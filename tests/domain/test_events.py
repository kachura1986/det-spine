"""Unit tests for lifecycle AgentEvent models, validate_event_sink, emit_agent_event, guard_event_sink, and StreamingAgentRunner protocol."""
import asyncio
import functools
import logging
from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import MagicMock

import pytest
from _testing import (
    FailingEventSink,
    FakeRunner,
    RecordingEventSink,
    SyncEventSink,
    SyncReturningCoroEventSink,
    fake_result,
    make_text_model,
)
from pydantic_ai import Agent

import det_spine
from det_spine import AgentResult, PydanticAgentRunner, Task, Trace
from det_spine._context import bind_run_id
from det_spine.domain import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    EVENT_SCHEMA_VERSION,
    AgentEvent,
    FinalizingEvent,
    FinishedEvent,
    PostconditionCheckedEvent,
    RunStartedEvent,
    StepStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    emit_agent_event,
    guard_event_sink,
    validate_event_sink,
)
from det_spine.domain.events import _GuardedEventSink
from det_spine.runner import StreamingAgentRunner

# ---------------------------------------------------------------------------
# Event dataclasses: frozen, slots, kind defaults, schema_version, and required fields
# ---------------------------------------------------------------------------

def test_event_dataclasses_are_frozen_slotted_and_carry_expected_kinds() -> None:
    """All seven lifecycle event models are frozen, use __slots__ without __dict__, and set exact kind literals and schema_version."""
    assert EVENT_SCHEMA_VERSION == 1
    assert det_spine.EVENT_SCHEMA_VERSION == EVENT_SCHEMA_VERSION
    assert DEFAULT_EVENT_SINK_TIMEOUT_SECONDS == 5.0
    assert det_spine.DEFAULT_EVENT_SINK_TIMEOUT_SECONDS == DEFAULT_EVENT_SINK_TIMEOUT_SECONDS

    result = fake_result()
    events: list[tuple[AgentEvent, str]] = [
        (RunStartedEvent(run_id='r1', agent_name='ag'), 'run_started'),
        (StepStartedEvent(run_id='r1', agent_name='ag', step=1), 'step_started'),
        (ToolStartedEvent(run_id='r1', agent_name='ag', step=1, tool_call_id='c1', tool_name='echo'), 'tool_started'),
        (
            ToolFinishedEvent(
                run_id='r1',
                agent_name='ag',
                step=1,
                tool_call_id='c1',
                tool_name='echo',
                status='ok',
                duration_ms=12,
            ),
            'tool_finished',
        ),
        (
            PostconditionCheckedEvent(
                run_id='r1',
                agent_name='ag',
                step=1,
                rule='rule_a',
                status='passed',
                attempt=1,
                retries=0,
                remaining_retries=3,
                duration_ms=4,
            ),
            'postcondition_checked',
        ),
        (FinalizingEvent(run_id='r1', agent_name='ag', step=1), 'finalizing'),
        (FinishedEvent(run_id='r1', agent_name='ag', status='completed', result=result), 'finished'),
    ]

    for event, expected_kind in events:
        assert event.kind == expected_kind
        assert event.schema_version == EVENT_SCHEMA_VERSION
        assert type(event.schema_version) is int
        assert hasattr(type(event), '__slots__')
        assert not hasattr(event, '__dict__')
        with pytest.raises(FrozenInstanceError):
            event.run_id = 'mutated'  # type: ignore[misc]


def test_tool_finished_event_requires_explicit_duration_ms() -> None:
    """ToolFinishedEvent has no default for duration_ms so callers must always report elapsed time."""
    with pytest.raises(TypeError, match='duration_ms'):
        ToolFinishedEvent(  # type: ignore[call-arg]
            run_id='r1',
            agent_name=None,
            step=1,
            tool_call_id='c1',
            tool_name='echo',
            status='ok',
        )


# ---------------------------------------------------------------------------
# FinishedEvent invariants
# ---------------------------------------------------------------------------

def test_finished_event_accepts_valid_status_combinations() -> None:
    """FinishedEvent accepts valid completed, failed, and cancelled payloads."""
    result = fake_result()

    completed = FinishedEvent(run_id='r1', agent_name='ag', status='completed', result=result)
    assert completed.result is result
    assert completed.error_code is None

    failed = FinishedEvent(run_id='r1', agent_name=None, status='failed', error_code='RuntimeError')
    assert failed.result is None
    assert failed.error_code == 'RuntimeError'

    cancelled = FinishedEvent(run_id='r1', agent_name='ag', status='cancelled')
    assert cancelled.result is None
    assert cancelled.error_code is None


@pytest.mark.parametrize(
    ('kwargs', 'expected_match'),
    [
        ({'status': 'completed', 'result': None}, 'requires result to be an AgentResult'),
        ({'status': 'completed', 'result': 'not-a-result'}, 'requires result to be an AgentResult'),
        ({'status': 'completed', 'result': fake_result(), 'error_code': 'RuntimeError'}, 'must have error_code=None'),
        ({'status': 'failed', 'result': fake_result(), 'error_code': 'RuntimeError'}, 'must have result=None'),
        ({'status': 'failed', 'error_code': None}, 'requires a non-empty error_code'),
        ({'status': 'failed', 'error_code': ''}, 'requires a non-empty error_code'),
        ({'status': 'failed', 'error_code': '   '}, 'requires a non-empty error_code'),
        ({'status': 'cancelled', 'result': fake_result()}, 'must have result=None'),
        ({'status': 'cancelled', 'error_code': 'CancelledError'}, 'must have error_code=None'),
        ({'status': 'unknown'}, 'FinishedEvent status must be'),
    ],
    ids=[
        'completed_missing_result',
        'completed_non_agent_result',
        'completed_with_error_code',
        'failed_with_result',
        'failed_none_error_code',
        'failed_empty_error_code',
        'failed_blank_error_code',
        'cancelled_with_result',
        'cancelled_with_error_code',
        'invalid_status',
    ],
)
def test_finished_event_rejects_invalid_status_invariants(kwargs: dict[str, Any], expected_match: str) -> None:
    """FinishedEvent.__post_init__ rejects inconsistent status/result/error_code combinations fail-fast."""
    with pytest.raises(ValueError, match=expected_match):
        FinishedEvent(run_id='r1', agent_name='ag', **kwargs)


# ---------------------------------------------------------------------------
# validate_event_sink: async callable validation & allow_none contract
# ---------------------------------------------------------------------------

def test_validate_event_sink_accepts_async_sinks_and_optional_none() -> None:
    """validate_event_sink returns valid async EventSink objects (including partial-wrapped async callables) by identity and handles allow_none."""

    class _AsyncCallableHandler:
        async def __call__(self, event: AgentEvent, *, tag: str = '') -> None:
            del event, tag

    class _AsyncAttrSink:
        def __init__(self) -> None:
            self.on_event = _AsyncCallableHandler()

    class _AsyncPartialAttrSink:
        def __init__(self) -> None:
            self.on_event = functools.partial(_AsyncCallableHandler(), tag='v1')

    class _AsyncNestedPartialAttrSink:
        def __init__(self) -> None:
            self.on_event = functools.partial(functools.partial(_AsyncCallableHandler(), tag='v1'))

    for sink in (
            RecordingEventSink(),
            _AsyncAttrSink(),
            _AsyncPartialAttrSink(),
            _AsyncNestedPartialAttrSink(),
    ):
        assert validate_event_sink(sink) is sink
        assert validate_event_sink(sink, allow_none=True) is sink
    assert validate_event_sink(None, allow_none=True) is None

    with pytest.raises(TypeError, match='event_sink must implement async on_event'):
        validate_event_sink(None)


def test_validate_event_sink_rejects_missing_non_callable_and_sync_on_event() -> None:
    """validate_event_sink rejects missing, non-callable, uninstantiated-class, and synchronous on_event (including partial wrappers and sync returning awaitable)."""

    class _NonCallableAttrSink:
        on_event = 'not-callable'

    class _SyncCallableHandler:
        def __call__(self, event: AgentEvent, *, tag: str = '') -> None:
            del event, tag

    class _AsyncCallableHandler:
        async def __call__(self, event: AgentEvent) -> None:
            del event

    class _SyncCallableAttrSink:
        def __init__(self) -> None:
            self.on_event = _SyncCallableHandler()

    class _SyncPartialAttrSink:
        def __init__(self) -> None:
            self.on_event = functools.partial(_SyncCallableHandler(), tag='v1')

    class _UninstantiatedAsyncClassAttrSink:
        def __init__(self) -> None:
            self.on_event = _AsyncCallableHandler

    class _PartialUninstantiatedAsyncClassAttrSink:
        def __init__(self) -> None:
            self.on_event = functools.partial(_AsyncCallableHandler)

    bad_sinks: list[Any] = [
        'not-a-sink',
        123,
        object(),
        _NonCallableAttrSink(),
        SyncEventSink(),
        SyncReturningCoroEventSink(),
        _SyncCallableAttrSink(),
        _SyncPartialAttrSink(),
        _UninstantiatedAsyncClassAttrSink(),
        _PartialUninstantiatedAsyncClassAttrSink(),
    ]

    for bad_sink in bad_sinks:
        with pytest.raises(TypeError, match=r'event_sink must implement async on_event\(event\);'):
            validate_event_sink(bad_sink, allow_none=False)
        with pytest.raises(TypeError, match=r'event_sink must implement async on_event\(event\) or be None;'):
            validate_event_sink(bad_sink, allow_none=True)


# ---------------------------------------------------------------------------
# emit_agent_event: None no-op, delivery, timeout, fail-open Exception, CancelledError propagation
# ---------------------------------------------------------------------------

async def test_emit_agent_event_noop_delivery_fail_open_and_cancellation(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """emit_agent_event handles None, delivers events, catches Exception fail-open, and propagates CancelledError."""
    event = RunStartedEvent(run_id='run-ev-1', agent_name='ag')

    # (A) None sink is a clean no-op
    await emit_agent_event(None, event)

    # (B) Normal sink receives events in order
    sink = RecordingEventSink()
    await emit_agent_event(sink, event)
    assert sink.events == [event]

    # (C) Failing sink is fail-open and logs WARNING with error_code='event_sink_error'
    exploding = FailingEventSink('sink crashed')
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        await emit_agent_event(exploding, event)
        with bind_run_id('bound-run-id'):
            await emit_agent_event(exploding, event)

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 2
    assert warnings_logged[0].error_code == 'event_sink_error'
    assert warnings_logged[0].event_kind == 'run_started'
    assert warnings_logged[0].run_id == 'run-ev-1'
    assert warnings_logged[1].run_id == 'bound-run-id'

    # (D) CancelledError is never swallowed by emit_agent_event
    class _CancellingSink:
        async def on_event(self, ev: AgentEvent) -> None:
            del ev
            raise asyncio.CancelledError

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with pytest.raises(asyncio.CancelledError):
            await emit_agent_event(_CancellingSink(), event)
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


@pytest.mark.parametrize(
    'bad_timeout',
    [0, -1.0, True, False, float('nan'), float('inf'), float('-inf'), '1.0'],
    ids=['zero', 'neg', 'bool_true', 'bool_false', 'nan', 'inf', 'neg_inf', 'str'],
)
async def test_emit_agent_event_rejects_invalid_timeout_seconds_even_when_sink_none(
        bad_timeout: Any,
) -> None:
    """emit_agent_event validates timeout_seconds fail-fast even when sink is None."""
    event = RunStartedEvent(run_id='run-bad-t', agent_name='ag')
    with pytest.raises(ValueError, match='timeout_seconds'):
        await emit_agent_event(None, event, timeout_seconds=bad_timeout)
    with pytest.raises(ValueError, match='timeout_seconds'):
        await emit_agent_event(RecordingEventSink(), event, timeout_seconds=bad_timeout)


async def test_emit_agent_event_timeout_cuts_off_hanging_sink_fail_open_and_propagates_cancel(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """emit_agent_event(..., timeout_seconds=...) cuts off a hanging sink fail-open while propagating external CancelledError."""
    event = RunStartedEvent(run_id='run-hang-1', agent_name='ag')
    entered = asyncio.Event()

    class _HangingSink:
        async def on_event(self, ev: AgentEvent) -> None:
            del ev
            entered.set()
            await asyncio.Event().wait()

    # (A) Hanging sink is cut off fail-open by timeout_seconds and logs WARNING with TimeoutError exc_info
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        await asyncio.wait_for(
            emit_agent_event(_HangingSink(), event, timeout_seconds=0.03),
            timeout=1.0,
        )

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].error_code == 'event_sink_error'
    assert warnings_logged[0].event_kind == 'run_started'
    assert warnings_logged[0].run_id == 'run-hang-1'
    assert warnings_logged[0].exc_info is not None
    assert issubclass(warnings_logged[0].exc_info[0], TimeoutError)

    # (B) External task cancellation while awaiting under timeout_seconds propagates without logging WARNING
    entered.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        task = asyncio.create_task(emit_agent_event(_HangingSink(), event, timeout_seconds=5.0))
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


# ---------------------------------------------------------------------------
# guard_event_sink: validation, anti-spam deduplication, recovery, timeout, idempotence
# ---------------------------------------------------------------------------

def test_guard_event_sink_validates_arguments_fail_fast() -> None:
    """guard_event_sink rejects invalid sink, run_id, agent_name, and timeout_seconds fail-fast."""
    valid_sink = RecordingEventSink()

    for bad_sink in (None, 'not-a-sink', SyncEventSink(), SyncReturningCoroEventSink()):
        with pytest.raises(TypeError, match='event_sink'):
            with guard_event_sink(bad_sink, run_id='r1'):  # type: ignore[arg-type]
                pass

    for bad_run_id in ('', '   ', None, 123):
        with pytest.raises(ValueError, match='run_id'):
            with guard_event_sink(valid_sink, run_id=bad_run_id):  # type: ignore[arg-type]
                pass

    for bad_agent in ('', '   ', 123):
        with pytest.raises(ValueError, match='agent_name'):
            with guard_event_sink(valid_sink, run_id='r1', agent_name=bad_agent):  # type: ignore[arg-type]
                pass

    for bad_timeout in (0, -1.0, True, False, float('nan'), float('inf'), '1.0'):
        with pytest.raises(ValueError, match='timeout_seconds'):
            with guard_event_sink(valid_sink, run_id='r1', timeout_seconds=bad_timeout):  # type: ignore[arg-type]
                pass


def test_guarded_event_sink_consumer_timed_out_tracks_internal_marker_only() -> None:
    """_GuardedEventSink.consumer_timed_out mirrors inner _det_spine_consumer_timed_out and ignores user attributes."""

    class _InternalStreamSink:
        def __init__(self) -> None:
            self._det_spine_consumer_timed_out = False

        async def on_event(self, event: AgentEvent) -> None:
            del event

    class _UserCollidingSink:
        consumer_timed_out = True

        async def on_event(self, event: AgentEvent) -> None:
            del event

    class _TruthyMockMarkerSink:
        _det_spine_consumer_timed_out = MagicMock()

        async def on_event(self, event: AgentEvent) -> None:
            del event

    internal_sink = _InternalStreamSink()
    with guard_event_sink(internal_sink, run_id='run-ct-1') as guarded:
        assert isinstance(guarded, _GuardedEventSink)
        assert guarded.consumer_timed_out is False
        assert guarded._det_spine_consumer_timed_out is False

        internal_sink._det_spine_consumer_timed_out = True
        assert guarded.consumer_timed_out is True
        assert guarded._det_spine_consumer_timed_out is True

    with guard_event_sink(_UserCollidingSink(), run_id='run-ct-2') as guarded_user:
        assert isinstance(guarded_user, _GuardedEventSink)
        assert guarded_user.consumer_timed_out is False
        assert guarded_user._det_spine_consumer_timed_out is False

    with guard_event_sink(_TruthyMockMarkerSink(), run_id='run-ct-3') as guarded_mock:
        assert isinstance(guarded_mock, _GuardedEventSink)
        assert guarded_mock.consumer_timed_out is False
        assert guarded_mock._det_spine_consumer_timed_out is False


async def test_guard_event_sink_logs_first_error_continues_for_recovery_and_emits_summary(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """guard_event_sink logs only the first error with exc_info, keeps calling inner for recovery, and emits one summary WARNING when suppressed > 0."""
    recovered: list[AgentEvent] = []

    class _FlakyRecoveringSink:
        def __init__(self) -> None:
            self.calls = 0

        async def on_event(self, ev: AgentEvent) -> None:
            self.calls += 1
            if self.calls == 4:
                recovered.append(ev)
                return
            raise RuntimeError(f'boom #{self.calls}')

    sink = _FlakyRecoveringSink()
    events = [
        RunStartedEvent(run_id='run-g1', agent_name='ag'),
        StepStartedEvent(run_id='run-g1', agent_name='ag', step=1),
        StepStartedEvent(run_id='run-g1', agent_name='ag', step=2),
        StepStartedEvent(run_id='run-g1', agent_name='ag', step=3),
        StepStartedEvent(run_id='run-g1', agent_name='ag', step=4),
    ]

    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with guard_event_sink(sink, run_id='run-g1', agent_name='ag') as guarded:
            for ev in events:
                await emit_agent_event(guarded, ev)

            # While still inside the run, only the first failure is logged (with traceback)
            mid_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert len(mid_warnings) == 1
            assert mid_warnings[0].error_code == 'event_sink_error'
            assert mid_warnings[0].event_kind == 'run_started'
            assert mid_warnings[0].run_id == 'run-g1'
            assert mid_warnings[0].exc_info is not None

    assert sink.calls == 5
    assert recovered == [events[3]]

    all_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(all_warnings) == 2
    assert all_warnings[1].error_code == 'event_sink_errors_suppressed'
    assert all_warnings[1].suppressed_count == 3
    assert all_warnings[1].run_id == 'run-g1'
    assert all_warnings[1].agent == 'ag'
    assert all_warnings[1].exc_info is None


async def test_guard_event_sink_omits_summary_when_zero_suppressed_and_is_idempotent(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """No summary log is emitted when suppressed_count == 0; nested guard_event_sink is idempotent and keeps outer timeout."""
    # (A) Single failure (suppressed_count == 0) emits only event_sink_error, no summary
    single_fail = FailingEventSink('once')
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with guard_event_sink(single_fail, run_id='run-single', agent_name='ag') as guarded:
            await emit_agent_event(guarded, RunStartedEvent(run_id='run-single', agent_name='ag'))

    warnings_single = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_single) == 1
    assert warnings_single[0].error_code == 'event_sink_error'

    # (B) Nested guard_event_sink returns the same object, preserves outer timeout_seconds=None, and emits one summary
    class _SlowThenFailingSink:
        def __init__(self) -> None:
            self.received: list[AgentEvent] = []
            self.calls = 0

        async def on_event(self, ev: AgentEvent) -> None:
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(0.03)
                self.received.append(ev)
                return
            raise RuntimeError('nested fail')

    nested_sink = _SlowThenFailingSink()
    ev1 = RunStartedEvent(run_id='run-idem', agent_name='ag')
    ev2 = StepStartedEvent(run_id='run-idem', agent_name='ag', step=1)
    ev3 = StepStartedEvent(run_id='run-idem', agent_name='ag', step=2)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with guard_event_sink(nested_sink, run_id='run-idem', agent_name='ag', timeout_seconds=None) as outer:
            with guard_event_sink(outer, run_id='run-idem', agent_name='ag', timeout_seconds=0.01) as inner:
                assert inner is outer
                await emit_agent_event(inner, ev1)  # 0.03s succeeds because outer timeout_seconds=None wins
                await emit_agent_event(inner, ev2)
                await emit_agent_event(inner, ev3)
            # Inner exit must NOT emit summary yet
            assert [r.error_code for r in caplog.records] == ['event_sink_error']

    assert nested_sink.received == [ev1]
    assert [r.error_code for r in caplog.records] == ['event_sink_error', 'event_sink_errors_suppressed']
    assert caplog.records[1].suppressed_count == 1


async def test_guard_event_sink_enforces_timeout_and_propagates_cancelled_error(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """guard_event_sink cuts off hanging sinks fail-open with deduplication and never catches CancelledError."""

    # (A) Timeout on two consecutive events -> 1 event_sink_error + 1 summary(suppressed_count=1)
    class _HangingSink:
        async def on_event(self, ev: AgentEvent) -> None:
            del ev
            await asyncio.Event().wait()

    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with guard_event_sink(_HangingSink(), run_id='run-to', agent_name='ag', timeout_seconds=0.03) as guarded:
            await asyncio.wait_for(
                emit_agent_event(guarded, RunStartedEvent(run_id='run-to', agent_name='ag')),
                timeout=1.0,
            )
            await asyncio.wait_for(
                emit_agent_event(guarded, StepStartedEvent(run_id='run-to', agent_name='ag', step=1)),
                timeout=1.0,
            )

    assert [r.error_code for r in caplog.records] == ['event_sink_error', 'event_sink_errors_suppressed']
    assert caplog.records[0].exc_info is not None
    assert issubclass(caplog.records[0].exc_info[0], TimeoutError)
    assert caplog.records[1].suppressed_count == 1
    assert caplog.records[1].exc_info is None

    # (B) CancelledError propagates out of guard_event_sink while still emitting summary for prior suppressed errors
    class _FailTwiceThenCancelSink:
        def __init__(self) -> None:
            self.calls = 0

        async def on_event(self, ev: AgentEvent) -> None:
            del ev
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError('transient')
            raise asyncio.CancelledError

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
        with pytest.raises(asyncio.CancelledError):
            with guard_event_sink(_FailTwiceThenCancelSink(), run_id='run-c', agent_name='ag') as guarded:
                await emit_agent_event(guarded, RunStartedEvent(run_id='run-c', agent_name='ag'))
                await emit_agent_event(guarded, StepStartedEvent(run_id='run-c', agent_name='ag', step=1))
                await emit_agent_event(guarded, StepStartedEvent(run_id='run-c', agent_name='ag', step=2))

    assert [r.error_code for r in caplog.records] == ['event_sink_error', 'event_sink_errors_suppressed']
    assert caplog.records[1].suppressed_count == 1


# ---------------------------------------------------------------------------
# StreamingAgentRunner @runtime_checkable protocol contract
# ---------------------------------------------------------------------------

def test_streaming_agent_runner_runtime_checkable_distinguishes_plain_and_streaming_runners() -> None:
    """isinstance(..., StreamingAgentRunner) is False for FakeRunner and True for PydanticAgentRunner and streaming runners."""
    assert isinstance(FakeRunner(), StreamingAgentRunner) is False

    agent: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
    pydantic_runner = PydanticAgentRunner(agent)
    assert isinstance(pydantic_runner, StreamingAgentRunner) is True

    class _CustomStreamingRunner:
        async def run(self, task: Task, *, trace: Trace) -> AgentResult:
            del task, trace
            return fake_result()

        async def run_streaming(self, task: Task, *, trace: Trace, event_sink: Any) -> AgentResult:
            del task, trace, event_sink
            return fake_result()

    assert isinstance(_CustomStreamingRunner(), StreamingAgentRunner) is True
