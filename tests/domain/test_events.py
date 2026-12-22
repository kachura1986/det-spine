"""Unit tests for lifecycle AgentEvent models, validate_event_sink, emit_agent_event, and StreamingAgentRunner protocol."""
import asyncio
import functools
import logging
from dataclasses import FrozenInstanceError
from typing import Any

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

from det_spine import AgentResult, PydanticAgentRunner, Task, Trace
from det_spine._context import bind_run_id
from det_spine.domain import (
    AgentEvent,
    FinalizingEvent,
    FinishedEvent,
    PostconditionCheckedEvent,
    RunStartedEvent,
    StepStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    emit_agent_event,
    validate_event_sink,
)
from det_spine.runner import StreamingAgentRunner

# ---------------------------------------------------------------------------
# Event dataclasses: frozen, slots, kind defaults, and required fields
# ---------------------------------------------------------------------------

def test_event_dataclasses_are_frozen_slotted_and_carry_expected_kinds() -> None:
    """All seven lifecycle event models are frozen, use __slots__ without __dict__, and set exact kind literals."""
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
# emit_agent_event: None no-op, delivery, fail-open Exception, CancelledError propagation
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
