"""Tests for AgentService Trace ownership, ContextVar run_id binding, postcondition overrides, error cleanup, and lifecycle streaming.

CONTRACT: AgentService forwards configuration and multi-turn history to Task/Trace, binds and restores run_id
via stdlib ContextVar (get_current_run_id), enforces postcondition UNSET/None/override precedence and __init__ validation,
falls back to Trace(None) on closed TraceWriter, closes Trace via its context manager while releasing the slot
on failure, and provides bounded backpressure lifecycle streaming via AgentService.stream() and run(event_sink=...).
"""
import asyncio
import contextlib
import gc
import logging
import warnings
from typing import Any

import pytest
from _testing import (
    FakeRunner,
    assert_free_slots,
    assert_no_resource_warnings,
    async_verifier,
    fake_result,
    make_text_model,
    read_jsonl,
    user_msg,
)
from pydantic_ai.messages import BinaryContent

from det_spine import (
    UNSET,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentResult,
    BudgetLimits,
    Finalization,
    Task,
    TerminationReason,
    Trace,
    TraceWriter,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine._utils import stable_hash
from det_spine.domain import (
    AgentEvent,
    EventSink,
    FinishedEvent,
    PostconditionSpec,
    RunStartedEvent,
    StepStartedEvent,
    emit_agent_event,
)
from det_spine.runner import StreamingAgentRunner
from det_spine.runtime import build_pydantic_runner
from det_spine.service import DEFAULT_EVENT_QUEUE_SIZE, AgentEventStream, AgentService
from det_spine.tools import ToolRegistry


async def test_multi_turn_dialog_with_assistant_role_preserved(service_kwargs):
    """Multi-turn history with 'user' and 'assistant' roles passes validation in order (unlike rejected 'system'/'tool' roles)."""
    runner = FakeRunner()

    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))
    dialog = [
        user_msg(role="user", content="Hello"),
        user_msg(role="assistant", content="Hi! How can I help?"),
        user_msg(role="user", content="What time is it?"),
    ]

    await service.run(dialog)

    assert runner.calls[0]["task"].initial_messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help?"},
        {"role": "user", "content": "What time is it?"},
    ]


async def test_service_forwards_configuration_to_task_and_trace(tmp_path):
    """system_prompt, budget_limits and trace_writer reach Task, Trace and runner unchanged."""
    runner = FakeRunner()

    budget_limits = BudgetLimits(max_steps=5, max_seconds=30, max_tokens=2000, max_cost=0.1)
    runs_dir = tmp_path / "custom_runs"
    with TraceWriter(runs_dir) as writer:
        service = AgentService(
            runner=runner,
            system_prompt="Custom system instructions.",
            trace_writer=writer,
            budget_limits=budget_limits,
            semaphore=asyncio.Semaphore(1),
        )

        await service.run([user_msg()])

    assert runner.calls[0]["task"].system_prompt == "Custom system instructions."
    assert runner.calls[0]["task"].budget_limits == budget_limits
    assert runner.calls[0]["trace"].path.parent == runs_dir


# ---------------------------------------------------------------------------
# agent_name: propagation into the Trace and Trace lifecycle ownership
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("agent_name", [None, "classifier_agent"])
async def test_agent_name_propagated_to_trace(service_kwargs, agent_name):
    """agent_name (default None) reaches Trace.agent_name; runner sees an open Trace and AgentService closes it via ``with trace:`` without ResourceWarning."""
    seen_closed_inside: list[bool] = []

    async def _observing_hook(*, task: Task, trace: Trace) -> AgentResult:
        del task
        seen_closed_inside.append(trace.closed)
        return fake_result()

    runner = FakeRunner(_observing_hook)

    semaphore = asyncio.Semaphore(1)
    kwargs = {**service_kwargs, "runner": runner, "semaphore": semaphore}
    if agent_name is not None:
        kwargs["agent_name"] = agent_name

    service = AgentService(**kwargs)

    with assert_no_resource_warnings():
        await service.run([user_msg()])

    trace = runner.calls[0]["trace"]
    assert seen_closed_inside == [False]
    assert trace.agent_name == agent_name
    assert trace.closed is True


@pytest.mark.parametrize("outer_run_id", [None, "outer-run-id"], ids=["no_outer", "with_outer"])
@pytest.mark.parametrize("should_raise", [False, True], ids=["ok", "raises"])
async def test_run_id_bound_during_run_and_restored_on_exit(
        service_kwargs, outer_run_id, should_raise,
):
    """run_id is bound to the active ContextVar during runner.run and restored in finally on any exit."""
    observed: dict[str, Any] = {}

    async def _hook(*args, **kwargs):
        observed["expected_run_id"] = kwargs["trace"].run_id
        observed["bound_run_id"] = get_current_run_id()
        if should_raise:
            raise RuntimeError("boom inside runner")

    runner = FakeRunner(_hook)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    async def _execute() -> None:
        if should_raise:
            with pytest.raises(RuntimeError, match="boom inside runner"):
                await service.run([user_msg()])
        else:
            await service.run([user_msg()])

    assert get_current_run_id() is None
    if outer_run_id is not None:
        with bind_run_id(outer_run_id):
            await _execute()
            assert get_current_run_id() == outer_run_id
    else:
        await _execute()
        assert get_current_run_id() is None

    assert observed["bound_run_id"] == observed["expected_run_id"]
    assert get_current_run_id() is None


async def test_closed_trace_writer_falls_back_to_noop_trace(service_kwargs, trace_writer, caplog):
    """A closed TraceWriter logs a warning and continues with a no-op Trace(None)."""

    async def _hook(*args, **kwargs):
        return AgentResult(
            run_id=kwargs["trace"].run_id,
            reason=TerminationReason.DONE,
            verified=True,
            answer="ok",
            steps=1,
            tokens=10,
            cost=0.0,
            seconds=0.1,
            history_len=1,
            trace_path=None,
            finalization=Finalization.NONE,
        )

    runner = FakeRunner(_hook)

    assert trace_writer.close() is True
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        result = await service.run([user_msg()])

    assert result.answer == "ok"
    assert result.trace_path is None
    assert runner.calls[0]["trace"].path is None
    assert runner.calls[0]["trace"].run_id
    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].error_code == "trace_create_failed"
    assert warnings_logged[0].run_id == result.run_id


# ---------------------------------------------------------------------------
# postcondition: precedence and __init__ fail-fast validation
# ---------------------------------------------------------------------------

async def test_postcondition_name_default_and_override_isolation(service_kwargs):
    """Omitting postcondition or passing UNSET inherits service default; None disables it; override without name resets postcondition_name to None."""

    def init_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    def per_run_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    def explicit_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    spec_verifier = PostconditionSpec(fn=async_verifier, name="spec_override_rule", timeout_seconds=1.5)

    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        postcondition=init_verifier,
        postcondition_name="service_default_rule",
    )

    await service.run([user_msg(content="q1")])
    await service.run([user_msg(content="q2")], postcondition=UNSET)
    await service.run([user_msg(content="q3")], postcondition=None)
    await service.run([user_msg(content="q4")], postcondition=per_run_verifier)
    await service.run(
        [user_msg(content="q5")],
        postcondition=explicit_verifier,
        postcondition_name="explicit_override_rule",
    )
    await service.run([user_msg(content="q6")], postcondition=async_verifier)
    await service.run([user_msg(content="q7")], postcondition=spec_verifier)
    await service.run(
        [user_msg(content="q8")],
        postcondition=spec_verifier,
        postcondition_name="spec_override_rule",
    )

    assert runner.calls[0]["task"].postcondition is init_verifier
    assert runner.calls[0]["task"].postcondition_name == "service_default_rule"
    assert runner.calls[1]["task"].postcondition is init_verifier
    assert runner.calls[1]["task"].postcondition_name == "service_default_rule"
    assert runner.calls[2]["task"].postcondition is None
    assert runner.calls[2]["task"].postcondition_name is None
    assert runner.calls[3]["task"].postcondition is per_run_verifier
    assert runner.calls[3]["task"].postcondition_name is None
    assert runner.calls[4]["task"].postcondition is explicit_verifier
    assert runner.calls[4]["task"].postcondition_name == "explicit_override_rule"
    assert runner.calls[5]["task"].postcondition is async_verifier
    assert runner.calls[5]["task"].postcondition_name is None
    assert runner.calls[6]["task"].postcondition is spec_verifier
    assert runner.calls[6]["task"].postcondition_name is None
    assert runner.calls[7]["task"].postcondition is spec_verifier
    assert runner.calls[7]["task"].postcondition_name == "spec_override_rule"


async def test_postcondition_none_logs_oneshot_warning_when_service_default_configured(
        service_kwargs, caplog,
):
    """Explicit postcondition=None on a service with a default postcondition logs a single WARNING per instance."""

    def init_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        agent_name="verified_agent",
        postcondition=init_verifier,
        postcondition_name="service_default_rule",
    )

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        # Validation failure before acquiring a slot must not burn the one-shot warning flag.
        with pytest.raises(ValueError, match="Messages cannot be empty"):
            await service.run([], postcondition=None)
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

        await service.run([user_msg(content="q1")], postcondition=None)
        await service.run([user_msg(content="q2")], postcondition=None)

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    rec = warnings_logged[0]
    assert rec.error_code == "postcondition_disabled_for_run"
    assert rec.agent == "verified_agent"
    assert rec.rule == "service_default_rule"
    assert rec.run_id == runner.calls[0]["trace"].run_id

    # PostconditionSpec default uses spec.name in the warning when postcondition_name is None.
    caplog.clear()
    spec_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="spec_agent",
        postcondition=PostconditionSpec(fn=async_verifier, name="spec_default_rule"),
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await spec_service.run([user_msg(content="q_spec")], postcondition=None)
    spec_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(spec_warnings) == 1
    assert spec_warnings[0].rule == "spec_default_rule"

    # Control: a service without a default postcondition stays silent on postcondition=None.
    caplog.clear()
    unverified_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="plain_agent",
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await unverified_service.run([user_msg(content="q3")], postcondition=None)
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_invalid_postcondition_name_in_init_fails_fast(service_kwargs):
    """Invalid, orphan, or conflicting postcondition_name fails fast in AgentService.__init__."""
    runner = FakeRunner()

    with pytest.raises(ValueError, match="postcondition is None"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=None,
            postcondition_name="orphan_rule",
        )

    with pytest.raises(ValueError, match="postcondition_name"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=lambda _a: (True, "ok"),
            postcondition_name="   ",
        )

    with pytest.raises(ValueError, match="conflicts with external name 'other_rule'"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=PostconditionSpec(fn=async_verifier, name="spec_rule"),
            postcondition_name="other_rule",
        )


def test_queue_timeout_seconds_validation_in_init_fails_fast(service_kwargs):
    """AgentService.__init__ accepts None or positive finite queue_timeout_seconds and rejects invalid values."""
    for valid_timeout in (None, 1, 0.25):
        svc = AgentService(
            **service_kwargs,
            semaphore=asyncio.Semaphore(1),
            queue_timeout_seconds=valid_timeout,
        )
        assert svc._queue_timeout_seconds == valid_timeout

    for bad_timeout in (0, -0.5, True, False, float("nan"), float("inf"), float("-inf"), "1.0"):
        with pytest.raises(ValueError, match="queue_timeout_seconds"):
            AgentService(
                **service_kwargs,
                semaphore=asyncio.Semaphore(1),
                queue_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# Trace lifecycle ownership and unexpected_error recording
# ---------------------------------------------------------------------------

async def test_unhandled_runner_exception_records_unexpected_error_and_closes_trace(
        service_kwargs, trace_writer,
):
    """An unhandled exception in runner.run() records zero-PII t='unexpected_error', closes Trace, and releases the slot for queued requests."""
    secret_msg = "SECRET-RUNNER-CRASH-PAYLOAD"
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _exploding_hook(*, task: Task, trace: Trace) -> AgentResult:
        nonlocal calls
        del task
        calls += 1
        assert trace.closed is False
        if calls == 1:
            entered.set()
            await release.wait()
            raise RuntimeError(secret_msg)
        return fake_result()

    runner = FakeRunner(_exploding_hook)
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name="crash_agent",
    )

    with assert_no_resource_warnings():
        first = asyncio.create_task(service.run([user_msg(content="first")]))
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        second = asyncio.create_task(service.run([user_msg(content="second")]))
        await asyncio.sleep(0)

        release.set()

        with pytest.raises(RuntimeError, match=secret_msg):
            await first

        second_result = await second

    assert second_result.reason == TerminationReason.DONE
    assert second_result.answer == "ok"

    trace = runner.calls[0]["trace"]
    assert trace.closed is True
    assert runner.calls[1]["trace"].closed is True
    assert trace.path is not None
    assert trace_writer.flush()

    raw = trace.path.read_text(encoding="utf-8")
    assert secret_msg not in raw

    records = read_jsonl(trace.path)
    assert len(records) == 1
    rec = records[0]
    assert rec["t"] == "unexpected_error"
    assert rec["agent"] == "crash_agent"
    assert rec["kind"] == "RuntimeError"
    assert rec["message_hash"] == stable_hash(secret_msg)
    assert rec["message_chars"] == len(secret_msg)
    await assert_free_slots(semaphore, 1)


async def test_unhandled_runner_exception_with_closed_trace_writer_propagates_cleanly(
        service_kwargs, trace_writer,
):
    """With a closed TraceWriter (no-op Trace(None)), an unhandled runner error propagates cleanly."""

    async def _exploding_hook(*, task: Task, trace: Trace) -> AgentResult:
        assert trace.path is None
        raise ValueError("boom with closed writer")

    runner = FakeRunner(_exploding_hook)
    assert trace_writer.close() is True

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore)

    assert get_current_run_id() is None
    with assert_no_resource_warnings():
        with pytest.raises(ValueError, match="boom with closed writer"):
            await service.run([user_msg()])

    assert runner.calls[0]["trace"].closed is True
    assert get_current_run_id() is None
    await assert_free_slots(semaphore, 1)


# ---------------------------------------------------------------------------
# Lifecycle streaming: AgentService.run(event_sink=...) & AgentService.stream()
# ---------------------------------------------------------------------------

async def test_plain_agent_runner_emits_service_level_events_in_run_and_stream(service_kwargs):
    """FakeRunner is not a StreamingAgentRunner; AgentService emits RunStartedEvent -> FinishedEvent around run()."""
    runner = FakeRunner()
    assert isinstance(runner, StreamingAgentRunner) is False

    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name="plain_agent",
    )

    sink_events: list[AgentEvent] = []

    class _Sink:
        async def on_event(self, event: AgentEvent) -> None:
            sink_events.append(event)

    run_res = await service.run([user_msg("via-run")], event_sink=_Sink())
    assert [ev.kind for ev in sink_events] == ["run_started", "finished"]
    assert isinstance(sink_events[0], RunStartedEvent)
    assert sink_events[0].agent_name == "plain_agent"
    assert isinstance(sink_events[1], FinishedEvent)
    assert sink_events[1].status == "completed"
    assert sink_events[1].result == run_res

    assert DEFAULT_EVENT_QUEUE_SIZE == 64
    streamed: list[AgentEvent] = []
    async with service.stream([user_msg("via-stream")]) as stream:
        assert isinstance(stream, AgentEventStream)
        assert stream.closed is False
        assert stream.result is None
        async for ev in stream:
            streamed.append(ev)

    assert [ev.kind for ev in streamed] == ["run_started", "finished"]
    assert isinstance(streamed[-1], FinishedEvent)
    assert stream.closed is True
    assert stream.result == streamed[-1].result
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    await assert_free_slots(semaphore, 1)


@pytest.mark.parametrize("bad_queue_size", [0, -1, True, False, 1.5], ids=["zero", "neg", "true", "false", "float"])
def test_stream_rejects_invalid_max_queue_size_synchronously(service_kwargs, bad_queue_size: Any):
    """AgentService.stream() validates max_queue_size strictly and synchronously."""
    service = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    with pytest.raises(ValueError, match="max_queue_size"):
        service.stream([user_msg()], max_queue_size=bad_queue_size)


async def test_stream_and_run_event_sink_validate_before_semaphore_and_trace(service_kwargs, trace_writer):
    """Invalid stream() arguments and invalid/synchronous run(event_sink=...) fail before slot acquisition and Trace creation."""
    runner = FakeRunner()
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
        max_attachment_bytes=8,
    )

    class _SyncSink:
        def on_event(self, event: AgentEvent) -> None:
            del event

    async def _noop_coro() -> None:
        return None

    class _SyncReturningCoroSink:
        def on_event(self, event: AgentEvent):
            del event
            return _noop_coro()

    oversized = BinaryContent(data=b"0123456789", media_type="image/png")

    await semaphore.acquire()
    try:
        with pytest.raises(ValueError, match="Messages cannot be empty"):
            service.stream([])
        with pytest.raises(ValueError, match="max_attachment_bytes"):
            service.stream([user_msg([oversized])])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="metadata must be a Mapping"):
            service.stream([user_msg()], metadata=["bad"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="explicit postcondition override"):
            service.stream([user_msg()], postcondition_name="orphan")
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink="not-a-sink")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink=_SyncSink())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink=_SyncReturningCoroSink())  # type: ignore[arg-type]
    finally:
        semaphore.release()

    assert trace_writer.flush()
    assert runner.calls == []
    assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
    await assert_free_slots(semaphore, 1)


async def test_stream_synchronously_snapshots_nested_messages_and_metadata_before_iteration(service_kwargs):
    """Mutating messages, nested multimodal dicts/lists, small buffers, or metadata between stream() and async for does not affect the run."""
    runner = FakeRunner()
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    img_part: dict[str, Any] = {"type": "image_url", "image_url": {"url": "https://example.test/orig.png"}}
    small_ba = bytearray(b"orig-bytes")
    bin_meta: dict[str, Any] = {"labels": ["l1"]}
    native_bin = BinaryContent(data=b"x", media_type="image/png", vendor_metadata=bin_meta)
    object.__setattr__(native_bin, "data", small_ba)

    content_list: list[Any] = [img_part, native_bin]
    messages = [user_msg(content_list)]  # type: ignore[arg-type]
    meta = {"tenant": "t-orig"}

    stream = service.stream(messages, metadata=meta)

    # Mutate all caller inputs BEFORE iteration begins
    messages.append(user_msg("injected", role="system"))
    content_list.append("mutated-tail")
    img_part["image_url"]["url"] = "https://evil.test/mutated.png"
    small_ba[:] = b"0000000000"
    bin_meta["labels"].append("mutated")
    meta["tenant"] = "t-mutated"

    async with stream:
        events = [ev async for ev in stream]

    assert [ev.kind for ev in events] == ["run_started", "finished"]
    task = runner.calls[0]["task"]
    assert task.metadata == {"tenant": "t-orig"}
    assert len(task.initial_messages) == 1
    parts = task.initial_messages[0]["content"]
    assert len(parts) == 2
    assert parts[0] == {"type": "image_url", "image_url": {"url": "https://example.test/orig.png"}}
    assert isinstance(parts[1], BinaryContent)
    assert type(parts[1].data) is bytes and parts[1].data == b"orig-bytes"
    assert parts[1].vendor_metadata == {"labels": ["l1"]}


async def test_stream_lazy_start_aclose_before_iteration_skips_semaphore_and_trace(service_kwargs, trace_writer):
    """Closing an uniterated AgentEventStream never acquires concurrency slots or creates Trace files."""
    runner = FakeRunner()
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
    )

    await semaphore.acquire()
    try:
        async with service.stream([user_msg("never-started")]) as stream:
            assert stream.closed is False
            assert stream.result is None
        assert stream.closed is True
        assert stream.result is None

        s2 = service.stream([user_msg("also-never-started")])
        await s2.aclose()
        assert s2.closed is True
        with pytest.raises(StopAsyncIteration):
            await s2.__anext__()
    finally:
        semaphore.release()

    assert trace_writer.flush()
    assert runner.calls == []
    assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
    await assert_free_slots(semaphore, 1)


async def test_failing_event_sink_is_fail_open_without_affecting_budget_or_trace(trace_writer, caplog):
    """A raising EventSink does not abort the run or alter Budget or JSONL Trace records."""
    runner = build_pydantic_runner(
        model=make_text_model("ok-despite-sink"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=2,
    )
    service = AgentService(
        runner=runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=BudgetLimits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
        semaphore=asyncio.Semaphore(1),
        agent_name="resilient_agent",
    )

    class _ExplodingSink:
        def __init__(self) -> None:
            self.calls = 0

        async def on_event(self, event: AgentEvent) -> None:
            del event
            self.calls += 1
            raise RuntimeError("sink exploded")

    sink = _ExplodingSink()
    with caplog.at_level(logging.WARNING, logger="det_spine.domain.events"):
        result = await service.run([user_msg("hi")], event_sink=sink)

    assert trace_writer.flush()
    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.answer == "ok-despite-sink"
    assert result.steps == 1
    assert result.tokens == 15
    assert sink.calls == 3  # run_started, step_started, finished
    assert result.trace_path is not None
    records = read_jsonl(result.trace_path)
    assert [r["t"] for r in records] == ["step", "finish"]
    assert len([r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_error"]) == 3


async def test_stream_backpressure_with_max_queue_size_1_preserves_finished_event(service_kwargs):
    """Bounded queue with max_queue_size=1 applies backpressure to the producer and still delivers FinishedEvent."""
    emitted_steps: list[int] = []

    class _BurstStreamingRunner:
        async def run(self, task: Task, *, trace: Trace) -> AgentResult:
            del task, trace
            return fake_result()

        async def run_streaming(self, task: Task, *, trace: Trace, event_sink: EventSink) -> AgentResult:
            del task
            await emit_agent_event(event_sink, RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name))
            for step in range(1, 6):
                await emit_agent_event(
                    event_sink,
                    StepStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name, step=step),
                )
                emitted_steps.append(step)
            res = fake_result()
            await emit_agent_event(
                event_sink,
                FinishedEvent(run_id=trace.run_id, agent_name=trace.agent_name, status="completed", result=res),
            )
            return res

    runner = _BurstStreamingRunner()
    assert isinstance(runner, StreamingAgentRunner) is True

    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    received: list[AgentEvent] = []
    async with service.stream([user_msg("burst")], max_queue_size=1) as stream:
        first = await stream.__anext__()
        received.append(first)
        assert isinstance(first, RunStartedEvent)

        # Let producer run while consumer is paused: max_queue_size=1 must stall it before finishing all 5 steps
        await asyncio.sleep(0.02)
        assert len(emitted_steps) <= 2

        async for ev in stream:
            received.append(ev)

    assert [ev.kind for ev in received] == [
        "run_started",
        "step_started",
        "step_started",
        "step_started",
        "step_started",
        "step_started",
        "finished",
    ]
    assert [ev.step for ev in received if isinstance(ev, StepStartedEvent)] == [1, 2, 3, 4, 5]
    assert isinstance(received[-1], FinishedEvent)
    assert received[-1].status == "completed"
    assert stream.result == received[-1].result


@pytest.mark.parametrize("close_mode", ["async_with", "aclosing"])
async def test_stream_early_exit_cancels_producer_and_frees_resources(service_kwargs, trace_writer, close_mode: str):
    """Exiting early via async with or contextlib.aclosing cancels producer and frees both semaphores, Trace, and ContextVar."""
    producer_cancelled = asyncio.Event()

    class _InfiniteStreamingRunner:
        async def run(self, task: Task, *, trace: Trace) -> AgentResult:
            del task, trace
            return fake_result()

        async def run_streaming(self, task: Task, *, trace: Trace, event_sink: EventSink) -> AgentResult:
            del task
            assert get_current_run_id() == trace.run_id
            await emit_agent_event(event_sink, RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name))
            try:
                for step in range(1, 100):
                    await emit_agent_event(
                        event_sink,
                        StepStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name, step=step),
                    )
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                producer_cancelled.set()
                raise
            return fake_result()

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": _InfiniteStreamingRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="early_exit_agent",
    )

    with assert_no_resource_warnings():
        with bind_run_id("outer-stream-id"):
            raw_stream = service.stream([user_msg("stop-early")], max_queue_size=1)
            cm = raw_stream if close_mode == "async_with" else contextlib.aclosing(raw_stream)
            async with cm as stream:
                seen = 0
                async for ev in stream:
                    seen += 1
                    if seen == 2:
                        assert isinstance(ev, StepStartedEvent)
                        break

            assert raw_stream.closed is True
            assert producer_cancelled.is_set()
            assert get_current_run_id() == "outer-stream-id"

    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


async def test_stream_unhandled_runner_exception_emits_failed_event_and_reraises(service_kwargs, trace_writer):
    """Unhandled runner exception emits FinishedEvent(status='failed', error_code=...), then reraises and closes Trace."""
    secret_msg = "SECRET-STREAM-RUNNER-CRASH"

    async def _boom(*, task: Task, trace: Trace) -> AgentResult:
        del task, trace
        raise RuntimeError(secret_msg)

    runner = FakeRunner(_boom)
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name="failing_stream_agent",
    )

    received: list[AgentEvent] = []
    with assert_no_resource_warnings():
        with pytest.raises(RuntimeError, match=secret_msg):
            async with service.stream([user_msg("crash")]) as stream:
                async for ev in stream:
                    received.append(ev)

    assert stream.closed is True
    assert stream.result is None
    assert [ev.kind for ev in received] == ["run_started", "finished"]
    assert isinstance(received[-1], FinishedEvent)
    assert received[-1].status == "failed"
    assert received[-1].result is None
    assert received[-1].error_code == "RuntimeError"
    assert secret_msg not in repr(received)

    trace = runner.calls[0]["trace"]
    assert trace.closed is True
    assert trace_writer.flush()
    assert trace.path is not None
    assert secret_msg not in trace.path.read_text(encoding="utf-8")
    records = read_jsonl(trace.path)
    assert len(records) == 1 and records[0]["t"] == "unexpected_error"
    await assert_free_slots(semaphore, 1)


async def test_stream_queue_timeout_raises_without_events_or_slot_leak(service_kwargs, trace_writer):
    """AgentService.stream() raises AgentQueueTimeoutError on slot timeout without emitting events or leaking slots."""
    runner = FakeRunner()
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
    )

    await semaphore.acquire()
    received: list[AgentEvent] = []
    try:
        with pytest.raises(AgentQueueTimeoutError):
            async with service.stream([user_msg("timeout")]) as stream:
                async for ev in stream:
                    received.append(ev)
    finally:
        semaphore.release()

    assert received == []
    assert stream.closed is True
    assert stream.result is None
    assert runner.calls == []
    assert trace_writer.flush()
    assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
    await assert_free_slots(semaphore, 1)


async def test_abandoned_stream_gc_cancels_producer_frees_resources_and_warns(service_kwargs, trace_writer):
    """GC'ing an abandoned AgentEventStream blocked on a full queue cancels its producer, frees both semaphores and Trace, and emits ResourceWarning."""
    producer_cancelled = asyncio.Event()
    producer_done = asyncio.Event()

    class _FloodStreamingRunner:
        async def run(self, task: Task, *, trace: Trace) -> AgentResult:
            del task, trace
            return fake_result()

        async def run_streaming(self, task: Task, *, trace: Trace, event_sink: EventSink) -> AgentResult:
            del task
            await emit_agent_event(event_sink, RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name))
            try:
                for step in range(1, 20):
                    await emit_agent_event(
                        event_sink,
                        StepStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name, step=step),
                    )
            except asyncio.CancelledError:
                producer_cancelled.set()
                raise
            return fake_result()

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": _FloodStreamingRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="abandoned_stream_agent",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        async def _abandon_stream() -> None:
            stream = service.stream([user_msg("abandoned")], max_queue_size=2)
            async for ev in stream:
                assert isinstance(ev, RunStartedEvent)
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())
                # Let producer fill max_queue_size=2 and block indefinitely on queue.put()
                await asyncio.sleep(0.02)
                assert agent_sem.locked() is True
                assert global_sem.locked() is True
                assert len(trace_writer._active_runs) == 1
                break

        await _abandon_stream()
        gc.collect()
        gc.collect()

        await asyncio.wait_for(producer_done.wait(), timeout=2.0)
        gc.collect()
        gc.collect()

    assert producer_cancelled.is_set() is True
    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert len(resource_warnings) == 1
    assert "AgentEventStream was not closed" in str(resource_warnings[0].message)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs

    # Service remains healthy and can immediately acquire both slots for subsequent runs
    follow_up = await service.run([user_msg("follow-up")])
    assert follow_up.answer == "ok"
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


async def test_stream_no_resource_warning_when_uniterated_or_fully_consumed(service_kwargs, trace_writer):
    """Uniterated or naturally exhausted AgentEventStream instances emit no ResourceWarning upon GC."""
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="clean_stream_agent",
    )

    with assert_no_resource_warnings():
        def _drop_uniterated() -> None:
            _ = service.stream([user_msg("never-iterated")])

        _drop_uniterated()

        async def _consume_without_context_manager() -> None:
            received = [ev async for ev in service.stream([user_msg("fully-consumed")])]
            assert [ev.kind for ev in received] == ["run_started", "finished"]

        await _consume_without_context_manager()

    assert trace_writer.flush()
    assert not trace_writer._active_runs
