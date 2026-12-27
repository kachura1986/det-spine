"""Tests for AgentService.run(event_sink=...), AgentService.stream(), and AgentEventStream core lifecycle contracts."""
import asyncio
import contextlib
import logging
from typing import Any

import pytest
from _testing import (
    BAD_POSITIVE_FLOATS,
    BAD_POSITIVE_INTS,
    FailingEventSink,
    FakeRunner,
    FakeStreamingRunner,
    RecordingEventSink,
    SyncEventSink,
    SyncReturningCoroEventSink,
    assert_free_slots,
    assert_no_resource_warnings,
    make_budget_limits,
    make_mutable_binary_content,
    make_pydantic_runner,
    make_text_model,
    read_jsonl,
    user_msg,
)
from pydantic_ai.messages import BinaryContent

from det_spine import (
    DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS,
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    EVENT_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentResult,
    Task,
    TerminationReason,
    Trace,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine._utils import stable_hash
from det_spine.domain import (
    AgentEvent,
    FinishedEvent,
    RunStartedEvent,
    StepStartedEvent,
)
from det_spine.runner import StreamingAgentRunner
from det_spine.service import DEFAULT_EVENT_QUEUE_SIZE, AgentEventStream, AgentService

# ---------------------------------------------------------------------------
# Basic streaming, synchronous validation, staging & lazy start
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

    sink = RecordingEventSink()
    run_res = await service.run([user_msg("via-run")], event_sink=sink)
    assert [ev.kind for ev in sink.events] == ["run_started", "finished"]
    assert all(ev.schema_version == EVENT_SCHEMA_VERSION for ev in sink.events)
    assert isinstance(sink.events[0], RunStartedEvent)
    assert sink.events[0].agent_name == "plain_agent"
    assert isinstance(sink.events[1], FinishedEvent)
    assert sink.events[1].status == "completed"
    assert sink.events[1].result == run_res

    assert DEFAULT_EVENT_QUEUE_SIZE == 64
    assert DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS == 30.0
    assert DEFAULT_EVENT_SINK_TIMEOUT_SECONDS == 5.0
    streamed: list[AgentEvent] = []
    async with service.stream([user_msg("via-stream")]) as stream:
        assert isinstance(stream, AgentEventStream)
        assert stream.closed is False
        assert stream.result is None
        async for ev in stream:
            streamed.append(ev)

    assert [ev.kind for ev in streamed] == ["run_started", "finished"]
    assert all(ev.schema_version == EVENT_SCHEMA_VERSION for ev in streamed)
    assert isinstance(streamed[-1], FinishedEvent)
    assert stream.closed is True
    assert stream.result == streamed[-1].result
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    await assert_free_slots(semaphore, 1)


@pytest.mark.parametrize("bad_queue_size", BAD_POSITIVE_INTS)
def test_stream_rejects_invalid_max_queue_size_synchronously(service_kwargs, bad_queue_size: Any):
    """AgentService.stream() validates max_queue_size strictly and synchronously."""
    service = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    with pytest.raises(ValueError, match="max_queue_size"):
        service.stream([user_msg()], max_queue_size=bad_queue_size)


@pytest.mark.parametrize("bad_timeout", BAD_POSITIVE_FLOATS)
def test_stream_rejects_invalid_queue_put_timeout_seconds_synchronously(service_kwargs, bad_timeout: Any):
    """AgentService.stream() validates queue_put_timeout_seconds strictly and synchronously."""
    service = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    with pytest.raises(ValueError, match="queue_put_timeout_seconds"):
        service.stream([user_msg()], queue_put_timeout_seconds=bad_timeout)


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
        with pytest.raises(ValueError, match="queue_put_timeout_seconds"):
            service.stream([user_msg()], queue_put_timeout_seconds=0)
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink="not-a-sink")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink=SyncEventSink())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="event_sink"):
            await service.run([user_msg()], event_sink=SyncReturningCoroEventSink())  # type: ignore[arg-type]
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
    native_bin = make_mutable_binary_content(small_ba, vendor_metadata=bin_meta)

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


# ---------------------------------------------------------------------------
# Fail-open user EventSink anti-spam
# ---------------------------------------------------------------------------


async def test_failing_event_sink_is_fail_open_without_affecting_budget_or_trace(trace_writer, caplog):
    """A raising EventSink does not abort the run, deduplicates per-run WARNING logs, and leaves Budget and Trace intact."""
    runner = make_pydantic_runner(
        model=make_text_model("ok-despite-sink"),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=2,
    )
    limits = make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0)
    service = AgentService(
        runner=runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=limits,
        semaphore=asyncio.Semaphore(1),
        agent_name="resilient_agent",
    )

    sink = FailingEventSink()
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
    assert [r["t"] for r in records] == ["start", "step", "finish"]
    assert all(r["schema_version"] == TRACE_SCHEMA_VERSION for r in records)
    assert records[0]["model"] == "fake"
    assert records[0]["budget_limits"] == limits.model_dump()

    sink_errors = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_error"]
    suppressed = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_errors_suppressed"]
    assert len(sink_errors) == 1
    assert sink_errors[0].exc_info is not None
    assert len(suppressed) == 1
    assert suppressed[0].exc_info is None
    assert suppressed[0].suppressed_count == 2
    assert suppressed[0].agent == "resilient_agent"


async def test_plain_runner_event_sink_antispam_is_fail_open(service_kwargs, caplog):
    """Plain AgentRunner (FakeRunner) applies per-run anti-spam fail-open on a failing user EventSink."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="plain_antispam",
    )
    failing_sink = FailingEventSink()
    with caplog.at_level(logging.WARNING, logger="det_spine.domain.events"):
        res = await service.run([user_msg("hi")], event_sink=failing_sink)

    assert res.answer == "ok"
    assert failing_sink.calls == 2
    sink_errors = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_error"]
    suppressed = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_errors_suppressed"]
    assert len(sink_errors) == 1
    assert sink_errors[0].exc_info is not None
    assert len(suppressed) == 1
    assert suppressed[0].exc_info is None
    assert suppressed[0].suppressed_count == 1
    assert suppressed[0].agent == "plain_antispam"
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


# ---------------------------------------------------------------------------
# Backpressure, early cancellation, errors, BaseException & queue timeout
# ---------------------------------------------------------------------------


async def test_stream_backpressure_with_max_queue_size_1_preserves_finished_event(service_kwargs):
    """Bounded queue with max_queue_size=1 applies backpressure to the producer and still delivers FinishedEvent."""
    runner = FakeStreamingRunner(steps=5)
    assert isinstance(runner, StreamingAgentRunner) is True

    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    received: list[AgentEvent] = []
    async with service.stream([user_msg("burst")], max_queue_size=1) as stream:
        first = await stream.__anext__()
        received.append(first)
        assert isinstance(first, RunStartedEvent)

        # Let producer run while consumer is paused: max_queue_size=1 must stall it before finishing all 5 steps
        await asyncio.sleep(0.02)
        assert len(runner.emitted_steps) <= 2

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
    runner = FakeStreamingRunner(
        steps=99,
        step_delay=0.05,
        on_cancel=producer_cancelled.set,
    )

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="early_exit_agent",
    )

    seen_run_id: str | None = None
    with assert_no_resource_warnings():
        with bind_run_id("outer-stream-id"):
            raw_stream = service.stream([user_msg("stop-early")], max_queue_size=1)
            cm = raw_stream if close_mode == "async_with" else contextlib.aclosing(raw_stream)
            async with cm as stream:
                seen = 0
                async for ev in stream:
                    seen += 1
                    seen_run_id = ev.run_id
                    if seen == 2:
                        assert isinstance(ev, StepStartedEvent)
                        break

            assert raw_stream.closed is True
            assert producer_cancelled.is_set()
            assert runner.observed_run_ids == [seen_run_id]
            assert get_current_run_id() == "outer-stream-id"

    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


@pytest.mark.parametrize(
    "break_on_failed",
    [False, True],
    ids=["reraise_on_drain", "break_after_failed_event"],
)
async def test_stream_unhandled_runner_exception_emits_failed_event_logs_and_cleans_up(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
        break_on_failed: bool,
):
    """Unhandled runner exception emits FinishedEvent(status='failed'), logs ERROR with exc_info, records unexpected_error in JSONL, and reraises unless consumer breaks."""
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
        with caplog.at_level(logging.ERROR, logger="det_spine.service"):
            if break_on_failed:
                async with service.stream([user_msg("crash")]) as stream:
                    async for ev in stream:
                        received.append(ev)
                        if isinstance(ev, FinishedEvent) and ev.status == "failed":
                            break
            else:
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

    run_id = received[0].run_id
    error_records = [
        r for r in caplog.records
        if r.levelno == logging.ERROR and getattr(r, "error_code", None) == "unexpected_error"
    ]
    assert len(error_records) == 1
    assert error_records[0].run_id == run_id
    assert error_records[0].agent == "failing_stream_agent"
    assert error_records[0].exc_info is not None
    assert error_records[0].exc_info[0] is RuntimeError
    assert str(error_records[0].exc_info[1]) == secret_msg

    trace = runner.calls[0]["trace"]
    assert trace.closed is True
    assert trace_writer.flush()
    assert not trace_writer._active_runs
    assert trace.path is not None
    assert secret_msg not in trace.path.read_text(encoding="utf-8")
    records = read_jsonl(trace.path)
    assert [r["t"] for r in records] == ["start", "unexpected_error"]
    assert all(r["schema_version"] == TRACE_SCHEMA_VERSION for r in records)
    await assert_free_slots(semaphore, 1)


async def test_stream_propagates_non_exception_base_exception_to_consumer(service_kwargs, trace_writer):
    """A custom non-Exception BaseException (distinct from CancelledError) propagates to the stream consumer and cleans up resources."""

    class _CustomFatalBaseError(BaseException):
        pass

    secret_msg = "SECRET-BASE-EXCEPTION-PAYLOAD"

    async def _raise_fatal(*, task: Task, trace: Trace) -> AgentResult:
        del task, trace
        raise _CustomFatalBaseError(secret_msg)

    runner = FakeRunner(_raise_fatal)
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="fatal_base_stream_agent",
    )

    received: list[AgentEvent] = []
    with assert_no_resource_warnings():
        with bind_run_id("outer-fatal-id"):
            with pytest.raises(_CustomFatalBaseError, match=secret_msg):
                async with service.stream([user_msg("fatal")]) as stream:
                    async for ev in stream:
                        received.append(ev)

            assert get_current_run_id() == "outer-fatal-id"

    assert stream.closed is True
    assert stream.result is None
    assert [ev.kind for ev in received] == ["run_started"]
    assert get_current_run_id() is None

    trace = runner.calls[0]["trace"]
    assert trace.closed is True
    assert trace_writer.flush()
    assert not trace_writer._active_runs
    assert trace.path is not None
    assert secret_msg not in trace.path.read_text(encoding="utf-8")
    records = read_jsonl(trace.path)
    assert [r["t"] for r in records] == ["start", "unexpected_error"]
    assert all(r["schema_version"] == TRACE_SCHEMA_VERSION for r in records)
    unexpected = records[1]
    assert unexpected["t"] == "unexpected_error"
    assert unexpected["kind"] == "_CustomFatalBaseError"
    assert unexpected["message_hash"] == stable_hash(secret_msg)
    assert unexpected["message_chars"] == len(secret_msg)

    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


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
