"""Tests for AgentService.run(event_sink=...), AgentService.stream(), and AgentEventStream lifecycle."""
import asyncio
import contextlib
import gc
import logging
import threading
import warnings
from typing import Any, Literal

import pytest
from _testing import (
    FailingEventSink,
    FakeRunner,
    RecordingEventSink,
    SyncEventSink,
    SyncReturningCoroEventSink,
    assert_free_slots,
    assert_no_resource_warnings,
    fake_result,
    make_budget_limits,
    make_mutable_binary_content,
    make_text_model,
    read_jsonl,
    user_msg,
)
from pydantic_ai.messages import BinaryContent

from det_spine import (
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
    EventSink,
    FinishedEvent,
    RunStartedEvent,
    StepStartedEvent,
    emit_agent_event,
)
from det_spine.runner import StreamingAgentRunner
from det_spine.runtime import build_pydantic_runner
from det_spine.service import DEFAULT_EVENT_QUEUE_SIZE, AgentEventStream, AgentService, _QueueEventSink
from det_spine.tools import ToolRegistry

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
    assert isinstance(sink.events[0], RunStartedEvent)
    assert sink.events[0].agent_name == "plain_agent"
    assert isinstance(sink.events[1], FinishedEvent)
    assert sink.events[1].status == "completed"
    assert sink.events[1].result == run_res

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
        budget_limits=make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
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
    assert [r["t"] for r in records] == ["step", "finish"]
    assert len([r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_error"]) == 3


# ---------------------------------------------------------------------------
# Backpressure, early cancellation, errors & BaseException propagation
# ---------------------------------------------------------------------------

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
    assert len(records) == 1
    assert records[0]["t"] == "unexpected_error"
    assert records[0]["kind"] == "_CustomFatalBaseError"
    assert records[0]["message_hash"] == stable_hash(secret_msg)
    assert records[0]["message_chars"] == len(secret_msg)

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


# ---------------------------------------------------------------------------
# Garbage-collection finalizer safety net
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gc_mode", ["on_loop", "off_loop"])
async def test_abandoned_stream_gc_cancels_producer_frees_resources_and_warns(
        service_kwargs,
        trace_writer,
        monkeypatch: pytest.MonkeyPatch,
        gc_mode: Literal["on_loop", "off_loop"],
):
    """GC'ing an abandoned AgentEventStream (on-loop or off-loop) cancels its producer, frees semaphores and Trace, and emits ResourceWarning."""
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
        agent_name=f"abandoned_{gc_mode}_agent",
    )

    loop = asyncio.get_running_loop()
    real_call_soon_threadsafe = loop.call_soon_threadsafe
    threadsafe_calls: list[tuple[int, Any]] = []

    def _spy_call_soon_threadsafe(callback: Any, *args: Any, **kwargs: Any) -> Any:
        threadsafe_calls.append((threading.get_ident(), callback))
        return real_call_soon_threadsafe(callback, *args, **kwargs)

    monkeypatch.setattr(loop, "call_soon_threadsafe", _spy_call_soon_threadsafe)

    holder: list[AgentEventStream] = []
    gc_thread: threading.Thread | None = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        async def _abandon_stream() -> None:
            stream = service.stream([user_msg(f"abandoned-{gc_mode}")], max_queue_size=2)
            async for ev in stream:
                assert isinstance(ev, RunStartedEvent)
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())
                # Let producer fill max_queue_size=2 and block indefinitely on queue.put()
                await asyncio.sleep(0.02)
                assert agent_sem.locked() is True
                assert global_sem.locked() is True
                assert len(trace_writer._active_runs) == 1
                if gc_mode == "off_loop":
                    holder.append(stream)
                break

        await _abandon_stream()

        if gc_mode == "off_loop":
            def _drop_and_collect_off_loop() -> None:
                holder.clear()
                gc.collect()
                gc.collect()

            gc_thread = threading.Thread(target=_drop_and_collect_off_loop)
            gc_thread.start()
            gc_thread.join(timeout=5.0)
            assert not gc_thread.is_alive()
        else:
            gc.collect()
            gc.collect()

        await asyncio.wait_for(producer_done.wait(), timeout=2.0)
        gc.collect()
        gc.collect()

    assert producer_cancelled.is_set() is True
    if gc_mode == "off_loop":
        assert gc_thread is not None
        assert len(threadsafe_calls) == 1
        assert threadsafe_calls[0][0] == gc_thread.ident
    else:
        assert threadsafe_calls == []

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


def test_finalize_unclosed_handles_closed_event_loop() -> None:
    """When the task's event loop is already closed, _finalize_unclosed closes the sink and warns without calling cancel()."""
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    assert closed_loop.is_closed() is True

    sink = _QueueEventSink(asyncio.Queue(maxsize=1))

    class _PendingTaskOnClosedLoop:
        def done(self) -> bool:
            return False

        def get_loop(self) -> asyncio.AbstractEventLoop:
            return closed_loop

        def cancel(self) -> bool:
            raise AssertionError("task.cancel() must not be called when loop.is_closed() is True")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AgentEventStream._finalize_unclosed(sink, _PendingTaskOnClosedLoop())  # type: ignore[arg-type]

    assert sink.closed is True
    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert len(resource_warnings) == 1
    assert "AgentEventStream was not closed" in str(resource_warnings[0].message)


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
