"""Tests for AgentService.run(event_sink=...), AgentService.stream(), and AgentEventStream lifecycle."""
import asyncio
import contextlib
import gc
import logging
import threading
import warnings
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from _testing import (
    EchoArgs,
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
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS,
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    TRACE_SCHEMA_VERSION,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentResult,
    TariffRates,
    Task,
    TerminationReason,
    Tool,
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
    ToolStartedEvent,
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


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1.0, True, False, float("nan"), float("inf"), float("-inf"), "1.0"],
    ids=["zero", "neg", "bool_true", "bool_false", "nan", "inf", "neg_inf", "str"],
)
def test_service_and_stream_validate_sink_and_queue_put_timeouts_fail_fast(
        service_kwargs,
        bad_timeout: Any,
):
    """AgentService.__init__ validates sink_timeout_seconds (including runner inheritance) and stream() validates queue_put_timeout_seconds synchronously."""
    with pytest.raises(ValueError, match="sink_timeout_seconds"):
        AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1), sink_timeout_seconds=bad_timeout)

    class _BadTimeoutRunner(FakeRunner):
        sink_timeout_seconds = bad_timeout

    with pytest.raises(ValueError, match="runner.sink_timeout_seconds"):
        AgentService(
            **{**service_kwargs, "runner": _BadTimeoutRunner()},
            semaphore=asyncio.Semaphore(1),
        )

    service = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    with pytest.raises(ValueError, match="queue_put_timeout_seconds"):
        service.stream([user_msg()], queue_put_timeout_seconds=bad_timeout)


def test_service_inherits_runner_sink_timeout_seconds_and_allows_explicit_override(service_kwargs):
    """AgentService defaults to runner.sink_timeout_seconds when present, else DEFAULT_EVENT_SINK_TIMEOUT_SECONDS, and allows explicit override including None."""
    plain_svc = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    assert plain_svc._sink_timeout_seconds == DEFAULT_EVENT_SINK_TIMEOUT_SECONDS

    runner_with_custom = build_pydantic_runner(
        model=make_text_model("ok", repeat_last=True),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=1,
        sink_timeout_seconds=1.25,
    )
    assert runner_with_custom.sink_timeout_seconds == 1.25

    inherited_svc = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
    )
    assert inherited_svc._sink_timeout_seconds == 1.25

    overridden_none = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
        sink_timeout_seconds=None,
    )
    assert overridden_none._sink_timeout_seconds is None

    overridden_val = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
        sink_timeout_seconds=0.5,
    )
    assert overridden_val._sink_timeout_seconds == 0.5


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


async def test_failing_event_sink_is_fail_open_without_affecting_budget_or_trace(trace_writer, caplog):
    """A raising EventSink does not abort the run, deduplicates per-run WARNING logs, and leaves Budget and Trace intact."""
    runner = build_pydantic_runner(
        model=make_text_model("ok-despite-sink"),
        tools=[],
        registry=ToolRegistry([]),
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


async def test_plain_runner_event_sink_antispam_and_timeout_fail_open(service_kwargs, trace_writer, caplog):
    """Plain AgentRunner (FakeRunner) applies per-run anti-spam and sink_timeout_seconds fail-open without leaking resources."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)

    # (A) Failing sink on FakeRunner: 2 calls (run_started, finished) -> 1 error + 1 summary(suppressed_count=1)
    service_fail = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="plain_antispam",
    )
    failing_sink = FailingEventSink()
    with caplog.at_level(logging.WARNING, logger="det_spine.domain.events"):
        res_fail = await service_fail.run([user_msg("hi")], event_sink=failing_sink)

    assert res_fail.answer == "ok"
    assert failing_sink.calls == 2
    sink_errors = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_error"]
    suppressed = [r for r in caplog.records if getattr(r, "error_code", None) == "event_sink_errors_suppressed"]
    assert len(sink_errors) == 1
    assert sink_errors[0].exc_info is not None
    assert len(suppressed) == 1
    assert suppressed[0].exc_info is None
    assert suppressed[0].suppressed_count == 1
    assert suppressed[0].agent == "plain_antispam"

    # (B) Hanging sink on FakeRunner cut off by sink_timeout_seconds on both boundary events
    class _HangingEventSink:
        def __init__(self) -> None:
            self.calls = 0

        async def on_event(self, event: AgentEvent) -> None:
            del event
            self.calls += 1
            await asyncio.Event().wait()

    caplog.clear()
    hanging_sink = _HangingEventSink()
    service_hang = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="plain_timeout",
        sink_timeout_seconds=0.03,
    )
    with assert_no_resource_warnings():
        with caplog.at_level(logging.WARNING, logger="det_spine.domain.events"):
            res_hang = await asyncio.wait_for(
                service_hang.run([user_msg("hi")], event_sink=hanging_sink),
                timeout=1.0,
            )

    assert res_hang.answer == "ok"
    assert hanging_sink.calls == 2
    assert [r.error_code for r in caplog.records] == ["event_sink_error", "event_sink_errors_suppressed"]
    assert caplog.records[0].exc_info is not None
    assert issubclass(caplog.records[0].exc_info[0], TimeoutError)
    assert caplog.records[1].suppressed_count == 1
    assert caplog.records[1].exc_info is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


# ---------------------------------------------------------------------------
# Backpressure, stalled-consumer timeout, early cancellation, errors & BaseException propagation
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


async def test_stream_internal_queue_sink_is_not_cut_off_by_short_runner_sink_timeout(trace_writer):
    """AgentService.stream() guards _QueueEventSink with timeout_seconds=None so runner.sink_timeout_seconds does not drop backpressured events."""
    runner = build_pydantic_runner(
        model=make_text_model("slow-consumer-ok"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=2,
        sink_timeout_seconds=0.02,
    )
    service = AgentService(
        runner=runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
        semaphore=asyncio.Semaphore(1),
        agent_name="slow_consumer_agent",
    )

    received: list[AgentEvent] = []
    async with service.stream(
            [user_msg("hi")],
            max_queue_size=1,
            queue_put_timeout_seconds=2.0,
    ) as stream:
        first = await stream.__anext__()
        received.append(first)
        # Pause longer than runner.sink_timeout_seconds (0.02s) but well below queue_put_timeout_seconds (2.0s)
        await asyncio.sleep(0.06)
        async for ev in stream:
            received.append(ev)

    assert [ev.kind for ev in received] == ["run_started", "step_started", "finished"]
    assert stream.result is not None
    assert stream.result.answer == "slow-consumer-ok"


async def test_stream_queue_put_timeout_mid_producer_aborts_and_frees_resources(service_kwargs, trace_writer):
    """Stalling a stream consumer mid-run trips queue_put_timeout_seconds, cancels producer, frees both semaphores and Trace, and raises TimeoutError on next read."""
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
                for step in range(1, 10):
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
        agent_name="stalled_mid_agent",
    )

    with assert_no_resource_warnings():
        with bind_run_id("outer-stalled-mid"):
            async with service.stream(
                    [user_msg("stall-mid")],
                    max_queue_size=1,
                    queue_put_timeout_seconds=0.05,
            ) as stream:
                first = await stream.__anext__()
                assert isinstance(first, RunStartedEvent)
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())

                # Consumer stops reading; producer fills queue(1) with step 1 and times out putting step 2
                await asyncio.wait_for(producer_done.wait(), timeout=2.0)

                assert producer_cancelled.is_set() is True
                await assert_free_slots(agent_sem, 1)
                await assert_free_slots(global_sem, 1)
                assert trace_writer.flush()
                assert not trace_writer._active_runs
                assert get_current_run_id() == "outer-stalled-mid"

                # Waking consumer immediately gets TimeoutError and closes stream without hanging
                with pytest.raises(TimeoutError, match="consumer stopped reading"):
                    await asyncio.wait_for(stream.__anext__(), timeout=1.0)
                assert stream.closed is True

    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


async def test_stream_queue_put_timeout_on_stream_end_sentinel_frees_resources_and_raises(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """Stalling before _STREAM_END logs stream_consumer_timeout, preserves stream.result, leaves Trace clean, and raises TimeoutError."""
    producer_done = asyncio.Event()
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="stalled_end_agent",
    )

    with assert_no_resource_warnings():
        with caplog.at_level(logging.WARNING, logger="det_spine.service"):
            async with service.stream(
                    [user_msg("stall-end")],
                    max_queue_size=1,
                    queue_put_timeout_seconds=0.05,
            ) as stream:
                # Consume RunStartedEvent; producer puts FinishedEvent into the 1-slot queue, finishes run,
                # releases semaphores & Trace, then blocks on queue.put(_STREAM_END) until timeout.
                first = await stream.__anext__()
                assert isinstance(first, RunStartedEvent)
                run_id = first.run_id
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())

                await asyncio.wait_for(producer_done.wait(), timeout=2.0)

                await assert_free_slots(agent_sem, 1)
                await assert_free_slots(global_sem, 1)
                assert trace_writer.flush()
                assert not trace_writer._active_runs

                with pytest.raises(TimeoutError, match="stream end sentinel"):
                    await asyncio.wait_for(stream.__anext__(), timeout=1.0)
                assert stream.closed is True
                assert stream.result is not None
                assert stream.result.answer == "ok"

    assert stream.result is not None
    assert stream.result.answer == "ok"
    warnings_logged = [r for r in caplog.records if getattr(r, "error_code", None) == "stream_consumer_timeout"]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].run_id == run_id
    records = read_jsonl(trace_writer.runs_dir / f"{run_id}.jsonl")
    assert [r["t"] for r in records] == ["start"]
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


async def test_stream_end_sentinel_timeout_preserves_run_id_on_unhandled_producer_error(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """When producer crashes with state.result=None and _STREAM_END times out, WARNING retains trace.run_id and original error propagates."""
    producer_done = asyncio.Event()

    async def _crash(*, task: Task, trace: Trace) -> AgentResult:
        del task, trace
        raise RuntimeError("producer-boom")

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner(_crash)},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="crashing_end_agent",
    )

    with assert_no_resource_warnings():
        with bind_run_id("outer-unrelated-run-id"):
            with caplog.at_level(logging.WARNING, logger="det_spine.service"):
                async with service.stream(
                        [user_msg("crash-and-stall")],
                        max_queue_size=1,
                        queue_put_timeout_seconds=0.05,
                ) as stream:
                    # Consume RunStartedEvent; producer crashes, fills queue(1) with FinishedEvent(status='failed'),
                    # exits bind_run_id with state.result=None, then times out putting _STREAM_END.
                    first = await stream.__anext__()
                    assert isinstance(first, RunStartedEvent)
                    run_id = first.run_id
                    assert stream._task is not None
                    stream._task.add_done_callback(lambda _t: producer_done.set())

                    await asyncio.wait_for(producer_done.wait(), timeout=2.0)

                    assert stream.result is None
                    assert stream._state.run_id == run_id

                    with pytest.raises(RuntimeError, match="producer-boom"):
                        await asyncio.wait_for(stream.__anext__(), timeout=1.0)
                    assert stream.closed is True

    warnings_logged = [r for r in caplog.records if getattr(r, "error_code", None) == "stream_consumer_timeout"]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].run_id == run_id
    assert warnings_logged[0].run_id != "outer-unrelated-run-id"
    assert warnings_logged[0].agent == "crashing_end_agent"
    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


async def test_stream_consumer_timeout_vs_external_aclose_in_jsonl_trace(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """Distinguish stalled stream consumer timeout from external aclose() in JSONL across parallel tools, single-step finish, and plain FakeRunner."""
    tool_entered = asyncio.Event()
    release_tool = asyncio.Event()

    async def _safe_tool_fn(value: str = "ok") -> str:
        tool_entered.set()
        if value == "block":
            await release_tool.wait()
        else:
            await asyncio.sleep(0.02)
        return f"OK:{value}"

    safe_tool = Tool(
        name="safe_echo",
        description="Concurrency-safe echo tool",
        fn=_safe_tool_fn,
        args_model=EchoArgs,
        concurrency_safe=True,
    )
    tariff = TariffRates(input_cost_per_million=100.0, output_cost_per_million=200.0)
    limits = make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=10_000, max_cost=0.5)

    def _make_parallel_batch_model(block_tools: bool) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            val = "block" if block_tools else "fast"
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="safe_echo", args={"value": val}, tool_call_id="p1"),
                    ToolCallPart(tool_name="safe_echo", args={"value": f"{val}_2"}, tool_call_id="p2"),
                ],
                usage=RequestUsage(input_tokens=40, output_tokens=10),
            )

        return FunctionModel(_handler, model_name="fake-parallel-stream")

    # (A) Parallel tool batch via AgentService.stream() through _GuardedEventSink:
    #     stalled consumer records ('error', 'stream_consumer_timeout') -> ('unexpected_error', 'CancelledError') with real Budget.
    parallel_runner = build_pydantic_runner(
        model=_make_parallel_batch_model(block_tools=False),
        tools=[safe_tool],
        registry=ToolRegistry([safe_tool], default_timeout_seconds=5.0, max_output_chars=1000),
        policy=AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=4),
        max_steps=limits.max_steps,
        tariff=tariff,
    )
    parallel_service = AgentService(
        runner=parallel_runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=limits,
        semaphore=asyncio.Semaphore(1),
        agent_name="parallel_stream_agent",
    )
    producer_done = asyncio.Event()
    with assert_no_resource_warnings():
        with caplog.at_level(logging.WARNING, logger="det_spine.service"):
            async with parallel_service.stream(
                    [user_msg("parallel-stall")],
                    max_queue_size=1,
                    queue_put_timeout_seconds=0.05,
            ) as stream:
                first = await stream.__anext__()
                assert isinstance(first, RunStartedEvent)
                stalled_run_id = first.run_id
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())

                await asyncio.wait_for(producer_done.wait(), timeout=2.0)
                with pytest.raises(TimeoutError, match="consumer stopped reading"):
                    await asyncio.wait_for(stream.__anext__(), timeout=1.0)

    assert trace_writer.flush()
    stalled_records = read_jsonl(trace_writer.runs_dir / f"{stalled_run_id}.jsonl")
    assert [(r["t"], r.get("kind")) for r in stalled_records[-2:]] == [
        ("error", "stream_consumer_timeout"),
        ("unexpected_error", "CancelledError"),
    ]
    timeout_rec = stalled_records[-2]
    assert timeout_rec["step"] == 1
    assert timeout_rec["message"] == "TimeoutError"
    assert timeout_rec["budget"]["steps"] == "1/3"
    assert timeout_rec["budget"]["tokens"] == "50/10000"
    assert timeout_rec["budget"]["cost"] == "0.006000/0.5"
    assert any(getattr(r, "error_code", None) == "stream_consumer_timeout" for r in caplog.records)

    # (B) External aclose() / client disconnect writes only unexpected_error: CancelledError (no stream_consumer_timeout).
    caplog.clear()
    tool_entered.clear()
    disconnect_runner = build_pydantic_runner(
        model=_make_parallel_batch_model(block_tools=True),
        tools=[safe_tool],
        registry=ToolRegistry([safe_tool], default_timeout_seconds=5.0, max_output_chars=1000),
        policy=AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=4),
        max_steps=limits.max_steps,
        tariff=tariff,
    )
    disconnect_service = AgentService(
        runner=disconnect_runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=limits,
        semaphore=asyncio.Semaphore(1),
        agent_name="disconnect_stream_agent",
    )
    disconnected_run_id: str | None = None
    with assert_no_resource_warnings():
        with caplog.at_level(logging.WARNING, logger="det_spine.service"):
            async with disconnect_service.stream([user_msg("external-disconnect")], max_queue_size=4) as stream:
                async for ev in stream:
                    disconnected_run_id = ev.run_id
                    if isinstance(ev, ToolStartedEvent):
                        await asyncio.wait_for(tool_entered.wait(), timeout=2.0)
                        break

    assert disconnected_run_id is not None
    assert trace_writer.flush()
    disconnect_records = read_jsonl(trace_writer.runs_dir / f"{disconnected_run_id}.jsonl")
    assert not any(r.get("kind") == "stream_consumer_timeout" for r in disconnect_records)
    assert disconnect_records[-1]["t"] == "unexpected_error"
    assert disconnect_records[-1]["kind"] == "CancelledError"
    assert not any(getattr(r, "error_code", None) == "stream_consumer_timeout" for r in caplog.records)

    # (C) Single-step PydanticAgentRunner that already wrote t='finish' and times out delivering FinishedEvent
    #     must NOT append stream_consumer_timeout or unexpected_error after t='finish'.
    single_step_runner = build_pydantic_runner(
        model=make_text_model("done-fast"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=1,
    )
    single_step_service = AgentService(
        runner=single_step_runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=make_budget_limits(max_steps=1, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
        semaphore=asyncio.Semaphore(1),
        agent_name="post_finish_timeout_agent",
    )
    q_post_finish: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    sink_post_finish = _QueueEventSink(q_post_finish, put_timeout_seconds=0.05)
    with pytest.raises(asyncio.CancelledError):
        await single_step_service.run([user_msg("hi")], event_sink=sink_post_finish)

    assert sink_post_finish.consumer_timed_out is True
    post_finish_run_id = q_post_finish.get_nowait().run_id
    assert trace_writer.flush()
    post_finish_records = read_jsonl(trace_writer.runs_dir / f"{post_finish_run_id}.jsonl")
    assert post_finish_records[-1]["t"] == "finish"
    assert not any(r.get("kind") == "stream_consumer_timeout" for r in post_finish_records)

    # (D) Plain AgentRunner (FakeRunner) with max_queue_size=1 timing out on FinishedEvent before t='finish'
    #     writes ('error', 'stream_consumer_timeout') with step=0 and synthetic Budget before CancelledError.
    plain_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="plain_timeout_trace_agent",
    )
    q_plain: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    sink_plain = _QueueEventSink(q_plain, put_timeout_seconds=0.05)
    with pytest.raises(asyncio.CancelledError):
        await plain_service.run([user_msg("plain-stall")], event_sink=sink_plain)

    assert sink_plain.consumer_timed_out is True
    plain_run_id = q_plain.get_nowait().run_id
    assert trace_writer.flush()
    plain_records = read_jsonl(trace_writer.runs_dir / f"{plain_run_id}.jsonl")
    assert [(r["t"], r.get("kind")) for r in plain_records] == [
        ("start", None),
        ("error", "stream_consumer_timeout"),
        ("unexpected_error", "CancelledError"),
    ]
    assert plain_records[1]["step"] == 0
    assert plain_records[1]["message"] == "TimeoutError"


async def test_stream_consumer_timeout_on_failed_finished_event_records_trace_for_pydantic_and_plain_runners(
        service_kwargs,
        trace_writer,
):
    """Timing out while delivering FinishedEvent(status='failed') on a full queue records stream_consumer_timeout for both PydanticAgentRunner and FakeRunner."""
    # (A) PydanticAgentRunner via AgentService.stream(): StepStartedEvent fills max_queue_size=1,
    #     then unhandled RuntimeError before trace.finish() triggers FinishedEvent(status='failed') timeout.
    limits = make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0)
    pydantic_runner = build_pydantic_runner(
        model=make_text_model("before-crash"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=limits.max_steps,
    )

    def _crash_finish(**_kwargs: Any) -> AgentResult:
        raise RuntimeError("unhandled-pydantic-crash")

    setattr(pydantic_runner, "_finish", _crash_finish)

    pydantic_sem = asyncio.Semaphore(1)
    pydantic_service = AgentService(
        runner=pydantic_runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=limits,
        semaphore=pydantic_sem,
        agent_name="failing_pydantic_timeout_agent",
    )

    producer_done = asyncio.Event()
    with assert_no_resource_warnings():
        async with pydantic_service.stream(
                [user_msg("crash-after-step")],
                max_queue_size=1,
                queue_put_timeout_seconds=0.05,
        ) as stream:
            first = await stream.__anext__()
            assert isinstance(first, RunStartedEvent)
            pydantic_run_id = first.run_id
            assert stream._task is not None
            stream._task.add_done_callback(lambda _t: producer_done.set())

            await asyncio.wait_for(producer_done.wait(), timeout=2.0)
            with pytest.raises(TimeoutError, match="consumer stopped reading"):
                await asyncio.wait_for(stream.__anext__(), timeout=1.0)
            assert stream.result is None

    assert trace_writer.flush()
    assert not trace_writer._active_runs
    await assert_free_slots(pydantic_sem, 1)

    pydantic_records = read_jsonl(trace_writer.runs_dir / f"{pydantic_run_id}.jsonl")
    assert not any(r["t"] == "finish" for r in pydantic_records)
    assert [(r["t"], r.get("kind")) for r in pydantic_records[-2:]] == [
        ("error", "stream_consumer_timeout"),
        ("unexpected_error", "CancelledError"),
    ]
    assert pydantic_records[-2]["step"] == 1
    assert pydantic_records[-2]["message"] == "TimeoutError"
    assert pydantic_records[-2]["budget"]["steps"] == "1/2"
    assert pydantic_records[-2]["budget"]["tokens"] == "15/2000"

    # (B) Plain AgentRunner (FakeRunner) with full queue(1) holding RunStartedEvent:
    #     unhandled RuntimeError triggers FinishedEvent(status='failed') timeout -> stream_consumer_timeout at step=0.
    async def _crash_plain(*, task: Task, trace: Trace) -> AgentResult:
        del task, trace
        raise RuntimeError("unhandled-plain-crash")

    plain_sem = asyncio.Semaphore(1)
    plain_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner(_crash_plain)},
        semaphore=plain_sem,
        agent_name="failing_plain_timeout_agent",
    )
    q_plain: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    sink_plain = _QueueEventSink(q_plain, put_timeout_seconds=0.05)

    with assert_no_resource_warnings():
        with pytest.raises(asyncio.CancelledError):
            await plain_service.run([user_msg("crash-plain")], event_sink=sink_plain)

    assert sink_plain.consumer_timed_out is True
    plain_run_id = q_plain.get_nowait().run_id
    assert trace_writer.flush()
    assert not trace_writer._active_runs
    await assert_free_slots(plain_sem, 1)

    plain_records = read_jsonl(trace_writer.runs_dir / f"{plain_run_id}.jsonl")
    assert [(r["t"], r.get("kind")) for r in plain_records] == [
        ("start", None),
        ("error", "stream_consumer_timeout"),
        ("unexpected_error", "CancelledError"),
    ]
    assert plain_records[1]["step"] == 0
    assert plain_records[1]["message"] == "TimeoutError"


@pytest.mark.parametrize("runner_kind", ["pydantic", "plain"])
@pytest.mark.parametrize("sink_kind", ["public_consumer_timed_out", "truthy_mock_marker"])
async def test_external_cancel_with_user_sink_consumer_timed_out_attr_does_not_trace_stream_timeout(
        service_kwargs,
        trace_writer,
        runner_kind: Literal["pydantic", "plain"],
        sink_kind: Literal["public_consumer_timed_out", "truthy_mock_marker"],
):
    """External task cancellation with a user EventSink exposing consumer_timed_out=True or truthy mock attributes must not record stream_consumer_timeout."""
    started = asyncio.Event()

    if runner_kind == "pydantic":
        async def _blocking_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            started.set()
            await asyncio.Event().wait()
            return ModelResponse(parts=[TextPart(content="unreachable")])

        runner: Any = build_pydantic_runner(
            model=FunctionModel(_blocking_model, model_name="blocking-cancel"),
            tools=[],
            registry=ToolRegistry([]),
            policy=AgentPolicy(empty_limit=1, repeat_limit=1),
            max_steps=1,
        )
    else:
        async def _blocking_plain(*, task: Task, trace: Trace) -> AgentResult:
            del task, trace
            started.set()
            await asyncio.Event().wait()
            return fake_result()

        runner = FakeRunner(_blocking_plain)

    class _UserSink:
        consumer_timed_out = True

        def __init__(self, *, with_mock_marker: bool) -> None:
            self.events: list[AgentEvent] = []
            if with_mock_marker:
                self._det_spine_consumer_timed_out = MagicMock()

        async def on_event(self, event: AgentEvent) -> None:
            self.events.append(event)

    user_sink = _UserSink(with_mock_marker=(sink_kind == "truthy_mock_marker"))
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name=f"cancel_user_sink_{runner_kind}",
    )

    with assert_no_resource_warnings():
        run_task = asyncio.create_task(service.run([user_msg("cancel-me")], event_sink=user_sink))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    assert user_sink.events
    run_id = user_sink.events[0].run_id
    assert trace_writer.flush()
    assert not trace_writer._active_runs
    await assert_free_slots(semaphore, 1)

    records = read_jsonl(trace_writer.runs_dir / f"{run_id}.jsonl")
    assert not any(r.get("kind") == "stream_consumer_timeout" for r in records)
    assert records[-1]["t"] == "unexpected_error"
    assert records[-1]["kind"] == "CancelledError"


@pytest.mark.parametrize(
    ("timeout_path", "expected_match"),
    [
        ("on_event", "consumer stopped reading"),
        ("sentinel", "stream end sentinel"),
    ],
    ids=["on_event_timeout_race", "stream_end_sentinel_timeout_race"],
)
async def test_stream_queue_put_timeout_race_wakes_consumer_without_deadlock(
        service_kwargs,
        trace_writer,
        monkeypatch: pytest.MonkeyPatch,
        timeout_path: Literal["on_event", "sentinel"],
        expected_match: str,
):
    """Deterministically reproduce single-tick drain/timeout interleaving so consumer wakes with TimeoutError instead of hanging in queue.get()."""
    put_timeout_seconds = 10.0
    real_queue_cls = asyncio.Queue
    real_timeout = asyncio.timeout
    captured_timeouts: list[asyncio.Timeout] = []
    put_blocked = asyncio.Event()
    race_queues: list[Any] = []

    def _spy_timeout(delay: float | None) -> asyncio.Timeout:
        cm = real_timeout(delay)
        if delay == put_timeout_seconds:
            captured_timeouts.append(cm)
        return cm

    class _RaceQueue(real_queue_cls):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.armed = False
            self.fired = False
            self.blocked_putters = 0
            race_queues.append(self)

        async def put(self, item: Any) -> None:
            blocking = self.full()
            if blocking:
                self.blocked_putters += 1
                put_blocked.set()
            try:
                await super().put(item)
            finally:
                if blocking:
                    self.blocked_putters -= 1

        def get_nowait(self) -> Any:
            if self.armed and not self.fired:
                self.fired = True
                # Expire the producer's timeout BEFORE super().get_nowait() wakes the putter,
                # so timeout cancellation runs ahead of producer._step in the same event-loop turn
                # while this get_nowait() leaves the queue empty for the consumer's next __anext__().
                captured_timeouts[-1].reschedule(0.0)
            return super().get_nowait()

    class _FloodStreamingRunner:
        async def run(self, task: Task, *, trace: Trace) -> AgentResult:
            del task, trace
            return fake_result()

        async def run_streaming(self, task: Task, *, trace: Trace, event_sink: EventSink) -> AgentResult:
            del task
            await emit_agent_event(event_sink, RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name))
            for step in range(1, 5):
                await emit_agent_event(
                    event_sink,
                    StepStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name, step=step),
                )
            return fake_result()

    runner: Any = _FloodStreamingRunner() if timeout_path == "on_event" else FakeRunner()
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name=f"race_{timeout_path}_agent",
    )

    monkeypatch.setattr(asyncio, "Queue", _RaceQueue)
    monkeypatch.setattr(asyncio, "timeout", _spy_timeout)

    with assert_no_resource_warnings():
        async with service.stream(
                [user_msg(f"race-{timeout_path}")],
                max_queue_size=1,
                queue_put_timeout_seconds=put_timeout_seconds,
        ) as stream:
            first = await stream.__anext__()
            assert isinstance(first, RunStartedEvent)

            # Wait deterministically until the producer enters blocked super().put() on a full queue,
            # then yield once so it suspends inside the underlying queue wait before arming the race.
            await asyncio.wait_for(put_blocked.wait(), timeout=2.0)
            await asyncio.sleep(0)

            assert len(race_queues) == 1
            assert race_queues[0].blocked_putters == 1
            assert captured_timeouts
            race_queues[0].armed = True

            # Use real_timeout (no new Task / no intervening yield) so the second __anext__()
            # enters await self._queue.get() in the exact same loop turn while state.error is still None.
            async with real_timeout(1.0):
                drained = await stream.__anext__()
                if timeout_path == "on_event":
                    assert isinstance(drained, StepStartedEvent)
                else:
                    assert isinstance(drained, FinishedEvent)
                assert stream._state.error is None
                assert stream._queue.empty()

                with pytest.raises(TimeoutError, match=expected_match):
                    await stream.__anext__()

            assert stream.closed is True

    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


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
    assert [r["t"] for r in records] == ["start", "unexpected_error"]
    assert all(r["schema_version"] == TRACE_SCHEMA_VERSION for r in records)
    await assert_free_slots(semaphore, 1)


async def test_stream_break_after_failed_finished_event_still_logs_unhandled_exception(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """Breaking out of async for right after FinishedEvent(status='failed') still records ERROR with exc_info and run_id."""
    secret_msg = "SECRET-STREAM-BREAK-ON-FAILED"

    async def _boom(*, task: Task, trace: Trace) -> AgentResult:
        del task, trace
        raise RuntimeError(secret_msg)

    runner = FakeRunner(_boom)
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name="break_on_failed_agent",
    )

    received: list[AgentEvent] = []
    with assert_no_resource_warnings():
        with caplog.at_level(logging.ERROR, logger="det_spine.service"):
            async with service.stream([user_msg("crash")]) as stream:
                async for ev in stream:
                    received.append(ev)
                    if isinstance(ev, FinishedEvent) and ev.status == "failed":
                        break

    assert stream.closed is True
    assert stream.result is None
    assert [ev.kind for ev in received] == ["run_started", "finished"]
    assert isinstance(received[-1], FinishedEvent)
    assert received[-1].status == "failed"
    assert received[-1].error_code == "RuntimeError"

    run_id = received[0].run_id
    error_records = [
        r for r in caplog.records
        if r.levelno == logging.ERROR and getattr(r, "error_code", None) == "unexpected_error"
    ]
    assert len(error_records) == 1
    assert error_records[0].run_id == run_id
    assert error_records[0].agent == "break_on_failed_agent"
    assert error_records[0].exc_info is not None
    assert error_records[0].exc_info[0] is RuntimeError
    assert str(error_records[0].exc_info[1]) == secret_msg

    assert trace_writer.flush()
    assert not trace_writer._active_runs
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
