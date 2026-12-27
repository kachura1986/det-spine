"""Tests for AgentService streaming timeouts, stalled-consumer JSONL traces, and queue timeout races."""
import asyncio
import logging
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from _testing import (
    EchoArgs,
    FakeRunner,
    FakeStreamingRunner,
    HangingEventSink,
    assert_free_slots,
    assert_no_resource_warnings,
    fake_result,
    make_budget_limits,
    make_pydantic_runner,
    make_text_model,
    read_jsonl,
    user_msg,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.service as service_mod
from det_spine import (
    AgentPolicy,
    AgentResult,
    TariffRates,
    Task,
    Tool,
    Trace,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine.domain import (
    AgentEvent,
    FinishedEvent,
    RunStartedEvent,
    StepStartedEvent,
    ToolStartedEvent,
)
from det_spine.service import AgentService, _QueueEventSink


def _make_parallel_tool_service(
        trace_writer,
        *,
        block_tools: bool,
        agent_name: str,
) -> tuple[AgentService, asyncio.Event, asyncio.Event]:
    """Build an AgentService with a two-call concurrency_safe=True tool batch and coordination events."""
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

    runner = make_pydantic_runner(
        model=FunctionModel(_handler, model_name="fake-parallel-stream"),
        tools=[safe_tool],
        policy=AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=4),
        max_steps=limits.max_steps,
        tariff=tariff,
    )
    service = AgentService(
        runner=runner,
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=limits,
        semaphore=asyncio.Semaphore(1),
        agent_name=agent_name,
    )
    return service, tool_entered, release_tool


# ---------------------------------------------------------------------------
# Internal queue sink vs. user EventSink timeout isolation
# ---------------------------------------------------------------------------

async def test_stream_internal_queue_sink_is_not_cut_off_by_short_runner_sink_timeout(trace_writer):
    """AgentService.stream() guards _QueueEventSink with timeout_seconds=None so runner.sink_timeout_seconds does not drop backpressured events."""
    runner = make_pydantic_runner(
        model=make_text_model("slow-consumer-ok"),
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


async def test_plain_runner_hanging_event_sink_times_out_fail_open_with_antispam(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """HangingEventSink on FakeRunner is cut off fail-open by sink_timeout_seconds on both boundary events with anti-spam summary."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    hanging_sink = HangingEventSink()
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name="plain_timeout",
        sink_timeout_seconds=0.03,
    )

    with assert_no_resource_warnings():
        with caplog.at_level(logging.WARNING, logger="det_spine.domain.events"):
            res = await asyncio.wait_for(
                service.run([user_msg("hi")], event_sink=hanging_sink),
                timeout=1.0,
            )

    assert res.answer == "ok"
    assert hanging_sink.calls == 2
    assert [r.error_code for r in caplog.records] == ["event_sink_error", "event_sink_errors_suppressed"]
    assert caplog.records[0].exc_info is not None
    assert caplog.records[0].exc_info[0] is not None
    assert issubclass(caplog.records[0].exc_info[0], TimeoutError)
    assert caplog.records[1].suppressed_count == 1
    assert caplog.records[1].exc_info is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs


# ---------------------------------------------------------------------------
# queue_put_timeout_seconds: mid-run, _STREAM_END sentinel, and run_id preservation
# ---------------------------------------------------------------------------

async def test_stream_queue_put_timeout_mid_producer_aborts_and_frees_resources(service_kwargs, trace_writer):
    """Stalling a stream consumer mid-run trips queue_put_timeout_seconds, cancels producer, frees both semaphores and Trace before aclose(), and raises TimeoutError on next read."""
    producer_cancelled = asyncio.Event()
    producer_done = asyncio.Event()

    runner = FakeStreamingRunner(
        steps=9,
        emit_finished=False,
        on_cancel=producer_cancelled.set,
    )
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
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

    # After __aexit__/aclose(): verify no double release() and preserved None result / restored ContextVar
    assert stream.result is None
    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


async def test_stream_queue_put_timeout_on_stream_end_sentinel_frees_resources_and_raises(
        service_kwargs,
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """Stalling before _STREAM_END logs stream_consumer_timeout, releases resources before aclose(), preserves stream.result, and raises TimeoutError."""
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

    # After __aexit__/aclose(): verify stream.result survived and no double release() occurred
    assert stream.result is not None
    assert stream.result.answer == "ok"
    warnings_logged = [r for r in caplog.records if getattr(r, "error_code", None) == "stream_consumer_timeout"]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].run_id == run_id
    records = read_jsonl(trace_writer.runs_dir / f"{run_id}.jsonl")
    assert [r["t"] for r in records] == ["start"]
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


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


# ---------------------------------------------------------------------------
# JSONL trace contracts: stream_consumer_timeout vs. external aclose vs. post-finish
# ---------------------------------------------------------------------------

async def test_stream_consumer_timeout_mid_parallel_tools_traces_real_budget_in_jsonl(
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """Stalled stream consumer mid-parallel tool batch records stream_consumer_timeout -> CancelledError with real Budget."""
    parallel_service, _, _ = _make_parallel_tool_service(
        trace_writer,
        block_tools=False,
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


async def test_stream_external_aclose_mid_tool_traces_only_cancelled_error_in_jsonl(
        trace_writer,
        caplog: pytest.LogCaptureFixture,
):
    """External aclose() / client disconnect writes only unexpected_error: CancelledError without stream_consumer_timeout."""
    disconnect_service, tool_entered, _ = _make_parallel_tool_service(
        trace_writer,
        block_tools=True,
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


async def test_stream_post_finish_consumer_timeout_does_not_append_after_finish_in_jsonl(trace_writer):
    """Timing out on FinishedEvent after t='finish' was already written leaves t='finish' as the final JSONL record."""
    single_step_runner = make_pydantic_runner(
        model=make_text_model("done-fast"),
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


async def test_stream_plain_runner_consumer_timeout_traces_step_zero_in_jsonl(service_kwargs, trace_writer):
    """Plain AgentRunner timing out on FinishedEvent before t='finish' records stream_consumer_timeout at step=0 before CancelledError."""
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


# ---------------------------------------------------------------------------
# Double-fault traceback preservation, user sink collision guard & timeout race
# ---------------------------------------------------------------------------

async def test_stream_consumer_timeout_on_failed_finished_event_records_trace_for_pydantic_and_plain_runners(
        service_kwargs,
        trace_writer,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
):
    """Timing out while delivering FinishedEvent(status='failed') on a full queue logs unexpected_error and records stream_consumer_timeout for both PydanticAgentRunner and FakeRunner."""
    # (A) PydanticAgentRunner via AgentService.stream(): StepStartedEvent fills max_queue_size=1,
    #     then unhandled RuntimeError in Trace.finish() before latching trace.finished triggers FinishedEvent(status='failed') timeout.
    limits = make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0)
    pydantic_runner = make_pydantic_runner(
        model=make_text_model("before-crash"),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=limits.max_steps,
    )

    def _crash_before_finish_latch(self: Trace, *_args: Any, **_kwargs: Any) -> None:
        del self
        raise RuntimeError("unhandled-pydantic-crash")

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
        with monkeypatch.context() as mp:
            mp.setattr(Trace, "finish", _crash_before_finish_latch)
            with caplog.at_level(logging.ERROR, logger="det_spine"):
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

    pydantic_error_logs = [
        r for r in caplog.records
        if r.levelno == logging.ERROR and getattr(r, "error_code", None) == "unexpected_error"
    ]
    assert len(pydantic_error_logs) == 1
    assert pydantic_error_logs[0].run_id == pydantic_run_id
    assert pydantic_error_logs[0].agent == "failing_pydantic_timeout_agent"
    assert pydantic_error_logs[0].exc_info is not None
    assert pydantic_error_logs[0].exc_info[0] is RuntimeError
    assert str(pydantic_error_logs[0].exc_info[1]) == "unhandled-pydantic-crash"
    assert pydantic_error_logs[0].exc_info[2] is not None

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
    caplog.clear()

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
        with caplog.at_level(logging.ERROR, logger="det_spine"):
            with pytest.raises(asyncio.CancelledError):
                await plain_service.run([user_msg("crash-plain")], event_sink=sink_plain)

    assert sink_plain.consumer_timed_out is True
    plain_run_id = q_plain.get_nowait().run_id
    assert trace_writer.flush()
    assert not trace_writer._active_runs
    await assert_free_slots(plain_sem, 1)

    plain_error_logs = [
        r for r in caplog.records
        if r.levelno == logging.ERROR and getattr(r, "error_code", None) == "unexpected_error"
    ]
    assert len(plain_error_logs) == 1
    assert plain_error_logs[0].run_id == plain_run_id
    assert plain_error_logs[0].agent == "failing_plain_timeout_agent"
    assert plain_error_logs[0].exc_info is not None
    assert plain_error_logs[0].exc_info[0] is RuntimeError
    assert str(plain_error_logs[0].exc_info[1]) == "unhandled-plain-crash"
    assert plain_error_logs[0].exc_info[2] is not None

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

        runner: Any = make_pydantic_runner(
            model=FunctionModel(_blocking_model, model_name="blocking-cancel"),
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
    """Deterministically reproduce single-tick drain/timeout interleaving (scoped to det_spine.service) so consumer wakes with TimeoutError instead of hanging in queue.get()."""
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

    class _ServiceAsyncioProxy:
        """Module-scoped asyncio proxy keeping Queue and timeout overrides isolated to det_spine.service."""

        Queue = _RaceQueue
        timeout = staticmethod(_spy_timeout)

        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

    runner: Any = (
        FakeStreamingRunner(steps=4, emit_finished=False)
        if timeout_path == "on_event"
        else FakeRunner()
    )
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name=f"race_{timeout_path}_agent",
    )

    monkeypatch.setattr(service_mod, "asyncio", _ServiceAsyncioProxy())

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
