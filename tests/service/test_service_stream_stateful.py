"""Hypothesis RuleBasedStateMachine tests for AgentEventStream, _QueueEventSink, and _GuardedEventSink."""
import asyncio
import gc
import tempfile
import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
from _testing import (
    EchoArgs,
    FakeRunner,
    assert_free_slots,
    assert_tool_events_paired,
    make_budget_limits,
    make_pydantic_runner,
    read_jsonl,
    user_msg,
)
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    EVENT_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    AgentEvent,
    AgentEventStream,
    AgentPolicy,
    AgentService,
    FinishedEvent,
    TariffRates,
    Tool,
    Trace,
    TraceWriter,
    get_current_run_id,
)

type _RunnerKind = Literal[
    'pydantic_single',
    'pydantic_parallel_tools',
    'plain_fake',
    'raising_plain',
    'raising_pydantic',
]


def _build_single_step_model(gate: asyncio.Event) -> FunctionModel:
    """Return a single text response once ``gate`` is released."""

    async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        await gate.wait()
        return ModelResponse(
            parts=[TextPart(content='single-done')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name='stateful-single')


def _build_parallel_tools_model(gate: asyncio.Event) -> FunctionModel:
    """Emit two parallel concurrency_safe tool calls on step 1 (after ``gate``) and a final answer on step 2."""
    step = 0

    async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if step == 1:
            await gate.wait()
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='safe_echo', args={'value': 'a'}, tool_call_id='p1'),
                    ToolCallPart(tool_name='safe_echo', args={'value': 'b'}, tool_call_id='p2'),
                ],
                usage=RequestUsage(input_tokens=30, output_tokens=15),
            )
        return ModelResponse(
            parts=[TextPart(content='parallel-done')],
            usage=RequestUsage(input_tokens=30, output_tokens=10),
        )

    return FunctionModel(_handler, model_name='stateful-parallel')


def _build_raising_streaming_model(gate: asyncio.Event, *, steps_before_crash: int) -> FunctionModel:
    """Emit ``steps_before_crash`` steps (filling a ``max_queue_size`` queue with ``StepStartedEvent``) before crashing."""
    step = 0

    async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if step == 1:
            await gate.wait()
        content = 'trigger-crash' if step >= steps_before_crash else ''
        return ModelResponse(
            parts=[TextPart(content=content)],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name='stateful-raising')


class AgentEventStreamStateMachine(RuleBasedStateMachine):
    """Stateful model verifying AgentEventStream lifecycle, timeouts, aclose(), semaphores, and JSONL contracts."""

    def __init__(self) -> None:
        super().__init__()
        self._stack: ExitStack | None = None
        self._loop_runner: asyncio.Runner | None = None
        self._runs_dir: Path | None = None
        self._writer: TraceWriter | None = None
        self._caught_warnings: list[warnings.WarningMessage] = []

        self._runner_kind: _RunnerKind = 'plain_fake'
        self._use_put_timeout = False
        self._producer_gate: asyncio.Event | None = None
        self._producer_released = False
        self._global_sem: asyncio.Semaphore | None = None
        self._agent_sem: asyncio.Semaphore | None = None
        self._stream: AgentEventStream | None = None

        self._started = False
        self._exhausted_normally = False
        self._saw_timeout_error = False
        self._saw_runtime_error = False
        self._saw_finished_completed = False
        self._received_events: list[AgentEvent] = []
        self._run_id: str | None = None

    @initialize(
        runner_kind=st.sampled_from([
            'pydantic_single',
            'pydantic_parallel_tools',
            'plain_fake',
            'raising_plain',
            'raising_pydantic',
        ]),
        max_queue_size=st.integers(min_value=1, max_value=4),
        use_put_timeout=st.booleans(),
    )
    def init_stream(
            self,
            runner_kind: _RunnerKind,
            max_queue_size: int,
            use_put_timeout: bool,
    ) -> None:
        self._runner_kind = runner_kind
        self._use_put_timeout = use_put_timeout
        limits = make_budget_limits(max_steps=4, max_seconds=10.0, max_tokens=10_000, max_cost=0.5)

        stack = ExitStack()
        try:
            caught_warnings = stack.enter_context(warnings.catch_warnings(record=True))
            warnings.simplefilter('always')
            # Run GC while catch_warnings is still active so leaked ResourceWarnings are captured
            stack.callback(gc.collect)
            stack.callback(gc.collect)

            tmp_dir_name = stack.enter_context(tempfile.TemporaryDirectory(prefix='det_spine_stream_sm_'))
            runs_dir = Path(tmp_dir_name)
            loop_runner = stack.enter_context(asyncio.Runner())
            writer = TraceWriter(runs_dir, max_files=None, ttl_days=None)
            stack.callback(writer.close, 5.0)

            if runner_kind == 'raising_pydantic':
                def _crash_before_finish_latch(self_trace: Trace, *_args: Any, **_kwargs: Any) -> None:
                    del self_trace
                    raise RuntimeError('stateful-runner-boom')

                stack.enter_context(patch.object(Trace, 'finish', _crash_before_finish_latch))

            async def _setup() -> tuple[
                asyncio.Event,
                asyncio.Semaphore,
                asyncio.Semaphore,
                AgentEventStream,
            ]:
                gate = asyncio.Event()
                global_sem = asyncio.Semaphore(1)
                agent_sem = asyncio.Semaphore(1)

                if runner_kind == 'plain_fake':
                    async def _gated_ok(*, task: Any, trace: Any) -> None:
                        del task, trace
                        await gate.wait()

                    runner: Any = FakeRunner(_gated_ok)
                elif runner_kind == 'raising_plain':
                    async def _gated_boom(*, task: Any, trace: Any) -> Any:
                        del task, trace
                        await gate.wait()
                        raise RuntimeError('stateful-runner-boom')

                    runner = FakeRunner(_gated_boom)
                elif runner_kind == 'raising_pydantic':
                    runner = make_pydantic_runner(
                        model=_build_raising_streaming_model(gate, steps_before_crash=max_queue_size),
                        policy=AgentPolicy(empty_limit=5, repeat_limit=3),
                        max_steps=limits.max_steps,
                        tariff=TariffRates(input_cost_per_million=10.0, output_cost_per_million=20.0),
                    )
                elif runner_kind == 'pydantic_single':
                    runner = make_pydantic_runner(
                        model=_build_single_step_model(gate),
                        policy=AgentPolicy(empty_limit=2, repeat_limit=3),
                        max_steps=limits.max_steps,
                        tariff=TariffRates(input_cost_per_million=10.0, output_cost_per_million=20.0),
                    )
                else:
                    async def _safe_echo_fn(value: str = 'ok') -> str:
                        await asyncio.sleep(0)
                        return f'OK:{value}'

                    safe_tool = Tool(
                        name='safe_echo',
                        description='Concurrency-safe echo',
                        fn=_safe_echo_fn,
                        args_model=EchoArgs,
                        concurrency_safe=True,
                    )
                    runner = make_pydantic_runner(
                        model=_build_parallel_tools_model(gate),
                        tools=[safe_tool],
                        policy=AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=4),
                        max_steps=limits.max_steps,
                        tariff=TariffRates(input_cost_per_million=10.0, output_cost_per_million=20.0),
                    )

                service = AgentService(
                    runner=runner,
                    system_prompt='You are a stateful test agent.',
                    trace_writer=writer,
                    budget_limits=limits,
                    semaphore=global_sem,
                    agent_semaphore=agent_sem,
                    agent_name=f'sm_{runner_kind}',
                )
                put_timeout = 0.045 if use_put_timeout else None
                stream = service.stream(
                    [user_msg('go')],
                    max_queue_size=max_queue_size,
                    queue_put_timeout_seconds=put_timeout,
                )
                return gate, global_sem, agent_sem, stream

            gate, global_sem, agent_sem, stream = loop_runner.run(_setup())
        except BaseException:
            stack.close()
            raise

        self._stack = stack
        self._caught_warnings = caught_warnings
        self._runs_dir = runs_dir
        self._loop_runner = loop_runner
        self._writer = writer
        self._producer_gate = gate
        self._global_sem = global_sem
        self._agent_sem = agent_sem
        self._stream = stream

    @rule()
    @precondition(
        lambda self: (
                self._stream is not None
                and self._loop_runner is not None
                and not self._stream.closed
                and (
                        not self._started
                        or self._producer_released
                        or not self._stream._queue.empty()
                        or self._stream._state.error is not None
                )
        )
    )
    def consume_next(self) -> None:
        """Advance the event stream by one __anext__() call without hanging."""
        assert self._stream is not None
        assert self._loop_runner is not None
        self._started = True

        async def _step() -> tuple[str, Any]:
            assert self._stream is not None
            guard_cm: asyncio.Timeout | None = None
            try:
                async with asyncio.timeout(2.0) as guard_cm:
                    ev = await self._stream.__anext__()
                return 'event', ev
            except StopAsyncIteration:
                return 'stop', None
            except TimeoutError as exc:
                if guard_cm is not None and guard_cm.expired():
                    raise AssertionError('AgentEventStream.__anext__() hung past safety timeout') from exc
                return 'timeout', exc
            except RuntimeError as exc:
                return 'runtime_error', exc

        kind, payload = self._loop_runner.run(_step())
        if kind == 'event':
            ev: AgentEvent = payload
            assert ev.schema_version == EVENT_SCHEMA_VERSION
            if self._run_id is None:
                self._run_id = ev.run_id
            else:
                assert ev.run_id == self._run_id
            self._received_events.append(ev)
            if isinstance(ev, FinishedEvent):
                if ev.status == 'completed':
                    self._saw_finished_completed = True
                    assert self._stream.result == ev.result
                elif ev.status == 'failed':
                    assert self._runner_kind in ('raising_plain', 'raising_pydantic')
                    assert ev.result is None
                    assert ev.error_code == 'RuntimeError'
        elif kind == 'stop':
            self._exhausted_normally = True
            assert self._stream.closed is True
        elif kind == 'timeout':
            assert self._use_put_timeout is True
            self._saw_timeout_error = True
            assert self._stream.closed is True
            if self._saw_finished_completed:
                assert self._stream.result is not None
        elif kind == 'runtime_error':
            assert self._runner_kind in ('raising_plain', 'raising_pydantic')
            assert 'stateful-runner-boom' in str(payload)
            self._saw_runtime_error = True
            assert self._stream.closed is True

    @rule()
    @precondition(
        lambda self: (
                self._stream is not None
                and self._loop_runner is not None
                and self._started
                and not self._producer_released
                and not self._stream.closed
        )
    )
    def release_producer(self) -> None:
        """Release the runner gate and yield briefly so the producer advances into events or backpressure."""
        assert self._loop_runner is not None
        self._producer_released = True

        async def _release() -> None:
            assert self._producer_gate is not None
            self._producer_gate.set()
            for _ in range(5):
                await asyncio.sleep(0)

        self._loop_runner.run(_release())

    @rule()
    @precondition(
        lambda self: (
                self._stream is not None
                and self._loop_runner is not None
                and self._started
                and self._producer_released
                and not self._stream.closed
                and self._use_put_timeout
        )
    )
    def stall_until_producer_finishes(self) -> None:
        """Pause consumer reads until a backpressured producer hits queue_put_timeout_seconds or finishes."""
        assert self._stream is not None
        assert self._loop_runner is not None

        async def _wait_producer() -> None:
            assert self._stream is not None
            task = self._stream._task
            if task is not None and not task.done():
                await asyncio.wait_for(asyncio.shield(task), timeout=1.0)

        try:
            self._loop_runner.run(_wait_producer())
        except asyncio.CancelledError:
            pass

    @rule()
    @precondition(lambda self: self._stream is not None and self._loop_runner is not None)
    def close_stream(self) -> None:
        """Close the stream early, mid-run, after completion, or idempotently."""
        assert self._stream is not None
        assert self._loop_runner is not None

        async def _close() -> None:
            assert self._stream is not None
            await asyncio.wait_for(self._stream.aclose(), timeout=2.0)

        self._loop_runner.run(_close())
        assert self._stream.closed is True

    @rule()
    @precondition(lambda self: self._stream is not None and self._loop_runner is not None and self._stream.closed)
    def read_closed_stream_raises_stop(self) -> None:
        """Further __anext__() calls on a closed stream always raise StopAsyncIteration."""
        assert self._stream is not None
        assert self._loop_runner is not None

        async def _read_closed() -> None:
            assert self._stream is not None
            with pytest.raises(StopAsyncIteration):
                await self._stream.__anext__()

        self._loop_runner.run(_read_closed())

    @invariant()
    def check_stream_invariants(self) -> None:
        """Verify outer ContextVar isolation and deterministic cleanup whenever the stream is closed."""
        assert get_current_run_id() is None
        if self._stream is None:
            return
        if self._stream.closed:
            assert self._global_sem is not None and not self._global_sem.locked()
            assert self._agent_sem is not None and not self._agent_sem.locked()
            if self._stream._task is not None:
                assert self._stream._task.done()

    def teardown(self) -> None:
        """Close resources, verify final semaphore/trace/JSONL contracts, and assert zero ResourceWarnings."""
        try:
            if self._stream is not None and self._loop_runner is not None:
                async def _finalize() -> None:
                    assert self._stream is not None
                    await asyncio.wait_for(self._stream.aclose(), timeout=2.0)
                    assert self._global_sem is not None
                    assert self._agent_sem is not None
                    await assert_free_slots(self._agent_sem, 1)
                    await assert_free_slots(self._global_sem, 1)

                self._loop_runner.run(_finalize())

            assert get_current_run_id() is None
            if self._writer is not None:
                assert self._writer.flush(timeout=5.0)
                assert not self._writer._active_runs

            if self._exhausted_normally:
                assert_tool_events_paired(self._received_events)
                assert self._received_events
                assert isinstance(self._received_events[-1], FinishedEvent)
                assert self._received_events[-1].status == 'completed'
                assert self._stream is not None and self._stream.result is not None

            if self._saw_runtime_error:
                assert self._stream is not None and self._stream.result is None

            if self._runs_dir is not None:
                if not self._started:
                    assert list(self._runs_dir.glob('*.jsonl')) == []
                elif self._stream is not None:
                    jsonl_files = list(self._runs_dir.glob('*.jsonl'))
                    if jsonl_files:
                        assert len(jsonl_files) == 1
                        records = read_jsonl(jsonl_files[0])
                        assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)
                        has_finish = any(r['t'] == 'finish' for r in records)
                        has_consumer_timeout = any(
                            r['t'] == 'error' and r.get('kind') == 'stream_consumer_timeout'
                            for r in records
                        )

                        if has_finish:
                            assert records[-1]['t'] == 'finish'

                        if self._stream._sink.consumer_timed_out:
                            if has_finish:
                                assert not has_consumer_timeout
                            else:
                                assert [(r['t'], r.get('kind')) for r in records[-2:]] == [
                                    ('error', 'stream_consumer_timeout'),
                                    ('unexpected_error', 'CancelledError'),
                                ]
                        else:
                            assert not has_consumer_timeout

                        if (
                                self._saw_timeout_error
                                and not self._stream._sink.consumer_timed_out
                                and self._runner_kind not in ('raising_plain', 'raising_pydantic')
                        ):
                            # Timed out on _STREAM_END after with trace: exited; result remains populated
                            assert self._stream.result is not None
        finally:
            self._stream = None
            self._writer = None
            self._loop_runner = None
            self._runs_dir = None
            if self._stack is not None:
                self._stack.close()
                self._stack = None

        leaked_warnings = [
            w for w in self._caught_warnings if issubclass(w.category, ResourceWarning)
        ]
        assert not leaked_warnings, (
            f'Unexpected ResourceWarning: {[str(w.message) for w in leaked_warnings]}'
        )


@pytest.mark.invariant
def test_stateful_agent_event_stream() -> None:
    """Run Hypothesis stateful verification over AgentEventStream lifecycle and queue and sink timeout contracts."""
    run_state_machine_as_test(
        AgentEventStreamStateMachine,
        settings=settings(max_examples=60, stateful_step_count=12, deadline=None),
    )
