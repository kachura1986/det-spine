"""Contract tests for per-call request timeouts, retry backoff budget expiry, and external task cancellation."""
import asyncio
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from _testing import (
    EchoArgs,
    assert_free_slots,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from contract._driver import ScriptStep, run_contract_scenario
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentPolicy,
    Budget,
    BudgetLimits,
    Finalization,
    ModelSettings,
    PydanticAgentRunner,
    RetrySettings,
    Task,
    TerminationReason,
    Tool,
    Trace,
    TraceWriter,
    build_agent_services,
    build_agent_services_from_yaml,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine.domain import StepStartedEvent, ToolStartedEvent
from det_spine.runtime.retry import execute_with_retry

# ---------------------------------------------------------------------------
# Per-call request timeout (ModelSettings, ad-hoc runner, YAML finalizer)
# ---------------------------------------------------------------------------

async def test_per_call_default_timeout_yields_llm_timeout_not_budget_time(
        tmp_path: Path,
) -> None:
    """Hitting per-call request_timeout_seconds (configured or on ad-hoc runner) returns LLM_TIMEOUT without retrying."""
    # (A) Configured agent via build_agent_services enforces ModelSettings.request_timeout_seconds.
    cfg = make_agent_config(
        model={'request_timeout_seconds': 0.08},
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=(),
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(text='hung call', delay=0.35),
            ScriptStep(text='must not retry'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.LLM_TIMEOUT
    assert res.answer is None
    assert res.steps == 1
    assert spy.call_count == 1
    assert any(r.get('kind') == 'llm_timeout' for r in records)
    assert not any(r.get('kind') == 'budget_time' for r in records)
    assert not any(r.get('kind') == 'llm_error' for r in records)
    assert not any(r.get('kind') == 'llm_retry' for r in records)

    # (B) Directly constructed PydanticAgentRunner enforces explicit request_timeout_seconds=0.08.
    direct_calls = 0

    async def _slow_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal direct_calls
        del messages, info
        direct_calls += 1
        await asyncio.sleep(0.35)
        return ModelResponse(parts=[TextPart(content='hung call')])

    direct_agent: Agent[Any, str] = Agent(FunctionModel(_slow_handler, model_name='fake-slow'), output_type=str)
    direct_runner = PydanticAgentRunner(
        direct_agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        request_timeout_seconds=0.08,
    )
    direct_task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=BudgetLimits(max_steps=4, max_seconds=30.0, max_tokens=10_000, max_cost=0.5),
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_direct_timeout') as writer:
            with Trace(writer, agent_name='direct') as trace:
                direct_res = await direct_runner.run(direct_task, trace=trace)
            assert writer.flush()
            direct_records = trace.records()

    assert direct_res.reason is TerminationReason.LLM_TIMEOUT
    assert direct_res.answer is None
    assert direct_res.steps == 1
    assert direct_calls == 1
    assert any(r.get('kind') == 'llm_timeout' for r in direct_records)
    assert not any(r.get('kind') == 'budget_time' for r in direct_records)
    assert not any(r.get('kind') == 'llm_error' for r in direct_records)
    assert not any(r.get('kind') == 'llm_retry' for r in direct_records)


async def test_yaml_request_timeout_seconds_enforced_in_finalizer(tmp_path: Path) -> None:
    """YAML model.request_timeout_seconds bounds finalizer calls while max_seconds remains -> Finalization.FALLBACK."""
    fin_yaml = write_agents_yaml(
        tmp_path,
        filename='fin_timeout.yaml',
        model={'request_timeout_seconds': 0.08},
        budget={'max_steps': 1, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    fin_calls = 0

    def _slow_fin_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal fin_calls
            del messages, info
            fin_calls += 1
            if fin_calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'saved'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            await asyncio.sleep(0.35)
            return ModelResponse(parts=[TextPart(content='too late')])

        return FunctionModel(_handler, model_name=settings.model_name)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_yaml_fin_timeout') as writer:
            fin_services = build_agent_services_from_yaml(
                fin_yaml,
                model_factory=_slow_fin_factory,
                trace_writer=writer,
                tools=[echo_tool()],
                max_concurrent_runs=1,
            )
            res_fin = await fin_services['default_agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res_fin.reason is TerminationReason.BUDGET_STEPS
    assert res_fin.finalization is Finalization.FALLBACK
    assert res_fin.answer is not None and 'PAYLOAD:saved' in res_fin.answer
    assert res_fin.steps == 1
    assert fin_calls == 2
    assert res_fin.trace_path is not None
    fin_records = read_jsonl(res_fin.trace_path)
    fallbacks = [r for r in fin_records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'llm_timeout'


# ---------------------------------------------------------------------------
# Overall max_seconds expiry and cancellation during transient retry backoff sleep
# ---------------------------------------------------------------------------

async def test_max_seconds_expiry_during_retry_backoff_skips_second_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TOCTOU guard: if max_seconds expires during retry backoff sleep, the second model call is skipped with BUDGET_TIME."""
    clock = {'elapsed': 0.0}
    real_sleep = asyncio.sleep

    async def _expire_on_backoff(delay: float, *args: Any, **kwargs: Any) -> Any:
        if delay > 0:
            clock['elapsed'] = 15.0
        return await real_sleep(0)

    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])
    monkeypatch.setattr(asyncio, 'sleep', _expire_on_backoff)

    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 10.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=(),
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
            ScriptStep(text='must not be called after backoff expiry'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.BUDGET_TIME
    assert res.answer is None
    assert res.steps == 1
    assert spy.call_count == 1
    assert any(r.get('kind') == 'llm_transient' for r in records)
    assert any(r.get('kind') == 'llm_retry' for r in records)


@pytest.mark.parametrize(
    'transient_exc',
    [
        ModelHTTPError(status_code=429, model_name='dummy', body='rate limited'),
        httpx2.ConnectError('connect failed'),
    ],
    ids=['http_429', 'connect_error'],
)
async def test_execute_with_retry_cancellation_during_backoff_sleep_propagates_without_second_attempt(
        monkeypatch: pytest.MonkeyPatch,
        transient_exc: Exception,
) -> None:
    """Cancelling execute_with_retry() during asyncio.sleep(backoff) propagates CancelledError without a second attempt."""
    backoff_entered = asyncio.Event()
    observed_delays: list[float] = []
    attempts = 0
    on_retry_calls = 0

    async def _blocking_backoff_sleep(delay: float) -> None:
        observed_delays.append(delay)
        backoff_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr('det_spine.runtime.retry.asyncio.sleep', _blocking_backoff_sleep)

    budget = Budget(
        limits=BudgetLimits(max_steps=4, max_seconds=30.0, max_tokens=10_000, max_cost=0.5),
    )
    model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]),
        model_name='dummy',
    )

    def _before_attempt() -> None:
        nonlocal attempts
        attempts += 1
        budget.steps += 1

    def _on_retry(_exc: Exception, _latency_ms: int) -> None:
        nonlocal on_retry_calls
        on_retry_calls += 1

    async def _op(_settings: Any, _timeout: float) -> str:
        raise transient_exc

    task = asyncio.create_task(
        execute_with_retry(
            _op,
            model=model,
            base_settings=None,
            budget=budget,
            retry_settings=RetrySettings(max_retries=2, backoff_seconds=1.0, min_timeout_seconds=1.0),
            request_timeout_seconds=10.0,
            provider='openai',
            log_prefix='Cancel backoff test',
            before_attempt=_before_attempt,
            can_retry_extra=budget.can_start_step,
            on_retry=_on_retry,
        )
    )

    await asyncio.wait_for(backoff_entered.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert attempts == 1
    assert budget.steps == 1
    assert on_retry_calls == 1
    assert len(observed_delays) == 1 and observed_delays[0] > 0.0


# ---------------------------------------------------------------------------
# External task cancellation (asyncio.CancelledError) across queue, LLM, and tool phases
# ---------------------------------------------------------------------------

def _extract_phase(messages: list[ModelMessage]) -> str:
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    return str(part.content)
    raise AssertionError('Missing UserPromptPart in ModelRequest')


async def _run_cancellation_phases(
        *,
        agent_cap: int,
        global_cap: int,
        outer_run_id: str | None,
        phases: list[str],
        trace_writer: TraceWriter | None,
) -> None:
    """Execute a cancellation sequence across queue, LLM, and tool phases and verify semaphore, ContextVar, and Trace invariants."""
    agent_sem = asyncio.Semaphore(agent_cap)
    global_sem = asyncio.Semaphore(global_cap)
    phase_entered: asyncio.Event | None = None
    observed_run_ids: list[str | None] = []

    async def _blocking_tool_fn(value: str = 'ok') -> str:
        del value
        observed_run_ids.append(get_current_run_id())
        assert phase_entered is not None
        phase_entered.set()
        await asyncio.Event().wait()
        return 'unreachable'

    blocking_tool = Tool(name='blocker', description='Blocks forever', fn=_blocking_tool_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['blocker'],
    )

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            phase = _extract_phase(messages)
            observed_run_ids.append(get_current_run_id())
            if phase == 'llm':
                assert phase_entered is not None
                phase_entered.set()
                await asyncio.Event().wait()
            if phase == 'tool':
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='blocker', args={'value': 'x'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                )
            return ModelResponse(
                parts=[TextPart(content='ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    assert get_current_run_id() is None
    outer_ctx = bind_run_id(outer_run_id) if outer_run_id is not None else nullcontext()

    with outer_ctx:
        services = build_agent_services(
            {'cancel_agent': cfg},
            model_factory=_model_factory,
            trace_writer=trace_writer,
            tools=[blocking_tool],
            semaphore=global_sem,
            agent_semaphores={'cancel_agent': agent_sem},
        )
        svc = services['cancel_agent']

        for phase in phases:
            observed_run_ids.clear()
            phase_entered = asyncio.Event()

            if phase == 'agent_queue':
                for _ in range(agent_cap):
                    await agent_sem.acquire()
                try:
                    task = asyncio.create_task(svc.run([user_msg('agent_queue')]))
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done()
                    await assert_free_slots(global_sem, global_cap)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    for _ in range(agent_cap):
                        agent_sem.release()
            elif phase == 'global_queue':
                for _ in range(global_cap):
                    await global_sem.acquire()
                try:
                    task = asyncio.create_task(svc.run([user_msg('global_queue')]))
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done()
                    await assert_free_slots(agent_sem, agent_cap - 1)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    for _ in range(global_cap):
                        global_sem.release()
            elif phase in ('llm', 'tool'):
                task = asyncio.create_task(svc.run([user_msg(phase)]))
                await asyncio.wait_for(phase_entered.wait(), timeout=2.0)
                await assert_free_slots(agent_sem, agent_cap - 1)
                await assert_free_slots(global_sem, global_cap - 1)
                assert observed_run_ids
                assert all(rid is not None and rid != outer_run_id for rid in observed_run_ids)
                assert len(set(observed_run_ids)) == 1
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                res = await svc.run([user_msg('none')])
                assert res.reason is TerminationReason.DONE_UNVERIFIED
                assert res.answer == 'ok'
                assert observed_run_ids == [res.run_id]

            await assert_free_slots(agent_sem, agent_cap)
            await assert_free_slots(global_sem, global_cap)
            assert get_current_run_id() == outer_run_id
            if trace_writer is not None:
                assert trace_writer.flush()
                assert not trace_writer._active_runs

        assert get_current_run_id() == outer_run_id

    assert get_current_run_id() is None


async def test_service_run_cancellation_closes_trace_across_all_phases(tmp_path: Path) -> None:
    """Cancelling AgentService.run across queue, LLM, and tool phases closes Trace/TraceWriter without ResourceWarning."""
    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_cancel_phases') as writer:
            await _run_cancellation_phases(
                agent_cap=1,
                global_cap=2,
                outer_run_id='outer-cancel-run-id',
                phases=['agent_queue', 'global_queue', 'llm', 'tool', 'none'],
                trace_writer=writer,
            )


@pytest.mark.invariant
@settings(max_examples=30, deadline=5000)
@given(
    agent_cap=st.integers(min_value=1, max_value=2),
    global_cap=st.integers(min_value=1, max_value=3),
    outer_run_id=st.sampled_from([None, 'outer-prop-run-id']),
    phases=st.lists(
        st.sampled_from(['agent_queue', 'global_queue', 'llm', 'tool', 'none']),
        min_size=1,
        max_size=5,
    ),
)
def test_property_service_run_cancellation_across_phases_preserves_invariants(
        agent_cap: int,
        global_cap: int,
        outer_run_id: str | None,
        phases: list[str],
) -> None:
    """Cancelling AgentService.run across arbitrary queue, LLM, and tool phases preserves semaphore balance and ContextVar."""
    # Append a trailing 'none' probe to verify liveness after arbitrary cancellation sequences
    asyncio.run(
        _run_cancellation_phases(
            agent_cap=agent_cap,
            global_cap=global_cap,
            outer_run_id=outer_run_id,
            phases=[*phases, 'none'],
            trace_writer=None,
        )
    )


# ---------------------------------------------------------------------------
# AgentService.stream() cancellation matrix across queue, LLM, and tool phases
# ---------------------------------------------------------------------------

async def _run_stream_cancellation_phases(
        *,
        agent_cap: int,
        global_cap: int,
        outer_run_id: str | None,
        cancel_mode: Literal['consumer_cancel', 'early_break'],
        phases: list[str],
        trace_writer: TraceWriter | None,
) -> None:
    """Execute a stream cancellation sequence across queue, LLM, and tool phases and verify resource invariants."""
    agent_sem = asyncio.Semaphore(agent_cap)
    global_sem = asyncio.Semaphore(global_cap)
    phase_entered: asyncio.Event | None = None
    observed_run_ids: list[str | None] = []

    async def _blocking_tool_fn(value: str = 'ok') -> str:
        del value
        observed_run_ids.append(get_current_run_id())
        assert phase_entered is not None
        phase_entered.set()
        await asyncio.Event().wait()
        return 'unreachable'

    blocking_tool = Tool(name='blocker', description='Blocks forever', fn=_blocking_tool_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['blocker'],
    )

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            phase = _extract_phase(messages)
            observed_run_ids.append(get_current_run_id())
            if phase == 'llm':
                assert phase_entered is not None
                phase_entered.set()
                await asyncio.Event().wait()
            if phase == 'tool':
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='blocker', args={'value': 'x'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                )
            return ModelResponse(
                parts=[TextPart(content='ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    assert get_current_run_id() is None
    outer_ctx = bind_run_id(outer_run_id) if outer_run_id is not None else nullcontext()

    with outer_ctx:
        services = build_agent_services(
            {'cancel_stream_agent': cfg},
            model_factory=_model_factory,
            trace_writer=trace_writer,
            tools=[blocking_tool],
            semaphore=global_sem,
            agent_semaphores={'cancel_stream_agent': agent_sem},
        )
        svc = services['cancel_stream_agent']

        async def _consume_all(prompt_phase: str) -> None:
            async with svc.stream([user_msg(prompt_phase)], max_queue_size=1) as stream:
                async for _ in stream:
                    pass

        for phase in phases:
            observed_run_ids.clear()
            phase_entered = asyncio.Event()

            if phase == 'agent_queue':
                for _ in range(agent_cap):
                    await agent_sem.acquire()
                try:
                    task = asyncio.create_task(_consume_all('agent_queue'))
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done()
                    await assert_free_slots(global_sem, global_cap)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    for _ in range(agent_cap):
                        agent_sem.release()
            elif phase == 'global_queue':
                for _ in range(global_cap):
                    await global_sem.acquire()
                try:
                    task = asyncio.create_task(_consume_all('global_queue'))
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done()
                    await assert_free_slots(agent_sem, agent_cap - 1)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    for _ in range(global_cap):
                        global_sem.release()
            elif phase in ('llm', 'tool'):
                if cancel_mode == 'early_break':
                    async with svc.stream([user_msg(phase)], max_queue_size=1) as stream:
                        async for ev in stream:
                            if phase == 'llm' and isinstance(ev, StepStartedEvent):
                                await asyncio.wait_for(phase_entered.wait(), timeout=2.0)
                                break
                            if phase == 'tool' and isinstance(ev, ToolStartedEvent):
                                await asyncio.wait_for(phase_entered.wait(), timeout=2.0)
                                break
                    assert stream.closed is True
                    assert observed_run_ids
                    assert all(rid is not None and rid != outer_run_id for rid in observed_run_ids)
                    assert len(set(observed_run_ids)) == 1
                else:
                    task = asyncio.create_task(_consume_all(phase))
                    await asyncio.wait_for(phase_entered.wait(), timeout=2.0)
                    await assert_free_slots(agent_sem, agent_cap - 1)
                    await assert_free_slots(global_sem, global_cap - 1)
                    assert observed_run_ids
                    assert all(rid is not None and rid != outer_run_id for rid in observed_run_ids)
                    assert len(set(observed_run_ids)) == 1
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
            else:
                async with svc.stream([user_msg('none')], max_queue_size=1) as stream:
                    async for _ in stream:
                        pass
                assert stream.result is not None
                assert stream.result.reason is TerminationReason.DONE_UNVERIFIED
                assert stream.result.answer == 'ok'
                assert observed_run_ids == [stream.result.run_id]

            await assert_free_slots(agent_sem, agent_cap)
            await assert_free_slots(global_sem, global_cap)
            assert get_current_run_id() == outer_run_id
            if trace_writer is not None:
                assert trace_writer.flush()
                assert not trace_writer._active_runs

        assert get_current_run_id() == outer_run_id

    assert get_current_run_id() is None


@pytest.mark.parametrize('cancel_mode', ['consumer_cancel', 'early_break'])
async def test_service_stream_cancellation_closes_trace_across_all_phases(
        tmp_path: Path,
        cancel_mode: Literal['consumer_cancel', 'early_break'],
) -> None:
    """Cancelling or exiting AgentService.stream() across queue, LLM, and tool phases closes Trace without ResourceWarning."""
    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_stream_cancel_{cancel_mode}') as writer:
            await _run_stream_cancellation_phases(
                agent_cap=1,
                global_cap=2,
                outer_run_id='outer-stream-cancel-id',
                cancel_mode=cancel_mode,
                phases=['agent_queue', 'global_queue', 'llm', 'tool', 'none'],
                trace_writer=writer,
            )


@pytest.mark.invariant
@settings(max_examples=25, deadline=5000)
@given(
    agent_cap=st.integers(min_value=1, max_value=2),
    global_cap=st.integers(min_value=1, max_value=3),
    outer_run_id=st.sampled_from([None, 'outer-stream-prop-id']),
    cancel_mode=st.sampled_from(['consumer_cancel', 'early_break']),
    phases=st.lists(
        st.sampled_from(['agent_queue', 'global_queue', 'llm', 'tool', 'none']),
        min_size=1,
        max_size=5,
    ),
)
def test_property_service_stream_cancellation_across_phases_preserves_invariants(
        agent_cap: int,
        global_cap: int,
        outer_run_id: str | None,
        cancel_mode: Literal['consumer_cancel', 'early_break'],
        phases: list[str],
) -> None:
    """Cancelling AgentService.stream() across arbitrary queue, LLM, and tool phases preserves semaphore balance and ContextVar."""
    asyncio.run(
        _run_stream_cancellation_phases(
            agent_cap=agent_cap,
            global_cap=global_cap,
            outer_run_id=outer_run_id,
            cancel_mode=cancel_mode,
            phases=[*phases, 'none'],
            trace_writer=None,
        )
    )
