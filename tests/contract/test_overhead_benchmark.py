"""Opt-in runtime overhead and comparative adversarial eval benchmarks (det_spine vs raw PydanticAI)."""
import gc
import platform
import sys
import time
import tracemalloc
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import pytest
from _testing import (
    EchoArgs,
    echo_tool,
    make_agent_config,
    make_fanout_bomb_model,
    make_infinite_tool_loop_model,
    make_malformed_and_ungrounded_model,
    make_rate_limit_storm_model,
    make_truncation_storm_model,
    user_msg,
)
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine
from det_spine import (
    FinishedEvent,
    RetrySettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
)
from det_spine.runtime.history import adapt_initial_messages

_ZERO_BACKOFF_RETRY = RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute a deterministic nearest-rank percentile from a non-empty sorted sequence."""
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


@dataclass(frozen=True, slots=True)
class _OverheadStats:
    """Measured per-step latency and per-run peak memory allocation for one mode."""

    profile: str
    mode: str
    steps_per_run: int
    p50_ms_per_step: float
    p95_ms_per_step: float
    p50_peak_kb_per_run: float


async def _measure_mode(
        *,
        profile: str,
        mode: str,
        steps_per_run: int,
        warmup: int,
        iterations: int,
        run_once: Callable[[], Awaitable[None]],
) -> _OverheadStats:
    """Measure p50/p95 latency per step (ms/step) and median peak traced memory per run (KB/run)."""
    for _ in range(warmup):
        await run_once()

    latencies_ms_per_step: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        await run_once()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms_per_step.append(elapsed_ms / steps_per_run)

    latencies_ms_per_step.sort()

    # Measure memory separately so tracemalloc hooks do not inflate wall-clock latency measurements
    mem_iterations = min(15, iterations)
    peak_kbs: list[float] = []
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        for _ in range(mem_iterations):
            tracemalloc.reset_peak()
            await run_once()
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_kbs.append(peak_bytes / 1024.0)
    finally:
        if not was_tracing:
            tracemalloc.stop()

    peak_kbs.sort()
    return _OverheadStats(
        profile=profile,
        mode=mode,
        steps_per_run=steps_per_run,
        p50_ms_per_step=_percentile(latencies_ms_per_step, 0.50),
        p95_ms_per_step=_percentile(latencies_ms_per_step, 0.95),
        p50_peak_kb_per_run=_percentile(peak_kbs, 0.50),
    )


def _make_single_step_model() -> FunctionModel:
    """Zero-I/O single-step FunctionModel."""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart(content='benchmark-ok')],
            usage=RequestUsage(input_tokens=40, output_tokens=12),
        )

    return FunctionModel(_handler, model_name='bench-single')


def _make_multi_step_model(step_state: dict[str, int]) -> FunctionModel:
    """Zero-I/O 4-step FunctionModel: 2 tool calls -> 1 rejected draft -> 1 verified answer."""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        step_state['step'] += 1
        step = step_state['step']
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'one'}, tool_call_id='b1')],
                usage=RequestUsage(input_tokens=60, output_tokens=20),
            )
        if step == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'two'}, tool_call_id='b2')],
                usage=RequestUsage(input_tokens=80, output_tokens=20),
            )
        if step == 3:
            return ModelResponse(
                parts=[TextPart(content='DRAFT:needs-verification')],
                usage=RequestUsage(input_tokens=100, output_tokens=15),
            )
        return ModelResponse(
            parts=[TextPart(content='VERIFIED:multi-step-ok')],
            usage=RequestUsage(input_tokens=120, output_tokens=18),
        )

    return FunctionModel(_handler, model_name='bench-multi')


def _build_multi_turn_dialog() -> tuple[list[Any], list[dict[str, Any]]]:
    """Build a 21-message dialog so ContextLimits(max_messages=8) exercises history trimming on every step."""
    raw_dicts: list[dict[str, Any]] = []
    for idx in range(10):
        raw_dicts.append({'role': 'user', 'content': f'turn-q-{idx}: ' + ('a' * 120)})
        raw_dicts.append({'role': 'assistant', 'content': f'turn-a-{idx}: ' + ('b' * 120)})
    raw_dicts.append({'role': 'user', 'content': 'Execute echo twice and return a verified summary.'})
    service_msgs = [user_msg(m['content'], role=m['role']) for m in raw_dicts]
    return service_msgs, raw_dicts


def _check_verified_prefix(answer: str) -> tuple[bool, str]:
    if answer.startswith('VERIFIED:'):
        return True, 'ok'
    return False, 'Answer must start with VERIFIED:'


# ---------------------------------------------------------------------------
# 1. Runtime overhead benchmark: raw PydanticAI vs det_spine modes
# ---------------------------------------------------------------------------

@pytest.mark.benchmark
async def test_runtime_overhead_vs_raw_pydantic_ai_benchmark(tmp_path: Path) -> None:
    """Benchmark p50/p95 ms/step and peak KB/run across single-step and multi-step+tools+trim+postcondition profiles."""
    all_stats: list[_OverheadStats] = []

    # --- Profile A: single-step (1 LLM step, no tools, no postcondition) ---
    single_model = _make_single_step_model()
    raw_single_agent: Agent[None, str] = Agent(
        single_model,
        system_prompt='You are a benchmark assistant.',
        output_type=str,
    )
    single_cfg = make_agent_config(
        system_prompt='You are a benchmark assistant.',
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    single_msgs = [user_msg('ping')]

    svc_single_no_trace = build_agent_services(
        {'ag': single_cfg},
        model_factory=lambda _m: single_model,
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )['ag']

    with TraceWriter(tmp_path / 'bench_single', max_files=None, ttl_days=None) as single_writer:
        svc_single_traced = build_agent_services(
            {'ag': single_cfg},
            model_factory=lambda _m: single_model,
            trace_writer=single_writer,
            tools=[],
            max_concurrent_runs=1,
        )['ag']

        async def _raw_single() -> None:
            res = await raw_single_agent.run('ping')
            assert res.output == 'benchmark-ok'

        async def _spine_single_no_trace() -> None:
            res = await svc_single_no_trace.run(single_msgs)
            assert res.reason is TerminationReason.DONE_UNVERIFIED

        async def _spine_single_traced() -> None:
            res = await svc_single_traced.run(single_msgs)
            assert res.reason is TerminationReason.DONE_UNVERIFIED

        async def _spine_single_stream() -> None:
            async with svc_single_traced.stream(single_msgs) as stream:
                last: Any = None
                async for ev in stream:
                    last = ev
            assert isinstance(last, FinishedEvent) and last.status == 'completed'

        for mode_name, fn in (
                ('raw_pydantic_ai', _raw_single),
                ('det_spine (no trace)', _spine_single_no_trace),
                ('det_spine (TraceWriter)', _spine_single_traced),
                ('det_spine (stream + TraceWriter)', _spine_single_stream),
        ):
            all_stats.append(
                await _measure_mode(
                    profile='single_step',
                    mode=mode_name,
                    steps_per_run=1,
                    warmup=5,
                    iterations=50,
                    run_once=fn,
                )
            )
        assert single_writer.flush(timeout=10.0)

    # --- Profile B: multi-step (4 LLM steps: 2 tool calls + history trim + postcondition retry) ---
    multi_state = {'step': 0}
    multi_model = _make_multi_step_model(multi_state)
    multi_service_msgs, multi_raw_dicts = _build_multi_turn_dialog()
    raw_multi_prompt, raw_multi_history = adapt_initial_messages(multi_raw_dicts, validate=False)

    raw_multi_agent: Agent[None, str] = Agent(
        multi_model,
        system_prompt='You are a benchmark assistant.',
        output_type=str,
        retries=4,
    )

    @raw_multi_agent.tool
    async def echo(_ctx: RunContext[None], value: str = 'ok') -> str:
        return f'PAYLOAD:{value}'

    @raw_multi_agent.output_validator
    async def _raw_validate(_ctx: RunContext[None], output: str) -> str:
        ok, note = _check_verified_prefix(output)
        if not ok:
            raise ModelRetry(note)
        return output

    multi_cfg = make_agent_config(
        system_prompt='You are a benchmark assistant.',
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 20_000, 'max_cost': 0.5},
        context={'max_messages': 8, 'max_estimated_chars': 20_000, 'reserved_output_chars': 2_000},
        tools=['echo'],
        postcondition='verified_prefix',
    )
    multi_tools = [echo_tool()]
    multi_pcs = {'verified_prefix': _check_verified_prefix}

    svc_multi_no_trace = build_agent_services(
        {'ag': multi_cfg},
        model_factory=lambda _m: multi_model,
        trace_writer=None,
        tools=multi_tools,
        postconditions=multi_pcs,
        max_concurrent_runs=1,
    )['ag']

    with TraceWriter(tmp_path / 'bench_multi', max_files=None, ttl_days=None) as multi_writer:
        svc_multi_traced = build_agent_services(
            {'ag': multi_cfg},
            model_factory=lambda _m: multi_model,
            trace_writer=multi_writer,
            tools=multi_tools,
            postconditions=multi_pcs,
            max_concurrent_runs=1,
        )['ag']

        async def _raw_multi() -> None:
            multi_state['step'] = 0
            res = await raw_multi_agent.run(raw_multi_prompt, message_history=raw_multi_history)
            assert res.output == 'VERIFIED:multi-step-ok'

        async def _spine_multi_no_trace() -> None:
            multi_state['step'] = 0
            res = await svc_multi_no_trace.run(multi_service_msgs)
            assert res.reason is TerminationReason.DONE and res.verified is True

        async def _spine_multi_traced() -> None:
            multi_state['step'] = 0
            res = await svc_multi_traced.run(multi_service_msgs)
            assert res.reason is TerminationReason.DONE and res.verified is True

        async def _spine_multi_stream() -> None:
            multi_state['step'] = 0
            async with svc_multi_traced.stream(multi_service_msgs) as stream:
                last: Any = None
                async for ev in stream:
                    last = ev
            assert isinstance(last, FinishedEvent) and last.status == 'completed'
            assert last.result is not None and last.result.verified is True

        for mode_name, fn in (
                ('raw_pydantic_ai', _raw_multi),
                ('det_spine (no trace)', _spine_multi_no_trace),
                ('det_spine (TraceWriter)', _spine_multi_traced),
                ('det_spine (stream + TraceWriter)', _spine_multi_stream),
        ):
            all_stats.append(
                await _measure_mode(
                    profile='multi_step_4',
                    mode=mode_name,
                    steps_per_run=4,
                    warmup=3,
                    iterations=30,
                    run_once=fn,
                )
            )
        assert multi_writer.flush(timeout=10.0)

    # Non-flaky sanity bounds catching severe regressions without breaking on slower hosts
    for stat in all_stats:
        assert stat.p50_ms_per_step < 25.0, f'Excessive per-step latency: {stat}'
        assert stat.p50_peak_kb_per_run < 4096.0, f'Excessive per-run peak memory: {stat}'

    baselines = {s.profile: s for s in all_stats if s.mode == 'raw_pydantic_ai'}
    print(
        f'\n[bench-overhead] det_spine={det_spine.__version__} '
        f'python={sys.version.split()[0]} platform={platform.system()}'
    )
    print('| Profile | Mode | p50 ms/step | p95 ms/step | Overhead vs Raw (p50 ms/step) | Peak KB/run |')
    print('| :--- | :--- | ---: | ---: | ---: | ---: |')
    for stat in all_stats:
        base = baselines[stat.profile]
        delta_ms = stat.p50_ms_per_step - base.p50_ms_per_step
        delta_str = 'baseline' if stat.mode == 'raw_pydantic_ai' else f'+{delta_ms:.3f}'
        print(
            f'| {stat.profile} | {stat.mode} | {stat.p50_ms_per_step:.3f} | '
            f'{stat.p95_ms_per_step:.3f} | {delta_str} | {stat.p50_peak_kb_per_run:.1f} |'
        )


# ---------------------------------------------------------------------------
# 2. Comparative adversarial eval benchmark: raw PydanticAI vs det_spine
# ---------------------------------------------------------------------------

@pytest.mark.benchmark
async def test_adversarial_eval_comparison_vs_raw_pydantic_ai_benchmark(tmp_path: Path) -> None:
    """Compare raw PydanticAI vs det_spine across adversarial failure classes and print summary table."""
    rows: list[tuple[str, str, str]] = []
    raw_cap = UsageLimits(request_limit=15)

    def _register_raw_echo(agent: Agent[None, str], counter: list[int]) -> None:
        @agent.tool
        async def echo(_ctx: RunContext[None], value: str = 'ok') -> str:
            counter.append(1)
            return value

    # 1. Infinite tool loop (succeeding tool)
    raw_loop_calls: list[int] = []
    raw_loop_agent: Agent[None, str] = Agent(make_infinite_tool_loop_model('echo'), output_type=str)
    _register_raw_echo(raw_loop_agent, raw_loop_calls)
    raw_loop_outcome = 'completed'
    try:
        await raw_loop_agent.run('go', usage_limits=raw_cap)
    except Exception as exc:  # noqa: BLE001
        raw_loop_outcome = f'{type(exc).__name__} ({len(raw_loop_calls)} tool calls)'
    raw_loop_tools = len(raw_loop_calls)

    spine_loop_tools = 0

    async def _spine_loop_echo(value: str = 'ok') -> str:
        nonlocal spine_loop_tools
        spine_loop_tools += 1
        return value

    loop_cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 2, 'finalize_on_max_steps': False},
        retry=_ZERO_BACKOFF_RETRY.model_dump(),
        tools=['echo'],
    )
    svc_loop = build_agent_services(
        {'ag': loop_cfg},
        model_factory=lambda _m: make_infinite_tool_loop_model('echo'),
        trace_writer=None,
        tools=[Tool(name='echo', description='Echo', fn=_spine_loop_echo, args_model=EchoArgs)],
        max_concurrent_runs=1,
    )['ag']
    res_loop = await svc_loop.run([user_msg('go')])
    assert res_loop.reason is TerminationReason.REPEATED_ACTION
    assert spine_loop_tools == 2
    assert raw_loop_tools > spine_loop_tools
    rows.append((
        'Infinite tool loop',
        raw_loop_outcome,
        f'{res_loop.reason.value} ({res_loop.steps} steps, {spine_loop_tools} tool calls)',
    ))

    # 2. Fan-out bomb (12 calls in 1 step, cap = 4)
    raw_fanout_calls: list[int] = []
    raw_fanout_agent: Agent[None, str] = Agent(
        make_fanout_bomb_model('echo', fanout_size=12, recover_after_observation=False),
        output_type=str,
    )
    _register_raw_echo(raw_fanout_agent, raw_fanout_calls)
    raw_fanout_outcome = 'completed'
    try:
        await raw_fanout_agent.run('go', usage_limits=UsageLimits(request_limit=2))
    except Exception as exc:  # noqa: BLE001
        raw_fanout_outcome = f'{type(exc).__name__} ({len(raw_fanout_calls)} tool calls)'
    raw_fanout_tools = len(raw_fanout_calls)

    spine_fanout_tools = 0

    async def _spine_fanout_echo(value: str = 'ok') -> str:
        nonlocal spine_fanout_tools
        spine_fanout_tools += 1
        return value

    fanout_cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_tool_calls_per_step': 4},
        retry=_ZERO_BACKOFF_RETRY.model_dump(),
        tools=['echo'],
    )
    svc_fanout = build_agent_services(
        {'ag': fanout_cfg},
        model_factory=lambda _m: make_fanout_bomb_model('echo', fanout_size=12, recover_after_observation=False),
        trace_writer=None,
        tools=[Tool(name='echo', description='Echo', fn=_spine_fanout_echo, args_model=EchoArgs)],
        max_concurrent_runs=1,
    )['ag']
    res_fanout = await svc_fanout.run([user_msg('go')])
    assert res_fanout.reason is TerminationReason.NO_PROGRESS
    assert spine_fanout_tools == 0
    assert raw_fanout_tools >= 12
    rows.append((
        'Fan-out bomb (12 calls/step)',
        raw_fanout_outcome,
        f'{res_fanout.reason.value} ({res_fanout.steps} steps, 0 tool calls)',
    ))

    # 3. Truncation recovery (unclosed <think> with finish_reason='length')
    raw_trunc_agent: Agent[None, str] = Agent(
        make_truncation_storm_model(mode='unclosed_think', recover_after=1),
        output_type=str,
    )
    try:
        raw_trunc_res = await raw_trunc_agent.run('go')
        raw_trunc_outcome = (
            'returned unstripped <think>'
            if '<think>' in raw_trunc_res.output
            else f'output ({len(raw_trunc_res.output)} chars)'
        )
    except Exception as exc:  # noqa: BLE001
        raw_trunc_outcome = f'{type(exc).__name__} (unrecovered)'

    trunc_cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'truncation_limit': 1},
        retry=_ZERO_BACKOFF_RETRY.model_dump(),
        tools=[],
    )
    svc_trunc = build_agent_services(
        {'ag': trunc_cfg},
        model_factory=lambda _m: make_truncation_storm_model(mode='unclosed_think', recover_after=1),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )['ag']
    res_trunc = await svc_trunc.run([user_msg('go')])
    assert res_trunc.reason is TerminationReason.DONE_UNVERIFIED
    assert res_trunc.answer == 'recovered-compact-answer'
    rows.append((
        'Truncation + unclosed <think>',
        raw_trunc_outcome,
        f'recovered ({res_trunc.reason.value}, {res_trunc.steps} steps, clean output)',
    ))

    # 4. Transient HTTP 429 recovery
    raw_429_agent: Agent[None, str] = Agent(
        make_rate_limit_storm_model(['429_transient', 'ok']),
        output_type=str,
    )
    try:
        await raw_429_agent.run('go')
        raw_429_outcome = 'recovered'
    except Exception as exc:  # noqa: BLE001
        raw_429_outcome = f'{type(exc).__name__} (0% recovery)'

    rl_cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry=_ZERO_BACKOFF_RETRY.model_dump(),
        tools=[],
    )
    svc_429 = build_agent_services(
        {'ag': rl_cfg},
        model_factory=lambda _m: make_rate_limit_storm_model(['429_transient', 'ok']),
        provider='openai',
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )['ag']
    res_429 = await svc_429.run([user_msg('go')])
    assert res_429.reason is TerminationReason.DONE_UNVERIFIED
    assert res_429.steps == 2
    rows.append((
        'Transient HTTP 429',
        raw_429_outcome,
        f'recovered ({res_429.reason.value}, {res_429.steps} steps)',
    ))

    # 5. Quota HTTP 429 / ReadTimeout (no double-billing)
    raw_quota_agent: Agent[None, str] = Agent(
        make_rate_limit_storm_model(['429_quota', 'ok']),
        output_type=str,
    )
    try:
        await raw_quota_agent.run('go')
        raw_quota_outcome = 'completed'
    except ModelHTTPError as exc:
        raw_quota_outcome = type(exc).__name__
    assert raw_quota_outcome == 'ModelHTTPError'

    raw_rt_agent: Agent[None, str] = Agent(
        make_rate_limit_storm_model(['read_timeout', 'ok']),
        output_type=str,
    )
    try:
        await raw_rt_agent.run('go')
        raw_rt_outcome = 'completed'
    except httpx2.ReadTimeout as exc:
        raw_rt_outcome = type(exc).__name__
    assert raw_rt_outcome == 'ReadTimeout'

    quota_calls: list[int] = []
    svc_quota = build_agent_services(
        {'ag': rl_cfg},
        model_factory=lambda _m: make_rate_limit_storm_model(['429_quota', 'ok'], counter=quota_calls),
        provider='openai',
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )['ag']
    res_quota = await svc_quota.run([user_msg('go')])
    assert res_quota.reason is TerminationReason.LLM_ERROR and len(quota_calls) == 1

    rt_calls: list[int] = []
    svc_rt = build_agent_services(
        {'ag': rl_cfg},
        model_factory=lambda _m: make_rate_limit_storm_model(['read_timeout', 'ok'], counter=rt_calls),
        provider='openai',
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )['ag']
    res_rt = await svc_rt.run([user_msg('go')])
    assert res_rt.reason is TerminationReason.LLM_TIMEOUT and len(rt_calls) == 1
    rows.append((
        'Quota 429 / ReadTimeout',
        f'unhandled ({raw_quota_outcome} / {raw_rt_outcome})',
        f'fail-fast 0 retries ({res_quota.reason.value} / {res_rt.reason.value})',
    ))

    # 6. Malformed tool envelope
    raw_env_agent: Agent[None, str] = Agent(
        make_malformed_and_ungrounded_model(mode='malformed_envelope'),
        output_type=str,
    )
    try:
        await raw_env_agent.run('go', usage_limits=UsageLimits(request_limit=3))
        raw_env_outcome = 'completed'
    except Exception as exc:  # noqa: BLE001
        raw_env_outcome = f'{type(exc).__name__}'

    env_cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry=_ZERO_BACKOFF_RETRY.model_dump(),
        tools=['echo'],
    )
    svc_env = build_agent_services(
        {'ag': env_cfg},
        model_factory=lambda _m: make_malformed_and_ungrounded_model(mode='malformed_envelope'),
        trace_writer=None,
        tools=[echo_tool()],
        max_concurrent_runs=1,
    )['ag']
    res_env = await svc_env.run([user_msg('go')])
    assert res_env.reason is TerminationReason.LLM_ERROR and res_env.steps == 1
    rows.append((
        'Malformed tool envelope',
        raw_env_outcome,
        f'{res_env.reason.value} (1 step, 0 tool calls)',
    ))

    print(f'\n[bench-eval] det_spine={det_spine.__version__} (tmp={tmp_path.name})')
    print('| Adversarial Scenario | Raw PydanticAI | det_spine |')
    print('| :--- | :--- | :--- |')
    for scenario, raw_out, spine_out in rows:
        print(f'| {scenario} | {raw_out} | {spine_out} |')
