"""Unit tests for exception group priority, tariff/timeout validation, UsageLimits, and execution contracts in det_spine.runtime.runner."""
import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import (
    BAD_NON_NEGATIVE_INTS,
    assert_no_resource_warnings,
    echo_tool,
    make_budget_limits,
    make_pydantic_runner,
    make_task,
    make_text_model,
    make_tool,
)
from pydantic import BaseModel, ConfigDict, model_serializer
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    DEFAULT_CONTEXT_LIMITS,
    TRACE_SCHEMA_VERSION,
    AgentPolicy,
    Budget,
    BudgetLimits,
    ContextLimits,
    Finalization,
    RetrySettings,
    StreamingAgentRunner,
    TariffRates,
    TerminationReason,
    Toolset,
    Trace,
    TraceWriter,
)
from det_spine.context.preflight import compute_toolset_schema_chars
from det_spine.runtime._internal import (
    _TERMINATION_REASON_PRIORITY,
    _PostconditionAbort,
    _TerminationAbort,
)
from det_spine.runtime.deps import LLMRunConfig
from det_spine.runtime.finalizer import FINALIZE_ANCHOR
from det_spine.runtime.runner import _DEFAULT_POLICY, PydanticAgentRunner, _extract_expected_from_group

# ---------------------------------------------------------------------------
# _extract_expected_from_group: priority ordering and nested groups
# ---------------------------------------------------------------------------

def test_termination_reason_priority_covers_all_termination_reasons() -> None:
    """_TERMINATION_REASON_PRIORITY defines a rank for every TerminationReason member."""
    assert set(_TERMINATION_REASON_PRIORITY) == set(TerminationReason)


@pytest.mark.parametrize(
    ('first_exc', 'priority_exc'),
    [
        (TimeoutError('task timed out'), _TerminationAbort(TerminationReason.BUDGET_COST)),
        (AgentRunError('generic run error'), _TerminationAbort(TerminationReason.REPEATED_ACTION)),
        (TimeoutError('task timed out'), _PostconditionAbort('preserved candidate')),
        (AgentRunError('generic run error'), _PostconditionAbort('preserved candidate')),
    ],
    ids=[
        'termination_beats_timeout',
        'termination_beats_agent_run_error',
        'postcondition_beats_timeout',
        'postcondition_beats_agent_run_error',
    ],
)
def test_extract_expected_from_group_prefers_internal_aborts_over_generic_errors(
        first_exc: BaseException,
        priority_exc: BaseException,
) -> None:
    """Internal abort signals win over earlier TimeoutError or AgentRunError items in a BaseExceptionGroup."""
    group = BaseExceptionGroup('tg', [first_exc, priority_exc])

    assert _extract_expected_from_group(group) is priority_exc


def test_extract_expected_from_group_prefers_postcondition_abort_over_termination_abort() -> None:
    """_PostconditionAbort takes precedence over _TerminationAbort regardless of tuple order."""
    term_exc = _TerminationAbort(TerminationReason.BUDGET_STEPS)
    pc_exc = _PostconditionAbort('candidate answer')

    group = BaseExceptionGroup('tg', [term_exc, pc_exc])

    assert _extract_expected_from_group(group) is pc_exc


@pytest.mark.parametrize(
    ('lower_reason', 'higher_reason'),
    [
        (TerminationReason.REPEATED_ACTION, TerminationReason.BUDGET_TIME),
        (TerminationReason.BUDGET_COST, TerminationReason.BUDGET_TIME),
        (TerminationReason.BUDGET_COST, TerminationReason.BUDGET_TOKENS),
        (TerminationReason.REPEATED_ACTION, TerminationReason.BUDGET_COST),
        (TerminationReason.LLM_ERROR, TerminationReason.REPEATED_ACTION),
        (TerminationReason.OUTPUT_TRUNCATED, TerminationReason.CONTENT_FILTER),
        (TerminationReason.NO_PROGRESS, TerminationReason.OUTPUT_TRUNCATED),
        (TerminationReason.LLM_ERROR, TerminationReason.LLM_TIMEOUT),
        (TerminationReason.POSTCONDITION_ERROR, TerminationReason.POSTCONDITION_FAILED),
    ],
    ids=[
        'budget_time_beats_repeated_action',
        'budget_time_beats_budget_cost',
        'budget_tokens_beats_budget_cost',
        'budget_cost_beats_repeated_action',
        'repeated_action_beats_llm_error',
        'content_filter_beats_output_truncated',
        'output_truncated_beats_no_progress',
        'llm_timeout_beats_llm_error',
        'postcondition_failed_beats_postcondition_error',
    ],
)
def test_extract_expected_from_group_orders_multiple_termination_aborts_deterministically(
        lower_reason: TerminationReason,
        higher_reason: TerminationReason,
) -> None:
    """Multiple _TerminationAbort leaves resolve by deterministic TerminationReason priority regardless of order."""
    low = _TerminationAbort(lower_reason)
    high = _TerminationAbort(higher_reason)

    assert _extract_expected_from_group(BaseExceptionGroup('tg', [low, high])) is high
    assert _extract_expected_from_group(BaseExceptionGroup('tg', [high, low])) is high


def test_extract_expected_from_group_finds_nested_high_priority_abort() -> None:
    """A deeply nested _TerminationAbort beats top-level TimeoutError and ModelHTTPError."""
    nested_abort = _TerminationAbort(TerminationReason.BUDGET_TOKENS)
    group = BaseExceptionGroup(
        'outer',
        [
            TimeoutError('outer timeout'),
            ModelHTTPError(status_code=500, model_name='fake', body='err'),
            BaseExceptionGroup(
                'mid',
                [
                    ValueError('unrelated'),
                    BaseExceptionGroup('inner', [nested_abort]),
                ],
            ),
        ],
    )

    assert _extract_expected_from_group(group) is nested_abort


def test_extract_expected_from_group_returns_none_for_unknown_exceptions() -> None:
    """Groups containing only unrecognized exceptions return None so the original group propagates."""
    group = BaseExceptionGroup(
        'unknown',
        [ValueError('bad value'), BaseExceptionGroup('nested', [KeyError('missing')])],
    )

    assert _extract_expected_from_group(group) is None


# ---------------------------------------------------------------------------
# Fail-fast tariff, strict_usage & request_timeout_seconds validation on Runner & LLMRunConfig
# ---------------------------------------------------------------------------

def test_pydantic_agent_runner_implements_streaming_agent_runner() -> None:
    """PydanticAgentRunner satisfies the runtime-checkable StreamingAgentRunner protocol."""
    agent: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
    runner = PydanticAgentRunner(agent)
    assert isinstance(runner, StreamingAgentRunner) is True


@pytest.mark.parametrize(
    'bad_tariff',
    [
        {'input_cost_per_million': 0.15, 'output_cost_per_million': 0.60},
        1.0,
        'free',
        object(),
    ],
    ids=['raw_dict', 'float', 'str', 'object'],
)
def test_runner_and_deps_reject_invalid_tariff_type_fail_fast(
        bad_tariff: Any,
) -> None:
    """Non-TariffRates values for tariff fail fast with TypeError in Runner and LLMRunConfig before mutating Agent."""
    agent: Agent[Any, str] = Agent(
        make_text_model('ok', repeat_last=True),
        output_type=str,
    )
    with pytest.raises(TypeError, match='tariff'):
        PydanticAgentRunner(agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2), tariff=bad_tariff)
    # Validation must fail before mutating the external Agent instance
    assert getattr(agent, '_det_spine_configured', False) is False

    with pytest.raises(TypeError, match='tariff'):
        LLMRunConfig(tariff=bad_tariff)


@pytest.mark.parametrize(
    'bad_strict_usage',
    [None, 1, 0, 'true', 'false'],
    ids=['none', 'int_1', 'int_0', 'str_true', 'str_false'],
)
def test_runner_and_deps_reject_invalid_strict_usage_type_fail_fast(
        bad_strict_usage: Any,
) -> None:
    """Non-bool values for strict_usage fail fast with TypeError in Runner and LLMRunConfig before mutating Agent."""
    agent: Agent[Any, str] = Agent(
        make_text_model('ok', repeat_last=True),
        output_type=str,
    )
    with pytest.raises(TypeError, match='strict_usage'):
        PydanticAgentRunner(
            agent,
            policy=AgentPolicy(empty_limit=2, repeat_limit=2),
            strict_usage=bad_strict_usage,
        )
    # Validation must fail before mutating the external Agent instance
    assert getattr(agent, '_det_spine_configured', False) is False

    with pytest.raises(TypeError, match='strict_usage'):
        LLMRunConfig(strict_usage=bad_strict_usage)


@pytest.mark.parametrize(
    'bad_timeout',
    [0, -1.0, math.nan, math.inf, -math.inf, True, False, None],
    ids=['zero', 'neg', 'nan', 'inf', 'neg_inf', 'bool_true', 'bool_false', 'none'],
)
def test_runner_and_deps_reject_invalid_request_timeout_seconds_fail_fast(bad_timeout: Any) -> None:
    """Non-positive, non-finite, bool, or None request_timeout_seconds fails fast before mutating Agent."""
    agent: Agent[Any, str] = Agent(
        make_text_model('ok', repeat_last=True),
        output_type=str,
    )
    with pytest.raises(ValueError, match='request_timeout_seconds'):
        PydanticAgentRunner(
            agent,
            policy=AgentPolicy(empty_limit=2, repeat_limit=2),
            request_timeout_seconds=bad_timeout,
        )
    assert getattr(agent, '_det_spine_configured', False) is False

    with pytest.raises(ValueError, match='request_timeout_seconds'):
        LLMRunConfig(request_timeout_seconds=bad_timeout)


@pytest.mark.parametrize(
    'tariff',
    [
        None,
        TariffRates(input_cost_per_million=0.0, output_cost_per_million=0.0),
        TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
            cached_input_cost_per_million=0.05,
            cache_write_cost_per_million=0.20,
            reasoning_output_cost_per_million=1.20,
        ),
    ],
    ids=['none', 'zero_pair', 'full_tiered_tariffs'],
)
def test_runner_and_deps_accept_valid_tariff_configurations(tariff: TariffRates | None) -> None:
    """TariffRates instances (including 0.0 and tiered overrides), None, and strict_usage bool wire into runner._llm_config."""
    agent: Agent[Any, str] = Agent(
        make_text_model('ok', repeat_last=True),
        output_type=str,
    )
    runner = PydanticAgentRunner(
        agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=tariff,
        strict_usage=True,
    )

    assert runner._llm_config.tariff == tariff
    assert runner._llm_config.strict_usage is True
    assert getattr(agent, '_det_spine_configured', False) is True


def test_pydantic_runner_model_name_handles_none_str_wrappers_and_cycles() -> None:
    """PydanticAgentRunner.model_name handles None, str, wrapped Model chains, and cyclic WrapperModel cleanly."""
    agent: Agent[Any, str] = Agent(model=None, output_type=str)
    runner = PydanticAgentRunner(agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
    assert runner.model_name is None

    agent.model = 'openai:gpt-4o-mini'
    assert runner.model_name == 'openai:gpt-4o-mini'

    agent.model = '   '
    assert runner.model_name is None

    base = make_text_model('ok', model_name='wrapped-target', repeat_last=True)
    agent.model = WrapperModel(WrapperModel(base))
    assert runner.model_name == 'wrapped-target'

    self_cycle = WrapperModel(base)
    self_cycle.wrapped = self_cycle
    agent.model = self_cycle
    assert runner.model_name is None

    wrapper_a = WrapperModel(base)
    wrapper_b = WrapperModel(wrapper_a)
    wrapper_a.wrapped = wrapper_b
    agent.model = wrapper_a
    assert runner.model_name is None


# ---------------------------------------------------------------------------
# Pre-flight schema metadata properties & fail-fast validation on PydanticAgentRunner
# ---------------------------------------------------------------------------

def test_pydantic_runner_preflight_properties_for_external_and_built_runners() -> None:
    """External runners expose None schema sizes; build_pydantic_runner computes exact base/dynamic schema weights."""
    # (A) External runner with string model (never triggers infer_model())
    str_agent: Agent[Any, str] = Agent(model=None, output_type=str)
    str_agent.model = 'openai:gpt-4o-mini'
    ext_runner = PydanticAgentRunner(str_agent)
    assert ext_runner.context_limits == DEFAULT_CONTEXT_LIMITS
    assert ext_runner.tariff is None
    assert ext_runner.policy == _DEFAULT_POLICY
    assert ext_runner.configured_max_tokens is None
    assert ext_runner.base_tool_schema_chars is None
    assert ext_runner.dynamic_pool_schema_chars is None
    assert ext_runner.has_dynamic_toolsets is False

    # (B) Built runner without tools -> explicit 0/0 schema sizes and configured_max_tokens from model settings
    custom_limits = ContextLimits(max_estimated_chars=12_000, reserved_output_chars=2_000)
    custom_tariff = TariffRates(input_cost_per_million=0.15, output_cost_per_million=0.60)
    empty_runner = make_pydantic_runner(
        model=make_text_model('ok', settings={'max_tokens': 512}),
        tools=[],
        tariff=custom_tariff,
        context_limits=custom_limits,
    )
    assert empty_runner.context_limits == custom_limits
    assert empty_runner.tariff == custom_tariff
    assert empty_runner.configured_max_tokens == 512
    assert empty_runner.base_tool_schema_chars == 0
    assert empty_runner.dynamic_pool_schema_chars == 0
    assert empty_runner.has_dynamic_toolsets is False

    # (C) Built runner with native + static + dynamic toolsets
    native_t = make_tool('native_t')
    static_ts = Toolset.static('static_ts', [make_tool('static_t')])
    dyn_ts = Toolset.dynamic(
        'dyn_ts',
        [make_tool('anchor_t'), make_tool('deferred_t')],
        deferred=True,
        always_visible=('anchor_t',),
    )
    built_runner = make_pydantic_runner(tools=[native_t], toolsets=[static_ts, dyn_ts])
    expected_base, expected_dyn, expected_has_dyn = compute_toolset_schema_chars(
        [native_t],
        [static_ts, dyn_ts],
    )
    assert built_runner.base_tool_schema_chars == expected_base
    assert built_runner.dynamic_pool_schema_chars == expected_dyn
    assert built_runner.has_dynamic_toolsets is expected_has_dyn is True


def test_pydantic_runner_rejects_invalid_schema_metadata_before_mutating_agent() -> None:
    """Invalid base_tool_schema_chars, dynamic_pool_schema_chars, or has_dynamic_toolsets fail fast before mutating Agent."""
    for bad_int in BAD_NON_NEGATIVE_INTS:
        agent_a: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
        with pytest.raises(ValueError, match='base_tool_schema_chars'):
            PydanticAgentRunner(
                agent_a,
                base_tool_schema_chars=bad_int,  # type: ignore[arg-type]
                dynamic_pool_schema_chars=0,
            )
        assert getattr(agent_a, '_det_spine_configured', False) is False

        agent_b: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
        with pytest.raises(ValueError, match='dynamic_pool_schema_chars'):
            PydanticAgentRunner(
                agent_b,
                base_tool_schema_chars=0,
                dynamic_pool_schema_chars=bad_int,  # type: ignore[arg-type]
                has_dynamic_toolsets=True,
            )
        assert getattr(agent_b, '_det_spine_configured', False) is False

    for bad_bool in (None, 1, 'true'):
        agent_c: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
        with pytest.raises(TypeError, match='has_dynamic_toolsets'):
            PydanticAgentRunner(agent_c, has_dynamic_toolsets=bad_bool)  # type: ignore[arg-type]
        assert getattr(agent_c, '_det_spine_configured', False) is False

    for kwargs in (
            {'base_tool_schema_chars': 10, 'dynamic_pool_schema_chars': None},
            {'base_tool_schema_chars': None, 'dynamic_pool_schema_chars': 0},
            {'base_tool_schema_chars': 10, 'dynamic_pool_schema_chars': 5, 'has_dynamic_toolsets': False},
    ):
        agent_d: Agent[Any, str] = Agent(make_text_model('ok', repeat_last=True), output_type=str)
        with pytest.raises(ValueError):
            PydanticAgentRunner(agent_d, **kwargs)  # type: ignore[arg-type]
        assert getattr(agent_d, '_det_spine_configured', False) is False


# ---------------------------------------------------------------------------
# PydanticAgentRunner.run & _finish: model=None, fallback cost, isolation, groups, timeout & UsageLimits
# ---------------------------------------------------------------------------

async def test_direct_pydantic_runner_rejects_model_none() -> None:
    """Direct PydanticAgentRunner fails fast with RuntimeError when the wrapped Agent has model=None."""
    modelless_agent: Agent[Any, str] = Agent(model=None, output_type=str)
    modelless_runner = PydanticAgentRunner(modelless_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
    task = make_task(
        system_prompt='EXTERNAL-SYS',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000, max_cost=1.0),
    )

    with Trace(None) as trace:
        with pytest.raises(RuntimeError, match='requires an Agent configured with a model'):
            await modelless_runner.run(task, trace=trace)


async def test_direct_pydantic_runner_uses_fallback_cost_when_tariff_is_none(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct PydanticAgentRunner falls back to ModelResponse.cost() when explicit tariff is None."""
    monkeypatch.setattr(
        ModelResponse,
        'cost',
        lambda self: SimpleNamespace(total_price=0.012345),
    )

    cost_agent: Agent[Any, str] = Agent(make_text_model('priced answer', model_name='ext-priced'), output_type=str)
    cost_runner = PydanticAgentRunner(
        cost_agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=None,
    )
    task = make_task(
        system_prompt='EXTERNAL-SYS',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000, max_cost=1.0),
    )

    with Trace(None) as trace:
        cost_res = await cost_runner.run(task, trace=trace)

    assert cost_res.reason is TerminationReason.DONE_UNVERIFIED
    assert cost_res.answer == 'priced answer'
    assert cost_res.cost == pytest.approx(0.012345)


async def test_direct_pydantic_runner_stays_concurrent_safe_on_shared_external_agent(tmp_path: Path) -> None:
    """Concurrent runs on a single external Agent remain isolated in answers, tokens, and postconditions."""
    default_budget = make_budget_limits(max_steps=3, max_tokens=5000, max_cost=1.0)

    async def _concurrent_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        prompt = ''
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):
                        prompt = str(part.content)
        tag = prompt.split(':', 1)[1]
        idx = int(tag)
        await asyncio.sleep(0.01 * (4 - idx))
        return ModelResponse(
            parts=[TextPart(content=f'EXT-ANS:{tag}')],
            usage=RequestUsage(input_tokens=10 * (idx + 1), output_tokens=5 * (idx + 1)),
        )

    shared_agent: Agent[Any, str] = Agent(FunctionModel(_concurrent_handler, model_name='ext-shared'), output_type=str)
    shared_runner = PydanticAgentRunner(
        shared_agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=TariffRates(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
        ),
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'ext_concurrent') as writer:
            async def _run_one(idx: int):
                task = make_task(
                    system_prompt=f'SYS-{idx}',
                    initial_messages=[{'role': 'user', 'content': f'id:{idx}'}],
                    postcondition=(lambda ans, expected=idx: (ans == f'EXT-ANS:{expected}', f'want {expected}')),
                    postcondition_name=f'ext_rule_{idx}',
                    budget_limits=default_budget,
                )
                with Trace(writer, agent_name=f'ext_{idx}') as tr:
                    return await shared_runner.run(task, trace=tr)

            results = await asyncio.gather(*(_run_one(i) for i in range(4)))
            assert writer.flush()

    for idx, res in enumerate(results):
        assert res.reason is TerminationReason.DONE
        assert res.answer == f'EXT-ANS:{idx}'
        assert res.steps == 1
        assert res.tokens == 15 * (idx + 1)


def test_runner_finish_samples_elapsed_once_for_result_and_trace_consistency(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PydanticAgentRunner._finish() shares one elapsed sample across AgentResult, Trace.finish(), and budget.snapshot()."""
    samples = iter([1.24, 1.26, 9.99])
    monkeypatch.setattr(Budget, 'elapsed', lambda self: next(samples))

    budget = Budget(
        limits=BudgetLimits(max_steps=5, max_seconds=30.0, max_tokens=10_000, max_cost=0.5),
        steps=2,
        tokens=150,
        cost=0.0023456,
    )

    with TraceWriter(tmp_path / 'runs_finish_consistency') as writer:
        with Trace(writer, agent_name='ag') as trace:
            result = PydanticAgentRunner._finish(
                trace=trace,
                budget=budget,
                reason=TerminationReason.DONE,
                answer='ok',
                history_len=2,
            )
        assert writer.flush()
        records = trace.records()

    assert [r['t'] for r in records] == ['start', 'finish']
    assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)
    finish_rec = records[1]
    assert result.seconds == 1.24
    assert finish_rec['seconds'] == 1.24
    assert finish_rec['budget']['seconds'] == '1.2/30.0'
    assert finish_rec['steps'] == result.steps == 2
    assert finish_rec['tokens'] == result.tokens == 150
    assert finish_rec['cost'] == result.cost == round(0.0023456, 6)
    assert next(samples) == 1.26


async def test_pydantic_runner_unwraps_higher_priority_abort_from_exception_group(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PydanticAgentRunner.run maps BaseExceptionGroup([TimeoutError, _TerminationAbort]) to the abort reason."""
    agent: Agent[Any, str] = Agent(make_text_model('unused', repeat_last=True), output_type=str)
    runner = PydanticAgentRunner(agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))

    async def _raise_group(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise BaseExceptionGroup(
            'taskgroup',
            [
                TimeoutError('sibling timeout'),
                _TerminationAbort(TerminationReason.BUDGET_COST),
            ],
        )

    monkeypatch.setattr(agent, 'run', _raise_group)

    task = make_task(budget_limits=make_budget_limits(max_steps=3, max_tokens=5000))

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_COST
    assert result.answer is None


async def test_pydantic_runner_uses_run_timeout_expired_to_distinguish_budget_time_and_llm_timeout(
        monkeypatch: pytest.MonkeyPatch,
        trace_writer: TraceWriter,
) -> None:
    """run_timeout.expired() maps outer run timeout to BUDGET_TIME even if remaining_seconds() > 0, and inner TimeoutError to LLM_TIMEOUT."""
    # (A) Outer run_timeout expires while Budget.remaining_seconds() still reports > 0 -> BUDGET_TIME
    agent_budget: Agent[Any, str] = Agent(make_text_model('unused', repeat_last=True), output_type=str)
    runner_budget = PydanticAgentRunner(agent_budget, policy=AgentPolicy(empty_limit=2, repeat_limit=2))

    async def _hang_past_run_timeout(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        await asyncio.sleep(1.0)

    monkeypatch.setattr(agent_budget, 'run', _hang_past_run_timeout)
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 10.0)

    with Trace(trace_writer) as trace_budget:
        res_budget = await runner_budget.run(
            make_task(budget_limits=make_budget_limits(max_steps=3, max_seconds=0.02, max_tokens=5000)),
            trace=trace_budget,
        )

    assert res_budget.reason is TerminationReason.BUDGET_TIME
    assert any(r.get('kind') == 'budget_time' for r in trace_budget.records())

    # (B) Inner TimeoutError raised while run_timeout has NOT expired and remaining_seconds() > 0 -> LLM_TIMEOUT
    agent_llm: Agent[Any, str] = Agent(make_text_model('unused', repeat_last=True), output_type=str)
    runner_llm = PydanticAgentRunner(agent_llm, policy=AgentPolicy(empty_limit=2, repeat_limit=2))

    async def _raise_inner_timeout(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise TimeoutError('inner request timeout')

    monkeypatch.setattr(agent_llm, 'run', _raise_inner_timeout)

    with Trace(trace_writer) as trace_llm:
        res_llm = await runner_llm.run(
            make_task(budget_limits=make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=5000)),
            trace=trace_llm,
        )

    assert res_llm.reason is TerminationReason.LLM_TIMEOUT
    assert any(r.get('kind') == 'llm_timeout' for r in trace_llm.records())


@pytest.mark.parametrize('max_steps', [1, 4])
@pytest.mark.parametrize('max_retries', [0, 1, 2])
async def test_pydantic_runner_passes_defense_in_depth_usage_limits(
        monkeypatch: pytest.MonkeyPatch,
        max_steps: int,
        max_retries: int,
) -> None:
    """PydanticAgentRunner.run sets UsageLimits(request_limit=max_steps * (max_retries + 1) + 3, total_tokens_limit=None)."""
    seen_limits: list[UsageLimits] = []

    agent: Agent[Any, str] = Agent(make_text_model('unused', repeat_last=True), output_type=str)
    runner = PydanticAgentRunner(
        agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        retry_settings=RetrySettings(max_retries=max_retries),
    )

    async def _spy_run(*args: Any, **kwargs: Any) -> Any:
        del args
        seen_limits.append(kwargs['usage_limits'])
        return SimpleNamespace(output='ok')

    monkeypatch.setattr(agent, 'run', _spy_run)

    task = make_task(budget_limits=make_budget_limits(max_steps=max_steps, max_tokens=5000))

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.answer == 'ok'
    assert len(seen_limits) == 1
    assert seen_limits[0].request_limit == max_steps * (max_retries + 1) + 3
    assert seen_limits[0].total_tokens_limit is None


# ---------------------------------------------------------------------------
# PydanticAgentRunner.run: structured output (output_schema -> AgentResult.data)
# ---------------------------------------------------------------------------

class _RunnerProbeSchema(BaseModel):
    intent: str
    priority: str = 'medium'


async def test_runner_done_with_output_schema_populates_data() -> None:
    """A verified DONE run with output_schema returns canonical answer and parsed data."""
    runner = make_pydantic_runner(
        make_text_model('{"priority": "high", "intent": "support"}', repeat_last=True),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        output_schema_name='classification',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.DONE
    assert result.verified is True
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data == {'intent': 'support', 'priority': 'high'}


async def test_runner_done_unverified_without_schema_has_no_data() -> None:
    """Without output_schema the run stays DONE_UNVERIFIED and data is None."""
    runner = make_pydantic_runner(make_text_model('plain answer', repeat_last=True))
    task = make_task(budget_limits=make_budget_limits(max_steps=3, max_tokens=5000))

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.verified is False
    assert result.answer == 'plain answer'
    assert result.data is None


async def test_runner_postcondition_failed_with_schema_has_no_data() -> None:
    """POSTCONDITION_FAILED preserves the cleaned candidate answer but never populates data."""
    runner = make_pydantic_runner(
        make_text_model('not valid json at all', repeat_last=True),
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, postcondition_limit=0),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.POSTCONDITION_FAILED
    assert result.verified is False
    assert result.answer == 'not valid json at all'
    assert result.data is None


async def test_runner_budget_steps_with_schema_has_no_data() -> None:
    """BUDGET_STEPS termination never populates data even when output_schema is configured."""
    runner = make_pydantic_runner(
        make_text_model('{"intent": "support"}', repeat_last=True),
    )

    def _always_fail(_answer: str) -> tuple[bool, str]:
        return False, 'never satisfied'

    task = make_task(
        output_schema=_RunnerProbeSchema,
        postcondition=_always_fail,
        budget_limits=make_budget_limits(max_steps=1, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_STEPS
    assert result.verified is False
    assert result.data is None


class _EscapedTagSchema(BaseModel):
    model_config = ConfigDict(extra='forbid')

    intent: str
    reason: str


async def test_runner_output_schema_preserves_escaped_reasoning_tag_inside_json_string() -> None:
    """A ``\\u003cthink\\u003e`` escape inside a JSON string decodes to a literal tag that must survive canonicalization."""
    raw_answer = '{"intent": "support", "reason": "ok \\u003cthink\\u003e tail"}'
    runner = make_pydantic_runner(make_text_model(raw_answer, repeat_last=True))
    task = make_task(
        output_schema=_EscapedTagSchema,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.DONE
    assert result.verified is True
    assert result.data == {'intent': 'support', 'reason': 'ok <think> tail'}
    assert result.answer == '{"intent": "support", "reason": "ok <think> tail"}'


async def test_runner_postcondition_error_with_schema_keeps_canonical_answer_but_no_data() -> None:
    """POSTCONDITION_ERROR preserves the canonical JSON candidate answer yet never populates data."""

    def _boom(_answer: str) -> tuple[bool, str]:
        raise RuntimeError('SECRET-VERIFIER-BOOM')

    runner = make_pydantic_runner(
        make_text_model('{"priority": "high", "intent": "support"}', repeat_last=True),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        postcondition=_boom,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.POSTCONDITION_ERROR
    assert result.verified is False
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data is None


class _UnserializableSerializerRunnerSchema(BaseModel):
    intent: str

    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        return {'intent': self.intent, 'bad': object()}


async def test_runner_output_schema_unserializable_serializer_maps_to_postcondition_error(
        trace_writer: TraceWriter,
) -> None:
    """A @model_serializer returning a non-JSON-serializable value maps to POSTCONDITION_ERROR with cleaned answer and data=None."""
    runner = make_pydantic_runner(
        make_text_model('<think>hidden</think>{"intent": "support"}', repeat_last=True),
    )
    task = make_task(
        output_schema=_UnserializableSerializerRunnerSchema,
        output_schema_name='unserializable',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with Trace(trace_writer) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.POSTCONDITION_ERROR
    assert result.verified is False
    assert result.answer == '{"intent": "support"}'
    assert result.data is None

    pc_errs = [r for r in trace.records() if r.get('kind') == 'postcondition_error']
    assert len(pc_errs) == 1
    assert pc_errs[0]['rule'] == 'output_schema:unserializable'
    assert pc_errs[0]['message'] == 'PydanticSerializationError'


async def test_runner_budget_tokens_with_schema_has_no_data() -> None:
    """BUDGET_TOKENS after a schema-valid reply keeps the candidate answer but never populates data."""

    async def _heavy_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart(content='{"intent": "support", "priority": "high"}')],
            usage=RequestUsage(input_tokens=400, output_tokens=200),
        )

    runner = make_pydantic_runner(FunctionModel(_heavy_handler, model_name='heavy'))
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=500, max_cost=0.5),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_TOKENS
    assert result.verified is False
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data is None


async def test_runner_budget_cost_preflight_with_schema_has_no_data() -> None:
    """BUDGET_COST pre-flight rejection returns no answer and no data even with output_schema configured."""
    runner = make_pydantic_runner(
        make_text_model('{"intent": "support", "priority": "high"}', repeat_last=True),
        tariff=TariffRates(input_cost_per_million=0.15, output_cost_per_million=0.60),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(
            max_steps=3,
            max_seconds=30.0,
            max_tokens=5000,
            max_cost=1e-9,
        ),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_COST
    assert result.verified is False
    assert result.answer is None
    assert result.data is None
    assert result.steps == 0


async def test_runner_budget_cost_post_step_with_schema_has_no_data() -> None:
    """BUDGET_COST overrun after a schema-valid reply keeps the cleaned candidate answer but never populates data."""
    runner = make_pydantic_runner(
        make_text_model('{"intent": "support", "priority": "high"}', repeat_last=True),
        tariff=TariffRates(input_cost_per_million=1000.0, output_cost_per_million=1000.0),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(
            max_steps=3,
            max_seconds=30.0,
            max_tokens=5000,
            max_cost=0.01,
        ),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_COST
    assert result.verified is False
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data is None
    assert result.steps == 1


async def test_runner_budget_time_preflight_with_schema_has_no_data(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUDGET_TIME pre-flight rejection returns no answer and no data even with output_schema configured."""
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.0)
    runner = make_pydantic_runner(
        make_text_model('{"intent": "support", "priority": "high"}', repeat_last=True),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_TIME
    assert result.verified is False
    assert result.answer is None
    assert result.data is None
    assert result.steps == 0


async def test_runner_budget_time_post_step_with_schema_has_no_data(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUDGET_TIME overrun after a schema-valid reply keeps the cleaned candidate answer but never populates data."""
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 2.0 if self.tokens > 0 else 0.0)
    runner = make_pydantic_runner(
        make_text_model('{"intent": "support", "priority": "high"}', repeat_last=True),
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_seconds=1.0, max_tokens=5000),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_TIME
    assert result.verified is False
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data is None
    assert result.steps == 1


def _finalize_aware_model(finalize_text: str) -> FunctionModel:
    """Build a FunctionModel issuing one echo tool call, then answering on the FINALIZE_ANCHOR step."""

    async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        is_finalize = any(
            isinstance(msg, ModelRequest) and FINALIZE_ANCHOR in str(getattr(msg, 'instructions', ''))
            for msg in messages
        )
        if is_finalize:
            return ModelResponse(
                parts=[TextPart(content=finalize_text)],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='echo',
                    args={'value': 'tool-payload'},
                    tool_call_id='call_1',
                )
            ],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name='finalize-aware')


async def test_runner_finalizer_valid_json_still_has_no_data() -> None:
    """A finalizer answer that happens to be schema-valid JSON is never schema-validated: data stays None."""
    runner = make_pydantic_runner(
        _finalize_aware_model('{"intent": "support", "priority": "high"}'),
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=True),
        tools=[echo_tool()],
        max_steps=1,
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=1, max_seconds=30.0, max_tokens=5000, max_cost=0.5),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_STEPS
    assert result.verified is False
    assert result.finalization is Finalization.LLM
    assert result.answer == '{"intent": "support", "priority": "high"}'
    assert result.data is None


async def test_runner_finalization_fallback_has_no_data() -> None:
    """Finalization.FALLBACK deterministic answer never populates data even with output_schema configured."""
    runner = make_pydantic_runner(
        _finalize_aware_model(''),
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=True),
        tools=[echo_tool()],
        max_steps=1,
    )
    task = make_task(
        output_schema=_RunnerProbeSchema,
        budget_limits=make_budget_limits(max_steps=1, max_seconds=30.0, max_tokens=5000, max_cost=0.5),
    )

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.BUDGET_STEPS
    assert result.verified is False
    assert result.finalization is Finalization.FALLBACK
    assert result.answer is not None
    assert 'PAYLOAD:tool-payload' in result.answer
    assert result.data is None
