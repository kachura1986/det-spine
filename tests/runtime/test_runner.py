"""Unit tests for exception group priority, tariff/timeout validation, and UsageLimits in det_spine.runtime.runner."""
import asyncio
import math
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import make_budget_limits, make_task, make_text_model
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError
from pydantic_ai.models.wrapper import WrapperModel

from det_spine import (
    AgentPolicy,
    Budget,
    RetrySettings,
    TariffRates,
    TerminationReason,
    Trace,
    TraceWriter,
)
from det_spine.runtime._internal import (
    _TERMINATION_REASON_PRIORITY,
    _PostconditionAbort,
    _TerminationAbort,
)
from det_spine.runtime.deps import LLMRunConfig
from det_spine.runtime.runner import PydanticAgentRunner, _extract_expected_from_group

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
# PydanticAgentRunner.run: end-to-end BaseExceptionGroup priority, timeout & UsageLimits
# ---------------------------------------------------------------------------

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
