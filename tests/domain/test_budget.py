"""Unit tests for TariffRates, Budget, and BudgetLimits: free-model cost semantics, ratios, soft warnings, and bounds."""
import math
import re
import time
from typing import Any
from unittest.mock import patch

import pytest
from _testing import make_budget_limits
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from det_spine import (
    DEFAULT_MAX_TOOL_CALLS_PER_STEP,
    AgentPolicy,
    Budget,
    BudgetLimits,
    TariffRates,
    TerminationReason,
)

# ---------------------------------------------------------------------------
# TariffRates validation & cost calculation
# ---------------------------------------------------------------------------

def test_tariff_rates_accepts_valid_base_and_optional_rates():
    """TariffRates accepts zero/int/float non-negative rates and defaults optional overrides to None."""
    free = TariffRates(input_cost_per_million=0, output_cost_per_million=0)
    assert free.input_cost_per_million == 0.0
    assert free.output_cost_per_million == 0.0
    assert free.cached_input_cost_per_million is None
    assert free.cache_write_cost_per_million is None
    assert free.reasoning_output_cost_per_million is None

    tiered = TariffRates(
        input_cost_per_million=1.0,
        output_cost_per_million=4.0,
        cached_input_cost_per_million=0.1,
        cache_write_cost_per_million=1.25,
        reasoning_output_cost_per_million=8.0,
    )
    assert tiered.cached_input_cost_per_million == 0.1
    assert tiered.cache_write_cost_per_million == 1.25
    assert tiered.reasoning_output_cost_per_million == 8.0


@pytest.mark.parametrize(
    'field',
    [
        'input_cost_per_million',
        'output_cost_per_million',
        'cached_input_cost_per_million',
        'cache_write_cost_per_million',
        'reasoning_output_cost_per_million',
    ],
)
@pytest.mark.parametrize(
    'bad_value',
    [-0.01, -1, math.inf, -math.inf, math.nan, True, False],
    ids=['neg_float', 'neg_int', 'inf', 'neg_inf', 'nan', 'bool_true', 'bool_false'],
)
def test_tariff_rates_rejects_negative_non_finite_and_bool_values(field: str, bad_value: Any):
    """All TariffRates fields reject negative, non-finite, and bool values fail-fast."""
    kwargs: dict[str, Any] = {
        'input_cost_per_million': 0.15,
        'output_cost_per_million': 0.60,
        field: bad_value,
    }
    with pytest.raises(ValidationError, match=field):
        TariffRates(**kwargs)


def test_tariff_rates_requires_both_base_rates():
    """Omitting either input_cost_per_million or output_cost_per_million fails validation."""
    with pytest.raises(ValidationError, match='output_cost_per_million'):
        TariffRates(input_cost_per_million=0.15)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match='input_cost_per_million'):
        TariffRates(output_cost_per_million=0.60)  # type: ignore[call-arg]


def test_tariff_rates_calculate_cost_fallback_tiered_zero_and_clamping():
    """calculate_cost handles base fallback, tiered overrides, zero tokens, and inconsistent breakdown clamping."""
    base_only = TariffRates(input_cost_per_million=1.0, output_cost_per_million=4.0)
    assert base_only.calculate_cost(
        in_tokens=1000,
        out_tokens=500,
        cached_tokens=400,
        cache_write_tokens=200,
        reasoning_tokens=300,
    ) == pytest.approx((1000 * 1.0 + 500 * 4.0) / 1_000_000.0)

    tiered = TariffRates(
        input_cost_per_million=1.0,
        output_cost_per_million=4.0,
        cached_input_cost_per_million=0.1,
        cache_write_cost_per_million=1.25,
        reasoning_output_cost_per_million=8.0,
    )
    assert tiered.calculate_cost(
        in_tokens=1000,
        out_tokens=500,
        cached_tokens=400,
        cache_write_tokens=200,
        reasoning_tokens=300,
    ) == pytest.approx((400 * 1.0 + 400 * 0.1 + 200 * 1.25 + 200 * 4.0 + 300 * 8.0) / 1_000_000.0)

    assert tiered.calculate_cost(in_tokens=0, out_tokens=0, cached_tokens=10) == 0.0

    # Inconsistent gateway breakdown: 80 + 50 > 100 -> eff_cache_write clamped to 20, billable_in=0;
    # reasoning 90 > 50 -> eff_reasoning clamped to 50, billable_out=0
    assert tiered.calculate_cost(
        in_tokens=100,
        out_tokens=50,
        cached_tokens=80,
        cache_write_tokens=50,
        reasoning_tokens=90,
    ) == pytest.approx((80 * 0.1 + 20 * 1.25 + 50 * 8.0) / 1_000_000.0)


@pytest.mark.parametrize(
    'param',
    ['in_tokens', 'out_tokens', 'cached_tokens', 'cache_write_tokens', 'reasoning_tokens'],
)
@pytest.mark.parametrize(
    'bad_count',
    [-1, True, False, 1.5, '10'],
    ids=['neg', 'bool_true', 'bool_false', 'float', 'str'],
)
def test_tariff_rates_calculate_cost_rejects_invalid_token_counts(param: str, bad_count: Any):
    """calculate_cost rejects negative, bool, and non-int token counts with ValueError."""
    tariff = TariffRates(input_cost_per_million=1.0, output_cost_per_million=2.0)
    kwargs: dict[str, Any] = {'in_tokens': 10, 'out_tokens': 5, param: bad_count}

    with pytest.raises(ValueError, match=param):
        tariff.calculate_cost(**kwargs)


# ---------------------------------------------------------------------------
# BudgetLimits validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('overrides', [
    {'max_steps': 0},
    {'max_steps': -1},
    {'max_seconds': 0.0},
    {'max_seconds': -1.0},
    {'max_tokens': 0},
    {'max_tokens': -10},
    {'max_cost': -0.01},
], ids=['steps_0', 'steps_neg', 'seconds_0', 'seconds_neg', 'tokens_0', 'tokens_neg', 'cost_neg'])
def test_budget_limits_rejects_invalid_bounds(overrides: dict):
    """Positive limits are required for steps/time/tokens; negative cost is rejected."""
    kwargs = {'max_steps': 5, 'max_seconds': 30.0, 'max_tokens': 1000, 'max_cost': 0.5, **overrides}
    with pytest.raises(ValidationError):
        BudgetLimits(**kwargs)


@pytest.mark.parametrize('field', ['max_seconds', 'max_cost'])
@pytest.mark.parametrize('non_finite', [math.inf, -math.inf, math.nan], ids=['inf', 'neg_inf', 'nan'])
def test_budget_limits_rejects_non_finite_floats(field: str, non_finite: float):
    """Non-finite floats (inf, -inf, nan) are rejected for max_seconds and max_cost."""
    kwargs = {'max_steps': 5, 'max_seconds': 30.0, 'max_tokens': 1000, 'max_cost': 0.5, field: non_finite}
    with pytest.raises(ValidationError, match=field):
        BudgetLimits(**kwargs)


def test_budget_limits_allows_zero_cost_for_free_models():
    """max_cost=0 is valid for free models alongside finite positive limits."""
    limits = make_budget_limits(max_cost=0.0)
    assert limits.max_cost == 0.0

    paid_limits = make_budget_limits(max_steps=5, max_seconds=12.5, max_tokens=2000, max_cost=1.25)
    assert paid_limits.max_seconds == 12.5
    assert paid_limits.max_cost == 1.25


# ---------------------------------------------------------------------------
# AgentPolicy validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('overrides', 'expected'),
    [
        (
                {'empty_limit': 1, 'repeat_limit': 1},
                {
                    'empty_limit': 1,
                    'repeat_limit': 1,
                    'truncation_limit': 1,
                    'postcondition_limit': None,
                    'fail_closed_on_budget': False,
                    'max_tool_calls_per_step': DEFAULT_MAX_TOOL_CALLS_PER_STEP,
                    'max_concurrent_tools': 4,
                },
        ),
        (
                {'empty_limit': 5, 'repeat_limit': 10},
                {'empty_limit': 5, 'repeat_limit': 10},
        ),
        (
                {'truncation_limit': 0},
                {'truncation_limit': 0},
        ),
        (
                {'truncation_limit': 3},
                {'truncation_limit': 3},
        ),
        (
                {'postcondition_limit': None, 'fail_closed_on_budget': True},
                {'postcondition_limit': None, 'fail_closed_on_budget': True},
        ),
        (
                {'postcondition_limit': 0, 'fail_closed_on_budget': True},
                {'postcondition_limit': 0, 'fail_closed_on_budget': True},
        ),
        (
                {'postcondition_limit': 10, 'fail_closed_on_budget': True},
                {'postcondition_limit': 10, 'fail_closed_on_budget': True},
        ),
        (
                {'max_tool_calls_per_step': None, 'max_concurrent_tools': 1},
                {'max_tool_calls_per_step': None, 'max_concurrent_tools': 1},
        ),
        (
                {'max_tool_calls_per_step': 1, 'max_concurrent_tools': 1},
                {'max_tool_calls_per_step': 1, 'max_concurrent_tools': 1},
        ),
        (
                {'max_tool_calls_per_step': 50, 'max_concurrent_tools': 32},
                {'max_tool_calls_per_step': 50, 'max_concurrent_tools': 32},
        ),
    ],
    ids=[
        'lower_bounds_and_defaults',
        'empty_repeat_upper_bounds',
        'truncation_min',
        'truncation_max',
        'postcondition_none_fail_closed',
        'postcondition_min_fail_closed',
        'postcondition_max_fail_closed',
        'fanout_none_concurrency_min',
        'fanout_concurrency_lower_bounds',
        'fanout_concurrency_upper_bounds',
    ],
)
def test_agent_policy_accepts_valid_boundaries_and_defaults(
        overrides: dict[str, Any],
        expected: dict[str, Any],
):
    """AgentPolicy accepts inclusive boundaries for all numeric/optional fields and sets expected defaults."""
    kwargs: dict[str, Any] = {'empty_limit': 2, 'repeat_limit': 3, **overrides}
    policy = AgentPolicy(**kwargs)
    for field_name, expected_value in expected.items():
        assert getattr(policy, field_name) == expected_value


@pytest.mark.parametrize('overrides', [
    {'empty_limit': 0},
    {'empty_limit': -1},
    {'empty_limit': 6},
    {'repeat_limit': 0},
    {'repeat_limit': -1},
    {'repeat_limit': 11},
    {'truncation_limit': -1},
    {'truncation_limit': 4},
    {'postcondition_limit': -1},
    {'postcondition_limit': 11},
    {'max_tool_calls_per_step': 0},
    {'max_tool_calls_per_step': -1},
    {'max_tool_calls_per_step': 51},
    {'max_concurrent_tools': 0},
    {'max_concurrent_tools': -1},
    {'max_concurrent_tools': 33},
], ids=[
    'empty_0',
    'empty_neg',
    'empty_over_max',
    'repeat_0',
    'repeat_neg',
    'repeat_over_max',
    'truncation_neg',
    'truncation_over_max',
    'postcondition_neg',
    'postcondition_over_max',
    'fanout_0',
    'fanout_neg',
    'fanout_over_max',
    'concurrent_0',
    'concurrent_neg',
    'concurrent_over_max',
])
def test_agent_policy_rejects_out_of_range_bounds(overrides: dict):
    """AgentPolicy rejects empty_limit, repeat_limit, truncation_limit, postcondition_limit, max_tool_calls_per_step, and max_concurrent_tools out of range."""
    kwargs = {'empty_limit': 3, 'repeat_limit': 3, **overrides}
    with pytest.raises(ValidationError):
        AgentPolicy(**kwargs)


# ---------------------------------------------------------------------------
# remaining_* and clamping
# ---------------------------------------------------------------------------

def test_remaining_cost_free_vs_paid_tariff():
    """max_cost=0 yields math.inf; paid tariffs return remaining balance clamped at 0.0."""
    free_budget = Budget(limits=make_budget_limits(max_cost=0.0))
    assert free_budget.remaining_cost() is math.inf
    free_budget.cost = 0.01
    assert free_budget.remaining_cost() is math.inf

    paid_budget = Budget(limits=make_budget_limits(max_cost=0.50))
    assert paid_budget.remaining_cost() == pytest.approx(0.50)
    paid_budget.cost = 0.75
    assert paid_budget.remaining_cost() == 0.0


def test_remaining_steps_tokens_and_seconds_clamp_at_zero(monkeypatch):
    """Remaining counters clamp at 0 when usage meets or exceeds configured limits."""
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 75.0)
    budget = Budget(limits=make_budget_limits(max_steps=3, max_seconds=60.0, max_tokens=500))

    assert budget.can_start_step() is True
    assert budget.remaining_steps() == 3

    budget.steps = 5
    budget.tokens = 650

    assert budget.can_start_step() is False
    assert budget.remaining_steps() == 0
    assert budget.remaining_tokens() == 0
    assert budget.remaining_seconds() == 0.0


# ---------------------------------------------------------------------------
# exceeded_without_steps
# ---------------------------------------------------------------------------

def test_exceeded_without_steps_free_model_semantics():
    """Free model (max_cost=0) passes at cost=0 and stops immediately on any positive cost."""
    budget = Budget(limits=make_budget_limits(max_cost=0.0))
    assert budget.exceeded_without_steps() is None

    budget.cost = 0.000001
    assert budget.exceeded_without_steps() == TerminationReason.BUDGET_COST


def test_exceeded_without_steps_paid_model_boundary():
    """Paid model stops when cost >= max_cost and ignores exhausted steps."""
    budget = Budget(limits=make_budget_limits(max_steps=1, max_cost=0.50))
    budget.steps = 1  # steps exhausted — must NOT trigger here
    budget.cost = 0.4999
    assert budget.exceeded_without_steps() is None

    budget.cost = 0.50
    assert budget.exceeded_without_steps() == TerminationReason.BUDGET_COST


def test_exceeded_without_steps_checks_time_then_tokens_then_cost(monkeypatch):
    """Check precedence is strictly time -> tokens -> cost."""
    budget = Budget(limits=make_budget_limits(max_seconds=10.0, max_tokens=100, max_cost=1.0))
    budget.tokens = 200
    budget.cost = 5.0

    # Time expired wins over tokens and cost
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 10.0)
    assert budget.exceeded_without_steps() == TerminationReason.BUDGET_TIME

    # With time remaining, tokens wins over cost
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 1.0)
    assert budget.exceeded_without_steps() == TerminationReason.BUDGET_TOKENS

    # With time and tokens within limits, cost triggers
    budget.tokens = 50
    assert budget.exceeded_without_steps() == TerminationReason.BUDGET_COST


# ---------------------------------------------------------------------------
# ratios, soft_warning, snapshot, and record_llm
# ---------------------------------------------------------------------------

def test_ratios_overrun_and_zero_max_cost_guard(monkeypatch):
    """ratios() exceeds 1.0 on overrun and avoids ZeroDivisionError when max_cost=0."""
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 30.0)

    free_budget = Budget(limits=make_budget_limits(max_steps=10, max_seconds=60.0, max_tokens=1000, max_cost=0.0))
    free_budget.steps = 12
    free_budget.tokens = 1500

    ratios = free_budget.ratios()
    assert ratios['steps'] == pytest.approx(1.2)
    assert ratios['time'] == pytest.approx(0.5)
    assert ratios['tokens'] == pytest.approx(1.5)
    assert ratios['cost'] == 0.0


@pytest.mark.parametrize('dimension,below_value,at_value', [
    ('steps', 7, 8),
    ('tokens', 799, 800),
    ('cost', 0.799, 0.80),
    ('time', 79.9, 80.0),
], ids=['steps', 'tokens', 'cost', 'time'])
def test_soft_warning_triggers_at_80_percent_on_any_dimension(
        monkeypatch, dimension: str, below_value: int | float, at_value: int | float,
):
    """soft_warning emits once any single utilization dimension reaches 0.8 (80%)."""
    elapsed = 0.0
    monkeypatch.setattr(Budget, 'elapsed', lambda self: elapsed)
    budget = Budget(limits=make_budget_limits(max_steps=10, max_seconds=100.0, max_tokens=1000, max_cost=1.0))

    if dimension == 'time':
        elapsed = below_value
    else:
        setattr(budget, dimension, below_value)
    assert budget.soft_warning() is None

    if dimension == 'time':
        elapsed = at_value
    else:
        setattr(budget, dimension, at_value)
    warning = budget.soft_warning()
    assert warning is not None
    assert '80%' in warning


def test_snapshot_format(monkeypatch):
    """snapshot returns human-readable usage/limit strings for all four dimensions."""
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 12.34)
    budget = Budget(limits=make_budget_limits(max_steps=12, max_seconds=60.0, max_tokens=2000, max_cost=0.25))
    budget.steps = 3
    budget.tokens = 450
    budget.cost = 0.01234

    snap = budget.snapshot()
    assert set(snap) == {'steps', 'tokens', 'cost', 'seconds'}
    assert snap['steps'] == '3/12'
    assert snap['tokens'] == '450/2000'
    assert re.fullmatch(r'\d+\.\d{6}/0\.25', snap['cost'])
    assert re.fullmatch(r'\d+\.\d/60\.0', snap['seconds'])


def test_snapshot_honors_explicit_elapsed_seconds_and_rejects_invalid_values(monkeypatch):
    """snapshot(elapsed_seconds=...) formats the provided value without calling elapsed() and rejects invalid values."""
    elapsed_calls = 0

    def _counting_elapsed(self: Budget) -> float:
        nonlocal elapsed_calls
        elapsed_calls += 1
        return 99.9

    monkeypatch.setattr(Budget, 'elapsed', _counting_elapsed)
    budget = Budget(limits=make_budget_limits(max_seconds=60.0))

    assert budget.snapshot(elapsed_seconds=0)['seconds'] == '0.0/60.0'
    assert budget.snapshot(elapsed_seconds=1.24)['seconds'] == '1.2/60.0'
    assert budget.snapshot(elapsed_seconds=12)['seconds'] == '12.0/60.0'
    assert elapsed_calls == 0

    for bad_elapsed in (-0.1, -1, True, False, math.nan, math.inf, -math.inf, '1.0', 10 ** 400):
        with pytest.raises(ValueError, match='elapsed_seconds'):
            budget.snapshot(elapsed_seconds=bad_elapsed)  # type: ignore[arg-type]

    assert elapsed_calls == 0


def test_budget_token_breakdown_defaults_and_direct_tokens_compatibility():
    """All five flat token counters default to 0, direct Budget(..., tokens=500) stays valid, and snapshot keys remain unchanged."""
    default_budget = Budget(limits=make_budget_limits())
    assert default_budget.tokens == 0
    assert default_budget.in_tokens == 0
    assert default_budget.out_tokens == 0
    assert default_budget.cached_tokens == 0
    assert default_budget.cache_write_tokens == 0
    assert default_budget.reasoning_tokens == 0

    direct = Budget(limits=make_budget_limits(), tokens=500)
    assert direct.tokens == 500
    assert direct.in_tokens == 0
    assert direct.out_tokens == 0
    assert direct.cached_tokens == 0
    assert direct.cache_write_tokens == 0
    assert direct.reasoning_tokens == 0
    assert set(direct.snapshot()) == {'steps', 'tokens', 'cost', 'seconds'}

    for field_name in ('in_tokens', 'out_tokens', 'cached_tokens', 'cache_write_tokens', 'reasoning_tokens'):
        with pytest.raises(ValidationError, match=field_name):
            Budget(limits=make_budget_limits(), **{field_name: -1})  # type: ignore[arg-type]


def test_record_llm_accumulates_and_rejects_invalid_values():
    """record_llm accumulates all 5 token categories atomically and leaves all 7 fields unchanged on ValidationError."""
    budget = Budget(limits=make_budget_limits())
    budget.record_llm(
        in_tokens=100,
        out_tokens=50,
        cost=0.01,
        cached_tokens=20,
        cache_write_tokens=10,
        reasoning_tokens=15,
    )
    budget.record_llm(
        in_tokens=200,
        out_tokens=25,
        cost=0.02,
        cached_tokens=40,
        cache_write_tokens=5,
        reasoning_tokens=5,
    )

    assert budget.tokens == 375
    assert budget.in_tokens == 300
    assert budget.out_tokens == 75
    assert budget.cached_tokens == 60
    assert budget.cache_write_tokens == 15
    assert budget.reasoning_tokens == 20
    assert budget.cost == pytest.approx(0.03)
    assert set(budget.snapshot()) == {'steps', 'tokens', 'cost', 'seconds'}

    def _state(b: Budget) -> tuple[int, int, int, int, int, int, float]:
        return (
            b.tokens,
            b.in_tokens,
            b.out_tokens,
            b.cached_tokens,
            b.cache_write_tokens,
            b.reasoning_tokens,
            b.cost,
        )

    before = _state(budget)
    invalid_calls: list[dict[str, Any]] = [
        {'in_tokens': -10, 'out_tokens': 5, 'cost': 0.01},
        {'in_tokens': 5, 'out_tokens': -1, 'cost': 0.01},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': 0.01, 'cached_tokens': -1},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': 0.01, 'cache_write_tokens': -1},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': 0.01, 'reasoning_tokens': -1},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': -0.01},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': float('inf')},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': float('-inf')},
        {'in_tokens': 5, 'out_tokens': 5, 'cost': float('nan')},
    ]
    for param in ('in_tokens', 'out_tokens', 'cached_tokens', 'cache_write_tokens', 'reasoning_tokens'):
        for bad_token in (True, False, 1.0, '10'):
            kwargs: dict[str, Any] = {'in_tokens': 10, 'out_tokens': 5, 'cost': 0.01}
            kwargs[param] = bad_token
            invalid_calls.append(kwargs)

    for bad_kwargs in invalid_calls:
        with pytest.raises(ValidationError):
            budget.record_llm(**bad_kwargs)
        assert _state(budget) == before

    # Cost float overflow to inf must fail atomically before mutating any token or cost counter
    overflow_budget = Budget(limits=make_budget_limits(), cost=1e308)
    overflow_before = _state(overflow_budget)
    with pytest.raises(ValidationError):
        overflow_budget.record_llm(
            in_tokens=10,
            out_tokens=5,
            cost=1e308,
            cached_tokens=2,
            cache_write_tokens=1,
            reasoning_tokens=3,
        )
    assert _state(overflow_budget) == overflow_before


def test_elapsed_uses_monotonic_clock():
    """elapsed() reflects wall-clock progression relative to Budget.started."""
    budget = Budget(limits=make_budget_limits())
    budget.started = time.monotonic() - 2.5
    assert budget.elapsed() >= 2.5


# ---------------------------------------------------------------------------
# Property-based tests (Hypothesis)
# ---------------------------------------------------------------------------

_RATE_ST = st.floats(min_value=0.0, max_value=1_000.0, allow_nan=False, allow_infinity=False)
_OPT_RATE_ST = st.one_of(st.none(), _RATE_ST)
_TOKEN_COUNT_ST = st.integers(min_value=0, max_value=10_000_000)


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(
    input_rate=_RATE_ST,
    output_rate=_RATE_ST,
    cached_rate=_OPT_RATE_ST,
    cache_write_rate=_OPT_RATE_ST,
    reasoning_rate=_OPT_RATE_ST,
    in_tokens=_TOKEN_COUNT_ST,
    out_tokens=_TOKEN_COUNT_ST,
    cached_tokens=_TOKEN_COUNT_ST,
    cache_write_tokens=_TOKEN_COUNT_ST,
    reasoning_tokens=_TOKEN_COUNT_ST,
)
def test_property_tariff_rates_calculate_cost_non_negative_and_no_double_counting(
        input_rate: float,
        output_rate: float,
        cached_rate: float | None,
        cache_write_rate: float | None,
        reasoning_rate: float | None,
        in_tokens: int,
        out_tokens: int,
        cached_tokens: int,
        cache_write_tokens: int,
        reasoning_tokens: int,
) -> None:
    """TariffRates.calculate_cost stays finite, non-negative, and bounded without double-counting under arbitrary breakdowns."""
    tariff = TariffRates(
        input_cost_per_million=input_rate,
        output_cost_per_million=output_rate,
        cached_input_cost_per_million=cached_rate,
        cache_write_cost_per_million=cache_write_rate,
        reasoning_output_cost_per_million=reasoning_rate,
    )

    cost = tariff.calculate_cost(
        in_tokens=in_tokens,
        out_tokens=out_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
    )

    assert math.isfinite(cost)
    assert cost >= 0.0

    if in_tokens == 0 and out_tokens == 0:
        assert cost == 0.0
        return

    r_cached = cached_rate if cached_rate is not None else input_rate
    r_cache_write = cache_write_rate if cache_write_rate is not None else input_rate
    r_reasoning = reasoning_rate if reasoning_rate is not None else output_rate

    in_rates = (input_rate, r_cached, r_cache_write)
    out_rates = (output_rate, r_reasoning)
    lower = (in_tokens * min(in_rates) + out_tokens * min(out_rates)) / 1_000_000.0
    upper = (in_tokens * max(in_rates) + out_tokens * max(out_rates)) / 1_000_000.0

    assert cost >= lower or math.isclose(cost, lower, rel_tol=1e-9, abs_tol=1e-12)
    assert cost <= upper or math.isclose(cost, upper, rel_tol=1e-9, abs_tol=1e-12)

    if cached_rate is None and cache_write_rate is None and reasoning_rate is None:
        expected_flat = (in_tokens * input_rate + out_tokens * output_rate) / 1_000_000.0
        assert math.isclose(cost, expected_flat, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(
    max_steps=st.integers(min_value=1, max_value=100),
    max_seconds=st.floats(min_value=0.01, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    max_tokens=st.integers(min_value=1, max_value=1_000_000),
    max_cost=st.one_of(
        st.just(0.0),
        st.floats(min_value=0.001, max_value=1_000.0, allow_nan=False, allow_infinity=False),
    ),
    steps=st.integers(min_value=0, max_value=200),
    elapsed=st.floats(min_value=0.0, max_value=20_000.0, allow_nan=False, allow_infinity=False),
    tokens=st.integers(min_value=0, max_value=2_000_000),
    cost=st.floats(min_value=0.0, max_value=2_000.0, allow_nan=False, allow_infinity=False),
)
def test_property_budget_exceeded_without_steps_enforces_time_tokens_cost_precedence(
        max_steps: int,
        max_seconds: float,
        max_tokens: int,
        max_cost: float,
        steps: int,
        elapsed: float,
        tokens: int,
        cost: float,
) -> None:
    """exceeded_without_steps follows strict time -> tokens -> cost precedence, ignores steps, and clamps remaining_*."""
    budget = Budget(
        limits=make_budget_limits(
            max_steps=max_steps,
            max_seconds=max_seconds,
            max_tokens=max_tokens,
            max_cost=max_cost,
        ),
        steps=steps,
        tokens=tokens,
        cost=cost,
    )

    if elapsed >= max_seconds:
        expected: TerminationReason | None = TerminationReason.BUDGET_TIME
    elif tokens >= max_tokens:
        expected = TerminationReason.BUDGET_TOKENS
    elif (max_cost > 0.0 and cost >= max_cost) or (max_cost == 0.0 and cost > 0.0):
        expected = TerminationReason.BUDGET_COST
    else:
        expected = None

    with patch.object(Budget, 'elapsed', return_value=elapsed):
        assert budget.exceeded_without_steps() is expected
        assert budget.remaining_seconds() >= 0.0
        assert budget.remaining_tokens() >= 0
        assert budget.remaining_steps() >= 0
        assert (budget.remaining_cost() is math.inf) is (max_cost == 0.0)
        if max_cost > 0.0:
            assert budget.remaining_cost() >= 0.0


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(
    max_steps=st.integers(min_value=1, max_value=100),
    max_seconds=st.floats(min_value=0.01, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    max_tokens=st.integers(min_value=1, max_value=1_000_000),
    max_cost=st.one_of(
        st.just(0.0),
        st.floats(min_value=0.001, max_value=1_000.0, allow_nan=False, allow_infinity=False),
    ),
    steps=st.integers(min_value=0, max_value=150),
    elapsed=st.floats(min_value=0.0, max_value=15_000.0, allow_nan=False, allow_infinity=False),
    tokens=st.integers(min_value=0, max_value=1_500_000),
    cost=st.floats(min_value=0.0, max_value=1_500.0, allow_nan=False, allow_infinity=False),
    d_steps=st.integers(min_value=0, max_value=50),
    d_elapsed=st.floats(min_value=0.0, max_value=5_000.0, allow_nan=False, allow_infinity=False),
    d_tokens=st.integers(min_value=0, max_value=500_000),
    d_cost=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_property_budget_soft_warning_threshold_and_monotonicity(
        max_steps: int,
        max_seconds: float,
        max_tokens: int,
        max_cost: float,
        steps: int,
        elapsed: float,
        tokens: int,
        cost: float,
        d_steps: int,
        d_elapsed: float,
        d_tokens: int,
        d_cost: float,
) -> None:
    """soft_warning triggers strictly at >= 0.8 utilization and stays monotonic under non-negative usage increments."""
    limits = make_budget_limits(
        max_steps=max_steps,
        max_seconds=max_seconds,
        max_tokens=max_tokens,
        max_cost=max_cost,
    )
    before = Budget(limits=limits, steps=steps, tokens=tokens, cost=cost)
    after = Budget(
        limits=limits,
        steps=steps + d_steps,
        tokens=tokens + d_tokens,
        cost=cost + d_cost,
    )

    with patch.object(Budget, 'elapsed', return_value=elapsed):
        worst_before = max(before.ratios().values())
        warn_before = before.soft_warning()

    expected_before = worst_before >= 0.8 or math.isclose(worst_before, 0.8, rel_tol=1e-9, abs_tol=1e-12)
    assert (warn_before is not None) is expected_before

    with patch.object(Budget, 'elapsed', return_value=elapsed + d_elapsed):
        worst_after = max(after.ratios().values())
        warn_after = after.soft_warning()

    expected_after = worst_after >= 0.8 or math.isclose(worst_after, 0.8, rel_tol=1e-9, abs_tol=1e-12)
    assert (warn_after is not None) is expected_after
    if warn_before is not None:
        assert warn_after is not None
