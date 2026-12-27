"""Unit tests for RetrySettings validation and shared retry execution in det_spine.runtime.retry."""
import asyncio
import math
import warnings
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx2
import openai
import pytest
from _testing import make_budget_limits, make_text_model
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelHTTPError

from det_spine import (
    DEFAULT_RETRY_SETTINGS,
    MIN_EXPECTED_TOKENS,
    Budget,
    RetrySettings,
    TerminationReason,
)
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.retry import (
    RetryFailure,
    RetrySuccess,
    execute_with_retry,
    has_retry_budget,
    retry_backoff,
)


def _make_budget(*, max_steps: int = 5, max_seconds: float = 100.0, max_tokens: int = 10_000) -> Budget:
    return Budget(
        limits=make_budget_limits(max_steps=max_steps, max_seconds=max_seconds, max_tokens=max_tokens, max_cost=1.0)
    )


# ---------------------------------------------------------------------------
# RetrySettings validation boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'kwargs',
    [
        {'max_retries': 0, 'backoff_seconds': 0.0, 'min_timeout_seconds': 0.01},
        {'max_retries': 1, 'backoff_seconds': 1.0, 'min_timeout_seconds': 5.0},
        {'max_retries': 2, 'backoff_seconds': 0.0, 'min_timeout_seconds': 0.5},
    ],
    ids=['zero_retries_zero_backoff', 'defaults', 'max_retries_2'],
)
def test_retry_settings_accepts_valid_boundaries(kwargs: dict[str, Any]) -> None:
    retry_settings = RetrySettings(**kwargs)
    assert retry_settings.max_retries == kwargs['max_retries']
    assert retry_settings.backoff_seconds == kwargs['backoff_seconds']
    assert retry_settings.min_timeout_seconds == kwargs['min_timeout_seconds']


@pytest.mark.parametrize(
    ('field', 'bad_value'),
    [
        ('max_retries', -1),
        ('max_retries', 3),
        ('backoff_seconds', -0.1),
        ('backoff_seconds', math.nan),
        ('backoff_seconds', math.inf),
        ('backoff_seconds', -math.inf),
        ('min_timeout_seconds', 0),
        ('min_timeout_seconds', -1.0),
        ('min_timeout_seconds', math.nan),
        ('min_timeout_seconds', math.inf),
        ('min_timeout_seconds', -math.inf),
    ],
    ids=[
        'max_retries_neg',
        'max_retries_over_max',
        'backoff_neg',
        'backoff_nan',
        'backoff_inf',
        'backoff_neg_inf',
        'min_timeout_zero',
        'min_timeout_neg',
        'min_timeout_nan',
        'min_timeout_inf',
        'min_timeout_neg_inf',
    ],
)
def test_retry_settings_rejects_invalid_bounds(field: str, bad_value: int | float) -> None:
    with pytest.raises(ValidationError, match=field):
        RetrySettings(**{field: bad_value})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# retry_backoff & has_retry_budget
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'remaining_seconds,expected',
    [
        (0.0, 0.0),
        (2.0, 0.5),
        (4.0, DEFAULT_RETRY_SETTINGS.backoff_seconds),
        (100.0, DEFAULT_RETRY_SETTINGS.backoff_seconds),
    ],
    ids=['zero', 'quarter_cap', 'exact_cap_boundary', 'large_remaining'],
)
def test_retry_backoff_caps_at_quarter_remaining_or_default(remaining_seconds: float, expected: float) -> None:
    assert retry_backoff(remaining_seconds) == pytest.approx(expected)


def test_retry_backoff_honors_custom_settings() -> None:
    assert retry_backoff(10.0, RetrySettings(backoff_seconds=0.0)) == 0.0
    assert retry_backoff(10.0, RetrySettings(backoff_seconds=0.25)) == pytest.approx(0.25)
    assert retry_backoff(0.4, RetrySettings(backoff_seconds=0.25)) == pytest.approx(0.1)


@pytest.mark.parametrize(
    'remaining_seconds,remaining_tokens,expected',
    [
        (0.0, MIN_EXPECTED_TOKENS, False),
        (
                DEFAULT_RETRY_SETTINGS.backoff_seconds + DEFAULT_RETRY_SETTINGS.min_timeout_seconds,
                MIN_EXPECTED_TOKENS,
                False,
        ),
        (
                DEFAULT_RETRY_SETTINGS.backoff_seconds + DEFAULT_RETRY_SETTINGS.min_timeout_seconds + 0.01,
                MIN_EXPECTED_TOKENS,
                True,
        ),
        (20.0, MIN_EXPECTED_TOKENS - 1, False),
        (20.0, MIN_EXPECTED_TOKENS, True),
    ],
    ids=[
        'time_zero',
        'time_exact_threshold_rejected',
        'time_above_threshold_allowed',
        'tokens_below_min_rejected',
        'tokens_at_min_allowed',
    ],
)
def test_has_retry_budget_boundaries(
        monkeypatch: pytest.MonkeyPatch,
        remaining_seconds: float,
        remaining_tokens: int,
        expected: bool,
) -> None:
    budget = _make_budget(max_steps=1)
    # Exhausted step limit is intentionally ignored by has_retry_budget (finalize_after_max_steps runs out-of-steps).
    budget.steps = 1

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: remaining_seconds)
    monkeypatch.setattr(Budget, 'remaining_tokens', lambda self: remaining_tokens)

    assert has_retry_budget(budget) is expected


def test_has_retry_budget_honors_custom_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = _make_budget()
    custom = RetrySettings(backoff_seconds=0.0, min_timeout_seconds=0.5)

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.5)
    assert has_retry_budget(budget, custom) is False

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.51)
    assert has_retry_budget(budget, custom) is True


# ---------------------------------------------------------------------------
# execute_with_retry: isolated execution contract
# ---------------------------------------------------------------------------

async def test_execute_with_retry_deprecated_two_arg_operation_warns_and_passes_timeout() -> None:
    observed: list[tuple[Any, float]] = []

    async def _legacy_op(settings: Any, timeout: float) -> str:
        observed.append((settings, timeout))
        return 'legacy-ok'

    with pytest.warns(DeprecationWarning, match=r'2-argument operation\(settings, timeout\)'):
        outcome = await execute_with_retry(
            _legacy_op,
            model=make_text_model('ok', model_name='dummy', repeat_last=True),
            base_settings=None,
            budget=_make_budget(max_seconds=100.0),
            retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01),
            request_timeout_seconds=7.5,
            provider='openai',
            log_prefix='Legacy call',
        )

    assert isinstance(outcome, RetrySuccess)
    assert outcome.value == 'legacy-ok'
    assert len(observed) == 1
    effective_settings, passed_timeout = observed[0]
    assert passed_timeout == pytest.approx(7.5)
    assert effective_settings['timeout'] == pytest.approx(7.5)


@pytest.mark.parametrize(
    'case_kind',
    [
        'optional_second_positional',
        'lambda_default_capture',
        'varargs',
        'keyword_only',
        'async_mock',
    ],
)
async def test_execute_with_retry_non_legacy_operation_signatures_do_not_warn_or_pass_timeout(
        case_kind: str,
) -> None:
    """1-arg callbacks with optional/default/varargs/keyword-only params and AsyncMock emit no DeprecationWarning and receive only settings."""
    observed: list[tuple[Any, ...]] = []
    mock_op: AsyncMock | None = None

    async def _default_arg_op(settings: Any, retries: int = 0) -> str:
        observed.append((settings, retries))
        return 'default-arg-ok'

    async def _capture_helper(settings: Any, bound: str) -> str:
        observed.append((settings, bound))
        return 'lambda-capture-ok'

    async def _varargs_op(settings: Any, *args: Any) -> str:
        observed.append((settings, args))
        return 'varargs-ok'

    async def _kwonly_op(settings: Any, *, timeout: float = 1.0) -> str:
        observed.append((settings, timeout))
        return 'kwonly-ok'

    def _build_operation() -> Any:
        nonlocal mock_op
        if case_kind == 'optional_second_positional':
            return _default_arg_op
        if case_kind == 'lambda_default_capture':
            return lambda settings, _bound='captured': _capture_helper(settings, _bound)
        if case_kind == 'varargs':
            return _varargs_op
        if case_kind == 'keyword_only':
            return _kwonly_op
        mock_op = AsyncMock(return_value='async-mock-ok')
        return mock_op

    operation = _build_operation()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        outcome = await execute_with_retry(
            operation,
            model=make_text_model('ok', model_name='dummy', repeat_last=True),
            base_settings=None,
            budget=_make_budget(max_seconds=100.0),
            retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01),
            request_timeout_seconds=7.5,
            provider='openai',
            log_prefix='Modern call',
        )

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert isinstance(outcome, RetrySuccess)

    if case_kind == 'optional_second_positional':
        assert outcome.value == 'default-arg-ok'
        assert len(observed) == 1
        assert observed[0][0]['timeout'] == pytest.approx(7.5)
        assert observed[0][1] == 0
    elif case_kind == 'lambda_default_capture':
        assert outcome.value == 'lambda-capture-ok'
        assert len(observed) == 1
        assert observed[0][0]['timeout'] == pytest.approx(7.5)
        assert observed[0][1] == 'captured'
    elif case_kind == 'varargs':
        assert outcome.value == 'varargs-ok'
        assert len(observed) == 1
        assert observed[0][0]['timeout'] == pytest.approx(7.5)
        assert observed[0][1] == ()
    elif case_kind == 'keyword_only':
        assert outcome.value == 'kwonly-ok'
        assert len(observed) == 1
        assert observed[0][0]['timeout'] == pytest.approx(7.5)
        assert observed[0][1] == 1.0
    else:
        assert mock_op is not None
        assert outcome.value == 'async-mock-ok'
        mock_op.assert_awaited_once()
        assert mock_op.call_args is not None
        assert len(mock_op.call_args.args) == 1
        assert mock_op.call_args.args[0]['timeout'] == pytest.approx(7.5)
        assert mock_op.call_args.kwargs == {}


@pytest.mark.parametrize(
    'transient_exc',
    [
        ModelHTTPError(status_code=429, model_name='dummy', body='rate limited'),
        httpx2.ConnectTimeout('connect timed out'),
    ],
    ids=['http_429', 'connect_timeout'],
)
async def test_execute_with_retry_max_retries_zero_disables_retry(transient_exc: Exception) -> None:
    attempts = 0
    on_retry_calls: list[Exception] = []

    async def _op(_settings: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise transient_exc

    outcome = await execute_with_retry(
        _op,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=0, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        on_retry=lambda exc, _ms: on_retry_calls.append(exc),
    )

    assert isinstance(outcome, RetryFailure)
    assert outcome.kind == 'llm_transient'
    assert outcome.exc is transient_exc
    assert attempts == 1
    assert on_retry_calls == []


async def test_execute_with_retry_max_retries_two_recovers_on_third_and_stops_after_third_failure() -> None:
    retry_cfg = RetrySettings(max_retries=2, backoff_seconds=0.0, min_timeout_seconds=0.01)

    # (A) Two 429s followed by success on attempt 3
    attempts_ok = 0
    retries_ok = 0

    async def _op_recover(_settings: Any) -> str:
        nonlocal attempts_ok
        attempts_ok += 1
        if attempts_ok <= 2:
            raise ModelHTTPError(status_code=429, model_name='dummy', body='rate limited')
        return 'recovered-on-3rd'

    def _on_retry_ok(_exc: Exception, _ms: int) -> None:
        nonlocal retries_ok
        retries_ok += 1

    ok_outcome = await execute_with_retry(
        _op_recover,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=retry_cfg,
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        on_retry=_on_retry_ok,
    )

    assert isinstance(ok_outcome, RetrySuccess)
    assert ok_outcome.value == 'recovered-on-3rd'
    assert attempts_ok == 3
    assert retries_ok == 2

    # (B) Three consecutive 429s stop with RetryFailure(kind='llm_transient')
    attempts_fail = 0
    retries_fail = 0

    async def _op_always_429(_settings: Any) -> str:
        nonlocal attempts_fail
        attempts_fail += 1
        raise ModelHTTPError(status_code=429, model_name='dummy', body='rate limited')

    def _on_retry_fail(_exc: Exception, _ms: int) -> None:
        nonlocal retries_fail
        retries_fail += 1

    fail_outcome = await execute_with_retry(
        _op_always_429,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=retry_cfg,
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        on_retry=_on_retry_fail,
    )

    assert isinstance(fail_outcome, RetryFailure)
    assert fail_outcome.kind == 'llm_transient'
    assert attempts_fail == 3
    assert retries_fail == 2


async def test_execute_with_retry_budget_exhausted_before_attempt_and_during_backoff(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (A) Already expired before attempt 0
    budget_zero = _make_budget()
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.0)
    before_calls = 0

    def _before() -> None:
        nonlocal before_calls
        before_calls += 1

    async def _never_called(_settings: Any) -> str:
        raise AssertionError('operation must not be called')

    outcome_zero = await execute_with_retry(
        _never_called,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=budget_zero,
        retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.01, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        before_attempt=_before,
    )
    assert outcome_zero == RetryFailure(kind='budget_exhausted', exc=None, latency_ms=0)
    assert before_calls == 0

    # (B) Expires during asyncio.sleep(backoff) before attempt 1
    remaining_state = {'seconds': 10.0}
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: remaining_state['seconds'])
    real_sleep = asyncio.sleep

    async def _expire_in_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
        if delay > 0:
            remaining_state['seconds'] = 0.0
        return await real_sleep(0)

    monkeypatch.setattr(asyncio, 'sleep', _expire_in_sleep)

    attempts = 0
    before_calls = 0

    async def _fail_once(_settings: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise ModelHTTPError(status_code=429, model_name='dummy', body='rate limited')

    outcome_sleep = await execute_with_retry(
        _fail_once,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.01, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        before_attempt=_before,
    )
    assert outcome_sleep == RetryFailure(kind='budget_exhausted', exc=None, latency_ms=0)
    assert attempts == 1
    assert before_calls == 1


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
    backoff_entered = asyncio.Event()
    observed_delays: list[float] = []
    attempts = 0
    on_retry_calls = 0

    async def _blocking_backoff_sleep(delay: float) -> None:
        observed_delays.append(delay)
        backoff_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr('det_spine.runtime.retry.asyncio.sleep', _blocking_backoff_sleep)

    budget = Budget(limits=make_budget_limits(max_steps=4))
    model = make_text_model('ok', model_name='dummy', repeat_last=True)

    def _before_attempt() -> None:
        nonlocal attempts
        attempts += 1
        budget.steps += 1

    def _on_retry(_exc: Exception, _latency_ms: int) -> None:
        nonlocal on_retry_calls
        on_retry_calls += 1

    async def _op(_settings: Any) -> str:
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


async def test_execute_with_retry_returns_budget_time_when_budget_expires_during_operation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    remaining_state = {'seconds': 5.0}
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: remaining_state['seconds'])

    async def _expire_and_raise(_settings: Any) -> str:
        remaining_state['seconds'] = 0.0
        raise TimeoutError('deadline reached')

    outcome = await execute_with_retry(
        _expire_and_raise,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
    )

    assert isinstance(outcome, RetryFailure)
    assert outcome.kind == 'budget_time'
    assert isinstance(outcome.exc, TimeoutError)


async def test_execute_with_retry_uses_budget_cm_expired_when_clock_has_not_ticked(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiring the remaining-budget timeout returns budget_time even if remaining_seconds() still reports > 0, while per-request timeout returns llm_timeout."""

    async def _slow_op(_settings: Any) -> str:
        await asyncio.sleep(1.0)
        return 'unreachable'

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.03)
    budget_outcome = await execute_with_retry(
        _slow_op,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Coarse clock test',
    )

    assert isinstance(budget_outcome, RetryFailure)
    assert budget_outcome.kind == 'budget_time'
    assert isinstance(budget_outcome.exc, TimeoutError)

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 10.0)
    req_outcome = await execute_with_retry(
        _slow_op,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=0.03,
        provider='openai',
        log_prefix='Request timeout test',
    )

    assert isinstance(req_outcome, RetryFailure)
    assert req_outcome.kind == 'llm_timeout'
    assert isinstance(req_outcome.exc, TimeoutError)


@pytest.mark.parametrize(
    'timeout_exc',
    [
        TimeoutError('per-call timeout'),
        httpx2.ReadTimeout('read timeout'),
        httpx2.WriteTimeout('write timeout'),
        httpx2.PoolTimeout('pool timeout'),
        openai.APITimeoutError(request=httpx2.Request('POST', 'https://api.example.test/v1/responses')),
    ],
    ids=['builtin_timeout', 'httpx2_read_timeout', 'httpx2_write_timeout', 'httpx2_pool_timeout', 'api_timeout'],
)
async def test_execute_with_retry_returns_llm_timeout_without_retry_when_budget_remains(
        timeout_exc: Exception,
) -> None:
    attempts = 0
    on_retry_calls: list[Exception] = []

    async def _op(_settings: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise timeout_exc

    outcome = await execute_with_retry(
        _op,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=2, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        on_retry=lambda exc, _ms: on_retry_calls.append(exc),
    )

    assert isinstance(outcome, RetryFailure)
    assert outcome.kind == 'llm_timeout'
    assert outcome.exc is timeout_exc
    assert attempts == 1
    assert on_retry_calls == []


async def test_execute_with_retry_can_retry_extra_false_blocks_retry() -> None:
    attempts = 0
    on_retry_called = False

    async def _op(_settings: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise ModelHTTPError(status_code=429, model_name='dummy', body='rate limited')

    def _on_retry(_exc: Exception, _ms: int) -> None:
        nonlocal on_retry_called
        on_retry_called = True

    outcome = await execute_with_retry(
        _op,
        model=make_text_model('ok', model_name='dummy', repeat_last=True),
        base_settings=None,
        budget=_make_budget(),
        retry_settings=RetrySettings(max_retries=2, backoff_seconds=0.0, min_timeout_seconds=0.01),
        request_timeout_seconds=10.0,
        provider='openai',
        log_prefix='Test call',
        can_retry_extra=lambda: False,
        on_retry=_on_retry,
    )

    assert isinstance(outcome, RetryFailure)
    assert outcome.kind == 'llm_transient'
    assert attempts == 1
    assert on_retry_called is False


async def test_execute_with_retry_propagates_runner_abort_without_retrying() -> None:
    attempts = 0

    async def _abort_op(_settings: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise _TerminationAbort(TerminationReason.BUDGET_COST)

    with pytest.raises(_TerminationAbort) as exc_info:
        await execute_with_retry(
            _abort_op,
            model=make_text_model('ok', model_name='dummy', repeat_last=True),
            base_settings=None,
            budget=_make_budget(),
            retry_settings=RetrySettings(max_retries=2, backoff_seconds=0.0, min_timeout_seconds=0.01),
            request_timeout_seconds=10.0,
            provider='openai',
            log_prefix='Test call',
        )

    assert exc_info.value.reason is TerminationReason.BUDGET_COST
    assert attempts == 1


# ---------------------------------------------------------------------------
# Property-based tests (Hypothesis)
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@settings(max_examples=120, deadline=500)
@given(
    max_retries=st.integers(min_value=0, max_value=2),
    backoff_seconds=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    min_timeout_seconds=st.floats(min_value=0.01, max_value=30.0, allow_nan=False, allow_infinity=False),
    remaining_low=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    delta_remaining=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    remaining_tokens=st.integers(min_value=0, max_value=2_000),
)
def test_property_retry_backoff_and_has_retry_budget_invariants(
        max_retries: int,
        backoff_seconds: float,
        min_timeout_seconds: float,
        remaining_low: float,
        delta_remaining: float,
        remaining_tokens: int,
) -> None:
    retry_cfg = RetrySettings(
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        min_timeout_seconds=min_timeout_seconds,
    )

    b_low = retry_backoff(remaining_low, retry_cfg)
    b_high = retry_backoff(remaining_low + delta_remaining, retry_cfg)

    assert 0.0 <= b_low <= backoff_seconds
    assert b_low <= (remaining_low / 4) + 1e-12
    assert b_low <= b_high

    max_seconds = 200.0
    max_tokens = 2_500
    budget = _make_budget(max_seconds=max_seconds, max_tokens=max_tokens)
    budget.tokens = max_tokens - remaining_tokens

    with patch.object(Budget, 'elapsed', return_value=max_seconds - remaining_low):
        rem = budget.remaining_seconds()
        actual = has_retry_budget(budget, retry_cfg)
        expected = (
                rem > retry_backoff(rem, retry_cfg) + min_timeout_seconds
                and budget.remaining_tokens() >= MIN_EXPECTED_TOKENS
        )
        assert actual is expected
        if actual:
            assert rem - retry_backoff(rem, retry_cfg) > min_timeout_seconds


@pytest.mark.invariant
@settings(max_examples=100, deadline=1500)
@given(
    max_retries=st.integers(min_value=0, max_value=2),
    backoff_seconds=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    min_timeout_seconds=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    max_steps=st.integers(min_value=1, max_value=4),
    initial_remaining=st.one_of(
        st.just(0.0),
        st.floats(min_value=0.05, max_value=20.0, allow_nan=False, allow_infinity=False),
    ),
    initial_tokens=st.integers(min_value=0, max_value=1_500),
    outcomes=st.lists(
        st.sampled_from([
            'ok',
            'transient_429',
            'transient_connect',
            'llm_timeout',
            'llm_error',
            'expire_on_call',
        ]),
        min_size=3,
        max_size=3,
    ),
    expire_on_backoff=st.booleans(),
)
def test_property_execute_with_retry_attempt_bounds_and_error_classification(
        max_retries: int,
        backoff_seconds: float,
        min_timeout_seconds: float,
        max_steps: int,
        initial_remaining: float,
        initial_tokens: int,
        outcomes: list[str],
        expire_on_backoff: bool,
) -> None:
    async def _run() -> None:
        max_seconds = 30.0
        clock = {'elapsed': max_seconds - initial_remaining}
        budget = Budget(
            limits=make_budget_limits(
                max_steps=max_steps,
                max_seconds=max_seconds,
                max_tokens=1_500,
                max_cost=1.0,
            ),
            tokens=initial_tokens,
        )
        retry_cfg = RetrySettings(
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            min_timeout_seconds=min_timeout_seconds,
        )

        attempts = 0
        on_retry_calls: list[Exception] = []

        def _before_attempt() -> None:
            nonlocal attempts
            attempts += 1
            budget.steps += 1

        async def _fake_sleep(delay: float) -> None:
            if delay > 0 and expire_on_backoff:
                clock['elapsed'] = max_seconds + 1.0

        async def _op(_settings: Any) -> str:
            step_kind = outcomes[attempts - 1]
            if step_kind == 'ok':
                return 'ok'
            if step_kind == 'transient_429':
                raise ModelHTTPError(status_code=429, model_name='dummy', body='rate limited')
            if step_kind == 'transient_connect':
                raise httpx2.ConnectError('connect failed')
            if step_kind == 'llm_timeout':
                raise httpx2.ReadTimeout('read timeout')
            if step_kind == 'llm_error':
                raise ModelHTTPError(status_code=400, model_name='dummy', body='bad request')
            clock['elapsed'] = max_seconds + 1.0
            raise TimeoutError('budget expired during call')

        with (
            patch.object(Budget, 'elapsed', lambda _self: clock['elapsed']),
            patch('det_spine.runtime.retry.asyncio.sleep', side_effect=_fake_sleep),
        ):
            outcome = await execute_with_retry(
                _op,
                model=make_text_model('ok', model_name='dummy', repeat_last=True),
                base_settings=None,
                budget=budget,
                retry_settings=retry_cfg,
                request_timeout_seconds=10.0,
                provider='openai',
                log_prefix='Property retry call',
                before_attempt=_before_attempt,
                can_retry_extra=budget.can_start_step,
                on_retry=lambda exc, _ms: on_retry_calls.append(exc),
            )

        assert attempts == budget.steps
        assert 0 <= attempts <= max_retries + 1
        assert attempts <= max_steps
        assert len(on_retry_calls) <= max_retries

        if initial_remaining <= 0.0:
            assert attempts == 0
            assert on_retry_calls == []
            assert isinstance(outcome, RetryFailure)
            assert outcome.kind == 'budget_exhausted'
            assert outcome.exc is None
            return

        assert attempts >= 1
        first_kind = outcomes[0]
        if first_kind == 'ok':
            assert isinstance(outcome, RetrySuccess)
            assert attempts == 1
            assert on_retry_calls == []
        elif first_kind == 'llm_timeout':
            assert isinstance(outcome, RetryFailure)
            assert outcome.kind == 'llm_timeout'
            assert attempts == 1
            assert on_retry_calls == []
        elif first_kind == 'llm_error':
            assert isinstance(outcome, RetryFailure)
            assert outcome.kind == 'llm_error'
            assert attempts == 1
            assert on_retry_calls == []
        elif first_kind == 'expire_on_call':
            assert isinstance(outcome, RetryFailure)
            assert outcome.kind == 'budget_time'
            assert attempts == 1
            assert on_retry_calls == []

        if isinstance(outcome, RetrySuccess):
            assert attempts == len(on_retry_calls) + 1
            assert outcomes[attempts - 1] == 'ok'
        elif outcome.kind == 'budget_exhausted':
            assert expire_on_backoff is True
            assert backoff_seconds > 0.0
            assert len(on_retry_calls) == attempts
        else:
            assert len(on_retry_calls) == attempts - 1

    asyncio.run(_run())
