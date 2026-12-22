"""Unit tests for the PydanticAI retry classifier adapter (det_spine.runtime.errors)."""
from typing import Any

import httpx2
import pytest
from _testing import _FakeAPIStatusError, with_cause, with_context
from pydantic_ai.exceptions import ModelHTTPError

import det_spine.runtime.errors as pai_errors_mod
from det_spine.providers import RetryDecision
from det_spine.runtime.errors import classify_pydantic_llm_error

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pydantic_exc(
        monkeypatch: pytest.MonkeyPatch,
        attr_name: str,
        *,
        message: str = 'pydantic error',
        **attrs: Any,
) -> Exception:
    """Instantiate an optional PydanticAI exception class, stubbing it when absent in pydantic-ai-slim."""
    # det_spine.runtime.errors looks up ModelConnectionError / ModelQuotaExceededError / ModelRateLimitError
    # via getattr(..., None) as forward/backward compatibility hooks; pydantic-ai-slim>=2.73.0 currently
    # exposes ModelHTTPError / ModelAPIError instead, so absent hooks are monkeypatched here to cover them.
    exc_cls = getattr(pai_errors_mod, attr_name)
    if exc_cls is None:
        exc_cls = type(attr_name.lstrip('_'), (Exception,), {})
        monkeypatch.setattr(pai_errors_mod, attr_name, exc_cls)

    exc = exc_cls.__new__(exc_cls)
    Exception.__init__(exc, message)
    for key, val in attrs.items():
        setattr(exc, key, val)
    return exc


# ---------------------------------------------------------------------------
# Optional PydanticAI compatibility hooks: ModelConnectionError, ModelQuotaExceededError, ModelRateLimitError
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('phase', 'expected'),
    [
        ('connect', True),
        ('read', False),
        ('write', False),
        ('pool', False),
        (None, False),
    ],
    ids=['phase_connect', 'phase_read', 'phase_write', 'phase_pool', 'phase_none'],
)
def test_pydantic_model_connection_error_phase_classification(
        monkeypatch: pytest.MonkeyPatch, phase: str | None, expected: bool,
) -> None:
    """Optional ModelConnectionError hook allows retry only for phase='connect'; read/write/pool/None return False."""
    exc = _make_pydantic_exc(monkeypatch, '_ModelConnectionError', phase=phase)
    assert classify_pydantic_llm_error(exc, provider='openai') is expected
    assert classify_pydantic_llm_error(exc, provider=None) is expected


def test_pydantic_model_connection_error_phase_none_defers_to_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional ModelConnectionError(phase=None) allows retry only if its causal chain confirms ConnectError/ConnectTimeout."""
    exc = with_cause(
        _make_pydantic_exc(monkeypatch, '_ModelConnectionError', phase=None),
        httpx2.ConnectError('dial failed'),
    )
    assert classify_pydantic_llm_error(exc, provider='openai') is True


def test_pydantic_model_quota_and_rate_limit_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional ModelQuotaExceededError hook is always False; ModelRateLimitError delegates final verdict to provider_rules."""
    quota_exc = _make_pydantic_exc(monkeypatch, '_ModelQuotaExceededError', status_code=429)
    assert classify_pydantic_llm_error(quota_exc, provider='openai') is False

    rl_exc = _make_pydantic_exc(monkeypatch, '_ModelRateLimitError')
    assert classify_pydantic_llm_error(rl_exc, provider='openai') is True
    assert classify_pydantic_llm_error(rl_exc, provider=None) is False
    assert classify_pydantic_llm_error(rl_exc, provider='unknown') is False

    # A custom provider rule denying retry overrides ModelRateLimitError (adapter does not grant RETRY prematurely)
    forbid_rule = {'openai': lambda _exc, _cat: RetryDecision.NO_RETRY}
    assert classify_pydantic_llm_error(rl_exc, provider='openai', provider_rules=forbid_rule) is False


# ---------------------------------------------------------------------------
# ModelHTTPError delegation smoke checks (full HTTP matrices live in providers/test_errors.py)
# ---------------------------------------------------------------------------

def test_pydantic_model_http_error_delegates_to_classify_retry() -> None:
    """ModelHTTPError delegates status, quota body, and optional provider_retry_hint veto checks to classify_retry."""
    assert classify_pydantic_llm_error(
        ModelHTTPError(status_code=429, model_name='gpt-4o-mini', body={'error': {'type': 'rate_limit_error'}}),
        provider='openai',
    ) is True
    assert classify_pydantic_llm_error(
        ModelHTTPError(
            status_code=429,
            model_name='gpt-4o-mini',
            body={'error': {'code': 'insufficient_quota', 'message': 'Limit reached'}},
        ),
        provider='openai',
    ) is False
    assert classify_pydantic_llm_error(
        ModelHTTPError(status_code=503, model_name='gpt-4o-mini', body='unavailable'),
        provider='openai',
    ) is False
    assert classify_pydantic_llm_error(
        ModelHTTPError(status_code=400, model_name='gpt-4o-mini', body='bad request'),
        provider='openai',
    ) is False

    # Synthetic subclass exercising the optional provider_retry_hint=False veto attribute
    class _HintedHTTPError(ModelHTTPError):
        @property
        def provider_retry_hint(self) -> bool:
            return False

    hint_429 = _HintedHTTPError(status_code=429, model_name='gpt-4o-mini', body='rate limit')
    assert classify_pydantic_llm_error(hint_429, provider='openai') is False


# ---------------------------------------------------------------------------
# Sibling branch veto from optional PydanticAI read phase
# ---------------------------------------------------------------------------

def test_global_veto_from_pydantic_read_phase_beats_sibling_429_and_connect(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional ModelConnectionError(phase='read') in a sibling branch vetoes 429 and ConnectError."""
    always_retry = {'openai': lambda _exc, _cat: RetryDecision.RETRY}
    read_phase_exc = _make_pydantic_exc(monkeypatch, '_ModelConnectionError', phase='read')

    exc = with_context(httpx2.ConnectError('connect failed'), read_phase_exc)
    assert classify_pydantic_llm_error(exc, provider='openai', provider_rules=always_retry) is False

    exc_429 = with_context(_FakeAPIStatusError(429), read_phase_exc)
    assert classify_pydantic_llm_error(exc_429, provider='openai', provider_rules=always_retry) is False
