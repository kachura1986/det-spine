"""Unit tests for the PydanticAI retry classifier adapter (det_spine.runtime.errors)."""
import importlib.util
import inspect
import sys
from types import ModuleType
from typing import Any

import httpx2
import pytest
from _testing import _FakeAPIStatusError, with_cause, with_context
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelQuotaExceededError,
    ModelRateLimitError,
)

import det_spine.runtime.errors as runtime_errors_mod
from det_spine.providers import RetryDecision
from det_spine.runtime.errors import _inspect_pydantic_exception, classify_pydantic_llm_error

# ---------------------------------------------------------------------------
# Canary contract for PydanticAI exception classes, signatures, and attributes
# ---------------------------------------------------------------------------


def test_pydantic_exception_contracts_canary() -> None:
    """Canary: verify upstream pydantic_ai.exceptions classes, signatures, and attributes relied on by runtime.errors."""
    common_params = {'model_name', 'message', 'body', 'provider_error_code', 'provider_error_type', 'in_stream'}
    expected_contracts: tuple[tuple[type[BaseException], set[str]], ...] = (
        (ModelConnectionError, common_params | {'phase'}),
        (ModelQuotaExceededError, common_params),
        (ModelRateLimitError, common_params),
    )

    for exc_cls, required_params in expected_contracts:
        assert issubclass(exc_cls, ModelAPIError)
        actual_params = set(inspect.signature(exc_cls.__init__).parameters)
        missing = sorted(required_params - actual_params)
        assert not missing, (
            f'pydantic_ai.exceptions.{exc_cls.__name__}.__init__ is missing expected parameters {missing}; '
            'update det_spine/runtime/errors.py and det_spine/providers/errors.py.'
        )

    conn_exc = ModelConnectionError(
        'gpt-4o-mini',
        'connect failed',
        phase='connect',
        provider_error_code='conn_reset',
        provider_error_type='connection_error',
        in_stream=True,
    )
    assert conn_exc.phase == 'connect'
    assert conn_exc.in_stream is True
    assert conn_exc.provider_error_code == 'conn_reset'
    assert conn_exc.provider_error_type == 'connection_error'

    quota_exc = ModelQuotaExceededError(
        'gpt-4o-mini',
        'quota exceeded',
        provider_error_code='insufficient_quota',
        provider_error_type='insufficient_quota',
        in_stream=True,
    )
    assert quota_exc.in_stream is True
    assert quota_exc.provider_error_code == 'insufficient_quota'
    assert quota_exc.provider_error_type == 'insufficient_quota'

    rl_exc = ModelRateLimitError(
        'gpt-4o-mini',
        'rate limited',
        provider_error_code='rate_limit_exceeded',
        provider_error_type='rate_limit_error',
        in_stream=True,
    )
    assert rl_exc.in_stream is True
    assert rl_exc.provider_error_code == 'rate_limit_exceeded'
    assert rl_exc.provider_error_type == 'rate_limit_error'


# ---------------------------------------------------------------------------
# ModelConnectionError, ModelQuotaExceededError, and ModelRateLimitError
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('phase', 'expected'),
    [
        ('connect', True),
        ('read', False),
        ('write', False),
        ('pool', False),
        ('other', False),
        (None, False),
    ],
    ids=['phase_connect', 'phase_read', 'phase_write', 'phase_pool', 'phase_other', 'phase_none'],
)
def test_pydantic_model_connection_error_phase_classification(phase: Any, expected: bool) -> None:
    """ModelConnectionError allows retry only for phase='connect'; any other non-None phase or None returns False."""
    exc = ModelConnectionError('gpt-4o-mini', 'connection error', phase=phase)
    assert classify_pydantic_llm_error(exc, provider='openai') is expected
    assert classify_pydantic_llm_error(exc, provider=None) is expected


def test_pydantic_model_connection_error_phase_none_defers_to_cause() -> None:
    """ModelConnectionError(phase=None) allows retry only if its causal chain confirms ConnectError/ConnectTimeout."""
    exc = with_cause(
        ModelConnectionError('gpt-4o-mini', 'connection error', phase=None),
        httpx2.ConnectError('dial failed'),
    )
    assert classify_pydantic_llm_error(exc, provider='openai') is True


def test_pydantic_in_stream_vetoes_retry() -> None:
    """in_stream=True vetoes retry for ModelConnectionError(phase='connect'), ModelRateLimitError, and sibling connect errors."""
    always_retry = {'openai': lambda _exc, _cat: RetryDecision.RETRY}

    conn_in_stream = ModelConnectionError('gpt-4o-mini', 'stream dropped', phase='connect', in_stream=True)
    assert classify_pydantic_llm_error(conn_in_stream, provider='openai', provider_rules=always_retry) is False
    assert classify_pydantic_llm_error(conn_in_stream, provider=None) is False

    rl_in_stream = ModelRateLimitError('gpt-4o-mini', 'rate limited mid-stream', in_stream=True)
    assert classify_pydantic_llm_error(rl_in_stream, provider='openai', provider_rules=always_retry) is False

    sibling_connect = with_context(httpx2.ConnectError('connect failed'), conn_in_stream)
    assert classify_pydantic_llm_error(sibling_connect, provider='openai', provider_rules=always_retry) is False


def test_pydantic_model_quota_and_rate_limit_delegation() -> None:
    """ModelQuotaExceededError is always False; ModelRateLimitError delegates to provider_rules and vetoes quota codes."""
    quota_exc = ModelQuotaExceededError('gpt-4o-mini', 'quota exceeded')
    assert classify_pydantic_llm_error(quota_exc, provider='openai') is False

    rl_exc = ModelRateLimitError('gpt-4o-mini', 'rate limited')
    assert classify_pydantic_llm_error(rl_exc, provider='openai') is True
    assert classify_pydantic_llm_error(rl_exc, provider=None) is False
    assert classify_pydantic_llm_error(rl_exc, provider='unknown') is False

    # Quota/billing codes in provider_error_code or provider_error_type veto ModelRateLimitError even with empty body
    rl_quota_code = ModelRateLimitError(
        'gpt-4o-mini',
        'rate limited',
        provider_error_code='insufficient_quota',
    )
    assert classify_pydantic_llm_error(rl_quota_code, provider='openai') is False

    rl_quota_type = ModelRateLimitError(
        'gpt-4o-mini',
        'rate limited',
        provider_error_type='billing_hard_limit_reached',
    )
    assert classify_pydantic_llm_error(rl_quota_type, provider='openai') is False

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

    # Synthetic subclass exercising the optional provider_retry_hint=False veto attribute directly in the adapter
    # (classify_retry short-circuits provider_retry_hint=False in step 1 before invoking node_inspector)
    class _HintedHTTPError(ModelHTTPError):
        @property
        def provider_retry_hint(self) -> bool:
            return False

    hint_429 = _HintedHTTPError(status_code=429, model_name='gpt-4o-mini', body='rate limit')
    assert _inspect_pydantic_exception(hint_429) is RetryDecision.NO_RETRY
    assert classify_pydantic_llm_error(hint_429, provider='openai') is False


# ---------------------------------------------------------------------------
# Sibling branch veto from PydanticAI read phase
# ---------------------------------------------------------------------------

def test_global_veto_from_pydantic_read_phase_beats_sibling_429_and_connect() -> None:
    """ModelConnectionError(phase='read') in a sibling branch vetoes 429 and ConnectError."""
    always_retry = {'openai': lambda _exc, _cat: RetryDecision.RETRY}
    read_phase_exc = ModelConnectionError('gpt-4o-mini', 'read failed', phase='read')

    exc = with_context(httpx2.ConnectError('connect failed'), read_phase_exc)
    assert classify_pydantic_llm_error(exc, provider='openai', provider_rules=always_retry) is False

    exc_429 = with_context(_FakeAPIStatusError(429), read_phase_exc)
    assert classify_pydantic_llm_error(exc_429, provider='openai', provider_rules=always_retry) is False


# ---------------------------------------------------------------------------
# Missing pydantic_ai.exceptions ImportError diagnostics
# ---------------------------------------------------------------------------

def test_runtime_errors_import_error_diagnostic_when_pydantic_exceptions_missing(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading det_spine.runtime.errors without required pydantic_ai.exceptions classes raises a diagnostic ImportError."""
    spec = importlib.util.spec_from_file_location(
        '_det_spine_runtime_errors_missing_exceptions',
        runtime_errors_mod.__file__,
    )
    assert spec is not None and spec.loader is not None
    isolated_mod = importlib.util.module_from_spec(spec)

    monkeypatch.setitem(sys.modules, 'pydantic_ai.exceptions', ModuleType('pydantic_ai.exceptions'))

    with pytest.raises(ImportError) as exc_info:
        spec.loader.exec_module(isolated_mod)

    msg = str(exc_info.value)
    assert 'pydantic-ai-slim[openai]>=2.73.0,<3.0.0' in msg
    assert 'ModelConnectionError' in msg
    assert 'ModelQuotaExceededError' in msg
    assert 'ModelRateLimitError' in msg
    assert 'docs/adr/0005-pydantic-ai-integration-contract.md' in msg
    assert isinstance(exc_info.value.__cause__, ImportError)
