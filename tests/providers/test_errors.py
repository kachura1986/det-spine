"""Unit tests for the financially safe retry classifier (det_spine.providers.errors)."""
import importlib.util
import sys
from typing import Any
from unittest.mock import MagicMock

import httpx2
import openai
import pytest
from _testing import _FakeAPIStatusError, with_cause, with_context

import det_spine.providers.errors as errors_mod
from det_spine.providers import (
    CANDIDATE_RETRY_STATUSES,
    NON_RETRYABLE_QUOTA_CODES,
    ErrorCategory,
    RetryDecision,
    classify_retry,
    extract_http_status,
    has_provider_rule,
    is_timeout_error,
)

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

_SKIP_NO_HTTPX = pytest.mark.skipif(httpx is None, reason='httpx is not installed')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _with_attr(exc: Exception, attr: str, value: Any) -> Exception:
    setattr(exc, attr, value)
    return exc


def _raised_httpx2_connect_timeout() -> httpx2.ConnectTimeout:
    """Build a realistic ``httpx2.ConnectTimeout`` chained via ``raise ... from TimeoutError``."""
    try:
        raise TimeoutError('os connect timeout')
    except TimeoutError as sock_exc:
        try:
            raise RuntimeError('httpcore2.ConnectTimeout') from sock_exc
        except RuntimeError as core_exc:
            try:
                raise httpx2.ConnectTimeout('connect timed out') from core_exc
            except httpx2.ConnectTimeout as ct_exc:
                return ct_exc


def _raised_httpx_connect_timeout() -> 'httpx.ConnectTimeout':
    """Build a realistic ``httpx.ConnectTimeout`` chained via ``raise ... from TimeoutError``."""
    assert httpx is not None
    try:
        raise TimeoutError('os connect timeout')
    except TimeoutError as sock_exc:
        try:
            raise RuntimeError('httpcore.ConnectTimeout') from sock_exc
        except RuntimeError as core_exc:
            try:
                raise httpx.ConnectTimeout('connect timed out') from core_exc
            except httpx.ConnectTimeout as ct_exc:
                return ct_exc


def _api_timeout_error() -> openai.APITimeoutError:
    """Build a real ``openai.APITimeoutError`` with no ``__cause__``."""
    request = httpx2.Request('POST', 'https://api.example.test/v1/responses')
    return openai.APITimeoutError(request=request)


def _api_connection_error() -> openai.APIConnectionError:
    """Build a real ``openai.APIConnectionError`` with no ``__cause__``."""
    request = httpx2.Request('POST', 'https://api.example.test/v1/responses')
    return openai.APIConnectionError(request=request)


def _api_status_error(
        status_code: int,
        *,
        body: Any = None,
        response_headers: dict[str, str] | None = None,
        request_headers: dict[str, str] | None = None,
) -> openai.APIStatusError:
    """Build a real ``openai.APIStatusError`` with optional body, response headers, and request headers."""
    request = httpx2.Request(
        'POST',
        'https://api.example.test/v1/responses',
        headers=request_headers,
    )
    response = httpx2.Response(
        status_code,
        request=request,
        headers=response_headers,
        json=body if isinstance(body, dict) else {'error': {'message': f'HTTP {status_code}'}},
    )
    return openai.APIStatusError(
        f'HTTP {status_code}',
        response=response,
        body=body,
    )


def _httpx2_status_error(
        status_code: int,
        *,
        response_headers: dict[str, str] | None = None,
        request_headers: dict[str, str] | None = None,
) -> httpx2.HTTPStatusError:
    request = httpx2.Request(
        'POST',
        'https://api.example.test/v1/responses',
        headers=request_headers,
    )
    response = httpx2.Response(status_code, request=request, headers=response_headers)
    return httpx2.HTTPStatusError(f'HTTP {status_code}', request=request, response=response)


def _httpx_status_error(
        status_code: int,
        *,
        response_headers: dict[str, str] | None = None,
        request_headers: dict[str, str] | None = None,
) -> 'httpx.HTTPStatusError':
    assert httpx is not None
    request = httpx.Request(
        'POST',
        'https://api.example.test/v1/responses',
        headers=request_headers,
    )
    response = httpx.Response(status_code, request=request, headers=response_headers)
    return httpx.HTTPStatusError(f'HTTP {status_code}', request=request, response=response)


# ---------------------------------------------------------------------------
# Post-connect transport, protocol, and socket tear-down errors -> False
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'exc_factory',
    [
        lambda: httpx2.ReadError('read failed'),
        lambda: httpx2.WriteError('write failed'),
        lambda: httpx2.CloseError('close failed'),
        lambda: httpx2.RemoteProtocolError('remote protocol'),
        lambda: httpx2.LocalProtocolError('local protocol'),
        pytest.param(lambda: httpx.ReadError('read failed'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.WriteError('write failed'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.CloseError('close failed'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.RemoteProtocolError('remote protocol'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.LocalProtocolError('local protocol'), marks=_SKIP_NO_HTTPX),
        lambda: BrokenPipeError('broken pipe'),
        lambda: ConnectionResetError('reset by peer'),
        lambda: ConnectionAbortedError('connection aborted'),
    ],
    ids=[
        'httpx2_read_error',
        'httpx2_write_error',
        'httpx2_close_error',
        'httpx2_remote_protocol_error',
        'httpx2_local_protocol_error',
        'httpx_read_error',
        'httpx_write_error',
        'httpx_close_error',
        'httpx_remote_protocol_error',
        'httpx_local_protocol_error',
        'broken_pipe',
        'connection_reset',
        'connection_aborted',
    ],
)
def test_post_connect_transport_and_protocol_errors_never_retry(exc_factory) -> None:
    """httpx2/httpx read/write/close/protocol and socket tear-down errors are strictly non-retryable."""
    exc = exc_factory()
    assert classify_retry(exc, provider='openai') is False
    assert classify_retry(exc, provider=None) is False
    assert classify_retry(with_cause(_api_connection_error(), exc), provider='openai') is False


# ---------------------------------------------------------------------------
# Positive connect-phase signals (httpx2 and httpx)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'exc_factory',
    [
        _raised_httpx2_connect_timeout,
        pytest.param(_raised_httpx_connect_timeout, marks=_SKIP_NO_HTTPX),
        lambda: httpx2.ConnectError('refused'),
        pytest.param(lambda: httpx.ConnectError('refused'), marks=_SKIP_NO_HTTPX),
        lambda: with_cause(httpx2.ConnectError('refused'), ConnectionRefusedError('ECONNREFUSED')),
        pytest.param(
            lambda: with_cause(httpx.ConnectError('refused'), ConnectionRefusedError('ECONNREFUSED')),
            marks=_SKIP_NO_HTTPX,
        ),
        lambda: with_cause(_api_connection_error(), httpx2.ConnectError('refused')),
        lambda: with_cause(_api_connection_error(), _raised_httpx2_connect_timeout()),
        pytest.param(
            lambda: with_cause(Exception('outer'), with_cause(Exception('inner'), httpx.ConnectError('refused'))),
            marks=_SKIP_NO_HTTPX,
        ),
    ],
    ids=[
        'httpx2_connect_timeout_prunes_inner_timeout_cause',
        'httpx_connect_timeout_prunes_inner_timeout_cause',
        'httpx2_connect_error',
        'httpx_connect_error',
        'httpx2_connect_error_from_connection_refused',
        'httpx_connect_error_from_connection_refused',
        'api_connection_wrapping_connect_error',
        'api_connection_wrapping_connect_timeout',
        'deep_cause_connect_error',
    ],
)
def test_confirmed_connect_phase_errors_allow_retry(exc_factory) -> None:
    """Confirmed connect-phase failures allow retry regardless of provider, including ConnectionRefusedError cause."""
    exc = exc_factory()
    assert classify_retry(exc, provider='openai') is True
    assert classify_retry(exc, provider=None) is True


# ---------------------------------------------------------------------------
# Bare broad base classes without confirmed connect cause -> False
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'exc_factory',
    [
        _api_connection_error,
        lambda: httpx2.TransportError('generic transport'),
        pytest.param(lambda: httpx.TransportError('generic transport'), marks=_SKIP_NO_HTTPX),
        lambda: ConnectionError('generic connection error'),
        lambda: ConnectionRefusedError('bare connection refused'),
        lambda: with_cause(Exception('wrapper'), ConnectionError('generic connection error')),
    ],
    ids=[
        'bare_api_connection_error',
        'bare_httpx2_transport_error',
        'bare_httpx_transport_error',
        'bare_builtin_connection_error',
        'bare_connection_refused_error',
        'wrapped_builtin_connection_error',
    ],
)
def test_broad_base_connection_and_transport_classes_do_not_retry_without_confirmed_cause(exc_factory) -> None:
    """APIConnectionError, TransportError, ConnectionError, and bare ConnectionRefusedError never grant retry on their own."""
    exc = exc_factory()
    assert classify_retry(exc, provider='openai') is False
    assert classify_retry(exc, provider=None) is False


# ---------------------------------------------------------------------------
# APITimeoutError deferred verdict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('exc_factory', 'expected'),
    [
        (_api_timeout_error, False),
        (lambda: with_cause(_api_timeout_error(), _raised_httpx2_connect_timeout()), True),
        (lambda: with_context(_api_timeout_error(), httpx2.ConnectTimeout('slow')), True),
        (lambda: with_cause(_api_timeout_error(), httpx2.ReadTimeout('slow')), False),
        (lambda: with_cause(_api_timeout_error(), httpx2.WriteTimeout('slow')), False),
        (lambda: with_cause(_api_timeout_error(), httpx2.PoolTimeout('slow')), False),
        pytest.param(
            lambda: with_cause(_api_timeout_error(), _raised_httpx_connect_timeout()),
            True,
            marks=_SKIP_NO_HTTPX,
        ),
        pytest.param(
            lambda: with_cause(_api_timeout_error(), httpx.ReadTimeout('slow')),
            False,
            marks=_SKIP_NO_HTTPX,
        ),
    ],
    ids=[
        'bare_api_timeout',
        'httpx2_connect_timeout_cause',
        'httpx2_connect_timeout_context',
        'httpx2_read_timeout_cause',
        'httpx2_write_timeout_cause',
        'httpx2_pool_timeout_cause',
        'httpx_connect_timeout_cause',
        'httpx_read_timeout_cause',
    ],
)
def test_api_timeout_error_requires_confirmed_connect_timeout_cause(exc_factory, expected: bool) -> None:
    """APITimeoutError allows retry only when ConnectTimeout is confirmed; bare or read/write/pool causes return False."""
    exc = exc_factory()
    if exc_factory is _api_timeout_error:
        assert exc.__cause__ is None
    assert classify_retry(exc, provider='openai') is expected


# ---------------------------------------------------------------------------
# HTTP statuses, quota/billing 429s, retry hints, 500, and 502/503/504
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'exc_factory',
    [
        lambda: _FakeAPIStatusError(429),
        lambda: _api_status_error(429, body={'error': {'code': 'rate_limit_exceeded'}}),
        lambda: _httpx2_status_error(429),
        pytest.param(lambda: _httpx_status_error(429), marks=_SKIP_NO_HTTPX),
    ],
    ids=['fake_api_status', 'openai_api_status', 'httpx2_status', 'httpx_status'],
)
def test_openai_429_rate_limit_is_retryable_across_sdk_and_http_wrappers(exc_factory) -> None:
    """Ordinary 429 rate-limit errors allow retry for provider='openai' across SDK, httpx, and httpx2."""
    assert classify_retry(exc_factory(), provider='openai') is True


@pytest.mark.parametrize('quota_code', sorted(NON_RETRYABLE_QUOTA_CODES))
def test_429_with_quota_or_billing_code_never_retries(quota_code: str) -> None:
    """All 8 permanent quota/billing codes on HTTP 429 return False in APIStatusError and raw bodies."""
    api_err = _api_status_error(429, body={'error': {'code': quota_code, 'type': quota_code}})
    assert classify_retry(api_err, provider='openai') is False

    fake_err = _FakeAPIStatusError(429)
    fake_err.code = quota_code  # type: ignore[attr-defined]
    assert classify_retry(fake_err, provider='openai') is False


def test_429_quota_check_reads_content_only_when_stream_consumed_true() -> None:
    """_has_quota_or_billing_error reads response.content when is_stream_consumed is True, skips unread streams, and falls back to _content."""
    quota_bytes = b'{"error": {"code": "insufficient_quota"}}'

    # (A) is_stream_consumed is True -> reads public response.content without needing private _content
    consumed_reads = 0

    class _ConsumedResponse:
        is_stream_consumed = True

        @property
        def content(self) -> bytes:
            nonlocal consumed_reads
            consumed_reads += 1
            return quota_bytes

    exc_consumed = _FakeAPIStatusError(429)
    exc_consumed.response = _ConsumedResponse()
    assert classify_retry(exc_consumed, provider='openai') is False
    assert consumed_reads == 1

    # (B) is_stream_consumed is False or truthy non-bool (MagicMock) -> never accesses response.content
    for stream_flag in (False, MagicMock()):
        unread_reads = 0

        class _UnreadResponse:
            is_stream_consumed = stream_flag

            @property
            def content(self) -> bytes:
                nonlocal unread_reads
                unread_reads += 1
                raise AssertionError('must not access response.content when is_stream_consumed is not True')

        exc_unread = _FakeAPIStatusError(429)
        exc_unread.response = _UnreadResponse()
        assert classify_retry(exc_unread, provider='openai') is True
        assert unread_reads == 0

    # (C) Fallback to _content when is_stream_consumed is False or when response.content raises
    class _FallbackUnreadResponse:
        is_stream_consumed = False
        _content = quota_bytes

        @property
        def content(self) -> bytes:
            raise AssertionError('must not access response.content when is_stream_consumed is False')

    exc_fb_unread = _FakeAPIStatusError(429)
    exc_fb_unread.response = _FallbackUnreadResponse()
    assert classify_retry(exc_fb_unread, provider='openai') is False

    class _RaisingContentResponse:
        is_stream_consumed = True
        _content = quota_bytes

        @property
        def content(self) -> bytes:
            raise RuntimeError('content getter failed')

    exc_fb_raising = _FakeAPIStatusError(429)
    exc_fb_raising.response = _RaisingContentResponse()
    assert classify_retry(exc_fb_raising, provider='openai') is False


@pytest.mark.parametrize(
    'exc_factory',
    [
        lambda: _with_attr(_FakeAPIStatusError(429), 'provider_retry_hint', False),
        lambda: _with_attr(_raised_httpx2_connect_timeout(), 'provider_retry_hint', False),
        lambda: _api_status_error(429, response_headers={'x-should-retry': 'false'}),
        pytest.param(
            lambda: _httpx_status_error(429, response_headers={'X-Should-Retry': 'False'}),
            marks=_SKIP_NO_HTTPX,
        ),
        lambda: _with_attr(_raised_httpx2_connect_timeout(), 'headers', {'x-should-retry': 'false'}),
    ],
    ids=[
        'provider_retry_hint_429',
        'provider_retry_hint_connect_timeout',
        'api_status_x_should_retry_false',
        'httpx_x_should_retry_false_mixed_case',
        'connect_timeout_x_should_retry_false',
    ],
)
def test_provider_retry_hint_false_and_should_retry_header_false_veto_every_error(exc_factory) -> None:
    """provider_retry_hint=False and x-should-retry: false veto 429, ConnectError, and ConnectTimeout."""
    assert classify_retry(exc_factory(), provider='openai') is False


@pytest.mark.parametrize(
    'wrapper_factory',
    [
        lambda code: _FakeAPIStatusError(code),
        lambda code: _httpx2_status_error(code),
        pytest.param(lambda code: _httpx_status_error(code), marks=_SKIP_NO_HTTPX),
        lambda code: _api_status_error(code, request_headers={'Idempotency-Key': 'idem-key-123'}),
    ],
    ids=['fake_api_status', 'httpx2_status', 'httpx_status', 'api_status_with_idempotency_key'],
)
@pytest.mark.parametrize(
    'status_code',
    [400, 401, 403, 404, 408, 422, 500, 502, 503, 504, 599, 600],
)
def test_non_429_http_statuses_do_not_retry_even_with_idempotency_key(wrapper_factory, status_code: int) -> None:
    """4xx, 500, and 502/503/504 return False for provider='openai', even when Idempotency-Key is sent."""
    assert classify_retry(wrapper_factory(status_code), provider='openai') is False


@pytest.mark.parametrize('bad_status', ['429', True, False, None])
def test_non_integer_and_bool_status_codes_are_ignored(bad_status: Any) -> None:
    """Non-int, bool, and None status_code values do not match candidate statuses."""
    exc = _FakeAPIStatusError(bad_status)
    assert extract_http_status(exc) is None
    assert classify_retry(exc, provider='openai') is False


# ---------------------------------------------------------------------------
# Absolute priority of global veto across sibling branches and custom rules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'veto_factory',
    [
        lambda: httpx2.ReadTimeout('read timeout'),
        lambda: httpx2.WriteTimeout('write timeout'),
        lambda: httpx2.PoolTimeout('pool timeout'),
        pytest.param(lambda: httpx.ReadTimeout('read timeout'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.WriteTimeout('write timeout'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.PoolTimeout('pool timeout'), marks=_SKIP_NO_HTTPX),
        lambda: TimeoutError('outer deadline'),
        lambda: httpx2.ReadError('read error'),
        pytest.param(lambda: httpx.ReadError('read error'), marks=_SKIP_NO_HTTPX),
        lambda: BrokenPipeError('broken pipe'),
        lambda: ConnectionResetError('reset'),
        lambda: ConnectionAbortedError('aborted'),
    ],
    ids=[
        'httpx2_read_timeout',
        'httpx2_write_timeout',
        'httpx2_pool_timeout',
        'httpx_read_timeout',
        'httpx_write_timeout',
        'httpx_pool_timeout',
        'builtin_timeout',
        'httpx2_read_error',
        'httpx_read_error',
        'broken_pipe',
        'connection_reset',
        'connection_aborted',
    ],
)
def test_global_veto_in_sibling_branch_beats_429_connect_and_permissive_provider_rule(veto_factory) -> None:
    """Any global veto in __context__ defeats 429, ConnectError, ConnectTimeout, and an always-RETRY provider rule."""
    always_retry = {'openai': lambda _exc, _cat: RetryDecision.RETRY}

    # Veto alongside 429
    exc_429 = with_context(_FakeAPIStatusError(429), veto_factory())
    assert classify_retry(exc_429, provider='openai', provider_rules=always_retry) is False

    # Veto alongside ConnectError
    exc_connect = with_context(httpx2.ConnectError('connect failed'), veto_factory())
    assert classify_retry(exc_connect, provider='openai', provider_rules=always_retry) is False

    # Veto alongside ConnectTimeout (independent __context__, not pruned __cause__)
    exc_ct = _raised_httpx2_connect_timeout()
    exc_ct.__context__ = veto_factory()
    assert classify_retry(exc_ct, provider='openai', provider_rules=always_retry) is False

    # Top-level TimeoutError wrapping ConnectTimeout / 429
    top_timeout = with_context(TimeoutError('wait_for expired'), _raised_httpx2_connect_timeout())
    assert classify_retry(top_timeout, provider='openai', provider_rules=always_retry) is False


def test_connect_timeout_itself_cannot_bypass_global_metadata_veto() -> None:
    """Quota/billing code or forbidden HTTP status attached directly to ConnectTimeout still triggers veto."""
    ct_quota = _raised_httpx2_connect_timeout()
    ct_quota.code = 'insufficient_quota'  # type: ignore[attr-defined]
    assert classify_retry(ct_quota, provider='openai') is False

    ct_bad_status = _raised_httpx2_connect_timeout()
    ct_bad_status.status_code = 500  # type: ignore[attr-defined]
    assert classify_retry(ct_bad_status, provider='openai') is False


# ---------------------------------------------------------------------------
# Cyclic exception graphs
# ---------------------------------------------------------------------------

def test_cyclic_exception_graphs_terminate_cleanly() -> None:
    """Self-referential and mutual __cause__/__context__ cycles finish without infinite loops."""
    self_cycle_perm = RuntimeError('loop')
    self_cycle_perm.__cause__ = self_cycle_perm
    assert classify_retry(self_cycle_perm, provider='openai') is False

    cycle_retry_a = httpx2.ConnectError('connect failed')
    cycle_retry_b = Exception('peer')
    cycle_retry_a.__cause__ = cycle_retry_b
    cycle_retry_b.__context__ = cycle_retry_a
    assert classify_retry(cycle_retry_a, provider='openai') is True

    cycle_veto_a = httpx2.ConnectError('connect failed')
    cycle_veto_b = httpx2.ReadTimeout('read timeout')
    cycle_veto_a.__context__ = cycle_veto_b
    cycle_veto_b.__cause__ = cycle_veto_a
    assert classify_retry(cycle_veto_a, provider='openai') is False


# ---------------------------------------------------------------------------
# Unknown provider and unknown exceptions -> False
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('provider', [None, '', 'unknown_provider'])
def test_unknown_provider_and_unknown_exceptions_default_to_false(provider: str | None) -> None:
    """Unknown providers never grant HTTP 429 retry; unknown exceptions always return False."""
    assert has_provider_rule(provider) is False
    assert has_provider_rule('openai') is True
    assert CANDIDATE_RETRY_STATUSES == frozenset({429, 502, 503, 504})

    assert classify_retry(_FakeAPIStatusError(429), provider=provider) is False
    assert classify_retry(_api_status_error(429), provider=provider) is False
    assert classify_retry(RuntimeError('boom'), provider=provider) is False
    assert classify_retry(ValueError('bad value'), provider=provider) is False
    assert classify_retry(RuntimeError('boom'), provider='openai') is False
    assert classify_retry(ValueError('bad value'), provider='openai') is False


def test_custom_provider_rule_receives_category_and_decides_retry() -> None:
    """Explicit provider_rules receive ErrorCategory from node_inspector and govern non-vetoed outcomes."""
    seen: list[tuple[type[BaseException], ErrorCategory | None]] = []

    def _custom_rule(exc: BaseException, category: ErrorCategory | None) -> RetryDecision:
        seen.append((type(exc), category))
        return RetryDecision.RETRY if category is ErrorCategory.RATE_LIMIT else RetryDecision.UNKNOWN

    class _SyntheticRateLimit(Exception):
        pass

    result = classify_retry(
        _SyntheticRateLimit('rl'),
        provider='custom',
        node_inspector=lambda exc: ErrorCategory.RATE_LIMIT if isinstance(exc,
                                                                          _SyntheticRateLimit) else RetryDecision.UNKNOWN,
        provider_rules={'custom': _custom_rule},
    )
    assert result is True
    assert seen == [(_SyntheticRateLimit, ErrorCategory.RATE_LIMIT)]


# ---------------------------------------------------------------------------
# Optional httpx import
# ---------------------------------------------------------------------------

def test_errors_module_imports_and_classifies_httpx2_without_httpx(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """det_spine.providers.errors imports cleanly when httpx is absent and still classifies httpx2 exceptions."""
    spec = importlib.util.spec_from_file_location(
        '_det_spine_providers_errors_no_httpx',
        errors_mod.__file__,
    )
    assert spec is not None and spec.loader is not None
    isolated_mod = importlib.util.module_from_spec(spec)

    monkeypatch.setitem(sys.modules, 'httpx', None)
    spec.loader.exec_module(isolated_mod)

    assert isolated_mod._httpx is None
    assert isolated_mod.classify_retry(_raised_httpx2_connect_timeout(), provider='openai') is True
    assert isolated_mod.classify_retry(httpx2.ConnectError('refused'), provider='openai') is True
    assert isolated_mod.classify_retry(httpx2.ReadTimeout('read timeout'), provider='openai') is False
    assert isolated_mod.classify_retry(httpx2.ReadError('read error'), provider='openai') is False
    assert isolated_mod.classify_retry(_httpx2_status_error(429), provider='openai') is True


# ---------------------------------------------------------------------------
# is_timeout_error
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'exc_factory',
    [
        lambda: TimeoutError('request timed out'),
        _api_timeout_error,
        lambda: httpx2.ReadTimeout('read timeout'),
        lambda: httpx2.WriteTimeout('write timeout'),
        lambda: httpx2.PoolTimeout('pool timeout'),
        pytest.param(lambda: httpx.ReadTimeout('read timeout'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.WriteTimeout('write timeout'), marks=_SKIP_NO_HTTPX),
        pytest.param(lambda: httpx.PoolTimeout('pool timeout'), marks=_SKIP_NO_HTTPX),
        lambda: with_cause(RuntimeError('outer'), httpx2.ReadTimeout('inner read timeout')),
        lambda: with_context(RuntimeError('outer'), TimeoutError('contextual timeout')),
        lambda: with_cause(_api_timeout_error(), httpx2.ReadTimeout('wrapped read timeout')),
    ],
    ids=[
        'builtin_timeout',
        'bare_api_timeout',
        'httpx2_read_timeout',
        'httpx2_write_timeout',
        'httpx2_pool_timeout',
        'httpx_read_timeout',
        'httpx_write_timeout',
        'httpx_pool_timeout',
        'nested_cause_read_timeout',
        'nested_context_timeout',
        'api_timeout_from_read_timeout',
    ],
)
def test_is_timeout_error_recognizes_non_connect_timeouts(exc_factory) -> None:
    """is_timeout_error returns True for builtin, SDK, httpx2, httpx, and chained non-connect timeouts."""
    assert is_timeout_error(exc_factory()) is True


@pytest.mark.parametrize(
    'exc_factory',
    [
        _raised_httpx2_connect_timeout,
        pytest.param(_raised_httpx_connect_timeout, marks=_SKIP_NO_HTTPX),
        lambda: with_cause(_api_timeout_error(), _raised_httpx2_connect_timeout()),
        lambda: httpx2.ReadError('read error'),
        pytest.param(lambda: httpx.ReadError('read error'), marks=_SKIP_NO_HTTPX),
        lambda: httpx2.ConnectError('connect refused'),
        lambda: _api_status_error(504),
        lambda: _httpx2_status_error(504),
        lambda: RuntimeError('generic error'),
    ],
    ids=[
        'httpx2_connect_timeout',
        'httpx_connect_timeout',
        'api_timeout_from_connect_timeout',
        'httpx2_read_error',
        'httpx_read_error',
        'httpx2_connect_error',
        'api_http_504',
        'httpx2_http_504',
        'runtime_error',
    ],
)
def test_is_timeout_error_rejects_connect_timeouts_read_errors_and_http_504(exc_factory) -> None:
    """is_timeout_error returns False for connect-phase timeouts, non-timeout transport errors, and HTTP 504."""
    assert is_timeout_error(exc_factory()) is False


def test_is_timeout_error_handles_cyclic_exception_graphs() -> None:
    """is_timeout_error terminates cleanly on cyclic __cause__/__context__ graphs."""
    non_timeout_cycle = RuntimeError('loop')
    non_timeout_cycle.__cause__ = non_timeout_cycle
    assert is_timeout_error(non_timeout_cycle) is False

    timeout_a = RuntimeError('outer')
    timeout_b = httpx2.ReadTimeout('read timeout')
    timeout_a.__cause__ = timeout_b
    timeout_b.__context__ = timeout_a
    assert is_timeout_error(timeout_a) is True
