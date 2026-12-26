"""Unit tests for tools/errors.py and ToolError / ToolDomainError / ToolResult invariants in tools/tool.py."""
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from det_spine._context import bind_run_id
from det_spine.tools.errors import (
    already_failed_result,
    domain_refusal_result,
    handle_execution_exception,
    is_temporary_failure,
    retry_after_seconds,
    unknown_tool_result,
    validation_hint,
)
from det_spine.tools.tool import (
    _MAX_ERROR_MESSAGE_CHARS,
    TemporaryFailureLogLevel,
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolResult,
    ToolStatus,
)


class _StatusError(Exception):
    """Minimal HTTP-status exception stand-in covering httpx, requests, and aiohttp shapes."""

    def __init__(self, *, status_code=None, status=None, response=None, headers=None) -> None:
        super().__init__('http error')
        if status_code is not None:
            self.status_code = status_code
        if status is not None:
            self.status = status
        if response is not None:
            self.response = response
        if headers is not None:
            self.headers = headers


# ---------------------------------------------------------------------------
# is_temporary_failure
# ---------------------------------------------------------------------------

def test_is_temporary_failure_builtin_and_permanent_exceptions():
    """Builtin TimeoutError/ConnectionError are temporary; generic exceptions are permanent."""
    assert is_temporary_failure(TimeoutError('slow')) is True
    assert is_temporary_failure(ConnectionError('reset')) is True
    assert is_temporary_failure(RuntimeError('boom')) is False
    assert is_temporary_failure(ValueError('bad')) is False


def test_is_temporary_failure_checks_mro_and_class_name():
    """Traverses __mro__ for subclasses and matches temporary exception names regardless of module."""
    PoolTimeout = type('PoolTimeout', (Exception,), {})

    class CustomPoolTimeout(PoolTimeout):
        pass

    ImpostorReadTimeout = type('ReadTimeout', (Exception,), {})

    assert is_temporary_failure(CustomPoolTimeout('pool exhausted')) is True
    assert is_temporary_failure(ImpostorReadTimeout('read timeout')) is True


@pytest.mark.parametrize(
    'status,expected',
    [
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (599, True),
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (408, False),
        (422, False),
        (600, False),
        (999, False),
    ],
)
def test_is_temporary_failure_http_status_codes(status: int, expected: bool):
    """HTTP 429 and 5xx (500..599) on status_code, status (aiohttp), or response.status_code (httpx) are temporary; other codes are permanent."""
    assert is_temporary_failure(_StatusError(status_code=status)) is expected
    assert is_temporary_failure(_StatusError(status=status)) is expected
    assert is_temporary_failure(_StatusError(response=SimpleNamespace(status_code=status))) is expected


def test_is_temporary_failure_ignores_non_int_status():
    """Non-integer and bool status attributes are ignored rather than raising TypeError."""
    assert is_temporary_failure(_StatusError(status_code='503')) is False
    assert is_temporary_failure(_StatusError(status_code=True)) is False
    assert is_temporary_failure(_StatusError(status_code=False)) is False
    assert is_temporary_failure(_StatusError(status_code=503.0)) is False
    assert is_temporary_failure(_StatusError(response=SimpleNamespace(status_code=None))) is False


# ---------------------------------------------------------------------------
# retry_after_seconds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('exc_factory,expected', [
    # 0 must return 0.0, not None (falsy trap)
    (lambda: SimpleNamespace(retry_after=0), 0.0),
    (lambda: SimpleNamespace(retry_after=-5.0), 0.0),
    (lambda: SimpleNamespace(retry_after='5'), 5.0),
    (lambda: SimpleNamespace(retry_after='soon'), None),
    (lambda: SimpleNamespace(retry_after=float('nan')), None),
    (lambda: SimpleNamespace(retry_after=float('inf')), None),
    (lambda: SimpleNamespace(retry_after=float('-inf')), None),
    # OverflowError when converting huge int to float
    (lambda: SimpleNamespace(retry_after=10 ** 400), None),
    (lambda: Exception('no attribute'), None),
    (lambda: SimpleNamespace(response=SimpleNamespace(headers={'Retry-After': '3.5'})), 3.5),
    (lambda: SimpleNamespace(response=SimpleNamespace(headers={'retry-after': '2'})), 2.0),
    (lambda: SimpleNamespace(headers={'Retry-After': '7'}), 7.0),
    (lambda: SimpleNamespace(headers={'retry-after': '1.5'}), 1.5),
    # HTTP-date format is intentionally unsupported -> None
    (lambda: SimpleNamespace(response=SimpleNamespace(headers={'Retry-After': 'Wed, 21 Oct 2015 07:28:00 GMT'})), None),
])
def test_retry_after_seconds(exc_factory, expected: float | None):
    """Extracts non-negative finite delta-seconds from exc.retry_after or response headers."""
    result = retry_after_seconds(exc_factory())
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# validation_hint
# ---------------------------------------------------------------------------

def test_validation_hint_from_real_pydantic_v2_errors():
    """Real Pydantic v2 error dicts produce actionable hints with field names and numeric bounds."""

    class _SampleArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

        req_field: str
        min_s: str = Field(min_length=3)
        max_s: str = Field(max_length=2)
        ge_n: int = Field(ge=10)
        le_n: int = Field(le=5)
        gt_n: int = Field(gt=0)
        lt_n: int = Field(lt=0)
        int_n: int
        str_s: str
        even_n: int

        @field_validator('even_n')
        @classmethod
        def _must_be_even(cls, v: int) -> int:
            if v % 2 != 0:
                raise ValueError('must be even.')
            return v

    with pytest.raises(ValidationError) as exc_info:
        _SampleArgs.model_validate({
            'unknown_arg': 1,
            'min_s': 'ab',
            'max_s': 'abc',
            'ge_n': 9,
            'le_n': 6,
            'gt_n': 0,
            'lt_n': 0,
            'int_n': 'not-int',
            'str_s': 123,
            'even_n': 3,
        })

    hint = validation_hint(exc_info.value.errors())
    assert "Provide the required field 'req_field'." in hint
    assert "Field 'unknown_arg' is not supported by the schema; remove it." in hint
    assert "Field 'min_s': provide a string at least 3 characters long." in hint
    assert "Field 'max_s': shorten the string to at most 2 characters." in hint
    assert "Field 'ge_n': the value must be greater than or equal to 10." in hint
    assert "Field 'le_n': the value must be less than or equal to 5." in hint
    assert "Field 'gt_n': the value must be greater than 0." in hint
    assert "Field 'lt_n': the value must be less than 0." in hint
    assert "Field 'int_n': provide a value of the correct numeric type." in hint
    assert "Field 'str_s': provide a string." in hint
    assert "Field 'even_n': must be even." in hint
    assert '..' not in hint


def test_validation_hint_edge_cases():
    """Handles empty errors, empty/nested loc tuples, unknown types, and '; ' joining."""
    assert validation_hint([]) == 'Correct the arguments according to the tool schema.'

    hint = validation_hint([
        {'loc': (), 'type': 'value_error', 'msg': 'Value error, root check failed'},
        {'loc': ('items', 0, 'id'), 'type': 'unmapped_pydantic_type'},
    ])
    assert hint == (
        'Arguments: root check failed.; '
        "Field 'items.0.id': the value does not match the argument schema."
    )


# ---------------------------------------------------------------------------
# handle_execution_exception, domain_refusal_result & structured logging
# ---------------------------------------------------------------------------

def test_handle_execution_exception_and_structured_logging(caplog):
    """Classifies temporary vs permanent failures and emits 'run_id', 'tool', and 'error_code' LogRecord extras."""
    temp_exc = TimeoutError('upstream timeout')
    temp_exc.retry_after = 4.0  # type: ignore[attr-defined]

    with bind_run_id('run-err-1'):
        with caplog.at_level(logging.ERROR):
            temp_res = handle_execution_exception('fetch_data', temp_exc)
            perm_res = handle_execution_exception('fetch_data', RuntimeError('db crash'))

    assert temp_res.status is ToolStatus.ERROR
    assert temp_res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert temp_res.retryable is True
    assert temp_res.error.retry_after == 4.0

    assert perm_res.status is ToolStatus.ERROR
    assert perm_res.error.error_code is ToolErrorCode.EXECUTION_FAILED
    assert perm_res.retryable is False
    assert perm_res.error.retry_after is None

    assert len(caplog.records) == 2
    assert caplog.records[0].run_id == 'run-err-1'
    assert caplog.records[0].tool == 'fetch_data'
    assert caplog.records[0].error_code == ToolErrorCode.TEMPORARY_FAILURE.value
    assert caplog.records[1].run_id == 'run-err-1'
    assert caplog.records[1].tool == 'fetch_data'
    assert caplog.records[1].error_code == ToolErrorCode.EXECUTION_FAILED.value


def test_domain_refusal_result_and_handle_execution_exception_log_debug_not_error(caplog):
    """ToolDomainError logs at DEBUG (never ERROR) with run_id/tool/error_code extras and sets is_user_message=True."""
    domain_exc = ToolDomainError('Order is already refunded', hint='Ask user for another order', retryable=False)

    with bind_run_id('run-domain-42'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            res_exc = handle_execution_exception('refund_order', domain_exc)
            res_direct = domain_refusal_result(
                'refund_order',
                ToolError(ToolErrorCode.VALIDATION, 'Bad business state', retryable=True),
            )

    assert res_exc.status is ToolStatus.ERROR
    assert res_exc.error is not None
    assert res_exc.error.error_code is ToolErrorCode.DOMAIN_REFUSED
    assert res_exc.error.is_user_message is True
    assert res_exc.retryable is False

    assert res_direct.status is ToolStatus.ERROR
    assert res_direct.error is not None
    assert res_direct.error.is_user_message is True
    assert res_direct.retryable is True

    error_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert error_records == []
    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug_records) == 2
    assert debug_records[0].run_id == 'run-domain-42'
    assert debug_records[0].tool == 'refund_order'
    assert debug_records[0].error_code == ToolErrorCode.DOMAIN_REFUSED.value
    assert debug_records[0].exc_info is None
    assert debug_records[1].run_id == 'run-domain-42'
    assert debug_records[1].error_code == ToolErrorCode.VALIDATION.value


@pytest.mark.parametrize(
    ('error_obj', 'error_code', 'retryable'),
    [
        (
                ToolError(ToolErrorCode.EXECUTION_FAILED, 'Upstream service error', retryable=False),
                ToolErrorCode.EXECUTION_FAILED,
                False,
        ),
        (
                ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'Upstream service error', retryable=True),
                ToolErrorCode.TEMPORARY_FAILURE,
                True,
        ),
        (
                ToolDomainError(
                    'upstream flap',
                    error_code=ToolErrorCode.TEMPORARY_FAILURE,
                    retryable=True,
                ),
                ToolErrorCode.TEMPORARY_FAILURE,
                True,
        ),
        (
                ToolDomainError(
                    'upstream hard failure',
                    error_code=ToolErrorCode.EXECUTION_FAILED,
                    retryable=False,
                ),
                ToolErrorCode.EXECUTION_FAILED,
                False,
        ),
    ],
    ids=[
        'tool_error_execution_failed',
        'tool_error_temporary_failure',
        'tool_domain_error_temporary_failure',
        'tool_domain_error_execution_failed',
    ],
)
def test_domain_refusal_result_logs_warning_for_execution_and_temporary_failures(
        caplog,
        error_obj: ToolError | ToolDomainError,
        error_code: ToolErrorCode,
        retryable: bool,
):
    """EXECUTION_FAILED and TEMPORARY_FAILURE in domain_refusal_result log at WARNING without exc_info and set is_user_message=True."""
    with bind_run_id('run-warn-7'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            res = domain_refusal_result('sync_orders', error_obj)

    assert res.status is ToolStatus.ERROR
    assert res.error is not None
    assert res.error.error_code is error_code
    assert res.error.is_user_message is True
    assert res.retryable is retryable

    assert [r for r in caplog.records if r.levelno == logging.DEBUG] == []
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 1
    assert warning_records[0].run_id == 'run-warn-7'
    assert warning_records[0].tool == 'sync_orders'
    assert warning_records[0].error_code == error_code.value
    assert warning_records[0].retryable is retryable
    assert warning_records[0].exc_info is None


@pytest.mark.parametrize(
    ('level_name', 'expected_levelno'),
    [
        ('warning', logging.WARNING),
        ('info', logging.INFO),
        ('debug', logging.DEBUG),
    ],
    ids=['warning', 'info', 'debug'],
)
@pytest.mark.parametrize(
    'path',
    ['domain_refusal_tool_error', 'domain_refusal_domain_error', 'handle_exception_domain_error'],
)
def test_temporary_failure_log_level_controls_controlled_temporary_failure_logging(
        caplog,
        level_name: TemporaryFailureLogLevel,
        expected_levelno: int,
        path: str,
):
    """temporary_failure_log_level sets the logging level for controlled TEMPORARY_FAILURE without exc_info."""
    with bind_run_id('run-temp-lvl-1'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            if path == 'domain_refusal_tool_error':
                res = domain_refusal_result(
                    'sync_orders',
                    ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'upstream flap', retryable=True),
                    temporary_failure_log_level=level_name,
                )
            elif path == 'domain_refusal_domain_error':
                res = domain_refusal_result(
                    'sync_orders',
                    ToolDomainError(
                        'upstream flap',
                        error_code=ToolErrorCode.TEMPORARY_FAILURE,
                        retryable=True,
                    ),
                    temporary_failure_log_level=level_name,
                )
            else:
                res = handle_execution_exception(
                    'sync_orders',
                    ToolDomainError(
                        'upstream flap',
                        error_code=ToolErrorCode.TEMPORARY_FAILURE,
                        retryable=True,
                    ),
                    temporary_failure_log_level=level_name,
                )

    assert res.status is ToolStatus.ERROR
    assert res.error is not None
    assert res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert res.error.is_user_message is True
    assert res.retryable is True

    assert len(caplog.records) == 1
    rec = caplog.records[0]
    assert rec.levelno == expected_levelno
    assert rec.exc_info is None
    assert rec.run_id == 'run-temp-lvl-1'
    assert rec.tool == 'sync_orders'
    assert rec.error_code == ToolErrorCode.TEMPORARY_FAILURE.value
    assert rec.retryable is True


def test_temporary_failure_log_level_does_not_affect_other_codes_or_uncaught_exceptions(caplog):
    """Configuring temporary_failure_log_level='debug' keeps EXECUTION_FAILED at WARNING, DOMAIN_REFUSED/VALIDATION at DEBUG, and uncaught temporary exceptions at ERROR with exc_info."""
    uncaught_exceptions = [
        TimeoutError('socket timeout'),
        ConnectionError('connection reset'),
        _StatusError(status_code=429),
        _StatusError(status_code=503),
    ]

    with bind_run_id('run-scope-1'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            domain_refusal_result(
                'sync_orders',
                ToolError(ToolErrorCode.EXECUTION_FAILED, 'hard fail', retryable=False),
                temporary_failure_log_level='debug',
            )
            domain_refusal_result(
                'sync_orders',
                ToolDomainError('domain refused'),
                temporary_failure_log_level='debug',
            )
            domain_refusal_result(
                'sync_orders',
                ToolError(ToolErrorCode.VALIDATION, 'bad input', retryable=True),
                temporary_failure_log_level='debug',
            )
            for exc in uncaught_exceptions:
                res = handle_execution_exception(
                    'sync_orders',
                    exc,
                    temporary_failure_log_level='debug',
                )
                assert res.error is not None
                assert res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE

    assert len(caplog.records) == 3 + len(uncaught_exceptions)
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[0].exc_info is None
    assert caplog.records[1].levelno == logging.DEBUG
    assert caplog.records[1].exc_info is None
    assert caplog.records[2].levelno == logging.DEBUG
    assert caplog.records[2].exc_info is None

    for rec in caplog.records[3:]:
        assert rec.levelno == logging.ERROR
        assert rec.exc_info is not None
        assert rec.error_code == ToolErrorCode.TEMPORARY_FAILURE.value


@pytest.mark.parametrize('bad_level', ['error', 'WARNING', '', None, 10])
def test_invalid_temporary_failure_log_level_fails_fast(bad_level: Any):
    """domain_refusal_result and handle_execution_exception reject invalid temporary_failure_log_level values."""
    with pytest.raises(ValueError, match='temporary_failure_log_level'):
        domain_refusal_result(
            'sync_orders',
            ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'flap', retryable=True),
            temporary_failure_log_level=bad_level,
        )

    with pytest.raises(ValueError, match='temporary_failure_log_level'):
        handle_execution_exception(
            'sync_orders',
            TimeoutError('timeout'),
            temporary_failure_log_level=bad_level,
        )


def test_handle_execution_exception_http_429_extracts_retry_after_and_4xx_fails_permanently():
    """HTTP 429/5xx map to TEMPORARY_FAILURE with Retry-After; 4xx maps to EXECUTION_FAILED."""
    httpx_429 = _StatusError(
        response=SimpleNamespace(status_code=429, headers={'Retry-After': '12'}),
    )
    aiohttp_429 = _StatusError(status=429, headers={'retry-after': '5.5'})
    http_503 = _StatusError(response=SimpleNamespace(status_code=503, headers={}))
    http_404 = _StatusError(response=SimpleNamespace(status_code=404, headers={'Retry-After': '10'}))

    res_httpx = handle_execution_exception('fetch', httpx_429)
    assert res_httpx.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert res_httpx.retryable is True
    assert res_httpx.error.retry_after == pytest.approx(12.0)

    res_aiohttp = handle_execution_exception('fetch', aiohttp_429)
    assert res_aiohttp.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert res_aiohttp.retryable is True
    assert res_aiohttp.error.retry_after == pytest.approx(5.5)

    res_503 = handle_execution_exception('fetch', http_503)
    assert res_503.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert res_503.retryable is True
    assert res_503.error.retry_after is None

    res_404 = handle_execution_exception('fetch', http_404)
    assert res_404.error.error_code is ToolErrorCode.EXECUTION_FAILED
    assert res_404.retryable is False
    assert res_404.error.retry_after is None


# ---------------------------------------------------------------------------
# ToolDomainError, ToolError & ToolResult invariants
# ---------------------------------------------------------------------------

def test_tool_domain_error_validation_and_conversion():
    """ToolDomainError validates message, hint, retryable, error_code (forbidding UNKNOWN_TOOL), and retry_after."""
    default_err = ToolDomainError('Access denied')
    assert default_err.error_code is ToolErrorCode.DOMAIN_REFUSED
    assert default_err.hint == ''
    assert default_err.retryable is False
    assert default_err.retry_after is None
    converted = default_err.to_tool_error()
    assert converted.error_code is ToolErrorCode.DOMAIN_REFUSED
    assert converted.is_user_message is True
    assert converted.message == 'Access denied'

    retry_err = ToolDomainError('Quota paused', retryable=True, retry_after=0)
    assert retry_err.retry_after == 0.0
    assert isinstance(retry_err.retry_after, float)

    for bad_msg in ('', '   ', 123, None):
        with pytest.raises(ValueError, match='message'):
            ToolDomainError(bad_msg)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='hint'):
        ToolDomainError('denied', hint=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='retryable'):
        ToolDomainError('denied', retryable=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='error_code'):
        ToolDomainError('denied', error_code='domain_refused')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='UNKNOWN_TOOL'):
        ToolDomainError('denied', error_code=ToolErrorCode.UNKNOWN_TOOL)

    for bad_retry_after in (-0.1, float('nan'), float('inf'), float('-inf'), True, False, '5', 10 ** 400):
        with pytest.raises(ValueError, match='retry_after'):
            ToolDomainError('denied', retry_after=bad_retry_after)  # type: ignore[arg-type]


def test_tool_error_validates_fields_in_post_init():
    """ToolError.__post_init__ validates error_code, message, hint, retryable, and retry_after and coerces int retry_after to float."""
    ok_err = ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'busy', retryable=True, retry_after=0)
    assert ok_err.retry_after == 0.0
    assert isinstance(ok_err.retry_after, float)

    unknown_err = ToolError(ToolErrorCode.UNKNOWN_TOOL, 'not registered', retryable=True)
    assert unknown_err.error_code is ToolErrorCode.UNKNOWN_TOOL

    with pytest.raises(TypeError, match='error_code'):
        ToolError('validation', 'msg')  # type: ignore[arg-type]

    for bad_msg in (123, '', '   '):
        with pytest.raises(ValueError, match='message'):
            ToolError(ToolErrorCode.VALIDATION, bad_msg)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='hint'):
        ToolError(ToolErrorCode.VALIDATION, 'msg', hint=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='retryable'):
        ToolError(ToolErrorCode.VALIDATION, 'msg', retryable='no')  # type: ignore[arg-type]

    for bad_retry_after in ('5', True, -1, float('nan'), float('inf'), float('-inf'), 10 ** 400):
        with pytest.raises(ValueError, match='retry_after'):
            ToolError(
                ToolErrorCode.TEMPORARY_FAILURE,
                'msg',
                retryable=True,
                retry_after=bad_retry_after,  # type: ignore[arg-type]
            )


def test_tool_error_is_user_message_and_message_truncation():
    """DOMAIN_REFUSED forces is_user_message=True; non-bool is rejected; oversized messages are truncated."""
    core_err = ToolError(ToolErrorCode.VALIDATION, 'bad args', 'fix', retryable=True)
    assert core_err.is_user_message is False

    domain_err = ToolError(ToolErrorCode.DOMAIN_REFUSED, 'business refusal')
    assert domain_err.is_user_message is True

    with pytest.raises(TypeError, match='is_user_message'):
        ToolError(ToolErrorCode.VALIDATION, 'msg', is_user_message='yes')  # type: ignore[arg-type]

    exact_limit = 'x' * _MAX_ERROR_MESSAGE_CHARS
    assert ToolError(ToolErrorCode.DOMAIN_REFUSED, exact_limit).message == exact_limit

    over_limit = 'HEAD-' + ('y' * (_MAX_ERROR_MESSAGE_CHARS + 500)) + '-TAIL'
    truncated_err = ToolError(ToolErrorCode.DOMAIN_REFUSED, over_limit)
    assert len(truncated_err.message) <= _MAX_ERROR_MESSAGE_CHARS
    assert '…[truncated ' in truncated_err.message


def test_tool_error_hint_truncation_boundary():
    """Hints up to 200 chars stay intact; 201+ chars are truncated to 197 + '...'."""
    exact_200 = 'a' * 200
    err_exact = ToolError(ToolErrorCode.VALIDATION, 'msg', exact_200, retryable=True)
    assert err_exact.hint == exact_200

    over_200 = 'b' * 201
    err_over = ToolError(ToolErrorCode.VALIDATION, 'msg', over_200, retryable=True)
    assert len(err_over.hint) == 200
    assert err_over.hint == 'b' * 197 + '...'


def test_tool_error_to_model_formatting():
    """to_model omits Hint when empty, renders retry_after=0.0 explicitly, and appends retry guidance."""
    retryable_err = ToolError(
        ToolErrorCode.TEMPORARY_FAILURE,
        'Rate limited',
        'Wait',
        retryable=True,
        retry_after=0.0,
    )
    assert retryable_err.to_model() == (
        'ERROR temporary_failure. Rate limited. Hint: Wait. '
        'Retry after 0.0 sec. Retry is possible.'
    )

    permanent_err = ToolError(
        ToolErrorCode.EXECUTION_FAILED,
        'Boom',
        'Stop',
        retryable=False,
    )
    assert permanent_err.to_model() == (
        'ERROR execution_failed. Boom. Hint: Stop. '
        'Retrying with the same arguments will not help.'
    )

    no_hint_err = ToolError(
        ToolErrorCode.DOMAIN_REFUSED,
        'Insufficient balance',
        hint='   ',
        retryable=False,
    )
    assert no_hint_err.to_model() == (
        'ERROR domain_refused. Insufficient balance. '
        'Retrying with the same arguments will not help.'
    )


def test_tool_result_invariants_and_to_model():
    """ToolResult enforces status/error consistency and returns OK content verbatim."""
    with pytest.raises(TypeError, match='ToolStatus'):
        ToolResult(status='ok')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='must not contain an error'):
        ToolResult(
            status=ToolStatus.OK,
            error=ToolError(ToolErrorCode.VALIDATION, 'm', 'h', retryable=True),
        )

    with pytest.raises(ValueError, match='must contain an error'):
        ToolResult(status=ToolStatus.ERROR, error=None)

    ok_res = ToolResult(status=ToolStatus.OK, content='{"raw": true}')
    assert ok_res.to_model() == '{"raw": true}'
    assert ok_res.retryable is False


def test_synthetic_error_result_helpers():
    """Synthetic error helpers produce non-retryable or retryable ToolResults with expected codes."""
    assert unknown_tool_result('x', '').error.error_code is ToolErrorCode.UNKNOWN_TOOL
    assert unknown_tool_result('x', 'a, b').retryable is True
    assert already_failed_result('x').retryable is False
