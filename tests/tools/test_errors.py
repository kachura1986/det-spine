"""Unit tests for det_spine.tools.errors: failure classification, Retry-After, validation hints, and error logging."""
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import BAD_TEMP_LOG_LEVELS, _FakeAPIStatusError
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
    TemporaryFailureLogLevel,
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolStatus,
)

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
    assert is_temporary_failure(_FakeAPIStatusError(status_code=status)) is expected
    assert is_temporary_failure(_FakeAPIStatusError(status=status)) is expected
    assert is_temporary_failure(_FakeAPIStatusError(response=SimpleNamespace(status_code=status))) is expected


def test_is_temporary_failure_ignores_non_int_status():
    """Non-integer and bool status attributes are ignored rather than raising TypeError."""
    assert is_temporary_failure(_FakeAPIStatusError(status_code='503')) is False
    assert is_temporary_failure(_FakeAPIStatusError(status_code=True)) is False
    assert is_temporary_failure(_FakeAPIStatusError(status_code=False)) is False
    assert is_temporary_failure(_FakeAPIStatusError(status_code=503.0)) is False
    assert is_temporary_failure(_FakeAPIStatusError(response=SimpleNamespace(status_code=None))) is False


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
        _FakeAPIStatusError(status_code=429),
        _FakeAPIStatusError(status_code=503),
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


@pytest.mark.parametrize('bad_level', BAD_TEMP_LOG_LEVELS)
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
    httpx_429 = _FakeAPIStatusError(
        response=SimpleNamespace(status_code=429, headers={'Retry-After': '12'}),
    )
    aiohttp_429 = _FakeAPIStatusError(status=429, headers={'retry-after': '5.5'})
    http_503 = _FakeAPIStatusError(response=SimpleNamespace(status_code=503, headers={}))
    http_404 = _FakeAPIStatusError(response=SimpleNamespace(status_code=404, headers={'Retry-After': '10'}))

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


def test_synthetic_error_result_helpers():
    """Synthetic error helpers produce non-retryable or retryable ToolResults with expected codes."""
    assert unknown_tool_result('x', '').error.error_code is ToolErrorCode.UNKNOWN_TOOL
    assert unknown_tool_result('x', 'a, b').retryable is True
    assert already_failed_result('x').retryable is False
