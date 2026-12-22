import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from .._context import get_current_run_id
from .._utils import get_header_ci
from .tool import TemporaryFailureLogLevel, ToolDomainError, ToolError, ToolErrorCode, ToolResult, ToolStatus

logger = logging.getLogger(__name__)

_TEMPORARY_FAILURE_LOG_LEVELS: Final[dict[TemporaryFailureLogLevel, int]] = {
    'warning': logging.WARNING,
    'info': logging.INFO,
    'debug': logging.DEBUG,
}

_TEMPORARY_EXCEPTION_NAMES = frozenset({
    'TimeoutException',
    'ConnectTimeout',
    'ReadTimeout',
    'WriteTimeout',
    'PoolTimeout',
    'ConnectError',
    'NetworkError',
    'TransportError',
    'ClientConnectionError',
    'ClientConnectorError',
    'ServerDisconnectedError',
    'ServiceRequestError',
    'ServiceResponseError',
})

_TYPE_HINTS: dict[str, str] = {
    'int_parsing': 'provide a value of the correct numeric type.',
    'int_type': 'provide a value of the correct numeric type.',
    'float_parsing': 'provide a value of the correct numeric type.',
    'float_type': 'provide a value of the correct numeric type.',
    'string_type': 'provide a string.',
}

_LIMIT_HINTS: dict[str, tuple[str, str]] = {
    'string_too_short': ('min_length', 'provide a string at least {} characters long.'),
    'string_too_long': ('max_length', 'shorten the string to at most {} characters.'),
    'greater_than_equal': ('ge', 'the value must be greater than or equal to {}.'),
    'less_than_equal': ('le', 'the value must be less than or equal to {}.'),
    'greater_than': ('gt', 'the value must be greater than {}.'),
    'less_than': ('lt', 'the value must be less than {}.'),
}


def _resolve_temporary_failure_log_level(level: TemporaryFailureLogLevel) -> int:
    """Validate ``temporary_failure_log_level`` and map it to a stdlib ``logging`` level."""
    if not isinstance(level, str) or level not in _TEMPORARY_FAILURE_LOG_LEVELS:
        raise ValueError(f"temporary_failure_log_level must be 'warning', 'info', or 'debug', got {level!r}.")

    return _TEMPORARY_FAILURE_LOG_LEVELS[level]


def is_temporary_failure(exc: Exception) -> bool:
    """Return True if the exception represents a temporary failure."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    if any(cls.__name__ in _TEMPORARY_EXCEPTION_NAMES for cls in type(exc).__mro__):
        return True

    status = getattr(exc, 'status_code', None)
    if status is None:
        status = getattr(exc, 'status', None)
    if status is None:
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', None)

    return isinstance(status, int) and not isinstance(status, bool) and (status == 429 or status >= 500)


def retry_after_seconds(exc: Exception) -> float | None:
    """Return the retry delay in seconds from the exception, or None if unavailable."""
    value = getattr(exc, 'retry_after', None)

    if value is None:
        response = getattr(exc, 'response', None)
        headers = getattr(response, 'headers', None)
        if headers is None:
            headers = getattr(exc, 'headers', None)

        value = get_header_ci(headers, 'Retry-After')

    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(value):
        return None

    return max(0.0, value)


def log_exception(message: str, tool_name: str, exc: Exception, error_code: str) -> None:
    """
    Log an exception with structured tool execution context.

    CONTRACT: full ``exc_info`` is written to standard ``logging``, not to the JSONL trace.
    """
    logger.error(
        message,
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={
            'run_id': get_current_run_id(),
            'tool': tool_name,
            'error_code': error_code,
        },
    )


def _format_single_error(error: Mapping[str, Any]) -> str:
    """Format a single Pydantic error dict into an actionable hint for the LLM."""
    location = '.'.join(str(x) for x in error.get('loc', ()))
    field = f"Field '{location}'" if location else 'Arguments'
    error_type = error.get('type', '')

    if error_type == 'missing':
        return f"Provide the required field '{location}'."

    if error_type == 'extra_forbidden':
        return f"Field '{location}' is not supported by the schema; remove it."

    if error_type == 'value_error':
        message = str(error.get('msg', 'Invalid value.')).removeprefix('Value error, ').rstrip('.')
        return f"{field}: {message}."

    if error_type in _LIMIT_HINTS:
        ctx_key, template = _LIMIT_HINTS[error_type]
        ctx = error.get('ctx') or {}
        return f"{field}: {template.format(ctx.get(ctx_key))}"

    if error_type in _TYPE_HINTS:
        return f"{field}: {_TYPE_HINTS[error_type]}"

    return f"{field}: the value does not match the argument schema."


def validation_hint(errors: Sequence[Mapping[str, Any]]) -> str:
    """Convert Pydantic validation errors into a hint for the LLM."""
    hints = [_format_single_error(error) for error in errors]

    return '; '.join(hints) or 'Correct the arguments according to the tool schema.'


def validation_error_result(message: str, hint: str) -> ToolResult:
    """Create a validation error result."""
    return ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.VALIDATION,
            message=message,
            hint=hint,
            retryable=True,
        ),
    )


def unknown_tool_result(name: str, available: str) -> ToolResult:
    """Create an error result for an unknown tool."""
    return ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.UNKNOWN_TOOL,
            message=f"Tool '{name}' is not registered.",
            hint=(
                f'Choose a tool from the following list: {available}.'
                if available
                else 'There are no registered tools in the current request.'
            ),
            retryable=True,
        ),
    )


def execution_failed_result(tool_name: str) -> ToolResult:
    """Create a result for an internal tool execution failure."""
    return ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.EXECUTION_FAILED,
            message=f"Tool '{tool_name}' failed due to an internal error.",
            hint=(
                "The argument schema has already been validated. Do not guess at corrections "
                f"or retry the call to '{tool_name}'; choose another available approach."
            ),
            retryable=False,
        ),
    )


def temporary_failure_result(tool_name: str, retry_after: float | None) -> ToolResult:
    """Create a result for a temporary tool failure."""
    if retry_after is None:
        hint = (
            f"Tool '{tool_name}' is temporarily unavailable. "
            "Do not retry immediately; choose another approach or try again later."
        )
    else:
        hint = (
            f"Tool '{tool_name}' is temporarily unavailable. Do not retry before {retry_after:.1f} seconds have passed; "
            "if waiting is not possible, choose another approach."
        )

    return ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.TEMPORARY_FAILURE,
            message=f"Tool '{tool_name}' is temporarily unavailable.",
            hint=hint,
            retryable=True,
            retry_after=retry_after,
        ),
    )


def domain_refusal_result(
        tool_name: str,
        error: ToolDomainError | ToolError,
        *,
        temporary_failure_log_level: TemporaryFailureLogLevel = 'warning',
) -> ToolResult:
    """
    Log a controlled domain refusal or returned :class:`ToolError` and wrap it as a user-sourced :class:`ToolResult`.

    CONTRACT: forces ``is_user_message=True`` and never logs with ``exc_info`` (unlike uncaught exceptions in
    :func:`handle_execution_exception`, which log at ``ERROR`` with traceback). Standard logging levels by
    :class:`ToolErrorCode`:
    - ``EXECUTION_FAILED``: ``WARNING`` on every call.
    - ``TEMPORARY_FAILURE``: ``temporary_failure_log_level`` (``'warning'``, ``'info'``, or ``'debug'``;
      default ``'warning'``, configurable via :class:`~det_spine.config.ToolSettings` / :class:`ToolRegistry`)
      so flapping upstreams stay visible without ``ERROR`` tracebacks.
    - ``DOMAIN_REFUSED`` and ``VALIDATION``: ``DEBUG``.
    """
    temp_log_level = _resolve_temporary_failure_log_level(temporary_failure_log_level)
    tool_error = (
        error.to_tool_error()
        if isinstance(error, ToolDomainError)
        else (error if error.is_user_message else replace(error, is_user_message=True))
    )
    if tool_error.error_code is ToolErrorCode.TEMPORARY_FAILURE:
        logger.log(
            temp_log_level,
            'Tool returned error | tool=%s | error_code=%s | retryable=%s',
            tool_name,
            tool_error.error_code.value,
            tool_error.retryable,
            extra={
                'run_id': get_current_run_id(),
                'tool': tool_name,
                'error_code': tool_error.error_code.value,
                'retryable': tool_error.retryable,
            },
        )
    elif tool_error.error_code is ToolErrorCode.EXECUTION_FAILED:
        logger.warning(
            'Tool returned error | tool=%s | error_code=%s | retryable=%s',
            tool_name,
            tool_error.error_code.value,
            tool_error.retryable,
            extra={
                'run_id': get_current_run_id(),
                'tool': tool_name,
                'error_code': tool_error.error_code.value,
                'retryable': tool_error.retryable,
            },
        )
    else:
        logger.debug(
            'Tool domain refusal | tool=%s | error_code=%s | retryable=%s',
            tool_name,
            tool_error.error_code.value,
            tool_error.retryable,
            extra={
                'run_id': get_current_run_id(),
                'tool': tool_name,
                'error_code': tool_error.error_code.value,
                'retryable': tool_error.retryable,
            },
        )
    return ToolResult(
        status=ToolStatus.ERROR,
        error=tool_error,
    )


def handle_execution_exception(
        tool_name: str,
        exc: Exception,
        *,
        temporary_failure_log_level: TemporaryFailureLogLevel = 'warning',
) -> ToolResult:
    """Classify an execution exception, log it, and return the appropriate result."""
    _resolve_temporary_failure_log_level(temporary_failure_log_level)

    if isinstance(exc, ToolDomainError):
        return domain_refusal_result(
            tool_name,
            exc,
            temporary_failure_log_level=temporary_failure_log_level,
        )

    if is_temporary_failure(exc):
        log_exception("Temporary tool failure.", tool_name, exc, ToolErrorCode.TEMPORARY_FAILURE.value)

        return temporary_failure_result(tool_name, retry_after_seconds(exc))

    log_exception("Tool execution failed.", tool_name, exc, ToolErrorCode.EXECUTION_FAILED.value)

    return execution_failed_result(tool_name)


def already_failed_result(tool_name: str) -> ToolResult:
    """Tool call whose exact form previously failed irrecoverably."""
    return ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.EXECUTION_FAILED,
            message=f"Tool '{tool_name}' previously failed irrecoverably.",
            hint="Do not retry the same call; choose a different approach.",
            retryable=False,
        ),
    )
