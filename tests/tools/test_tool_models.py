"""Unit tests for ToolError, ToolDomainError, ToolOutput, and ToolResult invariants in det_spine.tools.tool."""
from typing import Any

import pytest
from _testing import BAD_BLANK_STRS, BAD_NON_NEGATIVE_FLOATS

from det_spine.tools import (
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolOutput,
    ToolResult,
    ToolStatus,
)
from det_spine.tools.tool import _MAX_ERROR_MESSAGE_CHARS


def _build_error(cls_name: str, **overrides: Any) -> ToolError | ToolDomainError:
    if cls_name == 'ToolError':
        kwargs: dict[str, Any] = {
            'error_code': ToolErrorCode.VALIDATION,
            'message': 'msg',
            'hint': '',
            'retryable': False,
            'retry_after': None,
            **overrides,
        }
        return ToolError(**kwargs)

    kwargs = {
        'message': 'msg',
        'hint': '',
        'retryable': False,
        'error_code': ToolErrorCode.DOMAIN_REFUSED,
        'retry_after': None,
        **overrides,
    }
    return ToolDomainError(**kwargs)


# ---------------------------------------------------------------------------
# ToolError & ToolDomainError shared field validation and behavior
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('cls_name', ['ToolError', 'ToolDomainError'])
@pytest.mark.parametrize(
    ('field', 'bad_value', 'expected_exc'),
    [
        ('error_code', 'validation', TypeError),
        *(('message', bad_msg, ValueError) for bad_msg in (*BAD_BLANK_STRS, 123, None)),
        ('hint', 123, TypeError),
        ('retryable', 1, TypeError),
        ('retryable', 'no', TypeError),
        *(('retry_after', bad_ra, ValueError) for bad_ra in BAD_NON_NEGATIVE_FLOATS),
    ],
)
def test_tool_error_and_domain_error_reject_invalid_fields(
        cls_name: str,
        field: str,
        bad_value: Any,
        expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc, match=field):
        _build_error(cls_name, **{field: bad_value})


@pytest.mark.parametrize('cls_name', ['ToolError', 'ToolDomainError'])
def test_tool_error_and_domain_error_normalize_zero_retry_after_to_float(cls_name: str) -> None:
    err = _build_error(cls_name, error_code=ToolErrorCode.TEMPORARY_FAILURE, retryable=True, retry_after=0)
    assert err.retry_after == 0.0
    assert isinstance(err.retry_after, float)


def test_tool_domain_error_defaults_conversion_and_forbids_unknown_tool() -> None:
    default_err = ToolDomainError('Access denied')
    assert default_err.error_code is ToolErrorCode.DOMAIN_REFUSED
    assert default_err.hint == ''
    assert default_err.retryable is False
    assert default_err.retry_after is None

    converted = default_err.to_tool_error()
    assert converted.error_code is ToolErrorCode.DOMAIN_REFUSED
    assert converted.is_user_message is True
    assert converted.message == 'Access denied'

    with pytest.raises(ValueError, match='UNKNOWN_TOOL'):
        ToolDomainError('denied', error_code=ToolErrorCode.UNKNOWN_TOOL)


def test_tool_error_allows_unknown_tool_sets_user_message_and_truncates_message() -> None:
    unknown_err = ToolError(ToolErrorCode.UNKNOWN_TOOL, 'not registered', retryable=True)
    assert unknown_err.error_code is ToolErrorCode.UNKNOWN_TOOL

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


def test_tool_error_hint_truncation_boundary() -> None:
    """Hints up to 200 chars stay intact; 201+ chars are truncated to 197 + '...'."""
    exact_200 = 'a' * 200
    err_exact = ToolError(ToolErrorCode.VALIDATION, 'msg', exact_200, retryable=True)
    assert err_exact.hint == exact_200

    over_200 = 'b' * 201
    err_over = ToolError(ToolErrorCode.VALIDATION, 'msg', over_200, retryable=True)
    assert len(err_over.hint) == 200
    assert err_over.hint == 'b' * 197 + '...'


def test_tool_error_to_model_formatting() -> None:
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


# ---------------------------------------------------------------------------
# ToolOutput: activate_tools validation & normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'bad_container',
    [
        'my_tool',
        '',
        b'my_tool',
        bytearray(b'my_tool'),
        memoryview(b'my_tool'),
        {'my_tool': True},
        None,
        123,
        object(),
    ],
    ids=[
        'str',
        'empty_str',
        'bytes',
        'bytearray',
        'memoryview',
        'dict',
        'none',
        'int',
        'object',
    ],
)
def test_tool_output_rejects_string_bytes_mapping_and_non_iterable_activate_tools(
        bad_container: Any,
) -> None:
    with pytest.raises(TypeError, match='ToolOutput.activate_tools'):
        ToolOutput(content='ok', activate_tools=bad_container)


@pytest.mark.parametrize(
    ('bad_items', 'expected_exc'),
    [
        ((123,), TypeError),
        (['tool_a', None], TypeError),
        ([True], TypeError),
        (('',), ValueError),
        (['   '], ValueError),
        (['tool_a', '\n\t '], ValueError),
    ],
    ids=[
        'int_item',
        'none_item',
        'bool_item',
        'empty_str_item',
        'spaces_str_item',
        'whitespace_str_item',
    ],
)
def test_tool_output_rejects_invalid_activate_tools_items(
        bad_items: Any,
        expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc, match='ToolOutput.activate_tools items'):
        ToolOutput(content='ok', activate_tools=bad_items)


def test_tool_output_normalizes_valid_iterables_to_hashable_tuple() -> None:
    from_list = ToolOutput(content='ok', activate_tools=['tool_a', 'tool_b'])  # type: ignore[arg-type]
    assert from_list.activate_tools == ('tool_a', 'tool_b')
    assert type(from_list.activate_tools) is tuple
    assert isinstance(hash(from_list), int)

    from_gen = ToolOutput(
        content='ok',
        activate_tools=(name for name in ('tool_x', 'tool_y')),  # type: ignore[arg-type]
    )
    assert from_gen.activate_tools == ('tool_x', 'tool_y')
    assert type(from_gen.activate_tools) is tuple

    from_frozenset = ToolOutput(
        content='ok',
        activate_tools=frozenset({'only_tool'}),  # type: ignore[arg-type]
    )
    assert from_frozenset.activate_tools == ('only_tool',)


# ---------------------------------------------------------------------------
# ToolResult invariants & hashability
# ---------------------------------------------------------------------------

def test_tool_result_invariants_and_to_model() -> None:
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


def test_tool_result_is_hashable() -> None:
    """A ``list`` would break ``hash(ToolResult(...))`` despite ``frozen=True``; ``tuple`` keeps it hashable."""
    assert isinstance(hash(ToolResult(status=ToolStatus.OK)), int)
    assert isinstance(hash(ToolResult(status=ToolStatus.OK, args_keys=('q', 'r'))), int)
    # Same args_keys -> equal hash (tuple equality).
    assert hash(ToolResult(status=ToolStatus.OK, args_keys=('q',))) == hash(
        ToolResult(status=ToolStatus.OK, args_keys=('q',))
    )
