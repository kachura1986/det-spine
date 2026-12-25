"""Runtime invocation tests for ToolRegistry.invoke: timeouts, ToolContext, ToolOutput, ToolDomainError, args_keys, and truncation."""
import asyncio
import json
import logging
from types import MappingProxyType
from typing import Any

import pytest
from _testing import EchoArgs, echo_fn, failing_fn
from pydantic import BaseModel, ConfigDict

import det_spine.tools.registry as registry_mod
from det_spine._context import bind_run_id
from det_spine._utils import stable_hash
from det_spine.tools import (
    TemporaryFailureLogLevel,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolOutput,
    ToolRegistry,
    ToolResult,
    ToolStatus,
)

# ---------------------------------------------------------------------------
# ToolRegistry.invoke: per-tool timeouts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool_timeout, caller_timeout", [
    (0.05, None),
    (0.05, 10.0),
    (10.0, 0.05),
], ids=["per_tool_only", "per_tool_dominates", "caller_dominates"])
async def test_timeout_dominance(tool_timeout, caller_timeout):
    """The tool must not run longer than the tightest applicable timeout and must surface as a temporary failure."""

    async def hanging_fn(**kwargs):
        await asyncio.sleep(10)

    registry = ToolRegistry(
        [
            Tool(
                name="hang",
                description="",
                fn=hanging_fn,
                args_model=EchoArgs,
                timeout_seconds=tool_timeout,
            ),
        ],
        default_timeout_seconds=30.0,
        max_output_chars=15000,
    )

    res = await registry.invoke({"name": "hang", "arguments": {}}, timeout=caller_timeout)

    assert res.status is ToolStatus.ERROR
    assert res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
    assert res.retryable is True


async def test_quick_call_completes_within_per_tool_cap():
    """A tool that finishes before its per-tool cap returns a normal result."""

    async def quick_fn(**kwargs):
        await asyncio.sleep(0.01)
        return "ok"

    registry = ToolRegistry(
        [
            Tool(
                name="quick",
                description="",
                fn=quick_fn,
                args_model=EchoArgs,
                timeout_seconds=0.5,
            ),
        ],
        default_timeout_seconds=30.0,
        max_output_chars=15000,
    )

    res = await registry.invoke({"name": "quick", "arguments": {}})

    assert res.status is ToolStatus.OK
    assert res.content
    assert res.error is None


async def test_cancelled_error_propagates():
    """External cancellation (shutdown, parent timeout) must propagate, not be swallowed as a tool error."""

    async def cancelled_fn(**kwargs):
        raise asyncio.CancelledError()

    registry = ToolRegistry(
        [
            Tool(
                name="cancelled",
                description="",
                fn=cancelled_fn,
                args_model=EchoArgs,
                timeout_seconds=1.0,
            ),
        ],
        default_timeout_seconds=30.0,
        max_output_chars=15000,
    )

    with pytest.raises(asyncio.CancelledError):
        await registry.invoke({"name": "cancelled", "arguments": {}})


# ---------------------------------------------------------------------------
# ToolContext injection, ToolOutput unpacking, and ToolDomainError / ToolError returns
# ---------------------------------------------------------------------------

async def test_tool_registry_takes_context_validation_and_fail_fast() -> None:
    """takes_context=True stays hidden from JSON schema, fails fast on context=None, and injects ToolContext."""
    seen_ctx: list[ToolContext] = []

    async def _ctx_fn(ctx: ToolContext, value: str = 'ok') -> str:
        seen_ctx.append(ctx)
        return f'{ctx.run_id}:{ctx.metadata.get("tenant")}:{value}'

    ctx_tool = Tool(
        name='ctx_echo',
        description='Needs context',
        fn=_ctx_fn,
        args_model=EchoArgs,
        takes_context=True,
    )
    assert set(ctx_tool.parameters.get('properties', {})) == {'value'}

    registry = ToolRegistry([ctx_tool], default_timeout_seconds=5.0, max_output_chars=1000)

    # Fail-fast ValueError when context=None (must not be swallowed into EXECUTION_FAILED).
    with pytest.raises(ValueError, match='requires a ToolContext'):
        await registry.invoke({'name': 'ctx_echo', 'arguments': {'value': 'x'}}, context=None)

    tool_ctx = ToolContext(
        run_id='run-1',
        agent_name='ag',
        step=1,
        remaining_seconds=12.5,
        metadata=MappingProxyType({'tenant': 'acme'}),
    )
    res = await registry.invoke({'name': 'ctx_echo', 'arguments': {'value': 'hi'}}, context=tool_ctx)
    assert res.status is ToolStatus.OK
    assert res.content == 'run-1:acme:hi'
    assert seen_ctx == [tool_ctx]


async def test_tool_registry_unpacks_tool_output_with_truncation() -> None:
    """ToolRegistry.invoke unpacks ToolOutput.content (with truncation) and forwards activate_tools."""

    async def _discover_fn(value: str = 'ok') -> ToolOutput:
        return ToolOutput(content=f'{value}:' + ('x' * 300), activate_tools=('tool_a', 'tool_b'))

    tool = Tool(
        name='discover',
        description='Discover',
        fn=_discover_fn,
        args_model=EchoArgs,
        max_output_chars=100,
    )
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)

    res = await registry.invoke({'name': 'discover', 'arguments': {'value': 'q'}})
    assert res.status is ToolStatus.OK
    assert res.truncated is True
    assert len(res.content) <= 100
    assert res.activated_tools == ('tool_a', 'tool_b')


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
    """ToolOutput.__post_init__ rejects str, bytes-like, Mapping, and non-iterable activate_tools with TypeError."""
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
    """ToolOutput.__post_init__ rejects non-string items with TypeError and blank strings with ValueError."""
    with pytest.raises(expected_exc, match='ToolOutput.activate_tools items'):
        ToolOutput(content='ok', activate_tools=bad_items)


async def test_tool_output_normalizes_valid_iterables_and_registry_handles_string_mistake() -> None:
    """Valid iterables normalize to hashable tuple[str, ...]; returning str activate_tools fails as EXECUTION_FAILED."""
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

    async def _list_discover(value: str = 'ok') -> ToolOutput:
        return ToolOutput(content=value, activate_tools=['tool_a', 'tool_b'])  # type: ignore[arg-type]

    async def _str_mistake(value: str = 'ok') -> ToolOutput:
        return ToolOutput(content=value, activate_tools='my_tool')  # type: ignore[arg-type]

    registry = ToolRegistry(
        [
            Tool(name='list_discover', description='', fn=_list_discover, args_model=EchoArgs),
            Tool(name='str_mistake', description='', fn=_str_mistake, args_model=EchoArgs),
        ],
        default_timeout_seconds=5.0,
        max_output_chars=1000,
    )

    ok_res = await registry.invoke({'name': 'list_discover', 'arguments': {'value': 'hi'}})
    assert ok_res.status is ToolStatus.OK
    assert ok_res.activated_tools == ('tool_a', 'tool_b')

    err_res = await registry.invoke({'name': 'str_mistake', 'arguments': {'value': 'hi'}})
    assert err_res.status is ToolStatus.ERROR
    assert err_res.error is not None
    assert err_res.error.error_code is ToolErrorCode.EXECUTION_FAILED
    assert err_res.activated_tools == ()
    assert err_res.args_keys == ('value',)


@pytest.mark.parametrize(
    ('mode', 'expected_code', 'expected_retryable', 'expected_retry_after'),
    [
        ('raise_permanent', ToolErrorCode.DOMAIN_REFUSED, False, None),
        ('raise_retryable', ToolErrorCode.DOMAIN_REFUSED, True, 2.5),
        ('return_domain_exc', ToolErrorCode.DOMAIN_REFUSED, False, None),
        ('return_tool_error', ToolErrorCode.VALIDATION, True, None),
    ],
    ids=[
        'raise_domain_error_permanent',
        'raise_domain_error_retryable',
        'return_domain_error',
        'return_tool_error',
    ],
)
async def test_invoke_handles_domain_error_raise_and_return_without_error_logs(
        caplog: pytest.LogCaptureFixture,
        mode: str,
        expected_code: ToolErrorCode,
        expected_retryable: bool,
        expected_retry_after: float | None,
) -> None:
    """Raising or returning ToolDomainError or returning ToolError preserves args_keys, sets is_user_message=True, and emits no ERROR log."""

    async def _domain_fn(value: str = 'ok'):
        if mode == 'raise_permanent':
            raise ToolDomainError(f'Order {value} already cancelled', hint='Pick another order')
        if mode == 'raise_retryable':
            raise ToolDomainError(f'Order {value} locked', retryable=True, retry_after=2.5)
        if mode == 'return_domain_exc':
            return ToolDomainError(f'Order {value} archived')
        return ToolError(
            error_code=ToolErrorCode.VALIDATION,
            message=f'Business rule failed for {value}',
            hint='Adjust date range',
            retryable=True,
        )

    registry = _single_tool_registry(_domain_fn, name='order_tool')

    with caplog.at_level(logging.DEBUG, logger='det_spine.tools'):
        res = await registry.invoke({'name': 'order_tool', 'arguments': {'value': 'ORD-9'}})

    assert res.status is ToolStatus.ERROR
    assert res.error is not None
    assert res.error.error_code is expected_code
    assert res.error.is_user_message is True
    assert res.retryable is expected_retryable
    assert res.error.retry_after == expected_retry_after
    assert res.args_keys == ('value',)
    assert 'ORD-9' in res.to_model()
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.parametrize(
    ('error_code', 'retryable'),
    [
        (ToolErrorCode.EXECUTION_FAILED, False),
        (ToolErrorCode.TEMPORARY_FAILURE, True),
    ],
    ids=['execution_failed', 'temporary_failure'],
)
async def test_invoke_returned_execution_and_temporary_tool_errors_log_warning_and_trace_hashed(
        caplog: pytest.LogCaptureFixture,
        trace,
        error_code: ToolErrorCode,
        retryable: bool,
) -> None:
    """Returned ToolError with EXECUTION_FAILED/TEMPORARY_FAILURE logs WARNING and traces hashed error_hash/error_chars."""
    secret_msg = 'SECRET-UPSTREAM-ERROR-DETAIL'

    async def _err_return_fn(value: str = 'ok'):
        del value
        return ToolError(
            error_code=error_code,
            message=secret_msg,
            hint='Try another path',
            retryable=retryable,
        )

    registry = _single_tool_registry(_err_return_fn, name='order_tool')
    call = {'name': 'order_tool', 'arguments': {'value': 'ORD-9'}}

    with bind_run_id('run-tool-warn-1'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            res = await registry.invoke(call)

    assert res.status is ToolStatus.ERROR
    assert res.error is not None
    assert res.error.error_code is error_code
    assert res.error.is_user_message is True
    assert res.retryable is retryable
    assert res.args_keys == ('value',)

    assert [r for r in caplog.records if r.levelno == logging.DEBUG] == []
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 1
    assert warning_records[0].run_id == 'run-tool-warn-1'
    assert warning_records[0].tool == 'order_tool'
    assert warning_records[0].error_code == error_code.value
    assert warning_records[0].retryable is retryable

    trace.tool(1, call, res, 15)
    record = [r for r in trace.records() if r['t'] == 'tool'][0]
    assert record['message'] is None
    assert record['error_hash'] == stable_hash(secret_msg)
    assert record['error_chars'] == len(secret_msg)
    assert secret_msg not in json.dumps(record)


@pytest.mark.parametrize('bad_level', ['error', 'WARNING', '', None, 10])
def test_registry_rejects_invalid_temporary_failure_log_level(bad_level: Any) -> None:
    """ToolRegistry.__init__ validates temporary_failure_log_level fail-fast."""
    with pytest.raises(ValueError, match='temporary_failure_log_level'):
        ToolRegistry([], temporary_failure_log_level=bad_level)


@pytest.mark.parametrize(
    ('level_name', 'expected_levelno'),
    [
        ('info', logging.INFO),
        ('debug', logging.DEBUG),
    ],
    ids=['info', 'debug'],
)
async def test_invoke_forwards_temporary_failure_log_level_to_error_handlers(
        caplog: pytest.LogCaptureFixture,
        level_name: TemporaryFailureLogLevel,
        expected_levelno: int,
) -> None:
    """ToolRegistry forwards temporary_failure_log_level to controlled TEMPORARY_FAILURE paths without affecting uncaught exceptions."""

    async def _behavior_fn(value: str = 'ok'):
        if value == 'return_tool_error':
            return ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'upstream busy', retryable=True)
        if value == 'raise_domain_error':
            raise ToolDomainError(
                'upstream busy',
                error_code=ToolErrorCode.TEMPORARY_FAILURE,
                retryable=True,
            )
        raise TimeoutError('socket timeout')

    registry = ToolRegistry(
        [Tool(name='flaky', description='', fn=_behavior_fn, args_model=EchoArgs)],
        default_timeout_seconds=5.0,
        max_output_chars=1000,
        temporary_failure_log_level=level_name,
    )

    with bind_run_id('run-reg-lvl-1'):
        for mode in ('return_tool_error', 'raise_domain_error'):
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
                res = await registry.invoke({'name': 'flaky', 'arguments': {'value': mode}})
            assert res.error is not None and res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
            assert len(caplog.records) == 1
            assert caplog.records[0].levelno == expected_levelno
            assert caplog.records[0].exc_info is None

        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
            uncaught_res = await registry.invoke({'name': 'flaky', 'arguments': {'value': 'uncaught_timeout'}})
        assert uncaught_res.error is not None and uncaught_res.error.error_code is ToolErrorCode.TEMPORARY_FAILURE
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.ERROR
        assert caplog.records[0].exc_info is not None


async def test_invoke_rejects_returned_unknown_tool_error_as_execution_failed(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Returning ToolError(ToolErrorCode.UNKNOWN_TOOL, ...) is rejected as EXECUTION_FAILED with args_keys preserved."""

    async def _bad_return_fn(value: str = 'ok'):
        del value
        return ToolError(ToolErrorCode.UNKNOWN_TOOL, 'forged unknown', retryable=True)

    registry = _single_tool_registry(_bad_return_fn, name='forger')

    with caplog.at_level(logging.ERROR, logger='det_spine.tools.errors'):
        res = await registry.invoke({'name': 'forger', 'arguments': {'value': 'x'}})

    assert res.status is ToolStatus.ERROR
    assert res.error is not None
    assert res.error.error_code is ToolErrorCode.EXECUTION_FAILED
    assert res.retryable is False
    assert res.args_keys == ('value',)
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1


# ---------------------------------------------------------------------------
# ToolResult.args_keys — redaction policy (see ToolRegistry.invoke)
# ---------------------------------------------------------------------------

async def _slow_fn(**kwargs):
    await asyncio.Event().wait()
    return 'unreachable'  # pragma: no cover


def _single_tool_registry(tool_fn, *, name='echo', timeout_seconds=None):
    """Build a minimal registry with exactly one tool."""
    return ToolRegistry(
        [Tool(name=name, description='', fn=tool_fn, args_model=EchoArgs, timeout_seconds=timeout_seconds)],
        default_timeout_seconds=5.0,
        max_output_chars=1000,
    )


@pytest.mark.parametrize(
    "tool_fn,tool_name,timeout_seconds,call,invoke_timeout,expected_status,expected_error_code,expected_args_keys",
    [
        (
                echo_fn,
                'echo',
                None,
                {'name': 'echo', 'arguments': {'value': 'hi'}},
                5.0,
                ToolStatus.OK,
                None,
                ('value',),
        ),
        (
                echo_fn,
                'echo',
                None,
                # `unknown_field` is rejected by ``extra='forbid'``;
                # ``value`` is wrong type. Validation fails before invoke reaches the tool.
                {'name': 'echo', 'arguments': {'value': 123, 'unknown_field': 'x'}},
                5.0,
                ToolStatus.ERROR,
                ToolErrorCode.VALIDATION,
                (),
        ),
        (
                echo_fn,
                'echo',
                None,
                {'name': 'does_not_exist', 'arguments': {'value': 'hi', 'api_token': 'secret'}},
                5.0,
                ToolStatus.ERROR,
                ToolErrorCode.UNKNOWN_TOOL,
                (),
        ),
        (
                failing_fn,
                'echo',
                None,
                {'name': 'echo', 'arguments': {'value': 'hi'}},
                5.0,
                ToolStatus.ERROR,
                ToolErrorCode.EXECUTION_FAILED,
                ('value',),
        ),
        (
                _slow_fn,
                'slow',
                0.05,
                {'name': 'slow', 'arguments': {'value': 'hi'}},
                None,
                ToolStatus.ERROR,
                ToolErrorCode.TEMPORARY_FAILURE,
                ('value',),
        ),
    ],
    ids=['ok', 'validation', 'unknown_tool', 'execution_failed', 'temporary_failure'],
)
async def test_invoke_args_keys_across_outcomes(
        tool_fn,
        tool_name,
        timeout_seconds,
        call,
        invoke_timeout,
        expected_status,
        expected_error_code,
        expected_args_keys,
):
    """``args_keys`` is populated with validated schema field names after validation, and empty on validation/unknown-tool errors."""
    registry = _single_tool_registry(tool_fn, name=tool_name, timeout_seconds=timeout_seconds)
    result = await registry.invoke(call, timeout=invoke_timeout)

    assert result.status is expected_status
    if expected_error_code is None:
        assert result.error is None
    else:
        assert result.error.error_code is expected_error_code
    assert result.args_keys == expected_args_keys


async def test_invoke_args_keys_excludes_extra_fields_even_with_extra_allow():
    """Defense-in-depth: ``args_keys`` intersects with ``model_fields``, excluding undeclared extra keys."""

    class _AllowExtraArgs(BaseModel):
        model_config = ConfigDict(extra="allow")
        value: str = "ok"

    async def _accept_any_fn(**kwargs):
        return "ok"

    registry = ToolRegistry(
        [Tool(name="relaxed", description="", fn=_accept_any_fn, args_model=_AllowExtraArgs)],
        default_timeout_seconds=5.0,
        max_output_chars=1000,
    )

    result = await registry.invoke(
        {"name": "relaxed", "arguments": {"value": "hi", "leaked_extra": "secret"}},
        timeout=5.0,
    )

    assert result.status is ToolStatus.OK
    assert result.args_keys == ("value",)


async def test_trace_tool_does_not_leak_raw_field_names_via_hint(trace):
    """Regression: extra_forbidden puts the raw field name into the model-facing hint; it must not reach the trace."""
    registry = _single_tool_registry(echo_fn)
    call = {'name': 'echo', 'arguments': {'value': 'hi', 'api_token': 'secret-value'}}
    result = await registry.invoke(call)

    assert result.status is ToolStatus.ERROR
    assert result.error.error_code is ToolErrorCode.VALIDATION
    # Model must see the field name to be able to correct the call.
    assert 'api_token' in result.error.hint

    trace.tool(1, call, result, 100)
    record = [r for r in trace.records() if r['t'] == 'tool'][0]
    serialized = json.dumps(record)
    assert 'api_token' not in serialized
    assert 'secret-value' not in serialized


def test_tool_result_is_hashable():
    """A ``list`` would break ``hash(ToolResult(...))`` despite ``frozen=True``; ``tuple`` keeps it hashable."""
    assert isinstance(hash(ToolResult(status=ToolStatus.OK)), int)
    assert isinstance(hash(ToolResult(status=ToolStatus.OK, args_keys=('q', 'r'))), int)
    # Same args_keys ⇒ equal hash (tuple equality).
    assert hash(ToolResult(status=ToolStatus.OK, args_keys=('q',))) == hash(
        ToolResult(status=ToolStatus.OK, args_keys=('q',))
    )


# ---------------------------------------------------------------------------
# Truncation precedence matrix, hard safety ceiling, and malformed calls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_truncate", [1, 0, "false", []], ids=["int_1", "int_0", "str_false", "list"])
async def test_invoke_rejects_non_bool_truncate_before_parsing_call(bad_truncate: Any):
    """ToolRegistry.invoke fails fast with TypeError on non-bool truncate before parsing call or invoking tool.fn."""
    called = False

    async def _spy_fn(**kwargs):
        nonlocal called
        del kwargs
        called = True
        return "ok"

    registry = _single_tool_registry(_spy_fn, name="echo")

    for call in ("not-a-mapping", {"name": "echo", "arguments": {"value": "hi"}}):
        with pytest.raises(TypeError, match="truncate must be a bool or None"):
            await registry.invoke(call, truncate=bad_truncate)

    assert called is False


@pytest.mark.parametrize("tool_truncate,invoke_truncate,expected_truncated", [
    (True, None, True),
    (True, True, True),
    (True, False, False),
    (False, None, False),
    (False, True, True),
    (False, False, False),
])
async def test_invoke_truncate_precedence_matrix(
        tool_truncate: bool,
        invoke_truncate: bool | None,
        expected_truncated: bool,
):
    """Explicit invoke(truncate=...) overrides tool.truncate; None delegates to tool.truncate."""
    long_text = "x" * 2000
    cap = 100

    async def huge_fn(**kwargs):
        return long_text

    registry = ToolRegistry(
        [
            Tool(
                name="huge",
                description="",
                fn=huge_fn,
                args_model=EchoArgs,
                truncate=tool_truncate,
                max_output_chars=cap,
            ),
        ],
        default_timeout_seconds=5.0,
        max_output_chars=cap,
    )

    res = await registry.invoke({"name": "huge", "arguments": {}}, truncate=invoke_truncate)

    assert res.status is ToolStatus.OK
    assert res.truncated is expected_truncated
    if expected_truncated:
        assert len(res.content) <= cap
    else:
        assert res.content == long_text


@pytest.mark.parametrize("payload", [
    {"items": [{"id": i, "text": "x" * 100} for i in range(20)]},
    [{"id": i, "text": "x" * 100} for i in range(20)],
], ids=["dict_payload", "list_payload"])
async def test_invoke_non_string_output_uses_truncate_for_model(payload):
    """Non-string outputs serialize via truncate_for_model, honoring truncate=True and truncate=False."""
    cap = 150

    async def structured_fn(**kwargs):
        return payload

    registry = ToolRegistry(
        [
            Tool(
                name="structured",
                description="",
                fn=structured_fn,
                args_model=EchoArgs,
                max_output_chars=cap,
            ),
        ],
        default_timeout_seconds=5.0,
        max_output_chars=cap,
    )

    truncated_res = await registry.invoke({"name": "structured", "arguments": {}}, truncate=True)
    assert truncated_res.status is ToolStatus.OK
    assert truncated_res.truncated is True
    assert len(truncated_res.content) <= cap
    assert isinstance(json.loads(truncated_res.content), type(payload))

    full_res = await registry.invoke({"name": "structured", "arguments": {}}, truncate=False)
    assert full_res.status is ToolStatus.OK
    assert full_res.truncated is False
    assert json.loads(full_res.content) == payload


@pytest.mark.parametrize(
    "ceiling,text_len,max_output_chars,tool_truncate,invoke_truncate,expected_truncated",
    [
        (200, 500, 100, False, None, True),
        (200, 500, 100, True, False, True),
        (200, 500, 100, False, False, True),
        (200, 500, 10_000, True, None, True),
        (500, 300, 50, False, None, False),
    ],
    ids=[
        "tool_truncate_false",
        "invoke_truncate_false",
        "both_truncate_false",
        "oversized_budget_capped",
        "within_ceiling_above_small_budget",
    ],
)
async def test_invoke_hard_ceiling_for_str_outputs(
        monkeypatch,
        ceiling: int,
        text_len: int,
        max_output_chars: int,
        tool_truncate: bool,
        invoke_truncate: bool | None,
        expected_truncated: bool,
):
    """_HARD_MAX_OUTPUT_CHARS caps string outputs when truncate=False or max_output_chars exceeds the ceiling, while passing outputs within the ceiling when truncate=False."""
    monkeypatch.setattr(registry_mod, "_HARD_MAX_OUTPUT_CHARS", ceiling)
    text = "x" * text_len

    async def str_fn(**kwargs):
        return text

    registry = ToolRegistry(
        [
            Tool(
                name="str_tool",
                description="",
                fn=str_fn,
                args_model=EchoArgs,
                truncate=tool_truncate,
                max_output_chars=max_output_chars,
            ),
        ],
        default_timeout_seconds=5.0,
        max_output_chars=max_output_chars,
    )

    res = await registry.invoke({"name": "str_tool", "arguments": {}}, truncate=invoke_truncate)

    assert res.status is ToolStatus.OK
    assert res.truncated is expected_truncated
    if expected_truncated:
        assert len(res.content) <= ceiling
    else:
        assert res.content == text


@pytest.mark.parametrize("payload", [
    {"items": [{"id": i, "text": "x" * 50} for i in range(20)]},
    [{"id": i, "text": "x" * 50} for i in range(20)],
], ids=["dict_payload", "list_payload"])
async def test_invoke_enforces_hard_ceiling_for_structured_output_when_truncate_disabled(monkeypatch, payload):
    """Non-string outputs exceeding _HARD_MAX_OUTPUT_CHARS are truncated to valid JSON even when truncate=False."""
    ceiling = 200
    monkeypatch.setattr(registry_mod, "_HARD_MAX_OUTPUT_CHARS", ceiling)

    async def huge_structured_fn(**kwargs):
        return payload

    registry = ToolRegistry(
        [
            Tool(
                name="huge_structured",
                description="",
                fn=huge_structured_fn,
                args_model=EchoArgs,
                truncate=False,
                max_output_chars=100,
            ),
        ],
        default_timeout_seconds=5.0,
        max_output_chars=100,
    )

    res = await registry.invoke({"name": "huge_structured", "arguments": {}}, truncate=False)

    assert res.status is ToolStatus.OK
    assert res.truncated is True
    assert len(res.content) <= ceiling
    assert isinstance(json.loads(res.content), type(payload))


@pytest.mark.parametrize("malformed_call", [
    "not-a-mapping",
    123,
    {},
    {"name": None, "arguments": {}},
    {"name": "", "arguments": {}},
    {"name": "   ", "arguments": {}},
    {"name": 42, "arguments": {}},
    {"name": "echo"},
    {"name": "echo", "arguments": ["not-a-dict"]},
    {"name": "echo", "arguments": "not-a-dict"},
    {"name": "echo", "arguments": None},
])
async def test_invoke_rejects_malformed_call_envelope_with_validation_error(malformed_call):
    """Malformed call structures fail early with ToolErrorCode.VALIDATION and empty args_keys."""
    registry = _single_tool_registry(echo_fn)

    res = await registry.invoke(malformed_call)

    assert res.status is ToolStatus.ERROR
    assert res.error.error_code is ToolErrorCode.VALIDATION
    assert res.args_keys == ()
