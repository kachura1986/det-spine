"""Unit and canary tests for toolset handler phases, _extract_last_user_message, _make_tool_prepare, and _SpineDynamicToolset."""
import asyncio
import dataclasses
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from _testing import (
    EchoArgs,
    make_budget_limits,
    make_pydantic_runner,
    make_run_deps,
    make_task,
    make_text_model,
    make_tool,
)
from pydantic import BaseModel, ConfigDict
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.usage import RequestUsage, RunUsage

from det_spine import (
    AgentPolicy,
    Budget,
    PydanticAgentRunner,
    TerminationReason,
    Tool,
    ToolDomainError,
    ToolErrorCode,
    ToolFinishedEvent,
    ToolOutput,
    ToolRegistry,
    ToolSelectContext,
    Toolset,
    ToolStartedEvent,
    Trace,
    TraceWriter,
)
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.deps import PydanticRunDeps
from det_spine.runtime.toolset import (
    _extract_last_user_message,
    _make_tool_handler,
    _make_tool_prepare,
    build_registry_toolset,
)


def _build_dynamic_toolset_harness(
        *,
        name: str,
        resolver: Any,
        tools: Sequence[Tool] | None = None,
        resolve_timeout_seconds: float = 1.0,
        fallback_tools: Sequence[str] = ('fallback_tool',),
        on_resolve_error: Literal['fallback', 'fail'] = 'fallback',
        trace: Trace | None = None,
) -> tuple[AbstractToolset[PydanticRunDeps], RunContext[PydanticRunDeps], Trace]:
    """Build a real ``_SpineDynamicToolset`` over ``FunctionToolset`` and a matching ``RunContext``."""
    resolved_tools = (
        list(tools)
        if tools is not None
        else [make_tool('my_tool', description='Main'), make_tool('fallback_tool', description='Fallback')]
    )
    registry = ToolRegistry(resolved_tools, default_timeout_seconds=5.0, max_output_chars=1000)
    dyn_ts = Toolset.dynamic(
        name,
        resolved_tools,
        deferred=False,
        resolver=resolver,
        resolve_timeout_seconds=resolve_timeout_seconds,
        fallback_tools=fallback_tools,
        on_resolve_error=on_resolve_error,
    )
    wrapped_ts = build_registry_toolset([], registry, max_retries=2, toolsets=[dyn_ts])
    deps, resolved_trace = make_run_deps(trace=trace)
    ctx: RunContext[PydanticRunDeps] = RunContext(
        deps=deps,
        model=make_text_model('unused', model_name='toolset-harness', repeat_last=True),
        usage=RunUsage(),
        messages=[],
    )
    return wrapped_ts, ctx, resolved_trace


# ---------------------------------------------------------------------------
# _extract_last_user_message & ToolDefinition.strict / _make_tool_prepare canary
# ---------------------------------------------------------------------------


def test_extract_last_user_message_skips_memoryview_without_iteration() -> None:
    """_extract_last_user_message ignores bytes, bytearray, and memoryview without iterating over them."""

    def _msg_with_raw_content(raw_content: Any) -> list[ModelRequest]:
        part = UserPromptPart(content='')
        object.__setattr__(part, 'content', raw_content)
        return [ModelRequest(parts=[part])]

    # 1D memoryview, 2D memoryview (iterating raises NotImplementedError), and released memoryview (iterating raises ValueError)
    mv_1d = memoryview(b'raw-binary-payload')
    mv_2d = memoryview(b'abcd').cast('B', (2, 2))
    mv_released = memoryview(bytearray(b'released'))
    mv_released.release()

    assert _extract_last_user_message(_msg_with_raw_content(mv_1d)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(mv_2d)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(mv_released)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(b'raw-bytes')) == ''
    assert _extract_last_user_message(_msg_with_raw_content(bytearray(b'raw-bytearray'))) == ''

    # Controls: plain str and mixed multimodal sequence still extract text items only
    assert _extract_last_user_message([ModelRequest(parts=[UserPromptPart(content='plain text')])]) == 'plain text'
    mixed = [
        ImageUrl(url='https://example.test/a.png'),
        'first line',
        BinaryContent(data=b'png', media_type='image/png'),
        'second line',
    ]
    assert _extract_last_user_message(
        [ModelRequest(parts=[UserPromptPart(content=mixed)])]) == 'first line\nsecond line'


async def test_tool_definition_strict_canary_and_make_tool_prepare_contract() -> None:
    """Canary: verify ToolDefinition.strict exists and _make_tool_prepare forwards strict and normalizes empty schemas."""
    field_names = {f.name for f in dataclasses.fields(ToolDefinition)}
    assert 'strict' in field_names, (
        'pydantic_ai.tools.ToolDefinition is missing dataclass field "strict" relied on by '
        '_make_tool_prepare in det_spine/runtime/toolset.py.'
    )

    class _EmptyStrictArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

    raw_empty_schema = _EmptyStrictArgs.model_json_schema()
    assert 'required' not in raw_empty_schema

    base_def = ToolDefinition(name='get_schema', description='Inspect schema')
    dummy_ctx: Any = SimpleNamespace()

    prepared_strict = await _make_tool_prepare(raw_empty_schema, strict=True)(dummy_ctx, base_def)
    assert prepared_strict.strict is True
    assert prepared_strict.parameters_json_schema['additionalProperties'] is False
    assert prepared_strict.parameters_json_schema['required'] == []
    # Original input schema must not be mutated in place
    assert 'required' not in raw_empty_schema

    prepared_false = await _make_tool_prepare(raw_empty_schema, strict=False)(dummy_ctx, base_def)
    assert prepared_false.strict is False
    assert 'required' not in prepared_false.parameters_json_schema

    prepared_none = await _make_tool_prepare(raw_empty_schema, strict=None)(dummy_ctx, base_def)
    assert prepared_none.strict is None


# ---------------------------------------------------------------------------
# _make_tool_handler: Phase 1-3 invariants
# ---------------------------------------------------------------------------


async def test_invoke_under_gate_registers_active_call_without_lock_and_aborts_on_zero_remaining(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_invoke_under_gate tracks active_tool_calls right after ToolStartedEvent without tools.lock and aborts on remaining <= 0."""
    clock = {'elapsed': 0.0}
    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])

    invoked = False

    async def _fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked = True
        return value

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3, max_seconds=10.0)
    deps.budget.steps = 1

    emitted: list[Any] = []
    lock_held_by_sink = False

    class _BackpressureSink:
        async def on_event(self, event: Any) -> None:
            nonlocal lock_held_by_sink
            emitted.append(event)
            if isinstance(event, ToolStartedEvent):
                # Hold tools.lock across return to prove active_tool_calls registration does not re-acquire it,
                # and expire the wall-clock budget to verify remaining <= 0 aborts before registry.invoke(timeout=0.0).
                await deps.tools.lock.acquire()
                lock_held_by_sink = True
                clock['elapsed'] = 15.0

    deps.event_sink = _BackpressureSink()

    with trace:
        try:
            with pytest.raises(_TerminationAbort) as exc_info:
                await asyncio.wait_for(
                    handler(SimpleNamespace(deps=deps, tool_call_id='c_bp'), value='x'),
                    timeout=1.0,
                )
        finally:
            if lock_held_by_sink:
                deps.tools.lock.release()

        assert exc_info.value.reason is TerminationReason.BUDGET_TIME
        assert invoked is False
        assert len(deps.tools.active_tool_calls) == 1

        await PydanticAgentRunner._close_active_tool_calls(
            deps,
            error_code=ToolErrorCode.TEMPORARY_FAILURE.value,
            retryable=True,
        )

    assert deps.tools.active_tool_calls == {}
    assert len(emitted) == 2
    assert isinstance(emitted[0], ToolStartedEvent)
    assert isinstance(emitted[1], ToolFinishedEvent)
    assert emitted[0].tool_call_id == emitted[1].tool_call_id == 'c_bp'
    assert emitted[1].status == 'error'
    assert emitted[1].error_code == ToolErrorCode.TEMPORARY_FAILURE.value
    assert emitted[1].retryable is True


@pytest.mark.parametrize(
    'existing_reason',
    [TerminationReason.BUDGET_COST, TerminationReason.REPEATED_ACTION],
    ids=['budget_cost', 'repeated_action'],
)
async def test_phase2_and_phase3_prioritize_budget_time_over_lower_termination_reason(
        monkeypatch: pytest.MonkeyPatch,
        existing_reason: TerminationReason,
) -> None:
    """Phases 2 and 3 merge termination_reason by priority so BUDGET_TIME supersedes lower-priority reasons."""
    first_entered = asyncio.Event()
    first_release = asyncio.Event()
    second_invoked = False
    clock = {'elapsed': 0.0}

    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])

    async def _first_fn(value: str = 'ok') -> str:
        first_entered.set()
        await first_release.wait()
        return f'first:{value}'

    async def _second_fn(value: str = 'ok') -> str:
        nonlocal second_invoked
        second_invoked = True
        return f'second:{value}'

    first_tool = Tool(name='first', description='First', fn=_first_fn, args_model=EchoArgs, concurrency_safe=True)
    second_tool = Tool(name='second', description='Second', fn=_second_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([first_tool, second_tool], default_timeout_seconds=5.0, max_output_chars=1000)
    h1 = _make_tool_handler(first_tool, registry)
    h2 = _make_tool_handler(second_tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=1, repeat_limit=3, max_seconds=10.0)

    with trace:
        t1 = asyncio.create_task(h1(SimpleNamespace(deps=deps, tool_call_id='c1'), value='a'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        # t2 passes Phase 1 while clock is 0.0 and queues on tools.gate (max_concurrent=1).
        t2 = asyncio.create_task(h2(SimpleNamespace(deps=deps, tool_call_id='c2'), value='b'))
        await asyncio.sleep(0.02)
        assert not t2.done()

        # Simulate a sibling tool setting a lower-priority reason while wall-clock time also expires.
        deps.progress.termination_reason = existing_reason
        clock['elapsed'] = 20.0
        first_release.set()

        with pytest.raises(_TerminationAbort) as exc1:
            await t1
        with pytest.raises(_TerminationAbort) as exc2:
            await t2

    assert exc1.value.reason is TerminationReason.BUDGET_TIME
    assert exc2.value.reason is TerminationReason.BUDGET_TIME
    assert deps.progress.termination_reason is TerminationReason.BUDGET_TIME
    assert second_invoked is False


async def test_phase3_records_trace_and_state_even_when_termination_reason_already_set(
        tmp_path: Path,
) -> None:
    """In-flight parallel tools still record Trace.tool and update run state when a sibling sets termination_reason."""
    both_entered = asyncio.Event()
    release_both = asyncio.Event()
    entered_count = 0

    async def _ok_fn(value: str = 'ok') -> ToolOutput:
        nonlocal entered_count
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await release_both.wait()
        return ToolOutput(content=f'OK:{value}', activate_tools=('extra_tool',))

    async def _fail_fn(value: str = 'ok') -> str:
        nonlocal entered_count
        del value
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await release_both.wait()
        raise RuntimeError('permanent boom')

    ok_tool = Tool(name='ok_tool', description='OK', fn=_ok_fn, args_model=EchoArgs, concurrency_safe=True)
    fail_tool = Tool(name='fail_tool', description='Fail', fn=_fail_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([ok_tool, fail_tool], default_timeout_seconds=5.0, max_output_chars=1000)
    h_ok = _make_tool_handler(ok_tool, registry)
    h_fail = _make_tool_handler(fail_tool, registry)

    with TraceWriter(tmp_path / 'runs_phase3') as writer:
        trace = Trace(writer)
        deps, _ = make_run_deps(
            max_concurrent_tools=4,
            repeat_limit=3,
            trace=trace,
            activatable_tools=frozenset({'extra_tool'}),
        )
        deps.budget.steps = 1
        deps.tools.tool_call_order = {'c_ok': (1, 0), 'c_fail': (1, 1)}

        with trace:
            t_ok = asyncio.create_task(h_ok(SimpleNamespace(deps=deps, tool_call_id='c_ok'), value='one'))
            t_fail = asyncio.create_task(h_fail(SimpleNamespace(deps=deps, tool_call_id='c_fail'), value='two'))
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)

            deps.progress.termination_reason = TerminationReason.BUDGET_COST
            release_both.set()

            with pytest.raises(_TerminationAbort) as exc_ok:
                await t_ok
            with pytest.raises(_TerminationAbort) as exc_fail:
                await t_fail

        assert writer.flush()
        records = trace.records()

    assert exc_ok.value.reason is TerminationReason.BUDGET_COST
    assert exc_fail.value.reason is TerminationReason.BUDGET_COST
    assert deps.tools.has_tool_results is True
    assert deps.tools.last_tool_ok == 'OK:one'
    assert deps.tools.last_tool_ok_order == (1, 0)
    assert 'extra_tool' in deps.tools.activated_tools
    assert registry.fingerprint({'name': 'fail_tool', 'arguments': {'value': 'two'}}) in deps.tools.failed_actions

    tool_records = [r for r in records if r['t'] == 'tool']
    assert {(r['tool'], r['status']) for r in tool_records} == {
        ('ok_tool', 'ok'),
        ('fail_tool', 'error'),
    }


async def test_last_tool_ok_follows_batch_declaration_order_not_completion_order() -> None:
    """When an earlier-declared tool finishes after a later-declared tool, last_tool_ok keeps the later-declared result."""
    second_finished = asyncio.Event()

    async def _ordered_fn(value: str = 'ok') -> str:
        if value == 'first':
            await asyncio.wait_for(second_finished.wait(), timeout=2.0)
            return 'RES:first'
        return 'RES:second'

    tool = Tool(name='echo', description='Echo', fn=_ordered_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    deps.budget.steps = 1
    deps.tools.tool_call_order = {'c0': (1, 0), 'c1': (1, 1)}

    with trace:
        t0 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c0'), value='first'))
        t1 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c1'), value='second'))

        res1 = await asyncio.wait_for(t1, timeout=2.0)
        second_finished.set()
        res0 = await asyncio.wait_for(t0, timeout=2.0)

    assert res0 == 'RES:first'
    assert res1 == 'RES:second'
    assert deps.tools.last_tool_ok == 'RES:second'
    assert deps.tools.last_tool_ok_order == (1, 1)


# ---------------------------------------------------------------------------
# _SpineDynamicToolset: coarse-clock timeouts, resolver validation & sets
# ---------------------------------------------------------------------------


async def test_tool_handler_and_dynamic_resolver_use_budget_cm_expired_on_coarse_clock(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiring remaining-budget asyncio.timeout aborts with BUDGET_TIME and skips queued tools even if remaining_seconds() > 0."""
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.03)
    monkeypatch.setattr(Budget, 'exceeded_without_steps', lambda self: None)

    first_entered = asyncio.Event()
    second_invoked = False

    async def _slow_first(value: str = 'ok') -> str:
        first_entered.set()
        await asyncio.sleep(1.0)
        return value

    async def _fast_second(value: str = 'ok') -> str:
        nonlocal second_invoked
        second_invoked = True
        return value

    t1 = Tool(name='first', description='Slow', fn=_slow_first, args_model=EchoArgs, concurrency_safe=False)
    t2 = Tool(name='second', description='Fast', fn=_fast_second, args_model=EchoArgs, concurrency_safe=False)
    registry = ToolRegistry([t1, t2], default_timeout_seconds=5.0, max_output_chars=1000)
    h1 = _make_tool_handler(t1, registry)
    h2 = _make_tool_handler(t2, registry)
    deps, trace = make_run_deps(max_concurrent_tools=1, repeat_limit=3)
    deps.budget.steps = 1

    with trace:
        task1 = asyncio.create_task(h1(SimpleNamespace(deps=deps, tool_call_id='c1'), value='a'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        task2 = asyncio.create_task(h2(SimpleNamespace(deps=deps, tool_call_id='c2'), value='b'))
        await asyncio.sleep(0)

        with pytest.raises(_TerminationAbort) as exc1:
            await task1
        with pytest.raises(_TerminationAbort) as exc2:
            await task2

    assert exc1.value.reason is TerminationReason.BUDGET_TIME
    assert exc2.value.reason is TerminationReason.BUDGET_TIME
    assert deps.progress.termination_reason is TerminationReason.BUDGET_TIME
    assert second_invoked is False

    # Dynamic toolset resolver: expiring remaining-budget timeout aborts with BUDGET_TIME instead of fallback,
    # whereas expiring resolve_timeout_seconds while budget remains falls back to fallback_tools.
    async def _slow_resolver(_ctx: ToolSelectContext) -> list[str]:
        await asyncio.sleep(1.0)
        return ['first']

    wrapped_budget_ts, ctx_res, trace_res = _build_dynamic_toolset_harness(
        name='dyn_budget',
        resolver=_slow_resolver,
        tools=[t1],
        resolve_timeout_seconds=5.0,
        fallback_tools=('first',),
        on_resolve_error='fallback',
    )
    with trace_res:
        with pytest.raises(_TerminationAbort) as exc_res:
            await wrapped_budget_ts.get_tools(ctx_res)

    assert exc_res.value.reason is TerminationReason.BUDGET_TIME

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 10.0)
    wrapped_fallback_ts, ctx_fb, trace_fb = _build_dynamic_toolset_harness(
        name='dyn_fallback',
        resolver=_slow_resolver,
        tools=[t1],
        resolve_timeout_seconds=0.03,
        fallback_tools=('first',),
        on_resolve_error='fallback',
    )
    with trace_fb:
        resolved_tools = await wrapped_fallback_ts.get_tools(ctx_fb)

    assert list(resolved_tools) == ['first']
    assert isinstance(resolved_tools['first'], ToolsetTool)
    assert resolved_tools['first'].tool_def.name == 'first'


@pytest.mark.parametrize('on_resolve_error', ['fallback', 'fail'])
@pytest.mark.parametrize(
    'bad_return',
    [
        None,
        123,
        {'my_tool': True},
        'my_tool',
        b'my_tool',
        bytearray(b'my_tool'),
        memoryview(b'my_tool'),
        ['my_tool', 123],
    ],
    ids=[
        'none',
        'int',
        'dict',
        'bare_str',
        'bytes',
        'bytearray',
        'memoryview',
        'non_str_item',
    ],
)
async def test_dynamic_toolset_resolver_invalid_return_honors_on_resolve_error(
        trace_writer: TraceWriter,
        on_resolve_error: Literal['fallback', 'fail'],
        bad_return: Any,
) -> None:
    """Invalid resolver returns (None, int, dict, bare str, bytes-like, or non-str item) route through on_resolve_error and trace toolset_resolve_error."""

    async def _bad_resolver(_ctx: ToolSelectContext) -> Any:
        return bad_return

    with Trace(trace_writer) as trace:
        wrapped_ts, ctx, _ = _build_dynamic_toolset_harness(
            name='dyn_invalid',
            resolver=_bad_resolver,
            on_resolve_error=on_resolve_error,
            trace=trace,
        )
        if on_resolve_error == 'fallback':
            resolved = await wrapped_ts.get_tools(ctx)
            assert list(resolved) == ['fallback_tool']
            assert isinstance(resolved['fallback_tool'], ToolsetTool)
            assert resolved['fallback_tool'].tool_def.name == 'fallback_tool'
        else:
            with pytest.raises(_TerminationAbort) as exc_info:
                await wrapped_ts.get_tools(ctx)
            assert exc_info.value.reason is TerminationReason.LLM_ERROR

    records = trace.records()
    assert any(
        r.get('t') == 'error' and r.get('kind') == 'toolset_resolve_error' and r.get('message') == 'dyn_invalid'
        for r in records
    )


@pytest.mark.parametrize('on_resolve_error', ['fallback', 'fail'])
async def test_dynamic_toolset_resolver_slow_custom_iterable_exceeding_timeout_honors_on_resolve_error(
        trace_writer: TraceWriter,
        on_resolve_error: Literal['fallback', 'fail'],
) -> None:
    """A slow custom Iterable exceeding resolve_timeout_seconds inside _validate_resolved_tool_names() honors on_resolve_error and traces toolset_resolve_error."""

    class _SlowIterable:
        def __init__(self, delay_seconds: float) -> None:
            self._delay_seconds = delay_seconds
            self.iterated = False

        def __iter__(self):
            self.iterated = True
            time.sleep(self._delay_seconds)
            yield 'my_tool'

    slow_iterable = _SlowIterable(delay_seconds=0.06)

    async def _slow_iter_resolver(_ctx: ToolSelectContext) -> Any:
        return slow_iterable

    with Trace(trace_writer) as trace:
        wrapped_ts, ctx, _ = _build_dynamic_toolset_harness(
            name='dyn_slow_iter',
            resolver=_slow_iter_resolver,
            resolve_timeout_seconds=0.02,
            on_resolve_error=on_resolve_error,
            trace=trace,
        )
        if on_resolve_error == 'fallback':
            resolved = await wrapped_ts.get_tools(ctx)
            assert list(resolved) == ['fallback_tool']
            assert isinstance(resolved['fallback_tool'], ToolsetTool)
            assert resolved['fallback_tool'].tool_def.name == 'fallback_tool'
        else:
            with pytest.raises(_TerminationAbort) as exc_info:
                await wrapped_ts.get_tools(ctx)
            assert exc_info.value.reason is TerminationReason.LLM_ERROR

    assert slow_iterable.iterated is True
    records = trace.records()
    assert any(
        r.get('t') == 'error' and r.get('kind') == 'toolset_resolve_error' and r.get('message') == 'dyn_slow_iter'
        for r in records
    )


@pytest.mark.parametrize('on_resolve_error', ['fallback', 'fail'])
async def test_dynamic_toolset_resolver_accepts_set_of_strings(
        trace_writer: TraceWriter,
        on_resolve_error: Literal['fallback', 'fail'],
) -> None:
    """Valid set[str] returns from Toolset.resolver resolve matching tools without errors under both error policies."""

    async def _set_resolver(_ctx: ToolSelectContext) -> Any:
        return {'my_tool', 'unknown_ignored'}

    with Trace(trace_writer) as trace:
        wrapped_ts, ctx, _ = _build_dynamic_toolset_harness(
            name='dyn_set',
            resolver=_set_resolver,
            on_resolve_error=on_resolve_error,
            trace=trace,
        )
        resolved = await wrapped_ts.get_tools(ctx)

    assert list(resolved) == ['my_tool']
    assert isinstance(resolved['my_tool'], ToolsetTool)
    assert resolved['my_tool'].tool_def.name == 'my_tool'
    assert not any(r.get('kind') == 'toolset_resolve_error' for r in trace.records())


# ---------------------------------------------------------------------------
# Canary: FunctionToolset.max_retries vs per-run budget_limits.max_steps
# ---------------------------------------------------------------------------


async def test_function_toolset_max_retries_does_not_cap_per_run_budget_override_canary() -> None:
    """Canary: runner built with max_steps=1, repeat_limit=1 (tool_retries=8) allows 10 distinct ModelRetry calls under budget_limits.max_steps=12."""
    retry_calls: list[str] = []

    async def _flaky_distinct(value: str = 'ok') -> str:
        retry_calls.append(value)
        raise ToolDomainError(f'transient retry for {value}', retryable=True)

    flaky_tool = Tool(
        name='flaky_distinct',
        description='Always triggers ModelRetry',
        fn=_flaky_distinct,
        args_model=EchoArgs,
    )

    # Base runner: _compute_retry_limits(1, 1) -> FunctionToolset(max_retries=8)
    step = 0

    def _retry_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if step <= 10:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='flaky_distinct',
                        args={'value': f'arg_{step}'},
                        tool_call_id=f'c{step}',
                    )
                ],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        return ModelResponse(
            parts=[TextPart(content='recovered-after-10-retries')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    runner = make_pydantic_runner(
        model=FunctionModel(_retry_handler, model_name='canary-tool-retries'),
        tools=[flaky_tool],
        policy=AgentPolicy(empty_limit=2, repeat_limit=1),
        max_steps=1,
    )
    override_limits = make_budget_limits(max_steps=12, max_seconds=30.0, max_tokens=20_000, max_cost=0.5)
    task = make_task(budget_limits=override_limits)

    with Trace(None) as trace:
        result = await runner.run(task, trace=trace)

    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.answer == 'recovered-after-10-retries'
    assert result.steps == 11
    assert retry_calls == [f'arg_{i}' for i in range(1, 11)]

    # Control: repeating the exact same argument still trips REPEATED_ACTION via _preflight_tool_call
    retry_calls.clear()
    dup_step = 0

    def _dup_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal dup_step
        del messages, info
        dup_step += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='flaky_distinct',
                    args={'value': 'same_arg'},
                    tool_call_id=f'd{dup_step}',
                )
            ],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    dup_runner = make_pydantic_runner(
        model=FunctionModel(_dup_handler, model_name='canary-dup-repeat'),
        tools=[flaky_tool],
        policy=AgentPolicy(empty_limit=2, repeat_limit=1),
        max_steps=1,
    )
    with Trace(None) as trace_dup:
        dup_result = await dup_runner.run(make_task(budget_limits=override_limits), trace=trace_dup)

    assert dup_result.reason is TerminationReason.REPEATED_ACTION
    assert dup_result.steps == 2
    assert retry_calls == ['same_arg']
