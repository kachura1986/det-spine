"""Contract tests for dynamic Toolset resolution: multimodal Push, foreign filtering, error policies, and composition."""
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from _testing import assert_no_resource_warnings, make_agent_config, make_tool, read_jsonl, user_msg
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    ModelSettings,
    TerminationReason,
    ToolSelectContext,
    Toolset,
    TraceWriter,
    build_agent_services,
)
from det_spine.tools.search import (
    InMemoryBM25SearchBackend,
    ToolSearchEntry,
    create_tool_search_toolset,
)


def _sample_entries() -> list[ToolSearchEntry]:
    return [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Fetch customer details.', concurrency_safe=True),
            tags=('crm', 'customer'),
            aliases=('client', 'customer'),
        ),
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='List customer invoices.', concurrency_safe=True),
            tags=('billing', 'invoices'),
            aliases=('bill', 'statement', 'invoice'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'logistics_get_shipment',
                description='Fetch warehouse shipment status.',
                concurrency_safe=True,
            ),
            tags=('logistics', 'shipping'),
            aliases=('consignment', 'delivery', 'shipment'),
        ),
        ToolSearchEntry(
            tool=make_tool('inventory_check_stock', description='Check warehouse stock.', concurrency_safe=True),
            tags=('inventory', 'warehouse'),
            aliases=('warehouse', 'availability', 'stock'),
        ),
    ]


# ---------------------------------------------------------------------------
# Multimodal inputs: image-only skips Push; mixed text + image extracts text
# ---------------------------------------------------------------------------

async def test_multimodal_inputs_skip_push_without_text_and_extract_text_when_mixed() -> None:
    """Image-only inputs skip Push backend calls; mixed text + image inputs run Push on text parts only."""
    queries_seen: list[str] = []
    entries = _sample_entries()
    inner = InMemoryBM25SearchBackend(entries)

    class _SpyBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            queries_seen.append(query)
            return await inner.search(query, limit=limit)

    ts = create_tool_search_toolset(
        'entities',
        entries,
        backend=_SpyBackend(),
        preselect_top_k=2,
        resolve_timeout_seconds=1.0,
    )
    seen_tools: list[list[str]] = []

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            seen_tools.append([t.name for t in info.function_tools])
            return ModelResponse(
                parts=[TextPart(content='ok')],
                usage=RequestUsage(input_tokens=15, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        tools=['native_clock'],
        toolsets=['entities'],
    )
    services = build_agent_services(
        {'mm_agent': cfg},
        model_factory=_model_factory,
        trace_writer=None,
        tools=[make_tool('native_clock', concurrency_safe=True)],
        toolsets=[ts],
        max_concurrent_runs=1,
    )

    # (A) ImageUrl + BinaryContent without text -> Push skipped, only native + search_tools visible
    img_only = [
        ImageUrl(url='https://example.test/receipt.png'),
        BinaryContent(data=b'\x89PNG\r\n', media_type='image/png'),
    ]
    res_img = await services['mm_agent'].run([user_msg(img_only)])  # type: ignore[arg-type]
    assert res_img.reason is TerminationReason.DONE_UNVERIFIED
    assert queries_seen == []
    assert seen_tools[-1] == ['native_clock', 'search_tools']

    # (B) Mixed text + ImageUrl + BinaryContent -> Push receives only text and preselects billing_list_invoices
    mixed = [
        'check invoice statement',
        ImageUrl(url='https://example.test/receipt.png'),
        BinaryContent(data=b'\x89PNG\r\n', media_type='image/png'),
    ]
    res_mixed = await services['mm_agent'].run([user_msg(mixed)])  # type: ignore[arg-type]
    assert res_mixed.reason is TerminationReason.DONE_UNVERIFIED
    assert queries_seen == ['check invoice statement']
    assert 'billing_list_invoices' in seen_tools[-1]
    assert 'search_tools' in seen_tools[-1]


# ---------------------------------------------------------------------------
# Separate failure modes: Push resolver, foreign filtering, fallback_tools, search_tools, BUDGET_TIME
# ---------------------------------------------------------------------------

async def test_dynamic_toolset_resolver_filters_foreign_names_and_exposes_fallback_tools(
        tmp_path: Path,
) -> None:
    """_SpineDynamicToolset drops foreign tool names from custom resolvers and exposes fallback_tools on error."""
    t_a = make_tool('tool_a')
    t_b = make_tool('tool_b')

    async def _push_resolver(_ctx: ToolSelectContext) -> list[str]:
        return ['tool_a', 'foreign_tool_not_in_toolset']

    push_ts = Toolset.dynamic(
        'push_ts',
        [t_a, t_b],
        deferred=False,
        resolver=_push_resolver,
        resolve_timeout_seconds=1.0,
    )

    seen_tools: list[list[str]] = []

    def _ok_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            seen_tools.append([t.name for t in info.function_tools])
            return ModelResponse(
                parts=[TextPart(content='push-ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(tools=[], toolsets=['push_ts'])
    services = build_agent_services(
        {'push_agent': cfg},
        model_factory=_ok_model_factory,
        trace_writer=None,
        tools=[],
        toolsets=[push_ts],
        max_concurrent_runs=1,
    )
    res = await services['push_agent'].run([user_msg('find invoice')])
    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert seen_tools == [['tool_a']]

    async def _slow_resolver(_ctx: ToolSelectContext) -> list[str]:
        await asyncio.sleep(0.5)
        return ['tool_a']

    fallback_ts = Toolset.dynamic(
        'fb_ts',
        [t_a, t_b],
        deferred=False,
        resolver=_slow_resolver,
        resolve_timeout_seconds=0.03,
        fallback_tools=('tool_b',),
        on_resolve_error='fallback',
    )
    seen_tools.clear()
    cfg_fb = make_agent_config(tools=[], toolsets=['fb_ts'])

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_fb') as writer:
            fb_services = build_agent_services(
                {'fb_agent': cfg_fb},
                model_factory=_ok_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[fallback_ts],
                max_concurrent_runs=1,
            )
            res_fb = await fb_services['fb_agent'].run([user_msg('hi')])
            assert writer.flush()

    assert res_fb.reason is TerminationReason.DONE_UNVERIFIED
    assert seen_tools == [['tool_b']]
    assert res_fb.trace_path is not None
    fb_records = read_jsonl(res_fb.trace_path)
    assert any(r.get('kind') == 'toolset_resolve_error' and r.get('message') == 'fb_ts' for r in fb_records)


@pytest.mark.parametrize(
    ('failure_kind', 'on_resolve_error', 'expected_reason'),
    [
        ('timeout', 'fallback', TerminationReason.DONE_UNVERIFIED),
        ('timeout', 'fail', TerminationReason.LLM_ERROR),
        ('network', 'fallback', TerminationReason.DONE_UNVERIFIED),
        ('network', 'fail', TerminationReason.LLM_ERROR),
        ('runtime', 'fallback', TerminationReason.DONE_UNVERIFIED),
        ('runtime', 'fail', TerminationReason.LLM_ERROR),
    ],
    ids=[
        'timeout_fallback',
        'timeout_fail',
        'network_fallback',
        'network_fail',
        'runtime_fallback',
        'runtime_fail',
    ],
)
async def test_push_resolver_failures_respect_on_resolve_error_and_trace(
        tmp_path: Path,
        failure_kind: str,
        on_resolve_error: Any,
        expected_reason: TerminationReason,
) -> None:
    """TimeoutError, ConnectionError, and RuntimeError in Push resolver obey fallback/fail and record trace error."""

    class _FailingBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            del query, limit
            if failure_kind == 'timeout':
                await asyncio.sleep(0.4)
                return ['crm_get_customer']
            if failure_kind == 'network':
                raise ConnectionError('search backend unreachable')
            raise RuntimeError('internal search bug')

    ts = create_tool_search_toolset(
        'entities_err',
        _sample_entries(),
        backend=_FailingBackend(),
        preselect_top_k=2,
        resolve_timeout_seconds=0.04,
        on_resolve_error=on_resolve_error,
    )
    seen_tools: list[list[str]] = []

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            seen_tools.append([t.name for t in info.function_tools])
            return ModelResponse(
                parts=[TextPart(content='handled')],
                usage=RequestUsage(input_tokens=15, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        tools=[],
        toolsets=['entities_err'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_{failure_kind}_{on_resolve_error}') as writer:
            services = build_agent_services(
                {'ag': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[ts],
                max_concurrent_runs=1,
            )
            res = await services['ag'].run([user_msg('find customer')])
            assert writer.flush()

    assert res.reason is expected_reason
    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)
    assert any(
        r.get('t') == 'error'
        and r.get('kind') == 'toolset_resolve_error'
        and r.get('message') == 'entities_err'
        for r in records
    )
    if on_resolve_error == 'fallback':
        assert seen_tools == [['search_tools']]
    else:
        assert seen_tools == []


async def test_push_resolver_budget_time_exhaustion_takes_priority_over_fallback() -> None:
    """When overall BudgetLimits.max_seconds expires during Push resolver, TerminationReason.BUDGET_TIME wins."""

    class _SlowBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            del query, limit
            await asyncio.sleep(0.4)
            return ['crm_get_customer']

    ts = create_tool_search_toolset(
        'entities_slow',
        _sample_entries(),
        backend=_SlowBackend(),
        preselect_top_k=2,
        resolve_timeout_seconds=5.0,
        on_resolve_error='fallback',
    )

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        return FunctionModel(
            lambda _msgs, _info: ModelResponse(parts=[TextPart(content='never reached')]),
            model_name=settings.model_name,
        )

    cfg = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 0.08, 'max_tokens': 5_000, 'max_cost': 0.5},
        tools=[],
        toolsets=['entities_slow'],
    )
    services = build_agent_services(
        {'ag': cfg},
        model_factory=_model_factory,
        trace_writer=None,
        tools=[],
        toolsets=[ts],
        max_concurrent_runs=1,
    )

    res = await services['ag'].run([user_msg('find customer')])
    assert res.reason is TerminationReason.BUDGET_TIME
    assert res.answer is None


async def test_search_tools_timeout_and_backend_errors_map_to_tool_error_codes(tmp_path: Path) -> None:
    """Inside search_tools, timeout/ConnectionError yield TEMPORARY_FAILURE (retryable) and RuntimeError yields EXECUTION_FAILED."""
    attempts = 0
    entries = _sample_entries()
    inner = InMemoryBM25SearchBackend(entries)

    class _FlakyPullBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.sleep(0.3)
            if attempts == 2:
                raise ConnectionError('transient search blip')
            if query == 'permanent_error':
                raise RuntimeError('corrupted search index')
            return await inner.search(query, limit=limit)

    ts = create_tool_search_toolset(
        'entities_pull',
        entries,
        backend=_FlakyPullBackend(),
        preselect_top_k=0,  # Pure Pull: exercise search_tools directly
        timeout_seconds=0.05,
    )

    calls = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            if calls in (1, 2, 3):
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='search_tools', args={'query': 'shipment'}, tool_call_id=f'c{calls}')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if calls == 4:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_tools',
                            args={'query': 'permanent_error'},
                            tool_call_id='c4',
                        )
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='recovered')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 15.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 4},
        tools=[],
        toolsets=['entities_pull'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_pull_err') as writer:
            services = build_agent_services(
                {'ag': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[ts],
                max_concurrent_runs=1,
            )
            res = await services['ag'].run([user_msg('check shipment')])
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered'
    assert res.trace_path is not None

    records = read_jsonl(res.trace_path)
    tool_recs = [r for r in records if r['t'] == 'tool']
    assert [(r['status'], r['error_code'], r['retryable']) for r in tool_recs] == [
        ('error', 'temporary_failure', True),
        ('error', 'temporary_failure', True),
        ('ok', None, None),
        ('error', 'execution_failed', False),
    ]


# ---------------------------------------------------------------------------
# Multiple dynamic toolsets: memoized Push + custom per-step resolver + isolated fallback
# ---------------------------------------------------------------------------

async def test_multiple_dynamic_toolsets_combine_memoized_push_custom_step_resolver_and_fallback(
        tmp_path: Path,
) -> None:
    """Multiple dynamic toolsets isolate fallback errors, memoize Push search per run, and still run custom resolvers per step."""
    crm_backend_calls = 0
    flaky_backend_calls = 0
    custom_steps_seen: list[tuple[int, frozenset[str]]] = []

    crm_entries = [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Fetch customer details.', concurrency_safe=True),
            tags=('crm',),
            aliases=('client',),
        ),
        ToolSearchEntry(
            tool=make_tool('crm_get_notes', description='Read customer account notes.', concurrency_safe=True),
            tags=('crm', 'notes'),
            aliases=('memo',),
        ),
    ]
    crm_inner = InMemoryBM25SearchBackend(crm_entries)

    class _CrmSpyBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            nonlocal crm_backend_calls
            crm_backend_calls += 1
            return await crm_inner.search(query, limit=limit)

    class _FlakyOpsBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            nonlocal flaky_backend_calls
            del query, limit
            flaky_backend_calls += 1
            if flaky_backend_calls == 1:
                raise ConnectionError('ops search down on step 1')
            return ['ops_list_incidents']

    crm_ts = create_tool_search_toolset(
        'crm_search',
        crm_entries,
        backend=_CrmSpyBackend(),
        search_tool_name='search_crm_tools',
        preselect_top_k=1,
        resolve_timeout_seconds=1.0,
    )
    ops_ts = create_tool_search_toolset(
        'ops_search',
        [
            ToolSearchEntry(
                tool=make_tool('ops_list_incidents', description='List active ops incidents.', concurrency_safe=True),
                tags=('ops',),
                aliases=('incident',),
            ),
            ToolSearchEntry(
                tool=make_tool('ops_secret_hidden', description='Hidden ops tool.', concurrency_safe=True),
                tags=('secret',),
            ),
        ],
        backend=_FlakyOpsBackend(),
        search_tool_name='search_ops_tools',
        preselect_top_k=1,
        resolve_timeout_seconds=1.0,
        on_resolve_error='fallback',
    )

    async def _custom_workflow_resolver(ctx: ToolSelectContext) -> Sequence[str]:
        custom_steps_seen.append((ctx.step, ctx.activated_tools))
        return ('wf_finalize',) if 'crm_get_notes' in ctx.activated_tools else ('wf_init',)

    workflow_ts = Toolset.dynamic(
        'workflow_dyn',
        [make_tool('wf_init', concurrency_safe=True), make_tool('wf_finalize', concurrency_safe=True)],
        deferred=False,
        resolver=_custom_workflow_resolver,
        resolve_timeout_seconds=1.0,
    )

    seen_tools_per_step: list[list[str]] = []
    step_idx = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step_idx
            del messages
            step_idx += 1
            seen_tools_per_step.append([t.name for t in info.function_tools])
            if step_idx == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_crm_tools',
                            args={'query': 'memo notes'},
                            tool_call_id='c1',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='multi-toolset ok')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        tools=[],
        toolsets=['crm_search', 'ops_search', 'workflow_dyn'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_multi_ts') as writer:
            services = build_agent_services(
                {'multi': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[crm_ts, ops_ts, workflow_ts],
                max_concurrent_runs=1,
            )
            res = await services['multi'].run([user_msg('check client incident')])
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'multi-toolset ok'

    # crm_ts: 1 Push call on step 1 (memoized on step 2) + 1 explicit Pull call = 2 total
    assert crm_backend_calls == 2
    # ops_ts: failed on step 1 (not cached, fell back cleanly) and recovered on step 2 = 2 total
    assert flaky_backend_calls == 2
    # Custom dynamic resolver still ran on every step and observed newly activated tools on step 2
    assert custom_steps_seen == [
        (1, frozenset()),
        (2, frozenset({'crm_get_notes'})),
    ]

    assert seen_tools_per_step[0] == [
        'search_crm_tools',
        'crm_get_customer',
        'search_ops_tools',
        'wf_init',
    ]
    assert seen_tools_per_step[1] == [
        'search_crm_tools',
        'crm_get_customer',
        'crm_get_notes',
        'search_ops_tools',
        'ops_list_incidents',
        'wf_finalize',
    ]


async def test_search_tools_respects_policy_repeat_limit() -> None:
    """Identical search_tools queries trip REPEATED_ACTION past policy.repeat_limit while distinct queries succeed."""
    entries = _sample_entries()
    inner = InMemoryBM25SearchBackend(entries)
    backend_calls = 0

    class _CountingBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            nonlocal backend_calls
            backend_calls += 1
            return await inner.search(query, limit=limit)

    ts = create_tool_search_toolset(
        'entities_repeat',
        entries,
        backend=_CountingBackend(),
        preselect_top_k=0,
    )
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 15.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 2},
        tools=[],
        toolsets=['entities_repeat'],
    )

    # (A) Three distinct search_tools queries stay within repeat_limit=2 and complete cleanly
    distinct_queries = iter(['customer', 'invoice', 'shipment'])
    distinct_step = 0

    def _distinct_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal distinct_step
            del messages, info
            distinct_step += 1
            query = next(distinct_queries, None)
            if query is not None:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_tools',
                            args={'query': query},
                            tool_call_id=f'd{distinct_step}',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='distinct search ok')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    distinct_services = build_agent_services(
        {'ag': cfg},
        model_factory=_distinct_model_factory,
        trace_writer=None,
        tools=[],
        toolsets=[ts],
        max_concurrent_runs=1,
    )
    res_distinct = await distinct_services['ag'].run([user_msg('search entities')])

    assert res_distinct.reason is TerminationReason.DONE_UNVERIFIED
    assert res_distinct.answer == 'distinct search ok'
    assert res_distinct.steps == 4
    assert backend_calls == 3

    # (B) Repeating the exact same search_tools query past repeat_limit=2 aborts with REPEATED_ACTION
    backend_calls = 0
    loop_step = 0

    def _loop_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal loop_step
            del messages, info
            loop_step += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='search_tools',
                        args={'query': 'nonexistent_entity'},
                        tool_call_id=f'r{loop_step}',
                    ),
                ],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    loop_services = build_agent_services(
        {'ag': cfg},
        model_factory=_loop_model_factory,
        trace_writer=None,
        tools=[],
        toolsets=[ts],
        max_concurrent_runs=1,
    )
    res_loop = await loop_services['ag'].run([user_msg('loop search')])

    assert res_loop.reason is TerminationReason.REPEATED_ACTION
    assert res_loop.answer is None
    assert res_loop.steps == 3
    assert backend_calls == 2
