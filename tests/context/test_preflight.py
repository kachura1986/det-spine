"""Unit, property, and runtime-parity tests for pre-flight sizing, schema serialization, and cost estimation."""
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    BAD_NON_NEGATIVE_INTS,
    BAD_POSITIVE_INTS,
    EchoArgs,
    assert_no_resource_warnings,
    echo_fn,
    make_agent_config,
    make_budget_limits,
    make_mutable_binary_content,
    make_run_deps,
    make_text_model,
    make_tool,
    read_jsonl,
    user_msg,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import RunContext
from pydantic_ai.messages import BinaryContent, ImageUrl
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage

from det_spine import (
    AgentPolicy,
    BudgetLimits,
    ContextLimits,
    ContextOverflow,
    TariffRates,
    TerminationReason,
    Tool,
    ToolRegistry,
    ToolSearchEntry,
    ToolSelectContext,
    Toolset,
    TraceWriter,
    build_agent_services,
    create_tool_search_toolset,
)
from det_spine.context import PreflightEstimate, estimate_preflight_cost
from det_spine.context.context_window import AgentContextWindow, select_context_groups
from det_spine.context.preflight import compute_toolset_schema_chars, estimate_window_min_input_cost
from det_spine.runtime.instrumentation import InstrumentedModel
from det_spine.runtime.toolset import build_registry_toolset
from det_spine.tools.tool import estimate_tool_schema_chars, measure_tool_schema_chars


class _EmptyStrictArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')


class _StrictNestedPayload(BaseModel):
    model_config = ConfigDict(extra='forbid')

    code: str = Field(description='Код операции')
    empty_meta: _EmptyStrictArgs


class _CyrillicArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    query: str = Field(description='Поисковый запрос на кириллице')
    limit: int | None = Field(description='Максимум результатов')


# ---------------------------------------------------------------------------
# Unified tool schema serialization: strict=True, empty description='', Cyrillic
# ---------------------------------------------------------------------------

async def test_tool_schema_serialization_parity_across_strict_empty_description_and_cyrillic() -> None:
    """estimate_tool_schema_chars and InstrumentedModel._estimate_tool_definition_chars match byte-for-byte."""
    strict_empty = Tool(
        name='strict_empty',
        description='',
        fn=echo_fn,
        args_model=_EmptyStrictArgs,
        strict=True,
    )
    strict_nested = Tool(
        name='strict_nested',
        description='Строгий вложенный инструмент',
        fn=echo_fn,
        args_model=_StrictNestedPayload,
        strict=True,
    )
    cyrillic_tool = Tool(
        name='cyrillic_search',
        description='Поиск по каталогу товаров на русском языке',
        fn=echo_fn,
        args_model=_CyrillicArgs,
        strict=True,
    )
    plain_empty_desc = Tool(
        name='plain_empty_desc',
        description='',
        fn=echo_fn,
        args_model=EchoArgs,
        strict=None,
    )
    tools = [strict_empty, strict_nested, cyrillic_tool, plain_empty_desc]
    registry = ToolRegistry(tools, default_timeout_seconds=5.0, max_output_chars=1000)
    managed_toolset = build_registry_toolset(tools, registry, max_retries=2)

    deps, trace = make_run_deps()
    ctx: RunContext[Any] = RunContext(
        deps=deps,
        model=make_text_model('ok', repeat_last=True),
        usage=RunUsage(),
        messages=[],
    )
    with trace:
        runtime_tools = await managed_toolset.get_tools(ctx)

    for tool in tools:
        prepared_def = runtime_tools[tool.name].tool_def
        assert prepared_def.strict is tool.strict
        preflight_chars = estimate_tool_schema_chars(tool)
        runtime_chars = InstrumentedModel._estimate_tool_definition_chars(prepared_def)
        assert preflight_chars == runtime_chars

    assert runtime_tools['strict_empty'].tool_def.parameters_json_schema['required'] == []

    # Direct measure_tool_schema_chars normalizes '' and None descriptions identically
    assert measure_tool_schema_chars(
        name='x',
        description='',
        parameters_json_schema={'type': 'object'},
        strict=True,
    ) == measure_tool_schema_chars(
        name='x',
        description=None,
        parameters_json_schema={'type': 'object'},
        strict=True,
    )
    assert InstrumentedModel._estimate_tool_definition_chars(
        ToolDefinition(name='x', description=None, parameters_json_schema={'type': 'object'}, strict=True)
    ) == measure_tool_schema_chars(
        name='x',
        description='',
        parameters_json_schema={'type': 'object'},
        strict=True,
    )

    with pytest.raises(TypeError, match='Tool instance'):
        estimate_tool_schema_chars('not-a-tool')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# select_context_groups: unit & Hypothesis invariants
# ---------------------------------------------------------------------------

def test_select_context_groups_hard_pin_soft_pin_tail_and_validation() -> None:
    """select_context_groups enforces hard-pinned active turn, soft-pinned group 0, and contiguous tail."""
    assert select_context_groups([], max_messages=5, history_budget_chars=100) == set()

    for bad_max in BAD_POSITIVE_INTS:
        with pytest.raises(ValueError, match='max_messages'):
            select_context_groups([(1, 10)], max_messages=bad_max, history_budget_chars=100)  # type: ignore[arg-type]

    for bad_budget in BAD_NON_NEGATIVE_INTS:
        with pytest.raises(ValueError, match='history_budget_chars'):
            select_context_groups([(1, 10)], max_messages=5, history_budget_chars=bad_budget)  # type: ignore[arg-type]

    with pytest.raises(ContextOverflow) as exc_many:
        select_context_groups([(1, 10), (3, 10)], max_messages=2, history_budget_chars=100)
    assert exc_many.value.code == 'pinned_turns_too_many'

    with pytest.raises(ContextOverflow) as exc_large:
        select_context_groups([(1, 10), (1, 101)], max_messages=5, history_budget_chars=100)
    assert exc_large.value.code == 'pinned_turns_too_large'

    # Soft-pin group 0 is dropped when active + group 0 exceed budget, even though a smaller middle group fits
    assert select_context_groups(
        [(2, 80), (1, 15), (1, 30)],
        max_messages=5,
        history_budget_chars=50,
    ) == {1, 2}

    # Soft-pin group 0 takes precedence over middle turns when group 0 + active fit
    assert select_context_groups(
        [(2, 40), (2, 20), (1, 50)],
        max_messages=5,
        history_budget_chars=100,
    ) == {0, 2}

    # Contiguous tail stops on first non-fitting middle group (group 1 is smaller than group 2, yet skipped)
    assert select_context_groups(
        [(1, 10), (1, 10), (1, 90), (1, 10)],
        max_messages=10,
        history_budget_chars=50,
    ) == {0, 3}


@pytest.mark.invariant
@settings(max_examples=120, deadline=500)
@given(
    group_stats=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=5),
            st.integers(min_value=0, max_value=300),
        ),
        min_size=1,
        max_size=10,
    ),
    max_messages=st.integers(min_value=1, max_value=20),
    history_budget_chars=st.integers(min_value=0, max_value=1_000),
)
def test_property_select_context_groups_invariants(
        group_stats: list[tuple[int, int]],
        max_messages: int,
        history_budget_chars: int,
) -> None:
    """select_context_groups always keeps active tail within bounds and never introduces gaps in the recent tail."""
    active_idx = len(group_stats) - 1
    active_msgs, active_chars = group_stats[active_idx]

    if active_msgs > max_messages:
        with pytest.raises(ContextOverflow) as exc_many:
            select_context_groups(
                group_stats,
                max_messages=max_messages,
                history_budget_chars=history_budget_chars,
            )
        assert exc_many.value.code == 'pinned_turns_too_many'
        return

    if active_chars > history_budget_chars:
        with pytest.raises(ContextOverflow) as exc_large:
            select_context_groups(
                group_stats,
                max_messages=max_messages,
                history_budget_chars=history_budget_chars,
            )
        assert exc_large.value.code == 'pinned_turns_too_large'
        return

    keep = select_context_groups(
        group_stats,
        max_messages=max_messages,
        history_budget_chars=history_budget_chars,
    )
    assert active_idx in keep
    assert sum(group_stats[i][0] for i in keep) <= max_messages
    assert sum(group_stats[i][1] for i in keep) <= history_budget_chars

    tail_without_g0 = sorted(i for i in keep if i != 0)
    if tail_without_g0:
        assert tail_without_g0 == list(range(tail_without_g0[0], active_idx + 1))


# ---------------------------------------------------------------------------
# Character-for-character parity with first runtime t='step' (static tools)
# ---------------------------------------------------------------------------

async def test_static_preflight_parity_with_first_runtime_step_across_modalities_and_trimming(
        tmp_path: Path,
) -> None:
    """Without dynamic toolsets, service.estimate() matches the first real t='step' on text, BinaryContent, ImageUrl, tuple content, and trimmed history."""
    strict_empty = Tool(
        name='strict_empty',
        description='',
        fn=echo_fn,
        args_model=_EmptyStrictArgs,
        strict=True,
    )
    cyrillic_tool = Tool(
        name='cyrillic_search',
        description='Поиск по каталогу',
        fn=echo_fn,
        args_model=_CyrillicArgs,
        strict=True,
    )
    tariff = TariffRates(
        input_cost_per_million=2.0,
        output_cost_per_million=6.0,
        cached_input_cost_per_million=0.5,
    )
    limits = ContextLimits(
        max_messages=8,
        max_estimated_chars=12_000,
        reserved_output_chars=2_000,
        multimodal_part_weight=600,
        chars_per_token=2.5,
    )
    cfg = make_agent_config(
        system_prompt='  Ты строгий помощник по каталогу.  ',
        model={'tariff': tariff, 'max_tokens': 512},
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 1.0},
        context=limits,
        tools=['strict_empty', 'cyrillic_search'],
    )

    scenarios: list[tuple[str, list[Any]]] = [
        ('plain_cyrillic', [user_msg('Привет! Проверь остаток по артикулу А-100.')]),
        (
            'multimodal_tuple_and_native',
            [
                user_msg(
                    (
                        'Сравни фото с карточкой',
                        {'type': 'text', 'text': 'дополнительный текст'},
                        {'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}},
                        ImageUrl(url='https://example.test/native.png'),
                        BinaryContent(data=b'immutable-png', media_type='image/png'),
                        make_mutable_binary_content(bytearray(b'mutable-ba')),
                        make_mutable_binary_content(memoryview(bytearray(b'mutable-mv'))),
                    )
                ),
            ],
        ),
        (
            'long_trimmed_history',
            [
                *[
                    msg
                    for idx in range(7)
                    for msg in (
                        user_msg(f'q{idx}-' + ('а' * 220), role='user'),
                        user_msg(f'a{idx}-' + ('б' * 220), role='assistant'),
                    )
                ],
                user_msg('Финальный вопрос', role='user'),
            ],
        ),
        (
            'assistant_terminated_dialog',
            [
                user_msg('Первый вопрос', role='user'),
                user_msg('Ответ ассистента', role='assistant'),
            ],
        ),
    ]

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_parity') as writer:
            services = build_agent_services(
                {'static_agent': cfg},
                model_factory=lambda _m: make_text_model('готово', repeat_last=True),
                trace_writer=writer,
                tools=[strict_empty, cyrillic_tool],
                max_concurrent_runs=1,
            )
            service = services['static_agent']

            for label, dialog in scenarios:
                est = service.estimate(dialog)
                res = await service.run(dialog)
                assert writer.flush()

                assert res.reason is TerminationReason.DONE_UNVERIFIED, label
                assert res.trace_path is not None
                step_recs = [r for r in read_jsonl(res.trace_path) if r['t'] == 'step']
                assert len(step_recs) == 1, label
                step = step_recs[0]

                assert est.fits_context is True, label
                assert est.overflow_code is None, label
                assert est.has_dynamic_toolsets is False, label
                assert est.system_chars == step['system_chars'], label
                assert est.window_chars == step['window_chars'], label
                assert est.base_tool_schema_chars == step['tool_schema_chars'], label
                assert est.dynamic_pool_schema_chars == 0, label
                assert est.dropped_msgs == step['dropped_msgs'], label
                assert est.multimodal_parts == step['multimodal_parts'], label
                assert est.max_step_input_chars == limits.max_estimated_chars - limits.reserved_output_chars
                assert est.max_step1_input_chars == (
                        est.system_chars + est.window_chars + est.base_tool_schema_chars
                )
                assert est.max_step1_input_chars <= est.max_step_input_chars
                assert 'token_and_cost_estimates_use_chars_per_token_heuristic' in est.assumptions
                assert 'fits_context_uses_always_visible_baseline' not in est.assumptions
                assert 'tool_schema_chars_unavailable_for_external_runner' not in est.assumptions

                expected_in_tokens = int(
                    (step['system_chars'] + step['window_chars'] + step['tool_schema_chars'])
                    / limits.chars_per_token
                )
                assert est.estimated_in_tokens == expected_in_tokens
                expected_min_cost = (expected_in_tokens * 0.5) / 1_000_000.0
                assert est.estimated_min_input_cost == pytest.approx(expected_min_cost)
                assert est.estimated_min_input_cost <= est.estimated_max_first_step_cost
                assert est.estimated_max_first_step_cost <= est.estimated_upper_bound_cost


@pytest.mark.parametrize(
    ('expected_code', 'system_prompt', 'context_overrides', 'with_heavy_tool', 'dialog'),
    [
        (
                'system_prompt_too_large',
                'S' * 40,
                {'max_estimated_chars': 120, 'reserved_output_chars': 100},
                False,
                [user_msg('hi')],
        ),
        (
                'tool_schemas_too_large',
                'sys',
                {'max_estimated_chars': 350, 'reserved_output_chars': 100},
                True,
                [user_msg('hi')],
        ),
        (
                'pinned_turns_too_many',
                'sys',
                {'max_messages': 1, 'max_estimated_chars': 2_000, 'reserved_output_chars': 200},
                False,
                [user_msg('q', role='user'), user_msg('a', role='assistant')],
        ),
        (
                'pinned_turns_too_large',
                'sys',
                {'max_estimated_chars': 400, 'reserved_output_chars': 100},
                False,
                [user_msg('X' * 350)],
        ),
    ],
    ids=[
        'system_prompt_too_large',
        'tool_schemas_too_large',
        'pinned_turns_too_many',
        'pinned_turns_too_large',
    ],
)
async def test_static_preflight_overflow_code_parity_with_runtime_context_overflow(
        tmp_path: Path,
        expected_code: str,
        system_prompt: str,
        context_overrides: dict[str, Any],
        with_heavy_tool: bool,
        dialog: list[Any],
) -> None:
    """All four ContextOverflow codes match between service.estimate() and runtime step=0 CONTEXT_OVERFLOW."""
    heavy_tool = make_tool('heavy_schema_tool', description='D' * 400)
    cfg = make_agent_config(
        system_prompt=system_prompt,
        context=context_overrides,
        tools=['heavy_schema_tool'] if with_heavy_tool else [],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_{expected_code}') as writer:
            services = build_agent_services(
                {'overflow_agent': cfg},
                model_factory=lambda _m: make_text_model('never reached'),
                trace_writer=writer,
                tools=[heavy_tool] if with_heavy_tool else [],
                max_concurrent_runs=1,
            )
            service = services['overflow_agent']
            est = service.estimate(dialog)
            res = await service.run(dialog)
            assert writer.flush()

    assert est.fits_context is False
    assert est.overflow_code == expected_code
    assert est.window_chars == 0
    assert est.max_step1_input_chars == 0
    assert est.estimated_in_tokens == 0
    assert est.estimated_min_input_cost == 0.0
    assert est.estimated_max_first_step_cost == 0.0
    assert est.estimated_upper_bound_cost == 0.0

    assert res.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res.steps == 0
    assert res.trace_path is not None
    overflow_recs = [r for r in read_jsonl(res.trace_path) if r.get('kind') == 'context_overflow']
    assert len(overflow_recs) == 1
    assert overflow_recs[0]['step'] == 0
    assert overflow_recs[0]['message'] == expected_code


# ---------------------------------------------------------------------------
# Dynamic toolsets: 1,200-tool baseline, pool completeness & C invariant
# ---------------------------------------------------------------------------

def test_preflight_1200_tool_dynamic_catalog_uses_always_visible_baseline() -> None:
    """A 1,200-tool dynamic search toolset fits under always_visible baseline without false tool_schemas_too_large."""

    class _TaxAttrArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

        raw_value: str = Field(default='', description='Raw attribute value.')

    entries = [
        ToolSearchEntry(
            tool=Tool(
                name=f'attr_item_{idx:04d}',
                description=f'Normalization dictionary for category attribute #{idx:04d}.',
                fn=echo_fn,
                args_model=_TaxAttrArgs,
                concurrency_safe=True,
            ),
            tags=('taxonomy',),
        )
        for idx in range(1_200)
    ]
    taxonomy_ts = create_tool_search_toolset(
        'taxonomy_1200',
        entries,
        preselect_top_k=3,
        max_results=5,
        resolve_timeout_seconds=1.0,
    )
    limits = ContextLimits(max_estimated_chars=60_000, reserved_output_chars=8_000)
    search_tool = next(t for t in taxonomy_ts.tools if t.name == 'search_tools')

    est = estimate_preflight_cost(
        'You are a taxonomy moderator.',
        [{'role': 'user', 'content': 'Normalize IP rating'}],
        context_limits=limits,
        tariff=TariffRates(input_cost_per_million=0.15, output_cost_per_million=0.60),
        budget_limits=make_budget_limits(max_steps=4, max_tokens=16_000),
        toolsets=[taxonomy_ts],
    )

    assert est.fits_context is True
    assert est.overflow_code is None
    assert est.has_dynamic_toolsets is True
    assert est.base_tool_schema_chars == estimate_tool_schema_chars(search_tool)
    assert est.dynamic_pool_schema_chars > est.max_step_input_chars
    assert est.max_step_input_chars == 52_000
    assert est.max_step1_input_chars == 52_000
    assert 'fits_context_uses_always_visible_baseline' in est.assumptions
    assert 'token_and_cost_estimates_use_chars_per_token_heuristic' in est.assumptions


async def test_dynamic_pool_schema_chars_completeness_and_runtime_c_invariant(tmp_path: Path) -> None:
    """dynamic_pool_schema_chars covers resolver, deferred, and fallback tools without double-counting baseline, and B_1 <= C holds in runtime."""
    native_tool = make_tool('native_clock', description='Clock tool')
    static_tool = make_tool('static_lookup', description='Static lookup')
    anchor_tool = make_tool('dyn_anchor', description='Always visible anchor')
    resolver_tool = make_tool('dyn_resolver_only', description='Opened by resolver')
    deferred_tool = make_tool('dyn_deferred_only', description='Opened via pull activation')
    fallback_tool = make_tool('dyn_fallback_only', description='Opened on resolver error')

    async def _resolver(_ctx: ToolSelectContext) -> list[str]:
        return ['dyn_resolver_only']

    static_ts = Toolset.static('static_ts', [static_tool])
    dyn_ts = Toolset.dynamic(
        'dyn_ts',
        [anchor_tool, resolver_tool, deferred_tool, fallback_tool],
        deferred=True,
        always_visible=('dyn_anchor',),
        resolver=_resolver,
        resolve_timeout_seconds=1.0,
        fallback_tools=('dyn_fallback_only',),
    )

    expected_base = (
            estimate_tool_schema_chars(native_tool)
            + estimate_tool_schema_chars(static_tool)
            + estimate_tool_schema_chars(anchor_tool)
    )
    expected_pool = (
            estimate_tool_schema_chars(resolver_tool)
            + estimate_tool_schema_chars(deferred_tool)
            + estimate_tool_schema_chars(fallback_tool)
    )
    base_chars, pool_chars, has_dyn = compute_toolset_schema_chars([native_tool], [static_ts, dyn_ts])
    assert base_chars == expected_base
    assert pool_chars == expected_pool
    assert has_dyn is True

    limits = ContextLimits(max_estimated_chars=10_000, reserved_output_chars=2_000)
    cfg = make_agent_config(
        system_prompt='You are a test agent.',
        context=limits,
        tools=['native_clock'],
        toolsets=['static_ts', 'dyn_ts'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_dyn_c') as writer:
            services = build_agent_services(
                {'dyn_agent': cfg},
                model_factory=lambda _m: make_text_model('ok', repeat_last=True),
                trace_writer=writer,
                tools=[native_tool],
                toolsets=[static_ts, dyn_ts],
                max_concurrent_runs=1,
            )
            svc = services['dyn_agent']
            est = svc.estimate([user_msg('hello')])
            res = await svc.run([user_msg('hello')])
            assert writer.flush()

    assert est.fits_context is True
    assert est.has_dynamic_toolsets is True
    assert est.base_tool_schema_chars == expected_base
    assert est.dynamic_pool_schema_chars == expected_pool
    assert est.max_step_input_chars == 8_000
    assert est.max_step1_input_chars == min(
        8_000,
        est.system_chars + est.window_chars + expected_base + expected_pool,
    )
    assert est.max_step1_input_chars <= est.max_step_input_chars

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.trace_path is not None
    step = [r for r in read_jsonl(res.trace_path) if r['t'] == 'step'][0]
    step_total_chars = step['system_chars'] + step['window_chars'] + step['tool_schema_chars']
    assert step_total_chars <= est.max_step_input_chars
    assert step_total_chars <= est.max_step1_input_chars


# ---------------------------------------------------------------------------
# Cost bounds, tiered tariffs, policy finalization, and argument validation
# ---------------------------------------------------------------------------

def test_preflight_cost_monotonicity_tiered_tariffs_policy_and_edge_cases() -> None:
    """Cost bounds remain monotonic across tiered tariffs (cache_write > input, reasoning > output) and policy flags."""
    tiered_tariff = TariffRates(
        input_cost_per_million=3.0,
        output_cost_per_million=15.0,
        cached_input_cost_per_million=0.3,
        cache_write_cost_per_million=3.75,
        reasoning_output_cost_per_million=20.0,
    )
    limits = ContextLimits(max_estimated_chars=10_000, reserved_output_chars=2_000, chars_per_token=4.0)
    budget = BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=50_000, max_cost=5.0)
    msgs = [{'role': 'user', 'content': 'A' * 400}]

    est_with_fin = estimate_preflight_cost(
        'sys',
        msgs,
        context_limits=limits,
        tariff=tiered_tariff,
        budget_limits=budget,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=True, fail_closed_on_budget=False),
        max_output_tokens_per_step=1_000,
    )
    est_no_fin = estimate_preflight_cost(
        'sys',
        msgs,
        context_limits=limits,
        tariff=tiered_tariff,
        budget_limits=budget,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=False, fail_closed_on_budget=False),
        max_output_tokens_per_step=1_000,
    )
    est_fail_closed = estimate_preflight_cost(
        'sys',
        msgs,
        context_limits=limits,
        tariff=tiered_tariff,
        budget_limits=budget,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=True, fail_closed_on_budget=True),
        max_output_tokens_per_step=1_000,
    )

    assert hasattr(PreflightEstimate, '__slots__')
    assert not hasattr(est_with_fin, '__dict__')
    with pytest.raises(FrozenInstanceError):
        est_with_fin.fits_context = False  # type: ignore[misc]

    assert 0.0 < est_with_fin.estimated_min_input_cost <= est_with_fin.estimated_max_first_step_cost
    assert est_with_fin.estimated_max_first_step_cost < est_with_fin.estimated_upper_bound_cost
    # Extra finalizer call increases upper bound when enabled and not fail_closed_on_budget
    assert est_with_fin.estimated_upper_bound_cost > est_no_fin.estimated_upper_bound_cost
    assert est_no_fin.estimated_upper_bound_cost == pytest.approx(est_fail_closed.estimated_upper_bound_cost)

    # tariff=None -> 0.0 costs and explicit assumption
    est_no_tariff = estimate_preflight_cost('sys', msgs, context_limits=limits, tariff=None)
    assert est_no_tariff.estimated_min_input_cost == 0.0
    assert est_no_tariff.estimated_max_first_step_cost == 0.0
    assert est_no_tariff.estimated_upper_bound_cost == 0.0
    assert 'tariff_not_configured' in est_no_tariff.assumptions

    # budget_limits=None and max_output_tokens_per_step=None -> single-step fallback assumptions
    est_single = estimate_preflight_cost('sys', msgs, context_limits=limits, tariff=tiered_tariff)
    assert est_single.estimated_upper_bound_cost == est_single.estimated_max_first_step_cost
    assert 'per_step_output_tokens_derived_from_reserved_output_chars' in est_single.assumptions
    assert 'upper_bound_assumes_single_step_without_budget_limits' in est_single.assumptions

    # estimate_window_min_input_cost matches PreflightEstimate.estimated_min_input_cost
    win = AgentContextWindow(system='sys', messages=msgs, window_chars=400, tool_schema_chars=0)
    assert estimate_window_min_input_cost(win, tariff=tiered_tariff, limits=limits) == pytest.approx(
        est_with_fin.estimated_min_input_cost
    )


def test_estimate_preflight_cost_validation_errors() -> None:
    """estimate_preflight_cost validates types, conflicting schema params, and duplicate tools/toolsets fail-fast."""
    msgs = [{'role': 'user', 'content': 'hi'}]
    t1 = make_tool('alpha')

    with pytest.raises(TypeError, match='system_prompt'):
        estimate_preflight_cost(123, msgs)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='context_limits'):
        estimate_preflight_cost('sys', msgs, context_limits={})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='tariff'):
        estimate_preflight_cost('sys', msgs, tariff={})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='budget_limits'):
        estimate_preflight_cost('sys', msgs, budget_limits={})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='policy'):
        estimate_preflight_cost('sys', msgs, policy={})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='max_output_tokens_per_step'):
        estimate_preflight_cost('sys', msgs, max_output_tokens_per_step=0)

    with pytest.raises(TypeError, match='has_dynamic_toolsets'):
        estimate_preflight_cost('sys', msgs, has_dynamic_toolsets='yes')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='not both'):
        estimate_preflight_cost('sys', msgs, tools=[t1], base_tool_schema_chars=10, dynamic_pool_schema_chars=0)

    for asymmetric_unset in (
            {'dynamic_pool_schema_chars': 50},
            {'base_tool_schema_chars': 50},
            {'base_tool_schema_chars': None},
            {'dynamic_pool_schema_chars': None},
    ):
        with pytest.raises(ValueError, match='cannot mix UNSET'):
            estimate_preflight_cost('sys', msgs, **asymmetric_unset)  # type: ignore[arg-type]

    for asymmetric_none in (
            {'base_tool_schema_chars': None, 'dynamic_pool_schema_chars': 0},
            {'base_tool_schema_chars': 0, 'dynamic_pool_schema_chars': None},
    ):
        with pytest.raises(ValueError, match='cannot mix None'):
            estimate_preflight_cost('sys', msgs, **asymmetric_none)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='dynamic_pool_schema_chars must be 0'):
        estimate_preflight_cost(
            'sys',
            msgs,
            base_tool_schema_chars=10,
            dynamic_pool_schema_chars=50,
            has_dynamic_toolsets=False,
        )

    with pytest.raises(ValueError, match='Duplicate tool name'):
        estimate_preflight_cost('sys', msgs, tools=[t1, make_tool('alpha')])

    ts1 = Toolset.static('s1', [make_tool('beta')])
    with pytest.raises(ValueError, match='Duplicate toolset name'):
        estimate_preflight_cost('sys', msgs, toolsets=[ts1, Toolset.static('s1', [make_tool('gamma')])])
