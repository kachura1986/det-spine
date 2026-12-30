import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from .._utils import validate_non_negative_int, validate_positive_int
from ..domain import AgentPolicy, BudgetLimits, TariffRates, project_initial_messages_for_sizing
from ..domain.types import UNSET, Unset
from ..tools import Tool, Toolset, ToolsetMode
from ..tools.tool import estimate_tool_schema_chars
from .context_window import (
    DEFAULT_CONTEXT_LIMITS,
    AgentContextWindow,
    ContextLimits,
    ContextOverflow,
    count_message_multimodal_parts,
    estimate_message_size,
    prepare_context,
    select_context_groups,
)

__all__ = [
    'PreflightEstimate',
    'estimate_preflight_cost',
]

_TOKENS_PER_MILLION: Final[float] = 1_000_000.0


def _min_input_rate(tariff: TariffRates) -> float:
    """Return the lowest configured per-million input token rate on `tariff`."""
    rate = tariff.input_cost_per_million
    if tariff.cached_input_cost_per_million is not None:
        rate = min(rate, tariff.cached_input_cost_per_million)
    if tariff.cache_write_cost_per_million is not None:
        rate = min(rate, tariff.cache_write_cost_per_million)
    return rate


def _max_input_rate(tariff: TariffRates) -> float:
    """Return the highest configured per-million input token rate on `tariff`."""
    rate = tariff.input_cost_per_million
    if tariff.cached_input_cost_per_million is not None:
        rate = max(rate, tariff.cached_input_cost_per_million)
    if tariff.cache_write_cost_per_million is not None:
        rate = max(rate, tariff.cache_write_cost_per_million)
    return rate


def _max_output_rate(tariff: TariffRates) -> float:
    """Return the highest configured per-million output token rate on `tariff`."""
    rate = tariff.output_cost_per_million
    if tariff.reasoning_output_cost_per_million is not None:
        rate = max(rate, tariff.reasoning_output_cost_per_million)
    return rate


def estimate_window_min_input_cost(
        context_window: AgentContextWindow,
        *,
        tariff: TariffRates,
        limits: ContextLimits,
) -> float:
    """
    Estimate an approximate pre-flight input cost for `context_window` using character heuristics.

    INTERNAL: shared between pre-flight estimation, `det_spine.runtime.instrumentation`, and
    `det_spine.runtime.finalizer`; omitted from public exports. Heuristic approximation covering
    input text, multimodal weights, `tool_calls`, and visible tool schemas (excludes completion
    tokens); may overestimate on long repetitive ASCII sequences.
    """
    window_chars = (
        context_window.window_chars
        if context_window.window_chars > 0 or not context_window.messages
        else sum(
            estimate_message_size(msg, limits=limits)
            for msg in context_window.messages
        )
    )
    estimated_chars = len(context_window.system) + window_chars + context_window.tool_schema_chars
    estimated_in_tokens = int(estimated_chars / limits.chars_per_token)
    return (estimated_in_tokens * _min_input_rate(tariff)) / _TOKENS_PER_MILLION


def compute_toolset_schema_chars(
        tools: Sequence[Tool],
        toolsets: Sequence[Toolset],
) -> tuple[int, int, bool]:
    """
    Compute `(base_tool_schema_chars, dynamic_pool_schema_chars, has_dynamic_toolsets)` for an agent's tools.

    INTERNAL: cross-layer helper shared between `estimate_preflight_cost` and
    `det_spine.runtime.runner.build_pydantic_runner`; omitted from public exports.
    `base_tool_schema_chars` sums schemas visible on every step (native tools, STATIC tools,
    `always_visible` DYNAMIC members); `dynamic_pool_schema_chars` sums the remaining unique
    DYNAMIC tools without double-counting `always_visible`.
    """
    seen_tool_names: set[str] = set()
    base_chars = 0
    for tool in tools:
        if not isinstance(tool, Tool):
            raise TypeError(f'tools items must be Tool instances; got {type(tool).__name__}.')
        if tool.name in seen_tool_names:
            raise ValueError(f"Duplicate tool name: '{tool.name}'.")
        seen_tool_names.add(tool.name)
        base_chars += estimate_tool_schema_chars(tool)

    seen_toolset_names: set[str] = set()
    dynamic_pool_chars = 0
    has_dynamic_toolsets = False
    for ts in toolsets:
        if not isinstance(ts, Toolset):
            raise TypeError(f'toolsets items must be Toolset instances; got {type(ts).__name__}.')
        if ts.name in seen_toolset_names:
            raise ValueError(f"Duplicate toolset name: '{ts.name}'.")
        seen_toolset_names.add(ts.name)

        is_dynamic = ts.mode is ToolsetMode.DYNAMIC
        if is_dynamic:
            has_dynamic_toolsets = True
        always_visible_names = frozenset(ts.always_visible) if is_dynamic else frozenset()

        for tool in ts.tools:
            if not isinstance(tool, Tool):
                raise TypeError(
                    f"Toolset '{ts.name}' tools items must be Tool instances; got {type(tool).__name__}."
                )
            if tool.name in seen_tool_names:
                raise ValueError(
                    f"Duplicate tool name '{tool.name}' across tools and toolset '{ts.name}'."
                )
            seen_tool_names.add(tool.name)
            schema_chars = estimate_tool_schema_chars(tool)
            if not is_dynamic or tool.name in always_visible_names:
                base_chars += schema_chars
            else:
                dynamic_pool_chars += schema_chars

    return base_chars, dynamic_pool_chars, has_dynamic_toolsets


def _group_projected_messages(projected: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition projected initial messages into chronological turn groups matching runtime `_group_model_messages`."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in projected:
        if msg.get('role') == 'user' and current:
            groups.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        groups.append(current)
    return groups


@dataclass(frozen=True, slots=True)
class PreflightEstimate:
    """
    Synchronous zero-I/O pre-flight context and heuristic cost estimate for a candidate agent run.

    CONTRACT: three semantic modes — (1) static parity: with no dynamic toolsets, `fits_context` /
    `overflow_code` / char counts match the first runtime `t='step'` exactly; (2) dynamic
    `always_visible` baseline: `fits_context` reflects the baseline only (see
    `'fits_context_uses_always_visible_baseline'` in `assumptions`), not arbitrary resolver output;
    (3) heuristic costs: token/cost fields derive from `chars_per_token_used` (see
    `'token_and_cost_estimates_use_chars_per_token_heuristic'`), not a billing ceiling. See
    `docs/manual.md#pre-flight-estimation-agentserviceestimate--estimate_preflight_cost`.
    """

    fits_context: bool
    overflow_code: str | None
    has_dynamic_toolsets: bool
    system_chars: int
    window_chars: int
    base_tool_schema_chars: int
    dynamic_pool_schema_chars: int
    max_step1_input_chars: int
    max_step_input_chars: int
    dropped_msgs: int
    multimodal_parts: int
    estimated_in_tokens: int
    estimated_min_input_cost: float
    estimated_max_first_step_cost: float
    estimated_upper_bound_cost: float
    chars_per_token_used: float
    assumptions: tuple[str, ...]


def estimate_preflight_cost(
        system_prompt: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        context_limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        tariff: TariffRates | None = None,
        budget_limits: BudgetLimits | None = None,
        policy: AgentPolicy | None = None,
        max_output_tokens_per_step: int | None = None,
        tools: Sequence[Tool] = (),
        toolsets: Sequence[Toolset] = (),
        base_tool_schema_chars: int | None | Unset = UNSET,
        dynamic_pool_schema_chars: int | None | Unset = UNSET,
        has_dynamic_toolsets: bool | None = None,
        max_attachment_bytes: int | None | Unset = UNSET,
) -> PreflightEstimate:
    """
    Synchronously estimate context fit, trimming impact, and heuristic token/cost bounds with zero I/O.

    CONTRACT: pure and synchronous — never invokes async resolvers, copies binary buffers, computes
    SHA-256 digests, or writes traces; uses the same budget ceiling, schema serializer, message sizing,
    and turn-group selector as the runtime. `base_tool_schema_chars` / `dynamic_pool_schema_chars`
    must be supplied together: both `UNSET` computes them from `tools`/`toolsets` (mutually
    exclusive with those args), both `None` means unavailable external-runner schemas, both non-negative
    `int` are used verbatim. See `docs/manual.md#pre-flight-estimation-agentserviceestimate--estimate_preflight_cost`.
    """
    if not isinstance(system_prompt, str):
        raise TypeError(f'system_prompt must be a str; got {type(system_prompt).__name__}.')

    if not isinstance(context_limits, ContextLimits):
        raise TypeError(
            f'context_limits must be a ContextLimits instance; got {type(context_limits).__name__}.'
        )

    if tariff is not None and not isinstance(tariff, TariffRates):
        raise TypeError(f'tariff must be a TariffRates instance or None; got {type(tariff).__name__}.')

    if budget_limits is not None and not isinstance(budget_limits, BudgetLimits):
        raise TypeError(
            f'budget_limits must be a BudgetLimits instance or None; got {type(budget_limits).__name__}.'
        )

    if policy is not None and not isinstance(policy, AgentPolicy):
        raise TypeError(f'policy must be an AgentPolicy instance or None; got {type(policy).__name__}.')

    if max_output_tokens_per_step is not None:
        validate_positive_int(max_output_tokens_per_step, label='max_output_tokens_per_step')

    if has_dynamic_toolsets is not None and not isinstance(has_dynamic_toolsets, bool):
        raise TypeError(
            f'has_dynamic_toolsets must be a bool or None; got {type(has_dynamic_toolsets).__name__}.'
        )

    schema_unavailable = False
    if base_tool_schema_chars is UNSET and dynamic_pool_schema_chars is UNSET:
        resolved_base_chars, resolved_dyn_chars, computed_has_dyn = compute_toolset_schema_chars(
            tools,
            toolsets,
        )
        if has_dynamic_toolsets is not None and has_dynamic_toolsets != computed_has_dyn:
            raise ValueError(
                f'has_dynamic_toolsets={has_dynamic_toolsets} conflicts with supplied toolsets '
                f'(computed {computed_has_dyn}).'
            )
        resolved_has_dyn = computed_has_dyn
    else:
        if tools or toolsets:
            raise ValueError(
                'Pass either tools/toolsets or precomputed '
                'base_tool_schema_chars/dynamic_pool_schema_chars, not both.'
            )
        if base_tool_schema_chars is UNSET or dynamic_pool_schema_chars is UNSET:
            raise ValueError(
                'base_tool_schema_chars and dynamic_pool_schema_chars must both be provided together '
                '(cannot mix UNSET with an explicit value).'
            )
        if base_tool_schema_chars is None or dynamic_pool_schema_chars is None:
            if base_tool_schema_chars is not None or dynamic_pool_schema_chars is not None:
                raise ValueError(
                    'base_tool_schema_chars and dynamic_pool_schema_chars cannot mix None with an explicit int.'
                )
            resolved_base_chars = 0
            resolved_dyn_chars = 0
            resolved_has_dyn = False if has_dynamic_toolsets is None else has_dynamic_toolsets
            schema_unavailable = True
        else:
            validate_non_negative_int(base_tool_schema_chars, label='base_tool_schema_chars')
            validate_non_negative_int(dynamic_pool_schema_chars, label='dynamic_pool_schema_chars')
            resolved_base_chars = base_tool_schema_chars
            resolved_dyn_chars = dynamic_pool_schema_chars
            if has_dynamic_toolsets is None:
                resolved_has_dyn = resolved_dyn_chars > 0
            else:
                if not has_dynamic_toolsets and resolved_dyn_chars > 0:
                    raise ValueError(
                        'dynamic_pool_schema_chars must be 0 when has_dynamic_toolsets is False.'
                    )
                resolved_has_dyn = has_dynamic_toolsets

    effective_max_attachment_bytes = (
        context_limits.max_attachment_bytes
        if max_attachment_bytes is UNSET
        else max_attachment_bytes
    )
    projected = project_initial_messages_for_sizing(
        messages,
        max_attachment_bytes=effective_max_attachment_bytes,
    )

    max_step_input_chars = context_limits.max_estimated_chars - context_limits.reserved_output_chars
    system_chars = len(system_prompt.strip())
    cpt = context_limits.chars_per_token

    assumptions: list[str] = []
    if schema_unavailable:
        assumptions.append('tool_schema_chars_unavailable_for_external_runner')
    if resolved_has_dyn:
        assumptions.append('fits_context_uses_always_visible_baseline')
    assumptions.append('token_and_cost_estimates_use_chars_per_token_heuristic')
    if tariff is None:
        assumptions.append('tariff_not_configured')

    try:
        effective_system, history_budget = prepare_context(
            system_prompt,
            None,
            limits=context_limits,
            tool_schema_chars=resolved_base_chars,
        )
        groups = _group_projected_messages(projected)
        group_stats: list[tuple[int, int]] = []
        group_multimodal: list[int] = []
        for group in groups:
            char_size = sum(estimate_message_size(msg, limits=context_limits) for msg in group)
            mm_parts = sum(count_message_multimodal_parts(msg) for msg in group)
            group_stats.append((len(group), char_size))
            group_multimodal.append(mm_parts)

        keep = select_context_groups(
            group_stats,
            max_messages=context_limits.max_messages,
            history_budget_chars=history_budget,
        )
    except ContextOverflow as exc:
        return PreflightEstimate(
            fits_context=False,
            overflow_code=exc.code,
            has_dynamic_toolsets=resolved_has_dyn,
            system_chars=system_chars,
            window_chars=0,
            base_tool_schema_chars=resolved_base_chars,
            dynamic_pool_schema_chars=resolved_dyn_chars,
            max_step1_input_chars=0,
            max_step_input_chars=max_step_input_chars,
            dropped_msgs=0,
            multimodal_parts=0,
            estimated_in_tokens=0,
            estimated_min_input_cost=0.0,
            estimated_max_first_step_cost=0.0,
            estimated_upper_bound_cost=0.0,
            chars_per_token_used=cpt,
            assumptions=tuple(assumptions),
        )

    kept_messages: list[dict[str, Any]] = []
    for idx in sorted(keep):
        kept_messages.extend(groups[idx])

    window_chars = sum(group_stats[idx][1] for idx in keep)
    dropped_msgs = sum(group_stats[idx][0] for idx in range(len(groups)) if idx not in keep)
    multimodal_parts = sum(group_multimodal[idx] for idx in keep)
    if multimodal_parts > 0:
        assumptions.append('multimodal_parts_weighted_by_multimodal_part_weight')

    baseline_step1_chars = len(effective_system) + window_chars + resolved_base_chars
    max_step1_input_chars = min(
        max_step_input_chars,
        baseline_step1_chars + resolved_dyn_chars,
    )
    estimated_in_tokens = int(baseline_step1_chars / cpt)

    if tariff is None:
        estimated_min_input_cost = 0.0
        estimated_max_first_step_cost = 0.0
        estimated_upper_bound_cost = 0.0
    else:
        baseline_window = AgentContextWindow(
            system=effective_system,
            messages=kept_messages,
            dropped_msgs=dropped_msgs,
            window_chars=window_chars,
            tool_schema_chars=resolved_base_chars,
            multimodal_parts=multimodal_parts,
        )
        estimated_min_input_cost = estimate_window_min_input_cost(
            baseline_window,
            tariff=tariff,
            limits=context_limits,
        )

        max_in_rate = _max_input_rate(tariff)
        max_out_rate = _max_output_rate(tariff)

        if max_output_tokens_per_step is not None:
            per_step_out_cap = max_output_tokens_per_step
        else:
            per_step_out_cap = math.ceil(context_limits.reserved_output_chars / cpt)
            assumptions.append('per_step_output_tokens_derived_from_reserved_output_chars')

        step1_max_in_tokens = math.ceil(max_step1_input_chars / cpt)
        step1_out_tokens = (
            min(per_step_out_cap, budget_limits.max_tokens)
            if budget_limits is not None
            else per_step_out_cap
        )
        estimated_max_first_step_cost = (
                                                step1_max_in_tokens * max_in_rate + step1_out_tokens * max_out_rate
                                        ) / _TOKENS_PER_MILLION

        if budget_limits is None:
            assumptions.append('upper_bound_assumes_single_step_without_budget_limits')
            estimated_upper_bound_cost = estimated_max_first_step_cost
        else:
            include_finalizer = (
                policy.finalize_on_max_steps and not policy.fail_closed_on_budget
                if policy is not None
                else True
            )
            later_calls = (budget_limits.max_steps - 1) + (1 if include_finalizer else 0)
            total_calls = 1 + later_calls
            total_max_in_tokens = step1_max_in_tokens + later_calls * math.ceil(max_step_input_chars / cpt)
            total_max_out_tokens = min(total_calls * per_step_out_cap, budget_limits.max_tokens)
            estimated_upper_bound_cost = (
                                                 total_max_in_tokens * max_in_rate + total_max_out_tokens * max_out_rate
                                         ) / _TOKENS_PER_MILLION

    return PreflightEstimate(
        fits_context=True,
        overflow_code=None,
        has_dynamic_toolsets=resolved_has_dyn,
        system_chars=len(effective_system),
        window_chars=window_chars,
        base_tool_schema_chars=resolved_base_chars,
        dynamic_pool_schema_chars=resolved_dyn_chars,
        max_step1_input_chars=max_step1_input_chars,
        max_step_input_chars=max_step_input_chars,
        dropped_msgs=dropped_msgs,
        multimodal_parts=multimodal_parts,
        estimated_in_tokens=estimated_in_tokens,
        estimated_min_input_cost=estimated_min_input_cost,
        estimated_max_first_step_cost=estimated_max_first_step_cost,
        estimated_upper_bound_cost=estimated_upper_bound_cost,
        chars_per_token_used=cpt,
        assumptions=tuple(assumptions),
    )
