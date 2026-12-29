"""Post-``max_steps`` synthesis and deterministic fallback helpers for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import logging
import math
from collections.abc import Sequence
from typing import Any, Final

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters

from .._context import get_current_run_id
from ..context import ContextOverflow
from ..context.preflight import estimate_window_min_input_cost
from ..domain import MIN_EXPECTED_TOKENS, Finalization, FinalizingEvent, Reply, emit_agent_event
from .deps import PydanticRunDeps
from .history import ensure_system_instructions, messages_to_canonical_history, prepare_model_history
from .models import resolve_model_settings
from .output import extract_response_usage, log_internal_exception, normalize_model_response
from .retry import RetryFailure, execute_with_retry

logger = logging.getLogger(__name__)

FINALIZE_ANCHOR: Final[str] = (
    'You have reached the final step. Provide the best final answer now using '
    'the information already collected. Do not call any tools.'
)

_FINALIZE_OUTPUT_SCHEMA_SUFFIX: Final[str] = (
    ' Respond strictly with a single raw JSON object matching the required output schema, '
    'without markdown fences or surrounding commentary.'
)

_CANCELLED_TOOL_CALL_CONTENT: Final[str] = 'Tool call was not executed because the step limit was reached.'


def _close_unpaired_tool_calls(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """
    Append synthetic ``ToolReturnPart`` entries for any ``ToolCallPart`` lacking a matching tool response.

    CONTRACT: preserves the OpenAI Responses API pairing invariant (every ``function_call`` must have a
    corresponding ``function_call_output`` with the same ``call_id``) when a tool batch or step aborts
    before all tool results are recorded in ``captured``.
    """
    closed_ids: set[str] = set()
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if isinstance(part, (ToolReturnPart, RetryPromptPart)):
                call_id = part.tool_call_id
                if isinstance(call_id, str) and call_id.strip():
                    closed_ids.add(call_id)

    synthetic_returns: list[ToolReturnPart] = []
    for msg in messages:
        if not isinstance(msg, ModelResponse):
            continue
        for resp_part in msg.parts:
            if not isinstance(resp_part, ToolCallPart):
                continue
            call_id = resp_part.tool_call_id
            if not isinstance(call_id, str) or not call_id.strip() or call_id in closed_ids:
                continue
            tool_name = (
                resp_part.tool_name
                if isinstance(resp_part.tool_name, str) and resp_part.tool_name
                else 'unknown'
            )
            synthetic_returns.append(
                ToolReturnPart(
                    tool_name=tool_name,
                    content=_CANCELLED_TOOL_CALL_CONTENT,
                    tool_call_id=call_id,
                )
            )
            closed_ids.add(call_id)

    result: list[ModelMessage] = list(messages)
    if synthetic_returns:
        result.append(ModelRequest(parts=synthetic_returns))

    return result


def deterministic_fallback(history: Sequence[dict[str, Any]], last_tool_ok: str | None) -> str | None:
    """Build a fallback answer from last_tool_ok, or from the last tool error if none succeeded."""
    if last_tool_ok is not None:
        return (
            'The model could not produce a final answer within the step limit. Here is the most recent tool result:\n'
            f'{last_tool_ok}'
        )

    # No successful tool result: by elimination the last tool message must be an error (real or synthetic)
    for msg in reversed(history):
        if msg.get('role') != 'tool':
            continue

        content = msg.get('content') or ''

        return (
            'The model could not produce a final answer within the step limit. The last tool call failed:\n'
            f'{content}'
        )

    return None


def fallback_only(
        *,
        deps: PydanticRunDeps,
        captured: Sequence[ModelMessage],
        message: str,
        latency_ms: int = 0,
) -> tuple[str | None, Finalization]:
    """Emit ``finalization_fallback`` and build a deterministic answer from tool results."""
    canonical_history = messages_to_canonical_history(
        captured,
        binary_hash_cache=deps.binary_hash_cache,
    )
    if not canonical_history and deps.tools.has_tool_results:
        canonical_history = [{'role': 'tool', 'content': deps.tools.last_tool_ok or ''}]

    deps.trace.error(
        step=deps.budget.steps,
        kind='finalization_fallback',
        message=message,
        latency_ms=latency_ms,
        budget=deps.budget,
    )
    answer = deterministic_fallback(canonical_history, deps.tools.last_tool_ok)
    return answer, (Finalization.FALLBACK if answer is not None else Finalization.NONE)


async def finalize_after_max_steps(
        *,
        base_model: Model,
        deps: PydanticRunDeps,
        captured: Sequence[ModelMessage],
) -> tuple[str | None, Finalization]:
    """
    Perform one bounded tool-less synthesis call after ``max_steps``; fall back deterministically on failure.

    CONTRACT: does not increment ``budget.steps``, emits :class:`~det_spine.domain.FinalizingEvent`, checks remaining
    wall-clock, ``MIN_EXPECTED_TOKENS``, and finite remaining cost (including pre-flight minimum input cost when
    ``deps.llm.tariff`` is configured), closes any unpaired ``ToolCallPart`` before trimming, clamps per-call
    ``max_tokens`` to ``budget.remaining_tokens()``, retries transient failures according to
    ``deps.llm.retry_settings``, records ``trace.finalize`` on success (plus ``finalization_overrun`` if
    cost/tokens/time crossed limits), and emits exactly one ``finalization_fallback`` event on fallback. This is the
    only call site that may bypass ``Budget.can_start_step()``.
    """
    budget = deps.budget
    llm = deps.llm
    pending_observation = deps.progress.pending_postcondition_observation
    deps.progress.pending_postcondition_observation = None

    if deps.event_sink is not None:
        await emit_agent_event(
            deps.event_sink,
            FinalizingEvent(
                run_id=deps.trace.run_id,
                agent_name=deps.trace.agent_name,
                step=budget.steps,
            ),
        )

    remaining_cost = budget.remaining_cost()
    if (
            budget.remaining_seconds() <= 0
            or budget.remaining_tokens() < MIN_EXPECTED_TOKENS
            or (not math.isinf(remaining_cost) and remaining_cost <= 0.0)
    ):
        return fallback_only(deps=deps, captured=captured, message='budget_exhausted')

    candidate_messages: list[ModelMessage] = _close_unpaired_tool_calls(captured)
    if pending_observation is not None:
        # Attach via RetryFeedbackPart so the active turn stays pinned as the trailing group
        candidate_messages.append(
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content=pending_observation,
                        retry=RetryInfo(cause='model_retry'),
                    )
                ]
            )
        )

    finalize_warning = (
        f'{FINALIZE_ANCHOR}{_FINALIZE_OUTPUT_SCHEMA_SUFFIX}'
        if deps.task.output_schema is not None
        else FINALIZE_ANCHOR
    )

    try:
        trimmed_messages, context_window = prepare_model_history(
            candidate_messages,
            system_prompt=deps.task.system_prompt,
            warning=finalize_warning,
            limits=llm.context_limits,
            binary_hash_cache=deps.binary_hash_cache,
            tool_trim_cache=deps.tool_trim_cache,
        )
    except ContextOverflow as exc:
        logger.info(
            'Finalization context overflow: %s (step=%s): %s',
            exc.code,
            budget.steps,
            str(exc),
            extra={'run_id': get_current_run_id(), 'step': budget.steps},
        )
        return fallback_only(deps=deps, captured=captured, message='context_overflow')

    if not math.isinf(remaining_cost) and llm.tariff is not None:
        estimated_min_cost = estimate_window_min_input_cost(
            context_window,
            tariff=llm.tariff,
            limits=llm.context_limits,
        )
        if estimated_min_cost > remaining_cost:
            logger.info(
                'Finalization preflight cost check failed | step=%s | remaining=%.6f | estimated_min=%.6f',
                budget.steps,
                remaining_cost,
                estimated_min_cost,
                extra={'run_id': get_current_run_id(), 'step': budget.steps, 'error_code': 'preflight_cost'},
            )
            return fallback_only(deps=deps, captured=captured, message='budget_exhausted')

    finalize_messages = ensure_system_instructions(trimmed_messages, context_window.system, force=True)
    request_params = ModelRequestParameters(function_tools=[], allow_text_output=True)

    def _on_retry(exc: Exception, latency_ms: int) -> None:
        deps.trace.error(
            step=budget.steps,
            kind='llm_transient',
            message=type(exc).__name__,
            latency_ms=latency_ms,
            budget=budget,
        )
        deps.trace.error(
            step=budget.steps,
            kind='finalization_retry',
            message=type(exc).__name__,
            latency_ms=latency_ms,
            budget=budget,
        )

    outcome = await execute_with_retry(
        lambda effective_settings: base_model.request(
            finalize_messages,
            effective_settings,
            request_params,
        ),
        model=base_model,
        base_settings=resolve_model_settings(base_model),
        budget=budget,
        retry_settings=llm.retry_settings,
        request_timeout_seconds=llm.request_timeout_seconds,
        provider=llm.provider,
        log_prefix='Finalization LLM call',
        on_retry=_on_retry,
    )

    if isinstance(outcome, RetryFailure):
        return fallback_only(
            deps=deps,
            captured=captured,
            message=outcome.kind,
            latency_ms=outcome.latency_ms,
        )

    raw_response = outcome.value
    latency_ms = outcome.latency_ms

    try:
        usage = extract_response_usage(
            raw_response,
            tariff=llm.tariff,
            strict_usage=llm.strict_usage,
        )
        budget.record_llm(
            usage.in_tokens,
            usage.out_tokens,
            usage.cost,
            cached_tokens=usage.cached_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        )
    except Exception as acc_exc:  # noqa: BLE001
        log_internal_exception('Failed to record finalization LLM usage.', acc_exc, step=budget.steps)
        return fallback_only(
            deps=deps,
            captured=captured,
            message='accounting_failed',
            latency_ms=latency_ms,
        )

    try:
        _, cleaned_text, tool_calls, incomplete_reason = normalize_model_response(raw_response)

        if incomplete_reason is not None:
            return fallback_only(
                deps=deps,
                captured=captured,
                message='incomplete_reply',
                latency_ms=latency_ms,
            )
        if tool_calls:
            return fallback_only(
                deps=deps,
                captured=captured,
                message='tool_calls_in_reply',
                latency_ms=latency_ms,
            )
        if not cleaned_text.strip():
            return fallback_only(
                deps=deps,
                captured=captured,
                message='empty_reply',
                latency_ms=latency_ms,
            )

        reply = Reply(
            text=cleaned_text,
            tool_calls=[],
            model=getattr(raw_response, 'model_name', None) or base_model.model_name,
            in_tokens=usage.in_tokens,
            out_tokens=usage.out_tokens,
            cached_tokens=usage.cached_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost=usage.cost,
            incomplete_reason=None,
        )
    except Exception as norm_exc:  # noqa: BLE001
        log_internal_exception('Failed to normalize finalization LLM response.', norm_exc, step=budget.steps)
        return fallback_only(
            deps=deps,
            captured=captured,
            message='accounting_failed',
            latency_ms=latency_ms,
        )

    try:
        deps.trace.finalize(
            budget.steps,
            context_window.messages,
            reply,
            budget,
            latency_ms,
            system_prompt=context_window.system,
            known_tools=(),
            dropped_msgs=context_window.dropped_msgs,
            window_chars=context_window.window_chars,
            tool_schema_chars=0,
            multimodal_parts=context_window.multimodal_parts,
        )
    except Exception as trace_exc:  # noqa: BLE001
        log_internal_exception('Failed to write finalize trace.', trace_exc, step=budget.steps)

    overrun = budget.exceeded_without_steps()
    if overrun is not None:
        deps.trace.error(
            step=budget.steps,
            kind='finalization_overrun',
            message=overrun.value,
            latency_ms=latency_ms,
            budget=budget,
        )

    return cleaned_text, Finalization.LLM
