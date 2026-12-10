import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart

from .._context import get_current_run_id
from .._utils import strip_reasoning_tags
from ..domain import (
    IncompleteReason,
    TariffRates,
    TerminationReason,
    ToolCall,
    evaluate_postcondition,
    resolve_postcondition_name,
)
from ._internal import _PostconditionAbort, _TerminationAbort
from .deps import PydanticRunDeps
from .history import tool_call_from_part

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedUsage:
    """Validated token counts and estimated cost extracted from a ``ModelResponse``."""

    in_tokens: int
    out_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    cost: float


def format_observation(text: str) -> str:
    """Format a harness observation with the ``[observation]`` semantic prefix."""
    return f'[observation] {text}'


def elapsed_ms(t0: float) -> int:
    """Return elapsed time in whole milliseconds since monotonic timestamp ``t0``."""
    return int((time.monotonic() - t0) * 1000)


def log_internal_exception(message: str, exc: Exception, step: int | None = None) -> None:
    """Log an internal exception with full ``exc_info`` to standard logging (never JSONL trace)."""
    logger.error(
        '%s | step=%s',
        message,
        step,
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={'run_id': get_current_run_id(), 'step': step},
    )


def _validate_token_count(value: Any, *, label: str) -> int:
    """Validate that a raw token count is ``None`` (treated as 0) or a non-negative strict ``int``."""
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{label} must be a non-negative int.')
    return value


def _validate_cost(value: Any) -> float:
    """Validate that a raw cost value is a non-negative finite number (excluding ``bool`` and strings)."""
    if isinstance(value, bool) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError('cost must be a non-negative finite number.')
    try:
        cost = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('cost must be a non-negative finite number.') from exc
    if not math.isfinite(cost) or cost < 0:
        raise ValueError('cost must be a non-negative finite number.')
    return cost


def extract_response_usage(
        response: ModelResponse,
        *,
        tariff: TariffRates | None = None,
        strict_usage: bool = False,
) -> ExtractedUsage:
    """
    Extract and strictly validate token counts and cost from a ``ModelResponse``.

    CONTRACT: when ``strict_usage=True``, fails closed with ``ValueError`` if ``response.usage`` is missing, either
    input or output token count is ``None``, or both ``in_tokens`` and ``out_tokens`` are ``0`` (catching gateway
    responses where PydanticAI defaults omitted usage to ``RequestUsage(0, 0)``).
    """
    usage = response.usage

    raw_in = getattr(usage, 'input_tokens', None)
    if raw_in is None:
        raw_in = getattr(usage, 'request_tokens', None)
    in_tokens = _validate_token_count(raw_in, label='in_tokens')

    raw_out = getattr(usage, 'output_tokens', None)
    if raw_out is None:
        raw_out = getattr(usage, 'response_tokens', None)
    out_tokens = _validate_token_count(raw_out, label='out_tokens')

    if strict_usage and (
            usage is None
            or raw_in is None
            or raw_out is None
            or (in_tokens == 0 and out_tokens == 0)
    ):
        raise ValueError('LLM response is missing valid token usage statistics (strict_usage=True).')

    details = getattr(usage, 'details', None)

    # Native RequestUsage fields may default to 0 when custom gateways populate only usage.details;
    # validate native fields first (fail-closed) and fall back to details when native value is 0
    cached_tokens = _validate_token_count(getattr(usage, 'cache_read_tokens', None), label='cached_tokens')
    if cached_tokens == 0 and isinstance(details, Mapping):
        cached_tokens = _validate_token_count(details.get('cached_tokens'), label='cached_tokens')

    cache_write_tokens = _validate_token_count(
        getattr(usage, 'cache_write_tokens', None),
        label='cache_write_tokens',
    )
    if cache_write_tokens == 0 and isinstance(details, Mapping):
        raw_cache_write = details.get('cache_write_tokens')
        if raw_cache_write is None:
            raw_cache_write = details.get('cache_creation_input_tokens')
        cache_write_tokens = _validate_token_count(raw_cache_write, label='cache_write_tokens')

    reasoning_tokens = _validate_token_count(
        getattr(usage, 'output_reasoning_tokens', None),
        label='reasoning_tokens',
    )
    if reasoning_tokens == 0 and isinstance(details, Mapping):
        reasoning_tokens = _validate_token_count(details.get('reasoning_tokens'), label='reasoning_tokens')

    if tariff is not None:
        cost = tariff.calculate_cost(
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
        )
    else:
        cost = 0.0
        cost_fn = getattr(response, 'cost', None)
        if callable(cost_fn):
            try:
                price_calc = cost_fn()
                total_price = getattr(price_calc, 'total_price', None)
            except Exception:  # noqa: BLE001
                total_price = None
            if total_price is not None:
                cost = _validate_cost(total_price)

    cost = _validate_cost(cost)
    return ExtractedUsage(
        in_tokens=in_tokens,
        out_tokens=out_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        cost=cost,
    )


def normalize_model_response(
        response: ModelResponse,
) -> tuple[ModelResponse, str, list[ToolCall], IncompleteReason | None]:
    """
    Strip ``<reasoning>``/``<think>`` blocks from ``ModelResponse`` text and extract normalized metadata.

    Returns:
        Tuple ``(cleaned_response, cleaned_text, tool_calls, incomplete_reason)``.
    """
    raw_text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []

    for part in response.parts:
        if isinstance(part, TextPart):
            raw_text_chunks.append(part.content)
        elif isinstance(part, ToolCallPart):
            tool_calls.append(tool_call_from_part(part))

    raw_text = ''.join(raw_text_chunks)
    cleaned_text = strip_reasoning_tags(raw_text)

    finish_reason = getattr(response, 'finish_reason', None)
    if finish_reason == 'length':
        incomplete_reason: IncompleteReason | None = IncompleteReason.MAX_OUTPUT_TOKENS
    elif finish_reason == 'content_filter':
        incomplete_reason = IncompleteReason.CONTENT_FILTER
    elif finish_reason == 'error':
        incomplete_reason = IncompleteReason.ERROR
    else:
        provider_details = getattr(response, 'provider_details', None)
        raw_finish_reason = (
            provider_details.get('finish_reason')
            if isinstance(provider_details, Mapping)
            else None
        )
        incomplete_reason = IncompleteReason.UNKNOWN if raw_finish_reason == 'incomplete' else None

    non_text_parts: list[Any] = []
    first_text_pos: int | None = None

    for part in response.parts:
        if isinstance(part, TextPart):
            if first_text_pos is None:
                first_text_pos = len(non_text_parts)
        else:
            non_text_parts.append(part)

    if cleaned_text or not tool_calls:
        # Strict providers require ThinkingPart blocks to precede TextPart blocks
        after_thinking_pos = max(
            (idx + 1 for idx, part in enumerate(non_text_parts) if isinstance(part, ThinkingPart)),
            default=0,
        )
        insert_pos = (
            max(first_text_pos, after_thinking_pos)
            if first_text_pos is not None
            else after_thinking_pos
        )
        non_text_parts.insert(insert_pos, TextPart(content=cleaned_text))

    cleaned_response = replace(response, parts=non_text_parts)
    return cleaned_response, cleaned_text, tool_calls, incomplete_reason


def validate_output(ctx: RunContext[PydanticRunDeps], answer: str) -> str:
    """
    Validate candidate final answers against pending retry observations and ``Task.postcondition``.

    CONTRACT: preserves the candidate answer via ``_PostconditionAbort`` if the postcondition callable raises,
    and via ``_TerminationAbort(TerminationReason.POSTCONDITION_FAILED, answer=...)`` when retries exceed
    ``policy.postcondition_limit``.
    """
    deps = ctx.deps
    progress = deps.progress

    if progress.pending_retry_observation is not None:
        observation = progress.pending_retry_observation
        progress.pending_retry_observation = None
        raise ModelRetry(observation)

    cleaned_answer = strip_reasoning_tags(answer)

    if deps.task.postcondition is None:
        return cleaned_answer

    budget = deps.budget
    rule = resolve_postcondition_name(deps.task.postcondition, deps.task.postcondition_name)
    retries = progress.postcondition_attempts
    attempt = retries + 1
    postcondition_limit = deps.policy.postcondition_limit
    remaining_retries = budget.remaining_steps()
    if postcondition_limit is not None:
        remaining_retries = min(remaining_retries, max(0, postcondition_limit - retries))

    t0 = time.monotonic()
    try:
        ok, note = evaluate_postcondition(deps.task.postcondition, cleaned_answer)
    except Exception as exc:
        latency_ms = elapsed_ms(t0)
        log_internal_exception('Postcondition verification failed.', exc, step=budget.steps)
        deps.trace.postcondition_error(
            step=budget.steps,
            rule=rule,
            attempt=attempt,
            retries=retries,
            remaining_retries=remaining_retries,
            exc=exc,
            latency_ms=latency_ms,
            budget=budget,
        )
        progress.postcondition_attempts = attempt
        raise _PostconditionAbort(cleaned_answer) from exc

    latency_ms = elapsed_ms(t0)
    progress.postcondition_attempts = attempt

    deps.trace.postcondition(
        step=budget.steps,
        rule=rule,
        status='passed' if ok else 'failed',
        attempt=attempt,
        retries=retries,
        remaining_retries=remaining_retries,
        note=note,
        latency_ms=latency_ms,
        budget=budget,
    )

    if ok:
        return cleaned_answer

    if postcondition_limit is not None and retries >= postcondition_limit:
        raise _TerminationAbort(TerminationReason.POSTCONDITION_FAILED, answer=cleaned_answer)

    progress.last_text_candidate = None
    observation = format_observation(f'Postcondition not satisfied: {note}')
    if not budget.can_start_step():
        if (
                not deps.policy.fail_closed_on_budget
                and deps.policy.finalize_on_max_steps
                and deps.tools.has_tool_results
        ):
            progress.pending_postcondition_observation = observation
        raise _TerminationAbort(TerminationReason.BUDGET_STEPS)

    raise ModelRetry(observation)
