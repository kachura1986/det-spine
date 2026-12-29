"""Usage extraction, response normalization, and postcondition output validation for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, NoReturn, cast

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart

from .._context import get_current_run_id
from .._utils import strip_reasoning_tags, validate_non_negative_int
from ..domain import (
    IncompleteReason,
    Postcondition,
    PostconditionCheckedEvent,
    TariffRates,
    TerminationReason,
    ToolCall,
    emit_agent_event,
    evaluate_postcondition,
    evaluate_postcondition_async,
    resolve_postcondition_name,
    unpack_postcondition,
)
from ..domain.postcondition import parse_structured_json
from ._internal import _is_budget_time_expired, _PostconditionAbort, _TerminationAbort
from .deps import PydanticRunDeps
from .history import is_discarded_model_response, tool_call_from_part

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
    """Format a runtime observation with the ``[observation]`` semantic prefix."""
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
    validate_non_negative_int(value, label=label)

    return cast(int, value)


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

    cache_write_tokens = _validate_token_count(getattr(usage, 'cache_write_tokens', None), label='cache_write_tokens')
    if cache_write_tokens == 0 and isinstance(details, Mapping):
        raw_cache_write = details.get('cache_write_tokens')
        if raw_cache_write is None:
            raw_cache_write = details.get('cache_creation_input_tokens')
        cache_write_tokens = _validate_token_count(raw_cache_write, label='cache_write_tokens')

    reasoning_tokens = _validate_token_count(getattr(usage, 'output_reasoning_tokens', None), label='reasoning_tokens')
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
            except LookupError:
                total_price = None
            except Exception:
                logger.debug(
                    'Failed to compute fallback model cost via response.cost().',
                    exc_info=True,
                    extra={'run_id': get_current_run_id()},
                )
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


async def _record_postcondition_error(
        *,
        deps: PydanticRunDeps,
        rule: str,
        attempt: int,
        retries: int,
        remaining_retries: int,
        cleaned_answer: str,
        exc: Exception,
        t0: float,
        log_message: str = 'Postcondition verification failed.',
) -> _PostconditionAbort:
    """Log, trace, emit event for a postcondition error, update attempt count, and build ``_PostconditionAbort``."""
    budget = deps.budget
    latency_ms = elapsed_ms(t0)
    log_internal_exception(log_message, exc, step=budget.steps)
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
    deps.progress.postcondition_attempts = attempt
    if deps.event_sink is not None:
        await emit_agent_event(
            deps.event_sink,
            PostconditionCheckedEvent(
                run_id=deps.trace.run_id,
                agent_name=deps.trace.agent_name,
                step=budget.steps,
                rule=rule,
                status='error',
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                duration_ms=latency_ms,
            ),
        )
    return _PostconditionAbort(cleaned_answer)


def _handle_verification_failure(
        *,
        deps: PydanticRunDeps,
        candidate_answer: str,
        observation_body: str,
        postcondition_limit: int | None,
        retries: int,
) -> NoReturn:
    """
    Shared fail path for ``output_schema`` / ``postcondition`` rejections within one step attempt.

    CONTRACT: preserves the single-attempt semantics of the former inline postcondition tail —
    ``POSTCONDITION_FAILED`` when prior retries reach ``postcondition_limit``, a deferred
    ``pending_postcondition_observation`` + ``BUDGET_STEPS`` abort when no step can start and
    finalization is allowed, otherwise ``ModelRetry`` with the formatted observation.
    """
    if postcondition_limit is not None and retries >= postcondition_limit:
        raise _TerminationAbort(TerminationReason.POSTCONDITION_FAILED, answer=candidate_answer)

    deps.progress.last_text_candidate = None
    observation = format_observation(observation_body)
    budget = deps.budget
    if not budget.can_start_step():
        if (
                not deps.policy.fail_closed_on_budget
                and deps.policy.finalize_on_max_steps
                and deps.tools.has_tool_results
        ):
            deps.progress.pending_postcondition_observation = observation
        raise _TerminationAbort(TerminationReason.BUDGET_STEPS)

    raise ModelRetry(observation)


async def validate_output(ctx: RunContext[PydanticRunDeps], answer: str) -> str:
    """
    Validate candidate final answers against ``Task.output_schema`` and ``Task.postcondition``.

    CONTRACT: strips reasoning tags via ``strip_reasoning_tags(answer)`` before verification. When
    ``task.output_schema`` is set, the cleaned answer is parsed fail-closed via
    :func:`~det_spine.domain.postcondition.parse_structured_json` under rule
    ``output_schema:<name>``; on success the canonical JSON (``sort_keys=True``) becomes the candidate
    handed to the optional domain ``postcondition`` within the same step attempt, and the parsed dict is
    stored in ``progress.last_parsed_data`` only after every configured rule passes. Supports synchronous
    callables, async callables, and :class:`~det_spine.domain.PostconditionSpec`. Async verifiers run under nested
    ``asyncio.timeout(budget.remaining_seconds())`` and optional ``asyncio.timeout(spec.timeout_seconds)`` scopes to
    distinguish run wall-clock exhaustion (``_TerminationAbort(TerminationReason.BUDGET_TIME)`` with ``answer=None``),
    individual rule timeout, and internal ``TimeoutError`` raised by the verifier itself. Preserves the cleaned
    candidate answer via ``_PostconditionAbort`` on any verifier exception, invalid return shape, or rule timeout, and
    via ``_TerminationAbort(TerminationReason.POSTCONDITION_FAILED, answer=...)`` when prior retries reach
    ``policy.postcondition_limit`` (``retries >= policy.postcondition_limit``). When a failed check has no remaining
    steps (``not budget.can_start_step()``), stores the formatted observation in ``pending_postcondition_observation``
    for finalization (when ``not fail_closed_on_budget``, ``finalize_on_max_steps``, and ``has_tool_results`` hold)
    and raises ``_TerminationAbort(TerminationReason.BUDGET_STEPS)`` instead of ``ModelRetry``.
    """
    deps = ctx.deps
    progress = deps.progress
    progress.last_parsed_data = None

    if progress.pending_retry_observation is not None:
        observation = progress.pending_retry_observation
        progress.pending_retry_observation = None
        raise ModelRetry(observation)

    messages = getattr(ctx, 'messages', None)
    if messages and is_discarded_model_response(messages[-1]):
        logger.error(
            'Discarded placeholder response reached validate_output without pending retry observation | step=%s',
            deps.budget.steps,
            extra={
                'run_id': get_current_run_id() or deps.trace.run_id,
                'step': deps.budget.steps,
                'error_code': 'discarded_response_leak',
            },
        )
        deps.trace.error(
            step=deps.budget.steps,
            kind='llm_error',
            message='discarded_response_leak',
            latency_ms=0,
            budget=deps.budget,
        )
        raise _TerminationAbort(TerminationReason.LLM_ERROR)

    cleaned_answer = strip_reasoning_tags(answer)

    output_schema = deps.task.output_schema
    postcondition = deps.task.postcondition
    if output_schema is None and postcondition is None:
        return cleaned_answer

    budget = deps.budget
    retries = progress.postcondition_attempts
    attempt = retries + 1
    postcondition_limit = deps.policy.postcondition_limit
    remaining_retries = budget.remaining_steps()
    if postcondition_limit is not None:
        remaining_retries = min(remaining_retries, max(0, postcondition_limit - retries))

    canonical_data: dict[str, Any] | None = None
    candidate_for_postcondition = cleaned_answer

    if output_schema is not None:
        schema_rule = f"output_schema:{deps.task.output_schema_name or output_schema.__name__}"
        t0 = time.monotonic()
        try:
            parsed = parse_structured_json(cleaned_answer, output_schema)
        except Exception as exc:
            raise await _record_postcondition_error(
                deps=deps,
                rule=schema_rule,
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                cleaned_answer=cleaned_answer,
                exc=exc,
                t0=t0,
                log_message='Output schema verification failed.',
            ) from exc
        schema_ms = elapsed_ms(t0)

        if parsed[0] is True:
            _, canonical_data, candidate_for_postcondition = cast(
                tuple[Literal[True], dict[str, Any], str],
                parsed,
            )
            schema_note = 'ok'
            schema_status: Literal['passed', 'failed'] = 'passed'
        else:
            schema_note = cast(tuple[Literal[False], str], parsed)[1]
            schema_status = 'failed'

        progress.postcondition_attempts = attempt
        deps.trace.postcondition(
            step=budget.steps,
            rule=schema_rule,
            status=schema_status,
            attempt=attempt,
            retries=retries,
            remaining_retries=remaining_retries,
            note=schema_note,
            latency_ms=schema_ms,
            budget=budget,
        )
        if deps.event_sink is not None:
            await emit_agent_event(
                deps.event_sink,
                PostconditionCheckedEvent(
                    run_id=deps.trace.run_id,
                    agent_name=deps.trace.agent_name,
                    step=budget.steps,
                    rule=schema_rule,
                    status=schema_status,
                    attempt=attempt,
                    retries=retries,
                    remaining_retries=remaining_retries,
                    duration_ms=schema_ms,
                ),
            )

        if schema_status == 'failed':
            _handle_verification_failure(
                deps=deps,
                candidate_answer=cleaned_answer,
                observation_body=f'Output schema not satisfied: {schema_note}',
                postcondition_limit=postcondition_limit,
                retries=retries,
            )

        if postcondition is None:
            progress.last_parsed_data = canonical_data
            return candidate_for_postcondition

    assert postcondition is not None
    rule = resolve_postcondition_name(postcondition, deps.task.postcondition_name)

    verifier_fn, spec_timeout, is_async = unpack_postcondition(postcondition)

    if not is_async:
        t0 = time.monotonic()
        try:
            ok, note = evaluate_postcondition(cast(Postcondition, verifier_fn), candidate_for_postcondition)
        except Exception as exc:
            raise await _record_postcondition_error(
                deps=deps,
                rule=rule,
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                cleaned_answer=candidate_for_postcondition,
                exc=exc,
                t0=t0,
            ) from exc
    else:
        remaining = budget.remaining_seconds()
        if remaining <= 0:
            raise _TerminationAbort(TerminationReason.BUDGET_TIME)

        budget_cm: asyncio.Timeout | None = None
        spec_cm: asyncio.Timeout | None = None
        t0 = time.monotonic()
        try:
            async with asyncio.timeout(remaining) as budget_cm:
                if spec_timeout is not None:
                    async with asyncio.timeout(spec_timeout) as spec_cm:
                        ok, note = await evaluate_postcondition_async(verifier_fn, candidate_for_postcondition)
                else:
                    ok, note = await evaluate_postcondition_async(verifier_fn, candidate_for_postcondition)
        except TimeoutError as exc:
            latency_ms = elapsed_ms(t0)
            if _is_budget_time_expired(budget_cm, budget):
                deps.trace.error(
                    step=budget.steps,
                    kind='budget_time',
                    message=type(exc).__name__,
                    latency_ms=latency_ms,
                    budget=budget,
                )
                raise _TerminationAbort(TerminationReason.BUDGET_TIME) from exc

            log_message = (
                'Postcondition verification timed out.'
                if spec_cm is not None and spec_cm.expired()
                else 'Postcondition verification failed.'
            )
            raise await _record_postcondition_error(
                deps=deps,
                rule=rule,
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                cleaned_answer=candidate_for_postcondition,
                exc=exc,
                t0=t0,
                log_message=log_message,
            ) from exc
        except Exception as exc:
            raise await _record_postcondition_error(
                deps=deps,
                rule=rule,
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                cleaned_answer=candidate_for_postcondition,
                exc=exc,
                t0=t0,
            ) from exc

    latency_ms = elapsed_ms(t0)
    progress.postcondition_attempts = attempt

    status: Literal['passed', 'failed'] = 'passed' if ok else 'failed'
    deps.trace.postcondition(
        step=budget.steps,
        rule=rule,
        status=status,
        attempt=attempt,
        retries=retries,
        remaining_retries=remaining_retries,
        note=note,
        latency_ms=latency_ms,
        budget=budget,
    )
    if deps.event_sink is not None:
        await emit_agent_event(
            deps.event_sink,
            PostconditionCheckedEvent(
                run_id=deps.trace.run_id,
                agent_name=deps.trace.agent_name,
                step=budget.steps,
                rule=rule,
                status=status,
                attempt=attempt,
                retries=retries,
                remaining_retries=remaining_retries,
                duration_ms=latency_ms,
            ),
        )

    if ok:
        if canonical_data is not None:
            progress.last_parsed_data = canonical_data
        return candidate_for_postcondition

    _handle_verification_failure(
        deps=deps,
        candidate_answer=candidate_for_postcondition,
        observation_body=f'Postcondition not satisfied: {note}',
        postcondition_limit=postcondition_limit,
        retries=retries,
    )
