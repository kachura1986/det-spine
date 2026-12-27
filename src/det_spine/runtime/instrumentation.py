"""Per-run ``WrapperModel`` instrumentation and external-agent validation for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings
from pydantic_ai.tools import ToolDefinition

from .._context import get_current_run_id
from .._utils import UNKNOWN_TOOL_PLACEHOLDER, is_non_empty_str
from ..context import ContextLimits, ContextOverflow
from ..context.context_window import AgentContextWindow, estimate_message_size
from ..domain import (
    MIN_EXPECTED_TOKENS,
    IncompleteReason,
    Reply,
    StepStartedEvent,
    TariffRates,
    TerminationReason,
    ToolCall,
    emit_agent_event,
)
from ..tools import ToolRegistry
from ..tools.errors import unknown_tool_result, validation_error_result
from ._internal import (
    _DET_SPINE_TOOLSET_ATTR,
    _DISCARDED_RESPONSE_FLAG,
    _emit_paired_tool_events,
    _merge_termination_reason,
    _TerminationAbort,
)
from .deps import PydanticRunDeps
from .history import ensure_system_instructions, prepare_model_history
from .output import (
    extract_response_usage,
    format_observation,
    log_internal_exception,
    normalize_model_response,
    validate_output,
)
from .retry import RetryFailure, execute_with_retry

logger = logging.getLogger(__name__)

_DISCARDED_RESPONSE_SENTINEL: Final[str] = '__det_spine_discarded__'
_DET_SPINE_CONFIGURED_ATTR: Final[str] = '_det_spine_configured'
_TOKENS_PER_MILLION: Final[float] = 1_000_000.0


def _estimate_tool_definition_chars(tool_def: ToolDefinition) -> int:
    """Approximate serialized character weight of a single visible ``ToolDefinition``."""
    payload = {
        'name': tool_def.name,
        'description': tool_def.description,
        'parameters_json_schema': tool_def.parameters_json_schema,
        'strict': tool_def.strict,
    }
    try:
        return len(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), default=str))
    except (TypeError, ValueError):
        return len(repr(payload))


def estimate_preflight_min_cost(
        context_window: AgentContextWindow,
        *,
        tariff: TariffRates,
        limits: ContextLimits,
) -> float:
    """
    Estimate an approximate pre-flight input cost for ``context_window`` using character heuristics.

    CONTRACT: heuristic approximation covering input text, multimodal weights, recorded ``tool_calls``, and
    visible tool JSON schemas (excludes completion tokens). Divides estimated characters by
    :attr:`~det_spine.context.ContextLimits.chars_per_token` and truncates to an integer token count (see
    :class:`~det_spine.context.ContextLimits` for workload tuning); may overestimate on long repetitive ASCII
    sequences where BPE merges repeated characters into fewer tokens.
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

    min_input_rate = tariff.input_cost_per_million
    if tariff.cached_input_cost_per_million is not None:
        min_input_rate = min(min_input_rate, tariff.cached_input_cost_per_million)
    if tariff.cache_write_cost_per_million is not None:
        min_input_rate = min(min_input_rate, tariff.cache_write_cost_per_million)

    return (estimated_in_tokens * min_input_rate) / _TOKENS_PER_MILLION


def _discarded_model_response(response: ModelResponse) -> ModelResponse:
    """
    Return a flagged placeholder ``ModelResponse`` that routes to ``validate_output`` and is excluded from history.

    CONTRACT: PydanticAI skips ``output_validator`` on empty ``TextPart`` responses and would otherwise execute
    truncated tool calls or short-circuit with ``OutputTokenLimitExceeded`` before ``truncation_limit``. Replacing
    ``parts`` with ``_DISCARDED_RESPONSE_SENTINEL`` and clearing ``finish_reason`` forces ``validate_output``
    (``ModelRetry``), while setting ``_DISCARDED_RESPONSE_FLAG`` in ``provider_details`` marks the placeholder for
    exclusion from canonical history and subsequent model requests (see ADR 0005,
    ``docs/adr/0005-pydantic-ai-integration-contract.md``).
    """
    details: dict[str, Any] = (
        dict(response.provider_details)
        if isinstance(response.provider_details, Mapping)
        else {}
    )
    details[_DISCARDED_RESPONSE_FLAG] = True
    return replace(
        response,
        parts=[TextPart(content=_DISCARDED_RESPONSE_SENTINEL)],
        finish_reason=None,
        provider_details=details,
    )


class InstrumentedModel(WrapperModel):
    """
    Per-run ``WrapperModel`` enforcing ``det_spine`` budgets, retries, no-progress guards, and PII-minimized
    ``Trace`` records.

    CONTRACT: wraps a single run's ``Model`` for the duration of that run to perform pre-flight context
    preparation and budget checks, bounded transient retries, usage accounting and tracing, incomplete/empty
    and fan-out response guards, and unmanaged tool-call auditing.
    """

    def __init__(self, wrapped: Model, deps: PydanticRunDeps) -> None:
        super().__init__(wrapped)
        self._deps = deps
        self._tool_def_chars_cache: dict[str, tuple[ToolDefinition, int]] = {}

    def _estimate_visible_tool_schemas_chars(self, function_tools: Sequence[ToolDefinition]) -> int:
        """Compute cumulative serialized character weight of ``function_tools``, memoized per run by value."""
        total = 0
        cache = self._tool_def_chars_cache
        for tool_def in function_tools:
            cached = cache.get(tool_def.name)
            if cached is not None and cached[0] == tool_def:
                total += cached[1]
                continue
            chars = _estimate_tool_definition_chars(tool_def)
            cache[tool_def.name] = (tool_def, chars)
            total += chars
        return total

    def _prepare_step_context(
            self,
            messages: list[ModelMessage],
            model_request_parameters: ModelRequestParameters | None = None,
    ) -> tuple[list[ModelMessage], AgentContextWindow]:
        """
        Enforce pre-flight step/time/token/cost budgets, trim history, and attach effective system instructions.

        CONTRACT: injects ``budget.soft_warning()`` at most once per run (gated by
        ``deps.progress.budget_warning_emitted``) as a trailing ``[observation]`` ``UserPromptPart`` on the active
        request rather than mutating ``system_prompt``. Keeping the effective system prompt and ``system_hash``
        invariant across all regular steps preserves provider prefix caching and post-mortem JSONL trace diffing (while
        ``finalize_after_max_steps`` still places ``FINALIZE_ANCHOR`` in system instructions for its single tool-less
        synthesis call). Accounts for serialized visible ``function_tools`` schemas from ``model_request_parameters``
        when computing both history headroom and pre-flight cost. Pre-flight checks run in strict
        ``time -> tokens -> cost`` order; ``remaining_cost <= 0.0`` is enforced whenever ``budget.remaining_cost()``
        is finite (``max_cost > 0``), while the heuristic cost lower bound runs only when ``tariff is not None``.
        """
        deps = self._deps
        budget = deps.budget
        progress = deps.progress

        if not budget.can_start_step():
            raise _TerminationAbort(TerminationReason.BUDGET_STEPS)

        tail_observation: str | None = None
        if not progress.budget_warning_emitted:
            raw_warning = budget.soft_warning()
            if raw_warning is not None:
                progress.budget_warning_emitted = True
                tail_observation = format_observation(raw_warning)

        tool_schema_chars = (
            self._estimate_visible_tool_schemas_chars(model_request_parameters.function_tools)
            if model_request_parameters is not None
            else 0
        )

        try:
            trimmed_messages, context_window = prepare_model_history(
                messages,
                system_prompt=deps.task.system_prompt,
                tail_observation=tail_observation,
                limits=deps.llm.context_limits,
                tool_schema_chars=tool_schema_chars,
                binary_hash_cache=deps.binary_hash_cache,
                tool_trim_cache=deps.tool_trim_cache,
            )
        except ContextOverflow as exc:
            logger.info(
                'Context overflow: %s (step=%s): %s',
                exc.code,
                budget.steps,
                str(exc),
                extra={'run_id': get_current_run_id(), 'step': budget.steps},
            )
            deps.trace.error(
                step=budget.steps,
                kind='context_overflow',
                message=exc.code,
                latency_ms=0,
                budget=budget,
            )
            raise _TerminationAbort(TerminationReason.CONTEXT_OVERFLOW) from exc

        if budget.remaining_seconds() <= 0:
            raise _TerminationAbort(TerminationReason.BUDGET_TIME)

        if budget.remaining_tokens() < MIN_EXPECTED_TOKENS:
            logger.info(
                'Preflight token check failed | step=%s | remaining=%s | min=%s',
                budget.steps,
                budget.remaining_tokens(),
                MIN_EXPECTED_TOKENS,
                extra={'run_id': get_current_run_id(), 'step': budget.steps, 'error_code': 'preflight_tokens'},
            )
            deps.trace.error(
                step=budget.steps,
                kind='preflight_tokens',
                message='budget_tokens',
                latency_ms=0,
                budget=budget,
            )
            raise _TerminationAbort(TerminationReason.BUDGET_TOKENS)

        tariff = deps.llm.tariff
        remaining_cost = budget.remaining_cost()
        if not math.isinf(remaining_cost):
            estimated_min_cost = (
                estimate_preflight_min_cost(
                    context_window,
                    tariff=tariff,
                    limits=deps.llm.context_limits,
                )
                if tariff is not None
                else 0.0
            )
            over_estimate = tariff is not None and estimated_min_cost > remaining_cost
            if remaining_cost <= 0.0 or over_estimate:
                logger.info(
                    'Preflight cost check failed | step=%s | remaining=%.6f | estimated_min=%.6f',
                    budget.steps,
                    remaining_cost,
                    estimated_min_cost,
                    extra={'run_id': get_current_run_id(), 'step': budget.steps, 'error_code': 'preflight_cost'},
                )
                deps.trace.error(
                    step=budget.steps,
                    kind='preflight_cost',
                    message='budget_cost',
                    latency_ms=0,
                    budget=budget,
                )
                raise _TerminationAbort(TerminationReason.BUDGET_COST)

        prepared_messages = ensure_system_instructions(
            trimmed_messages,
            context_window.system,
            force=True,
        )
        return prepared_messages, context_window

    async def _request_with_retry(
            self,
            prepared_messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelResponse, int]:
        """Execute the wrapped model request with per-call timeout and configured transient retries."""
        deps = self._deps
        budget = deps.budget
        llm = deps.llm

        async def _before_attempt() -> None:
            budget.steps += 1
            if deps.event_sink is not None:
                await emit_agent_event(
                    deps.event_sink,
                    StepStartedEvent(
                        run_id=deps.trace.run_id,
                        agent_name=deps.trace.agent_name,
                        step=budget.steps,
                    ),
                )

        def _on_retry(exc: Exception, latency_ms: int) -> None:
            deps.trace.error(
                step=budget.steps,
                kind='llm_transient',
                message=type(exc).__name__,
                latency_ms=latency_ms,
                budget=budget,
            )
            deps.trace.error(
                step=budget.steps + 1,
                kind='llm_retry',
                message=type(exc).__name__,
                latency_ms=latency_ms,
                budget=budget,
            )

        outcome = await execute_with_retry(
            lambda effective_settings: self.wrapped.request(
                prepared_messages,
                effective_settings,
                model_request_parameters,
            ),
            model=self.wrapped,
            base_settings=model_settings,
            budget=budget,
            retry_settings=llm.retry_settings,
            request_timeout_seconds=llm.request_timeout_seconds,
            provider=llm.provider,
            log_prefix='LLM request',
            before_attempt=_before_attempt,
            can_retry_extra=budget.can_start_step,
            on_retry=_on_retry,
        )

        if isinstance(outcome, RetryFailure):
            # budget_exhausted: wall-clock expired before attempt start / during backoff (step unstarted, budget.steps
            # not incremented, so skip trace.error); budget_time: expired after step start (records trace.error below)
            if outcome.kind == 'budget_exhausted':
                raise _TerminationAbort(TerminationReason.BUDGET_TIME)

            err_message = type(outcome.exc).__name__ if outcome.exc is not None else outcome.kind
            deps.trace.error(
                step=budget.steps,
                kind=outcome.kind,
                message=err_message,
                latency_ms=outcome.latency_ms,
                budget=budget,
            )
            if outcome.kind == 'budget_time':
                raise _TerminationAbort(TerminationReason.BUDGET_TIME) from outcome.exc
            if outcome.kind == 'llm_timeout':
                raise _TerminationAbort(TerminationReason.LLM_TIMEOUT) from outcome.exc

            raise _TerminationAbort(TerminationReason.LLM_ERROR) from outcome.exc

        return outcome.value, outcome.latency_ms

    def _record_usage_and_trace(
            self,
            raw_response: ModelResponse,
            context_window: AgentContextWindow,
            latency_ms: int,
            model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelResponse, Reply, list[ToolCall]]:
        """Account for LLM usage, normalize the response, emit ``Trace.step``, and enforce post-step budgets."""
        deps = self._deps
        budget = deps.budget
        llm = deps.llm

        try:
            usage = extract_response_usage(
                raw_response,
                tariff=llm.tariff,
                strict_usage=llm.strict_usage,
            )
            budget.record_llm(usage.in_tokens, usage.out_tokens, usage.cost)
        except Exception as acc_exc:
            log_internal_exception('Failed to record LLM usage.', acc_exc, step=budget.steps)
            deps.trace.error(
                step=budget.steps,
                kind='llm_error',
                message=type(acc_exc).__name__,
                latency_ms=latency_ms,
                budget=budget,
            )
            raise _TerminationAbort(TerminationReason.LLM_ERROR) from acc_exc

        try:
            cleaned_response, cleaned_text, tool_calls, incomplete_reason = normalize_model_response(raw_response)
            reply = Reply(
                text=cleaned_text,
                tool_calls=tool_calls,
                model=getattr(raw_response, 'model_name', None) or self.wrapped.model_name,
                in_tokens=usage.in_tokens,
                out_tokens=usage.out_tokens,
                cached_tokens=usage.cached_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cost=usage.cost,
                incomplete_reason=incomplete_reason,
            )
        except Exception as norm_exc:
            log_internal_exception('Failed to normalize LLM response.', norm_exc, step=budget.steps)
            deps.trace.error(
                step=budget.steps,
                kind='llm_error',
                message=type(norm_exc).__name__,
                latency_ms=latency_ms,
                budget=budget,
            )
            raise _TerminationAbort(TerminationReason.LLM_ERROR) from norm_exc

        known_tools = {t.name for t in model_request_parameters.function_tools}
        try:
            deps.trace.step(
                budget.steps,
                context_window.messages,
                reply,
                budget,
                latency_ms,
                system_prompt=context_window.system,
                known_tools=known_tools,
                dropped_msgs=context_window.dropped_msgs,
                window_chars=context_window.window_chars,
                tool_schema_chars=context_window.tool_schema_chars,
            )
        except Exception as trace_exc:  # noqa: BLE001
            log_internal_exception('Failed to write step trace.', trace_exc, step=budget.steps)

        exceeded = budget.exceeded_without_steps()
        if exceeded is not None:
            candidate: str | None = None
            if (
                    not deps.policy.fail_closed_on_budget
                    and incomplete_reason is None
                    and not tool_calls
                    and cleaned_text.strip()
            ):
                candidate = cleaned_text
            deps.progress.last_text_candidate = candidate
            raise _TerminationAbort(exceeded, answer=candidate)

        return cleaned_response, reply, tool_calls

    def _handle_no_progress(
            self,
            cleaned_response: ModelResponse,
            reply: Reply,
            tool_calls: list[ToolCall],
    ) -> ModelResponse | None:
        """Handle incomplete, fan-out-exceeded, or empty model replies, returning a discarded placeholder or ``None`` on progress."""
        deps = self._deps
        budget = deps.budget
        progress = deps.progress

        if reply.incomplete_reason is not None:
            progress.last_text_candidate = None
            reason_val = reply.incomplete_reason.value
            if reply.incomplete_reason is IncompleteReason.MAX_OUTPUT_TOKENS:
                progress.truncation_steps_since_progress += 1
            elif reply.incomplete_reason is not IncompleteReason.CONTENT_FILTER:
                progress.consecutive_no_progress_steps += 1
            logger.warning(
                'Incomplete LLM response discarded | step=%s | model=%s | in_tokens=%s | out_tokens=%s | '
                'reasoning_tokens=%s | incomplete_reason=%s | tool_calls=%s | consecutive_no_progress_steps=%s | '
                'truncation_steps_since_progress=%s',
                budget.steps,
                reply.model,
                reply.in_tokens,
                reply.out_tokens,
                reply.reasoning_tokens,
                reason_val,
                len(tool_calls),
                progress.consecutive_no_progress_steps,
                progress.truncation_steps_since_progress,
                extra={'run_id': get_current_run_id(), 'step': budget.steps, 'incomplete_reason': reason_val},
            )
            if reply.incomplete_reason is IncompleteReason.CONTENT_FILTER:
                raise _TerminationAbort(TerminationReason.CONTENT_FILTER)

            if reply.incomplete_reason is IncompleteReason.MAX_OUTPUT_TOKENS:
                if progress.truncation_steps_since_progress > deps.policy.truncation_limit:
                    raise _TerminationAbort(TerminationReason.OUTPUT_TRUNCATED)

                obs = (
                    'Previous response was truncated at max_output_tokens and discarded. '
                    'Rewrite the complete response much more concisely, or issue fewer/smaller tool calls.'
                )
                if reply.reasoning_tokens > 0 and not reply.text.strip():
                    obs += ' Keep internal reasoning brief so tokens remain for the final response.'
            else:
                if progress.consecutive_no_progress_steps > deps.policy.empty_limit:
                    raise _TerminationAbort(TerminationReason.NO_PROGRESS)
                obs = (
                    f'Previous response was incomplete ({reason_val}) and discarded. '
                    'Provide a complete, concise final answer or choose a tool.'
                )
            progress.pending_retry_observation = format_observation(obs)
            return _discarded_model_response(cleaned_response)

        max_calls = deps.policy.max_tool_calls_per_step
        if max_calls is not None and len(tool_calls) > max_calls:
            progress.last_text_candidate = None
            progress.consecutive_no_progress_steps += 1
            logger.warning(
                'Tool fan-out exceeded | step=%s | model=%s | tool_calls=%s | max_tool_calls_per_step=%s | '
                'consecutive_no_progress_steps=%s',
                budget.steps,
                reply.model,
                len(tool_calls),
                max_calls,
                progress.consecutive_no_progress_steps,
                extra={'run_id': get_current_run_id(), 'step': budget.steps, 'error_code': 'tool_fanout_exceeded'},
            )
            deps.trace.error(
                step=budget.steps,
                kind='tool_fanout_exceeded',
                message='max_tool_calls_per_step',
                latency_ms=0,
                budget=budget,
            )
            if progress.consecutive_no_progress_steps > deps.policy.empty_limit:
                raise _TerminationAbort(TerminationReason.NO_PROGRESS)

            progress.pending_retry_observation = format_observation(
                f'Too many tool calls in one step ({len(tool_calls)} > {max_calls}). '
                f'Issue at most {max_calls} tool calls per step.'
            )
            return _discarded_model_response(cleaned_response)

        if not tool_calls and not reply.text.strip():
            progress.last_text_candidate = None
            progress.consecutive_no_progress_steps += 1
            logger.warning(
                'Empty LLM response | step=%s | model=%s | in_tokens=%s | out_tokens=%s | '
                'reasoning_tokens=%s | consecutive_no_progress_steps=%s',
                budget.steps,
                reply.model,
                reply.in_tokens,
                reply.out_tokens,
                reply.reasoning_tokens,
                progress.consecutive_no_progress_steps,
                extra={'run_id': get_current_run_id(), 'step': budget.steps},
            )
            if progress.consecutive_no_progress_steps > deps.policy.empty_limit:
                raise _TerminationAbort(TerminationReason.NO_PROGRESS)

            progress.pending_retry_observation = format_observation(
                'Empty response. Choose a tool or provide a final answer.'
            )
            return _discarded_model_response(cleaned_response)

        progress.consecutive_no_progress_steps = 0
        progress.truncation_steps_since_progress = 0
        progress.pending_retry_observation = None
        return None

    async def _audit_unmanaged_tool_calls(
            self,
            tool_calls: list[ToolCall],
            model_request_parameters: ModelRequestParameters,
    ) -> None:
        """Validate tool call envelopes and enforce ``repeat_limit``, tracing, and lifecycle events for unknown or non-dict calls."""
        deps = self._deps
        budget = deps.budget
        tools = deps.tools
        progress = deps.progress

        if not all(
                is_non_empty_str(c.get('id')) and is_non_empty_str(c.get('name'))
                for c in tool_calls
        ):
            progress.last_text_candidate = None
            logger.error(
                'LLM returned malformed tool call envelope | step=%s',
                budget.steps,
                extra={'run_id': get_current_run_id(), 'step': budget.steps, 'error_code': 'malformed_tool_call'},
            )
            deps.trace.error(
                step=budget.steps,
                kind='llm_error',
                message='malformed_tool_call',
                latency_ms=0,
                budget=budget,
            )
            raise _TerminationAbort(TerminationReason.LLM_ERROR)

        registered_tools = {tool_def.name for tool_def in model_request_parameters.function_tools}
        available_tools = ', '.join(sorted(registered_tools))
        for call in tool_calls:
            is_registered = call['name'] in registered_tools
            # Non-dict arguments (malformed JSON, arrays, scalars) are rejected by PydanticAI before
            # reaching _make_tool_handler(**kwargs), so enforce repeat_limit and tracing here
            if is_registered and isinstance(call.get('arguments'), dict):
                continue

            fp = ToolRegistry.fingerprint(call)
            count = tools.action_counts.get(fp, 0) + 1
            tools.action_counts[fp] = count

            if count > deps.policy.repeat_limit:
                tools.has_tool_results = True
                progress.termination_reason = _merge_termination_reason(
                    progress.termination_reason,
                    TerminationReason.REPEATED_ACTION,
                )
                raise _TerminationAbort(progress.termination_reason)

            err_result = (
                validation_error_result(
                    'Invalid tool arguments structure.',
                    "The 'arguments' field must be an object with named fields.",
                )
                if is_registered
                else unknown_tool_result(call['name'], available_tools)
            )
            deps.trace.tool(budget.steps, call, err_result, 0)
            tools.has_tool_results = True

            if deps.event_sink is not None:
                event_tool_name = call['name'] if is_registered else UNKNOWN_TOOL_PLACEHOLDER
                await _emit_paired_tool_events(
                    deps,
                    step=budget.steps,
                    tool_call_id=call['id'],
                    tool_name=event_tool_name,
                    result=err_result,
                )

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        prepared_messages, context_window = self._prepare_step_context(messages, model_request_parameters)
        raw_response, latency_ms = await self._request_with_retry(
            prepared_messages,
            model_settings,
            model_request_parameters,
        )
        cleaned_response, reply, tool_calls = self._record_usage_and_trace(
            raw_response,
            context_window,
            latency_ms,
            model_request_parameters,
        )

        discarded = self._handle_no_progress(cleaned_response, reply, tool_calls)
        if discarded is not None:
            return discarded

        if tool_calls:
            self._deps.progress.last_text_candidate = None
            await self._audit_unmanaged_tool_calls(tool_calls, model_request_parameters)
            self._deps.tools.tool_call_order = {}
            for idx, call in enumerate(tool_calls):
                self._deps.tools.tool_call_order.setdefault(call['id'], (self._deps.budget.steps, idx))
        else:
            self._deps.progress.last_text_candidate = reply.text if reply.text.strip() else None

        return cleaned_response


def task_instructions(ctx: RunContext[PydanticRunDeps]) -> str:
    """Inject ``Task.system_prompt`` into every model request regardless of ``message_history``."""
    return ctx.deps.task.system_prompt.strip()


def mark_agent_configured(agent: Agent[Any, str]) -> None:
    """Record that ``agent`` already has ``det_spine`` instructions and output validator hooks."""
    setattr(agent, _DET_SPINE_CONFIGURED_ATTR, True)


def _validate_external_agent(agent: Agent[Any, str]) -> None:
    """Reject external ``Agent`` instances carrying unmanaged output validators or tools/toolsets."""
    if getattr(agent, '_output_validators', None):
        raise ValueError(
            'External Agent must not define custom output_validators; '
            'pass final-answer verifiers via Task.postcondition or AgentService(..., postcondition=...).'
        )

    fn_toolset = getattr(agent, '_function_toolset', None)
    fn_tools = getattr(fn_toolset, 'tools', None)
    has_unmanaged_fn_tools = bool(fn_tools)

    has_unmanaged_toolsets = False
    for attr in ('_user_toolsets', '_dynamic_toolsets', '_cap_toolsets'):
        toolsets = getattr(agent, attr, None)
        if toolsets and any(not getattr(ts, _DET_SPINE_TOOLSET_ATTR, False) for ts in toolsets):
            has_unmanaged_toolsets = True
            break

    if has_unmanaged_fn_tools or has_unmanaged_toolsets:
        raise ValueError(
            'External Agent must not register unmanaged tools or toolsets; '
            'register tools via ToolRegistry and build_pydantic_runner.'
        )


def ensure_agent_configured(agent: Agent[Any, str]) -> None:
    """Validate an external ``Agent`` and idempotently attach ``task_instructions`` and ``validate_output``."""
    if getattr(agent, _DET_SPINE_CONFIGURED_ATTR, False):
        return

    _validate_external_agent(agent)
    agent.instructions(task_instructions)
    agent.output_validator(validate_output)
    mark_agent_configured(agent)
