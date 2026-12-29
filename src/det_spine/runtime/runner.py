"""PydanticAI execution runner and builder for ``det_spine.runtime``.

Public symbols in this module are limited to those re-exported in ``det_spine.runtime.__all__``
(:class:`PydanticAgentRunner` and :func:`build_pydantic_runner`). All other helpers in this module
are INTERNAL and excluded from backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

from pydantic_ai import Agent, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, UserContent, UserPromptPart
from pydantic_ai.models import Model, infer_model

from .._context import get_current_run_id
from .._utils import (
    CONSUMER_TIMED_OUT_ATTR,
    is_non_empty_str,
    strip_reasoning_tags,
    validate_non_negative_int,
    validate_positive_finite_number,
)
from ..context import DEFAULT_CONTEXT_LIMITS, ContextLimits, ContextOverflow
from ..context.preflight import compute_toolset_schema_chars
from ..domain import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    AgentPolicy,
    AgentResult,
    Budget,
    EventSink,
    Finalization,
    FinishedEvent,
    RetrySettings,
    RunStartedEvent,
    TariffRates,
    Task,
    TerminationReason,
    ToolFinishedEvent,
    emit_agent_event,
    guard_event_sink,
    validate_event_sink,
    validate_initial_messages,
)
from ..tools import Tool, ToolErrorCode, ToolRegistry, Toolset, ToolsetMode
from ..tracing import Trace
from ._internal import (
    _TERMINATION_REASON_PRIORITY,
    _is_budget_time_expired,
    _PostconditionAbort,
    _TerminationAbort,
)
from .deps import LLMRunConfig, PydanticRunDeps
from .finalizer import finalize_after_max_steps
from .history import adapt_initial_messages, messages_to_canonical_history, prepare_model_history
from .instrumentation import InstrumentedModel, ensure_agent_configured, mark_agent_configured, task_instructions
from .models import infer_provider, resolve_configured_max_tokens, resolve_model_name
from .output import elapsed_ms, log_internal_exception, validate_output
from .toolset import build_registry_toolset

logger = logging.getLogger(__name__)

_DEFAULT_POLICY = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
_TOOLSET_MAX_RETRIES_CEILING: Final[int] = 1_000_000

_EXPECTED_GROUP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    _PostconditionAbort,
    _TerminationAbort,
    UsageLimitExceeded,
    TimeoutError,
    UnexpectedModelBehavior,
    ModelHTTPError,
    AgentRunError,
)


def _compute_retry_limits(max_steps: int, repeat_limit: int) -> tuple[int, int]:
    """Return ``(tool_retries, output_retries)`` keeping ``Budget`` and ``AgentPolicy`` authoritative."""
    tool_retries = max(max_steps * repeat_limit + 2, 8)
    output_retries = max_steps + 1
    return tool_retries, output_retries


def _flatten_group_exceptions(exc: BaseExceptionGroup, out: list[BaseException]) -> None:
    """Collect leaf exceptions from a ``BaseExceptionGroup`` in depth-first order."""
    for item in exc.exceptions:
        if isinstance(item, BaseExceptionGroup):
            _flatten_group_exceptions(item, out)
        else:
            out.append(item)


def _extract_expected_from_group(exc: BaseExceptionGroup) -> BaseException | None:
    """
    Extract the highest-priority known runner/PydanticAI exception from a TaskGroup ``ExceptionGroup``.

    CONTRACT: checks ``_EXPECTED_GROUP_EXCEPTIONS`` in order; when multiple ``_TerminationAbort`` leaves
    appear in the same group (e.g. mixed parallel tool failures), selects the highest-priority reason per
    ``_TERMINATION_REASON_PRIORITY`` (the single source of truth for reason precedence).
    """
    leaves: list[BaseException] = []
    _flatten_group_exceptions(exc, leaves)

    for expected_cls in _EXPECTED_GROUP_EXCEPTIONS:
        matches = [item for item in leaves if isinstance(item, expected_cls)]
        if not matches:
            continue
        if expected_cls is _TerminationAbort:
            return min(
                matches,
                key=lambda item: _TERMINATION_REASON_PRIORITY.get(
                    item.reason,  # type: ignore[attr-defined]
                    len(_TERMINATION_REASON_PRIORITY),
                ),
            )
        return matches[0]

    return None


def build_pydantic_runner(
        *,
        model: Model,
        tools: Sequence[Tool],
        toolsets: Sequence[Toolset] = (),
        registry: ToolRegistry,
        policy: AgentPolicy,
        max_steps: int,
        tariff: TariffRates | None = None,
        strict_usage: bool = False,
        provider: str | None = None,
        context_limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        retry_settings: RetrySettings = DEFAULT_RETRY_SETTINGS,
        sink_timeout_seconds: float | None = DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
) -> 'PydanticAgentRunner':
    """
    Construct a singleton PydanticAI ``Agent`` and wrap it in :class:`PydanticAgentRunner`.

    CONTRACT: called once per configured agent in the composition root (never per ``run()``). Computes
    ``base_tool_schema_chars``, ``dynamic_pool_schema_chars``, and ``has_dynamic_toolsets`` up front via
    ``compute_toolset_schema_chars()`` so :meth:`~det_spine.service.AgentService.estimate` can size prompts
    synchronously with zero I/O. Because the singleton ``FunctionToolset``'s ``max_retries`` caps per-tool
    retries ahead of per-run ``agent.run(..., retries={'tools': ...})`` overrides, ``build_registry_toolset()``
    is constructed with a high static safety ceiling (``max(tool_retries, _TOOLSET_MAX_RETRIES_CEILING)``) so
    per-run ``BudgetLimits.max_steps`` overrides above the startup default are never preempted; authoritative
    step, retry, and anti-loop limits remain enforced by ``Budget`` (``task.budget_limits.max_steps``), per-run
    ``agent.run(..., retries=...)`` (sized via :func:`_compute_retry_limits`), and ``_preflight_tool_call``
    (``action_counts[fp] > policy.repeat_limit``).
    """
    base_tool_schema_chars, dynamic_pool_schema_chars, has_dynamic_toolsets = compute_toolset_schema_chars(
        tools,
        toolsets,
    )
    tool_retries, output_retries = _compute_retry_limits(max_steps, policy.repeat_limit)
    managed_toolsets = (
        [
            build_registry_toolset(
                tools,
                registry,
                max_retries=max(tool_retries, _TOOLSET_MAX_RETRIES_CEILING),
                toolsets=toolsets,
            )
        ]
        if (tools or toolsets)
        else []
    )
    activatable_tools = frozenset(
        tool.name
        for ts in toolsets
        if ts.mode is ToolsetMode.DYNAMIC and ts.deferred
        for tool in ts.tools
    )

    agent: Agent[PydanticRunDeps, str] = Agent(
        model,
        deps_type=PydanticRunDeps,
        output_type=str,
        toolsets=managed_toolsets,
        retries={'tools': tool_retries, 'output': output_retries},
    )
    agent.instructions(task_instructions)
    agent.output_validator(validate_output)
    mark_agent_configured(agent)

    return PydanticAgentRunner(
        agent,
        policy=policy,
        tariff=tariff,
        strict_usage=strict_usage,
        provider=provider,
        context_limits=context_limits,
        request_timeout_seconds=request_timeout_seconds,
        retry_settings=retry_settings,
        activatable_tools=activatable_tools,
        sink_timeout_seconds=sink_timeout_seconds,
        base_tool_schema_chars=base_tool_schema_chars,
        dynamic_pool_schema_chars=dynamic_pool_schema_chars,
        has_dynamic_toolsets=has_dynamic_toolsets,
    )


class PydanticAgentRunner:
    """StreamingAgentRunner adapter over the PydanticAI execution runtime."""

    def __init__(
            self,
            agent: Agent[Any, str],
            *,
            policy: AgentPolicy = _DEFAULT_POLICY,
            tariff: TariffRates | None = None,
            strict_usage: bool = False,
            provider: str | None = None,
            context_limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
            request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
            retry_settings: RetrySettings = DEFAULT_RETRY_SETTINGS,
            activatable_tools: frozenset[str] = frozenset(),
            sink_timeout_seconds: float | None = DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
            base_tool_schema_chars: int | None = None,
            dynamic_pool_schema_chars: int | None = None,
            has_dynamic_toolsets: bool = False,
    ) -> None:
        """
        Initialize the runner around a PydanticAI ``Agent``.

        CONTRACT: validates ``tariff``, ``strict_usage``, ``request_timeout_seconds`` (via :class:`LLMRunConfig`),
        ``sink_timeout_seconds``, and pre-flight tool schema metadata fail-fast before mutating ``agent`` in place
        via ``ensure_agent_configured`` — ``task_instructions`` and ``validate_output`` hooks are attached, and
        agents carrying their own ``output_validators`` or unmanaged toolsets are rejected. External
        ``PydanticAgentRunner(agent)`` instances leave ``base_tool_schema_chars`` and ``dynamic_pool_schema_chars``
        as ``None``, signaling :func:`~det_spine.context.estimate_preflight_cost` to emit
        ``'tool_schema_chars_unavailable_for_external_runner'`` in ``assumptions``.

        Args:
            agent: PydanticAI ``Agent`` instance configured with a ``Model`` (without custom
                ``output_validators`` or unmanaged tools/toolsets).
            policy: Execution limits and guardrails (:class:`~det_spine.domain.AgentPolicy`).
            tariff: Optional per-million token billing schedule (:class:`~det_spine.domain.TariffRates`).
            strict_usage: When True, fail closed if a model response omits valid token usage statistics
                (see :func:`~det_spine.runtime.output.extract_response_usage`).
            provider: Optional explicit provider identifier (e.g. ``'openai'``) for retry classification
                (see :class:`~det_spine.config.ModelSettings`); when ``None``, inferred automatically via
                :func:`~det_spine.runtime.models.infer_provider`.
            context_limits: Context window trimming, heuristic cost, and attachment byte limits.
            request_timeout_seconds: Per-call LLM request timeout in seconds (bounded by ``BudgetLimits.max_seconds``).
            retry_settings: Transient LLM retry policy (:class:`~det_spine.domain.RetrySettings`).
            activatable_tools: Tool names from deferred dynamic toolsets eligible for side-channel
                activation via ``ToolOutput.activate_tools``.
            sink_timeout_seconds: Optional per-event timeout in seconds enforced on unguarded ``event_sink``
                deliveries in :meth:`run_streaming` (defaults to :data:`DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`;
                ``None`` disables the per-event timeout).
            base_tool_schema_chars: Optional precomputed character weight of always-visible tool schemas
                (populated by :func:`build_pydantic_runner`; ``None`` for external runners).
            dynamic_pool_schema_chars: Optional precomputed character weight of remaining unique tools in
                connected dynamic toolsets (populated by :func:`build_pydantic_runner`; ``None`` for external
                runners).
            has_dynamic_toolsets: Whether the runner is configured with at least one ``ToolsetMode.DYNAMIC``
                toolset.

        Raises:
            TypeError: If ``tariff`` is neither a :class:`TariffRates` instance nor ``None``,
                ``strict_usage`` is not a ``bool``, or ``has_dynamic_toolsets`` is not a ``bool``.
            ValueError: If ``request_timeout_seconds``, ``sink_timeout_seconds``, ``base_tool_schema_chars``,
                or ``dynamic_pool_schema_chars`` is invalid, if only one schema size is ``None``, if
                ``dynamic_pool_schema_chars`` is positive while ``has_dynamic_toolsets`` is ``False``, or if
                ``agent`` carries unmanaged hooks/tools.
        """
        llm_config = LLMRunConfig(
            tariff=tariff,
            strict_usage=strict_usage,
            provider=provider,
            context_limits=context_limits,
            request_timeout_seconds=request_timeout_seconds,
            retry_settings=retry_settings,
        )
        if sink_timeout_seconds is not None:
            validate_positive_finite_number(sink_timeout_seconds, label='sink_timeout_seconds')
        if not isinstance(has_dynamic_toolsets, bool):
            raise TypeError(
                f'has_dynamic_toolsets must be a bool; got {type(has_dynamic_toolsets).__name__}.'
            )
        if base_tool_schema_chars is not None:
            validate_non_negative_int(base_tool_schema_chars, label='base_tool_schema_chars')
        if dynamic_pool_schema_chars is not None:
            validate_non_negative_int(dynamic_pool_schema_chars, label='dynamic_pool_schema_chars')
        if (base_tool_schema_chars is None) != (dynamic_pool_schema_chars is None):
            raise ValueError(
                'base_tool_schema_chars and dynamic_pool_schema_chars must both be ints or both be None.'
            )
        if not has_dynamic_toolsets and dynamic_pool_schema_chars not in (None, 0):
            raise ValueError(
                'dynamic_pool_schema_chars must be 0 or None when has_dynamic_toolsets is False.'
            )
        ensure_agent_configured(agent)
        self._agent = agent
        self._policy = policy
        self._llm_config = llm_config
        self._activatable_tools = frozenset(activatable_tools)
        self._sink_timeout_seconds = sink_timeout_seconds
        self._base_tool_schema_chars = base_tool_schema_chars
        self._dynamic_pool_schema_chars = dynamic_pool_schema_chars
        self._has_dynamic_toolsets = has_dynamic_toolsets

    @property
    def max_attachment_bytes(self) -> int | None:
        """Cumulative attachment byte ceiling configured via ``context_limits``, or ``None`` if uncapped."""
        return self._llm_config.context_limits.max_attachment_bytes

    @property
    def sink_timeout_seconds(self) -> float | None:
        """Per-event timeout in seconds applied to user ``EventSink`` deliveries, or ``None`` if uncapped."""
        return self._sink_timeout_seconds

    @property
    def context_limits(self) -> ContextLimits:
        """Configured :class:`~det_spine.context.ContextLimits` used for context trimming and pre-flight estimates."""
        return self._llm_config.context_limits

    @property
    def tariff(self) -> TariffRates | None:
        """Configured :class:`~det_spine.domain.TariffRates` schedule, or ``None`` when unset."""
        return self._llm_config.tariff

    @property
    def policy(self) -> AgentPolicy:
        """Configured :class:`~det_spine.domain.AgentPolicy` governing retries and finalization."""
        return self._policy

    @property
    def configured_max_tokens(self) -> int | None:
        """Configured per-call ``max_tokens`` from ``self._agent.model`` without invoking ``infer_model()``, or ``None``."""
        model = self._agent.model
        if not isinstance(model, Model):
            return None
        return resolve_configured_max_tokens(model)

    @property
    def base_tool_schema_chars(self) -> int | None:
        """Precomputed character weight of always-visible tool schemas, or ``None`` for external runners."""
        return self._base_tool_schema_chars

    @property
    def dynamic_pool_schema_chars(self) -> int | None:
        """Precomputed character weight of remaining dynamic tool schemas, or ``None`` for external runners."""
        return self._dynamic_pool_schema_chars

    @property
    def has_dynamic_toolsets(self) -> bool:
        """Whether this runner is configured with at least one dynamic toolset."""
        return self._has_dynamic_toolsets

    @property
    def model_name(self) -> str | None:
        """Configured model identifier from ``self._agent.model`` without invoking ``infer_model()``, or ``None``."""
        model = self._agent.model
        if model is None:
            return None
        if isinstance(model, str):
            return model if is_non_empty_str(model) else None
        return resolve_model_name(model)

    def _resolve_base_model(self) -> Model:
        if self._agent.model is None:
            raise RuntimeError('PydanticAgentRunner requires an Agent configured with a model.')
        if isinstance(self._agent.model, Model):
            return self._agent.model

        return infer_model(self._agent.model)

    def _preflight_context(
            self,
            task: Task,
            user_prompt: str | Sequence[UserContent] | None,
            message_history: Sequence[ModelMessage],
            *,
            trace: Trace,
            budget: Budget,
            binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
            tool_trim_cache: dict[tuple[int, int], tuple[str, str]] | None = None,
    ) -> AgentResult | None:
        """Validate initial context budget before starting the run loop, returning an overflow result if exceeded."""
        preflight_messages: list[ModelMessage] = list(message_history)
        if user_prompt is not None:
            preflight_messages.append(ModelRequest(parts=[UserPromptPart(content=user_prompt)]))

        try:
            prepare_model_history(
                preflight_messages,
                system_prompt=task.system_prompt,
                limits=self._llm_config.context_limits,
                binary_hash_cache=binary_hash_cache,
                tool_trim_cache=tool_trim_cache,
            )
        except ContextOverflow as exc:
            logger.info(
                'Context overflow: %s (step=0): %s',
                exc.code,
                str(exc),
                extra={'run_id': get_current_run_id() or trace.run_id, 'step': 0},
            )
            trace.error(
                step=0,
                kind='context_overflow',
                message=exc.code,
                latency_ms=0,
                budget=budget,
            )
            return self._finish(
                trace=trace,
                budget=budget,
                reason=TerminationReason.CONTEXT_OVERFLOW,
                answer=None,
                history_len=len(task.initial_messages),
            )

        return None

    @staticmethod
    async def _close_active_tool_calls(deps: PydanticRunDeps, *, error_code: str, retryable: bool) -> None:
        """Emit synthetic ``ToolFinishedEvent`` for any in-flight tool calls interrupted by a handled abort."""
        if deps.event_sink is None:
            return

        async with deps.tools.lock:
            pending = list(deps.tools.active_tool_calls.values())
            deps.tools.active_tool_calls.clear()

        for step, call_id, tool_name, t0 in pending:
            await emit_agent_event(
                deps.event_sink,
                ToolFinishedEvent(
                    run_id=deps.trace.run_id,
                    agent_name=deps.trace.agent_name,
                    step=step,
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    status='error',
                    duration_ms=elapsed_ms(t0),
                    error_code=error_code,
                    retryable=retryable,
                    truncated=False,
                ),
            )

    async def _maybe_finalize(
            self,
            *,
            base_model: Model,
            deps: PydanticRunDeps,
            captured: Sequence[ModelMessage],
    ) -> tuple[str | None, Finalization]:
        """
        Unconditionally close any interrupted active tool calls via :meth:`_close_active_tool_calls`, then run
        ``finalize_after_max_steps`` when enabled by policy, not fail-closed, and tool results exist.
        """
        await self._close_active_tool_calls(
            deps,
            error_code=ToolErrorCode.TEMPORARY_FAILURE.value,
            retryable=True,
        )
        if self._policy.fail_closed_on_budget or not (
                self._policy.finalize_on_max_steps and deps.tools.has_tool_results
        ):
            return None, Finalization.NONE
        return await finalize_after_max_steps(
            base_model=base_model,
            deps=deps,
            captured=captured,
        )

    async def run(self, task: Task, *, trace: Trace) -> AgentResult:
        """Execute ``task`` via PydanticAI while leaving ``trace`` closure to the caller."""
        return await self._run_impl(task, trace=trace, event_sink=None)

    async def run_streaming(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink,
    ) -> AgentResult:
        """Execute ``task`` via PydanticAI while pushing lifecycle events to ``event_sink``."""
        validated_sink = validate_event_sink(event_sink)
        with guard_event_sink(
                validated_sink,
                run_id=trace.run_id,
                agent_name=trace.agent_name,
                timeout_seconds=self._sink_timeout_seconds,
        ) as guarded_sink:
            return await self._run_impl(task, trace=trace, event_sink=guarded_sink)

    async def _execute_with_deps(
            self,
            *,
            deps: PydanticRunDeps,
            base_model: Model,
            user_prompt: str | Sequence[UserContent] | None,
            message_history: Sequence[ModelMessage],
    ) -> AgentResult:
        """Run the instrumented PydanticAI loop with a concrete ``deps`` bundle and map handled aborts to ``AgentResult``."""
        task = deps.task
        trace = deps.trace
        budget = deps.budget
        instrumented_model = InstrumentedModel(base_model, deps)

        # Defense-in-depth ceiling; total_tokens_limit=None keeps Budget authoritative for BUDGET_TOKENS
        # (and last-step answer retention) without premature UsageLimitExceeded (see ADR 0005)
        usage_limits = UsageLimits(
            request_limit=task.budget_limits.max_steps * (deps.llm.retry_settings.max_retries + 1) + 3,
            total_tokens_limit=None,
        )
        tool_retries, output_retries = _compute_retry_limits(task.budget_limits.max_steps, self._policy.repeat_limit)

        reason: TerminationReason
        answer: str | None = None
        data: dict[str, Any] | None = None
        finalization = Finalization.NONE
        # True when history_len needs +1 because the returned answer was never appended to capture_run_messages()
        # (finalize_after_max_steps() or post-step budget overrun; POSTCONDITION_FAILED is already captured — ADR 0005)
        answer_outside_captured = False
        run_timeout: asyncio.Timeout | None = None

        try:
            with capture_run_messages() as captured:
                try:
                    try:
                        async with asyncio.timeout(task.budget_limits.max_seconds) as run_timeout:
                            run_result = await self._agent.run(
                                user_prompt,
                                message_history=message_history,
                                deps=deps,
                                model=instrumented_model,
                                usage_limits=usage_limits,
                                retries={'tools': tool_retries, 'output': output_retries},
                            )
                    except BaseExceptionGroup as group_exc:
                        unwrapped = _extract_expected_from_group(group_exc)
                        if unwrapped is not None:
                            raise unwrapped from group_exc
                        raise

                    if task.output_schema is not None:
                        # validate_output() already returned canonical JSON (sort_keys=True); do not re-strip
                        answer = run_result.output
                        reason = TerminationReason.DONE
                        data = deps.progress.last_parsed_data
                    elif task.postcondition is not None:
                        answer = strip_reasoning_tags(run_result.output)
                        reason = TerminationReason.DONE
                    else:
                        answer = strip_reasoning_tags(run_result.output)
                        reason = TerminationReason.DONE_UNVERIFIED

                except _PostconditionAbort as exc:
                    reason = TerminationReason.POSTCONDITION_ERROR
                    answer = exc.answer

                except _TerminationAbort as exc:
                    reason = exc.reason
                    answer = exc.answer
                    if reason is TerminationReason.BUDGET_STEPS:
                        answer, finalization = await self._maybe_finalize(
                            base_model=base_model,
                            deps=deps,
                            captured=captured,
                        )
                    answer_outside_captured = (
                            answer is not None and reason is not TerminationReason.POSTCONDITION_FAILED
                    )

                except UsageLimitExceeded:
                    exceeded = budget.exceeded_without_steps()
                    if exceeded is not None:
                        reason = exceeded
                        answer = None if self._policy.fail_closed_on_budget else deps.progress.last_text_candidate
                    else:
                        reason = TerminationReason.BUDGET_STEPS
                        answer, finalization = await self._maybe_finalize(
                            base_model=base_model,
                            deps=deps,
                            captured=captured,
                        )
                        answer_outside_captured = answer is not None

                except TimeoutError as exc:
                    log_internal_exception('PydanticAI run timed out.', exc, step=budget.steps)
                    if _is_budget_time_expired(run_timeout, budget):
                        trace.error(
                            step=budget.steps,
                            kind='budget_time',
                            message=type(exc).__name__,
                            latency_ms=0,
                            budget=budget,
                        )
                        reason = TerminationReason.BUDGET_TIME
                    else:
                        trace.error(
                            step=budget.steps,
                            kind='llm_timeout',
                            message=type(exc).__name__,
                            latency_ms=0,
                            budget=budget,
                        )
                        reason = TerminationReason.LLM_TIMEOUT

                except UnexpectedModelBehavior as exc:
                    log_internal_exception('Unexpected model behavior.', exc, step=budget.steps)
                    if not budget.can_start_step():
                        reason = TerminationReason.BUDGET_STEPS
                        answer, finalization = await self._maybe_finalize(
                            base_model=base_model,
                            deps=deps,
                            captured=captured,
                        )
                        answer_outside_captured = answer is not None
                    else:
                        trace.error(
                            step=budget.steps,
                            kind='llm_error',
                            message=type(exc).__name__,
                            latency_ms=0,
                            budget=budget,
                        )
                        reason = TerminationReason.NO_PROGRESS

                except (ModelHTTPError, AgentRunError) as exc:
                    log_internal_exception('PydanticAI execution error.', exc, step=budget.steps)
                    trace.error(
                        step=budget.steps,
                        kind='llm_error',
                        message=type(exc).__name__,
                        latency_ms=0,
                        budget=budget,
                    )
                    reason = TerminationReason.LLM_ERROR

            await self._close_active_tool_calls(
                deps,
                error_code=ToolErrorCode.TEMPORARY_FAILURE.value,
                retryable=True,
            )

            canonical_final = messages_to_canonical_history(captured, binary_hash_cache=deps.binary_hash_cache)
            history_len = len(canonical_final) if canonical_final else len(task.initial_messages)
            if answer_outside_captured:
                history_len += 1

            return self._finish(
                trace=trace,
                budget=budget,
                reason=reason,
                answer=answer,
                history_len=history_len,
                finalization=finalization,
                data=data,
            )
        except Exception:
            await self._close_active_tool_calls(
                deps,
                error_code=ToolErrorCode.EXECUTION_FAILED.value,
                retryable=False,
            )
            raise

    async def _run_impl(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink | None,
    ) -> AgentResult:
        """Shared execution core for :meth:`run` and :meth:`run_streaming`."""
        budget = Budget(limits=task.budget_limits)
        validate_initial_messages(
            task.initial_messages,
            snapshot=False,
            max_attachment_bytes=self._llm_config.context_limits.max_attachment_bytes,
        )
        user_prompt, message_history = adapt_initial_messages(task.initial_messages, validate=False)
        binary_hash_cache: dict[int, tuple[bytes, str]] = {}
        tool_trim_cache: dict[tuple[int, int], tuple[str, str]] = {}

        if event_sink is not None:
            await emit_agent_event(
                event_sink,
                RunStartedEvent(
                    run_id=trace.run_id,
                    agent_name=trace.agent_name,
                ),
            )

        finished_emitted = False

        def _record_consumer_timeout() -> None:
            if (
                    event_sink is not None
                    and getattr(event_sink, CONSUMER_TIMED_OUT_ATTR, False) is True
                    and not finished_emitted
                    and not trace.finished
            ):
                trace.error(
                    step=budget.steps,
                    kind='stream_consumer_timeout',
                    message='TimeoutError',
                    latency_ms=0,
                    budget=budget,
                )

        try:
            overflow_result = self._preflight_context(
                task,
                user_prompt,
                message_history,
                trace=trace,
                budget=budget,
                binary_hash_cache=binary_hash_cache,
                tool_trim_cache=tool_trim_cache,
            )
            if overflow_result is not None:
                if event_sink is not None:
                    finished_emitted = True
                    await emit_agent_event(
                        event_sink,
                        FinishedEvent(
                            run_id=trace.run_id,
                            agent_name=trace.agent_name,
                            status='completed',
                            result=overflow_result,
                        ),
                    )
                return overflow_result

            base_model = self._resolve_base_model()
            llm_config = self._llm_config
            if llm_config.provider is None:
                inferred = infer_provider(base_model)
                if inferred is not None:
                    llm_config = replace(llm_config, provider=inferred)

            deps = PydanticRunDeps.create(
                task=task,
                trace=trace,
                budget=budget,
                policy=self._policy,
                llm=llm_config,
                activatable_tools=self._activatable_tools,
                event_sink=event_sink,
                binary_hash_cache=binary_hash_cache,
                tool_trim_cache=tool_trim_cache,
            )
            result = await self._execute_with_deps(
                deps=deps,
                base_model=base_model,
                user_prompt=user_prompt,
                message_history=message_history,
            )
            if event_sink is not None:
                finished_emitted = True
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status='completed',
                        result=result,
                    ),
                )
            return result
        except asyncio.CancelledError:
            _record_consumer_timeout()
            if event_sink is not None and not finished_emitted:
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status='cancelled',
                    ),
                )
            raise
        except Exception as exc:
            if event_sink is not None and not finished_emitted:
                try:
                    await emit_agent_event(
                        event_sink,
                        FinishedEvent(
                            run_id=trace.run_id,
                            agent_name=trace.agent_name,
                            status='failed',
                            result=None,
                            error_code=type(exc).__name__,
                        ),
                    )
                except asyncio.CancelledError:
                    logger.error(
                        'Unhandled exception during agent run',
                        exc_info=(type(exc), exc, exc.__traceback__),
                        extra={
                            'run_id': trace.run_id,
                            'error_code': 'unexpected_error',
                            'agent': trace.agent_name,
                        },
                    )
                    _record_consumer_timeout()
                    raise
            raise

    @staticmethod
    def _finish(
            *,
            trace: Trace,
            budget: Budget,
            reason: TerminationReason,
            answer: str | None,
            history_len: int,
            finalization: Finalization = Finalization.NONE,
            data: dict[str, Any] | None = None,
    ) -> AgentResult:
        elapsed = budget.elapsed()
        trace.finish(reason, budget, answer, finalization=finalization, elapsed_seconds=elapsed)
        return AgentResult(
            run_id=trace.run_id,
            agent_name=trace.agent_name,
            reason=reason,
            verified=(reason is TerminationReason.DONE),
            answer=answer,
            data=data,
            steps=budget.steps,
            tokens=budget.tokens,
            in_tokens=budget.in_tokens,
            out_tokens=budget.out_tokens,
            cached_tokens=budget.cached_tokens,
            cache_write_tokens=budget.cache_write_tokens,
            reasoning_tokens=budget.reasoning_tokens,
            cost=round(budget.cost, 6),
            seconds=round(elapsed, 2),
            history_len=history_len,
            trace_path=str(trace.path) if trace.path is not None else None,
            finalization=finalization,
        )
