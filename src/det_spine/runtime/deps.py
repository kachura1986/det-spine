"""Per-run runtime dependency and mutable state containers for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

from .._utils import validate_positive_finite_number
from ..context import DEFAULT_CONTEXT_LIMITS, ContextLimits
from ..domain import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    AgentPolicy,
    Budget,
    EventSink,
    RetrySettings,
    TariffRates,
    Task,
    TerminationReason,
)
from ..tracing import Trace

if TYPE_CHECKING:
    from .toolset import ToolConcurrencyGate


@dataclass(frozen=True, slots=True)
class LLMRunConfig:
    """
    Immutable LLM billing, provider, context, timeout, and retry settings.

    CONTRACT: validates ``tariff`` type, ``strict_usage`` type, and ``request_timeout_seconds``
    fail-fast at construction.
    """

    tariff: TariffRates | None = None
    strict_usage: bool = False
    provider: str | None = None
    context_limits: ContextLimits = DEFAULT_CONTEXT_LIMITS
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    retry_settings: RetrySettings = DEFAULT_RETRY_SETTINGS

    def __post_init__(self) -> None:
        if self.tariff is not None and not isinstance(self.tariff, TariffRates):
            raise TypeError(f'tariff must be a TariffRates instance or None; got {type(self.tariff).__name__}.')
        if not isinstance(self.strict_usage, bool):
            raise TypeError(f'strict_usage must be a bool; got {type(self.strict_usage).__name__}.')
        validate_positive_finite_number(self.request_timeout_seconds, label='request_timeout_seconds')


@dataclass(slots=True)
class StepProgressState:
    """
    Mutable per-run step, retry-observation, postcondition, and termination tracking state.

    ``consecutive_no_progress_steps`` (bounded by ``AgentPolicy.empty_limit``) and ``truncation_steps_since_progress``
    (bounded by ``AgentPolicy.truncation_limit``) are tracked independently and both reset to ``0`` only on a
    valid progress step.
    """

    postcondition_attempts: int = 0
    consecutive_no_progress_steps: int = 0
    truncation_steps_since_progress: int = 0
    budget_warning_emitted: bool = False
    last_text_candidate: str | None = None
    pending_retry_observation: str | None = None
    pending_postcondition_observation: str | None = None
    termination_reason: TerminationReason | None = None


@dataclass(slots=True)
class FingerprintLock:
    """Reference-counted per-fingerprint serialization lock for active and waiting tool coroutines."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ref_count: int = 0


@dataclass(slots=True)
class ToolRunState:
    """
    Mutable per-run tool execution, deduplication, activation, and concurrency gate state.

    ``tool_call_order`` maps ``tool_call_id -> (step, call_index)`` in model declaration order, and
    ``active_tool_calls`` maps ``seq -> (step, tool_call_id, tool_name, monotonic_t0)``.
    """

    gate: 'ToolConcurrencyGate'
    activatable_tools: frozenset[str] = frozenset()
    action_counts: dict[str, int] = field(default_factory=dict)
    failed_actions: set[str] = field(default_factory=set)
    activated_tools: set[str] = field(default_factory=set)
    last_tool_ok: str | None = None
    last_tool_ok_order: tuple[int, int] | None = None
    has_tool_results: bool = False
    tool_call_order: dict[str, tuple[int, int]] = field(default_factory=dict)
    fallback_tool_order: int = 0
    active_tool_calls: dict[int, tuple[int, str, str, float]] = field(default_factory=dict)
    active_tool_call_seq: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    fp_locks: dict[str, FingerprintLock] = field(default_factory=dict)

    @classmethod
    def from_policy(
            cls,
            policy: AgentPolicy,
            *,
            activatable_tools: frozenset[str] = frozenset(),
            **overrides: Any,
    ) -> Self:
        """
        Construct a :class:`ToolRunState` with a :class:`~det_spine.runtime.toolset.ToolConcurrencyGate`
        sized from ``policy``.
        """
        from .toolset import ToolConcurrencyGate

        return cls(
            gate=ToolConcurrencyGate(policy.max_concurrent_tools),
            activatable_tools=activatable_tools,
            **overrides,
        )


@dataclass(slots=True)
class PydanticRunDeps:
    """
    Per-run state bundle injected via ``deps`` into a shared PydanticAI ``Agent``.

    CONTRACT: created fresh inside ``PydanticAgentRunner.run`` / ``run_streaming`` so a single ``Agent``
    instance built at composition time remains safe for concurrent runs. Keep ``binary_hash_cache`` and
    ``tool_trim_cache`` strictly per-run (see :func:`~det_spine.runtime.history.messages_to_canonical_history`
    and :func:`~det_spine.runtime.history.prepare_model_history` for strong-reference semantics).
    """

    task: Task
    trace: Trace
    budget: Budget
    policy: AgentPolicy
    tools: ToolRunState
    llm: LLMRunConfig = field(default_factory=LLMRunConfig)
    progress: StepProgressState = field(default_factory=StepProgressState)
    event_sink: EventSink | None = None
    binary_hash_cache: dict[int, tuple[bytes, str]] = field(default_factory=dict)
    tool_trim_cache: dict[tuple[int, int], tuple[str, str]] = field(default_factory=dict)

    @classmethod
    def create(
            cls,
            *,
            task: Task,
            trace: Trace,
            budget: Budget,
            policy: AgentPolicy,
            llm: LLMRunConfig | None = None,
            progress: StepProgressState | None = None,
            tools: ToolRunState | None = None,
            activatable_tools: frozenset[str] = frozenset(),
            event_sink: EventSink | None = None,
            binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
            tool_trim_cache: dict[tuple[int, int], tuple[str, str]] | None = None,
    ) -> Self:
        """Build a :class:`PydanticRunDeps` with default ``llm``, ``progress``, and policy-sized ``tools``."""
        resolved_tools = (
            tools
            if tools is not None
            else ToolRunState.from_policy(policy, activatable_tools=activatable_tools)
        )
        return cls(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
            tools=resolved_tools,
            llm=llm if llm is not None else LLMRunConfig(),
            progress=progress if progress is not None else StepProgressState(),
            event_sink=event_sink,
            binary_hash_cache=binary_hash_cache if binary_hash_cache is not None else {},
            tool_trim_cache=tool_trim_cache if tool_trim_cache is not None else {},
        )
