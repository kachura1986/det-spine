"""Internal control-flow signals and event helpers for `det_spine.runtime`.

INTERNAL: not part of the public `det_spine` API; excluded from backward-compatibility
guarantees (see `docs/deprecation-policy.md`).
"""

import asyncio
from typing import TYPE_CHECKING, Final, Literal

from ..domain import Budget, TerminationReason, ToolFinishedEvent, ToolStartedEvent, emit_agent_event
from ..tools import ToolResult, ToolStatus

if TYPE_CHECKING:
    from .deps import PydanticRunDeps

_DISCARDED_RESPONSE_FLAG: Final[str] = '__det_spine_discarded__'
_DET_SPINE_TOOLSET_ATTR: Final[str] = '_det_spine_toolset'

# Deterministic priority when multiple termination reasons race across parallel tool calls
# or surface together in one TaskGroup ExceptionGroup.
# Mirrors Budget.exceeded_without_steps() precedence (time -> tokens -> cost) ahead of policy/step aborts
_TERMINATION_REASON_PRIORITY: dict[TerminationReason, int] = {
    reason: idx
    for idx, reason in enumerate((
        TerminationReason.BUDGET_TIME,
        TerminationReason.BUDGET_TOKENS,
        TerminationReason.BUDGET_COST,
        TerminationReason.REPEATED_ACTION,
        TerminationReason.BUDGET_STEPS,
        TerminationReason.CONTENT_FILTER,
        TerminationReason.OUTPUT_TRUNCATED,
        TerminationReason.NO_PROGRESS,
        TerminationReason.LLM_TIMEOUT,
        TerminationReason.LLM_ERROR,
        TerminationReason.CONTEXT_OVERFLOW,
        TerminationReason.POSTCONDITION_FAILED,
        TerminationReason.POSTCONDITION_ERROR,
        TerminationReason.DONE,
        TerminationReason.DONE_UNVERIFIED,
    ))
}


def _merge_termination_reason(current: TerminationReason | None, candidate: TerminationReason) -> TerminationReason:
    """Return the higher-priority reason between `current` and `candidate` per `_TERMINATION_REASON_PRIORITY`."""
    if current is None:
        return candidate
    current_rank = _TERMINATION_REASON_PRIORITY.get(current, len(_TERMINATION_REASON_PRIORITY))
    candidate_rank = _TERMINATION_REASON_PRIORITY.get(candidate, len(_TERMINATION_REASON_PRIORITY))

    return candidate if candidate_rank < current_rank else current


def _is_budget_time_expired(budget_cm: asyncio.Timeout | None, budget: Budget) -> bool:
    """Return True if the wall-clock budget timeout scope expired or remaining wall-clock time is exhausted."""
    return (budget_cm is not None and budget_cm.expired()) or budget.remaining_seconds() <= 0


async def _emit_tool_started(deps: 'PydanticRunDeps', *, step: int, tool_call_id: str, tool_name: str) -> None:
    """Emit `ToolStartedEvent` to `deps.event_sink` when streaming is enabled."""
    if deps.event_sink is None:
        return

    await emit_agent_event(
        deps.event_sink,
        ToolStartedEvent(
            run_id=deps.trace.run_id,
            agent_name=deps.trace.agent_name,
            step=step,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        ),
    )


async def _emit_tool_finished(
        deps: 'PydanticRunDeps',
        *,
        step: int,
        tool_call_id: str,
        tool_name: str,
        result: ToolResult,
        duration_ms: int,
) -> None:
    """Emit `ToolFinishedEvent` derived from `result` to `deps.event_sink` when streaming is enabled."""
    if deps.event_sink is None:
        return

    status: Literal['ok', 'error'] = 'ok' if result.status is ToolStatus.OK else 'error'
    await emit_agent_event(
        deps.event_sink,
        ToolFinishedEvent(
            run_id=deps.trace.run_id,
            agent_name=deps.trace.agent_name,
            step=step,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            duration_ms=duration_ms,
            error_code=result.error.error_code.value if result.error is not None else None,
            retryable=result.error.retryable if result.error is not None else None,
            truncated=result.truncated,
        ),
    )


async def _emit_paired_tool_events(
        deps: 'PydanticRunDeps',
        *,
        step: int,
        tool_call_id: str,
        tool_name: str,
        result: ToolResult,
        duration_ms: int = 0,
) -> None:
    """Emit a paired `ToolStartedEvent` and `ToolFinishedEvent` for short-circuited or unmanaged tool calls."""
    if deps.event_sink is None:
        return

    await _emit_tool_started(
        deps,
        step=step,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
    )
    await _emit_tool_finished(
        deps,
        step=step,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        result=result,
        duration_ms=duration_ms,
    )


class _RunnerAbort(Exception):
    """Base internal control-flow signal mapped deterministically to AgentResult."""


class _PostconditionAbort(_RunnerAbort):
    """Raised when an `output_schema`/`postcondition` check fails operationally; preserves the cleaned answer."""

    def __init__(self, answer: str) -> None:
        super().__init__('postcondition raised an exception')
        self.answer = answer


class _TerminationAbort(_RunnerAbort):
    """Raised to stop the PydanticAI run loop with a known TerminationReason."""

    def __init__(self, reason: TerminationReason, *, answer: str | None = None) -> None:
        super().__init__(reason.value)
        self.reason = reason
        self.answer = answer
