import logging
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast, overload

from .._context import get_current_run_id
from .._utils import is_async_callable, is_non_empty_str
from .result import AgentResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunStartedEvent:
    """Emitted once when an agent run starts execution."""

    run_id: str
    agent_name: str | None
    kind: Literal['run_started'] = 'run_started'


@dataclass(frozen=True, slots=True)
class StepStartedEvent:
    """Emitted immediately before each LLM request attempt (1-based ``budget.steps``, including retries)."""

    run_id: str
    agent_name: str | None
    step: int
    kind: Literal['step_started'] = 'step_started'


@dataclass(frozen=True, slots=True)
class ToolStartedEvent:
    """Emitted before a tool call executes (or enters a handled short-circuit path)."""

    run_id: str
    agent_name: str | None
    step: int
    tool_call_id: str
    tool_name: str
    kind: Literal['tool_started'] = 'tool_started'


@dataclass(frozen=True, slots=True)
class ToolFinishedEvent:
    """Emitted when a tool call finishes; paired with :class:`ToolStartedEvent` by ``tool_call_id``."""

    run_id: str
    agent_name: str | None
    step: int
    tool_call_id: str
    tool_name: str
    status: Literal['ok', 'error']
    duration_ms: int
    error_code: str | None = None
    retryable: bool | None = None
    truncated: bool = False
    kind: Literal['tool_finished'] = 'tool_finished'


@dataclass(frozen=True, slots=True)
class PostconditionCheckedEvent:
    """Zero-PII notification emitted after each postcondition verification attempt."""

    run_id: str
    agent_name: str | None
    step: int
    rule: str
    status: Literal['passed', 'failed', 'error']
    attempt: int
    retries: int
    remaining_retries: int
    duration_ms: int
    kind: Literal['postcondition_checked'] = 'postcondition_checked'


@dataclass(frozen=True, slots=True)
class FinalizingEvent:
    """Emitted when a run enters post-``max_steps`` finalization."""

    run_id: str
    agent_name: str | None
    step: int
    kind: Literal['finalizing'] = 'finalizing'


@dataclass(frozen=True, slots=True)
class FinishedEvent:
    """
    Terminal lifecycle event emitted once at the end of a run.

    CONTRACT:
    - ``status == 'completed'`` requires ``result`` to be an :class:`AgentResult` instance (covering every handled
      :class:`~det_spine.domain.TerminationReason`) and ``error_code is None``.
    - ``status == 'failed'`` (unhandled runtime exception) requires ``result is None`` and a non-empty
      ``error_code`` (typically ``type(exc).__name__``, never raw ``str(exc)``).
    - ``status == 'cancelled'`` requires ``result is None`` and ``error_code is None``.
    """

    run_id: str
    agent_name: str | None
    status: Literal['completed', 'failed', 'cancelled']
    result: AgentResult | None = None
    error_code: str | None = None
    kind: Literal['finished'] = 'finished'

    def __post_init__(self) -> None:
        if self.status == 'completed':
            if not isinstance(self.result, AgentResult):
                raise ValueError("FinishedEvent with status='completed' requires result to be an AgentResult.")
            if self.error_code is not None:
                raise ValueError("FinishedEvent with status='completed' must have error_code=None.")
        elif self.status == 'failed':
            if self.result is not None:
                raise ValueError("FinishedEvent with status='failed' must have result=None.")
            if not is_non_empty_str(self.error_code):
                raise ValueError("FinishedEvent with status='failed' requires a non-empty error_code.")
        elif self.status == 'cancelled':
            if self.result is not None:
                raise ValueError("FinishedEvent with status='cancelled' must have result=None.")
            if self.error_code is not None:
                raise ValueError("FinishedEvent with status='cancelled' must have error_code=None.")
        else:
            raise ValueError(
                f"FinishedEvent status must be 'completed', 'failed', or 'cancelled'; got {self.status!r}."
            )


type AgentEvent = (
        RunStartedEvent
        | StepStartedEvent
        | ToolStartedEvent
        | ToolFinishedEvent
        | PostconditionCheckedEvent
        | FinalizingEvent
        | FinishedEvent
)


class EventSink(Protocol):
    """
    Async push consumer for lifecycle :data:`AgentEvent` notifications.

    CONTRACT: ``on_event`` MUST be fast and non-blocking (for example, enqueuing onto an in-memory buffer or
    updating lightweight metrics). :func:`emit_agent_event` does not wrap ``on_event`` in a per-event timeout:
    in-loop events share the ``BudgetLimits.max_seconds`` scope, whereas boundary events (``RunStartedEvent``,
    ``FinalizingEvent``, and terminal ``FinishedEvent``, which must still be delivered after ``BUDGET_TIME``)
    run outside it, so a deadlocked sink can block run completion until external task cancellation.
    """

    async def on_event(self, event: AgentEvent) -> None: ...


@overload
def validate_event_sink(event_sink: Any, *, allow_none: Literal[False] = False) -> EventSink: ...


@overload
def validate_event_sink(event_sink: Any, *, allow_none: Literal[True]) -> EventSink | None: ...


@overload
def validate_event_sink(event_sink: Any, *, allow_none: bool) -> EventSink | None: ...


def validate_event_sink(event_sink: Any, *, allow_none: bool = False) -> EventSink | None:
    """
    Validate that ``event_sink`` implements an async ``on_event(event)`` callable fail-fast.

    CONTRACT: uses :func:`~det_spine._utils.is_async_callable` so synchronous ``def on_event`` methods
    (including sync methods returning awaitables) are rejected immediately with ``TypeError`` rather than
    failing mid-run inside :func:`emit_agent_event`. Returns valid sinks unchanged by identity.

    Args:
        event_sink: Candidate :class:`EventSink` object, or ``None`` when ``allow_none=True``.
        allow_none: When True, ``None`` is accepted and returned as ``None``. Defaults to False.

    Returns:
        The validated :class:`EventSink` by identity, or ``None`` when ``allow_none=True`` and
        ``event_sink is None``.

    Raises:
        TypeError: If ``event_sink`` is ``None`` (with ``allow_none=False``) or does not expose an
            async callable ``on_event`` attribute.
    """
    if event_sink is None:
        if allow_none:
            return None
        raise TypeError('event_sink must implement async on_event(event); got NoneType.')

    on_event = getattr(event_sink, 'on_event', None)
    if not is_async_callable(on_event):
        suffix = ' or be None' if allow_none else ''
        raise TypeError(
            f'event_sink must implement async on_event(event){suffix}; got {type(event_sink).__name__}.'
        )

    return cast(EventSink, event_sink)


async def emit_agent_event(sink: EventSink | None, event: AgentEvent) -> None:
    """
    Deliver a lifecycle ``event`` to ``sink`` fail-open without affecting ``Budget`` or ``Trace``.

    CONTRACT: no-op when ``sink`` is ``None``. Catches ``Exception`` (logging at ``WARNING`` with
    ``error_code='event_sink_error'``) so a failing sink never aborts the run, alters ``Budget``, or interferes
    with ``Trace``. Never catches ``asyncio.CancelledError`` (or other ``BaseException`` subclasses) so task
    cancellation and outer timeouts propagate immediately. Does not wrap ``sink.on_event`` in a per-event
    timeout; see :class:`EventSink` for non-blocking requirements and timeout scope semantics.
    """
    if sink is None:
        return

    try:
        await sink.on_event(event)
    except Exception as exc:
        logger.warning(
            'EventSink.on_event failed; continuing run | kind=%s | error=%s',
            event.kind,
            type(exc).__name__,
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={
                'run_id': get_current_run_id() or event.run_id,
                'error_code': 'event_sink_error',
                'event_kind': event.kind,
            },
        )
