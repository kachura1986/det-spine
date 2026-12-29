import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, cast, overload

from .._context import get_current_run_id
from .._utils import (
    CONSUMER_TIMED_OUT_ATTR,
    is_async_callable,
    is_non_empty_str,
    validate_positive_finite_number,
)
from .result import AgentResult

logger = logging.getLogger(__name__)

EVENT_SCHEMA_VERSION: Final[int] = 1
DEFAULT_EVENT_SINK_TIMEOUT_SECONDS: Final[float] = 5.0


@dataclass(frozen=True, slots=True)
class RunStartedEvent:
    """Emitted once when an agent run starts execution."""

    run_id: str
    agent_name: str | None
    kind: Literal['run_started'] = 'run_started'
    schema_version: int = EVENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class StepStartedEvent:
    """Emitted immediately before each LLM request attempt (1-based ``budget.steps``, including retries)."""

    run_id: str
    agent_name: str | None
    step: int
    kind: Literal['step_started'] = 'step_started'
    schema_version: int = EVENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class ToolStartedEvent:
    """Emitted before a tool call executes (or enters a handled short-circuit path)."""

    run_id: str
    agent_name: str | None
    step: int
    tool_call_id: str
    tool_name: str
    kind: Literal['tool_started'] = 'tool_started'
    schema_version: int = EVENT_SCHEMA_VERSION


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
    schema_version: int = EVENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class PostconditionCheckedEvent:
    """Zero-PII notification emitted after each ``output_schema`` or ``postcondition`` verification attempt."""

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
    schema_version: int = EVENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class FinalizingEvent:
    """Emitted when a run enters post-``max_steps`` finalization."""

    run_id: str
    agent_name: str | None
    step: int
    kind: Literal['finalizing'] = 'finalizing'
    schema_version: int = EVENT_SCHEMA_VERSION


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
    schema_version: int = EVENT_SCHEMA_VERSION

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
    updating lightweight metrics). Direct calls to :func:`emit_agent_event` apply a per-event timeout only when
    ``timeout_seconds`` is passed explicitly; managed runs (:class:`~det_spine.service.AgentService` and
    :class:`~det_spine.runtime.PydanticAgentRunner`) wrap user sinks via :func:`guard_event_sink` with a per-event
    timeout (default :data:`DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`, configurable via ``sink_timeout_seconds``) covering
    both in-loop events and boundary events (``RunStartedEvent``, ``FinalizingEvent``, and terminal ``FinishedEvent``)
    so a stalled sink fails open and never blocks semaphore or ``Trace`` release.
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


class _GuardedEventSink:
    """Per-run fail-open wrapper enforcing optional per-event timeouts and deduplicating error logs."""

    __slots__ = (
        '_inner',
        '_run_id',
        '_agent_name',
        '_timeout_seconds',
        '_error_logged',
        '_suppressed_count',
        '_summary_emitted',
    )

    def __init__(
            self,
            inner: EventSink,
            *,
            run_id: str,
            agent_name: str | None = None,
            timeout_seconds: float | None = None,
    ) -> None:
        self._inner = inner
        self._run_id = run_id
        self._agent_name = agent_name
        self._timeout_seconds = timeout_seconds
        self._error_logged = False
        self._suppressed_count = 0
        self._summary_emitted = False

    @property
    def consumer_timed_out(self) -> bool:
        """Return True if the wrapped internal stream sink aborted due to a stalled consumer timeout."""
        # Inspect the private-prefixed marker so user EventSinks defining their own
        # ``consumer_timed_out`` attribute never collide with internal stream timeout detection
        return getattr(self._inner, CONSUMER_TIMED_OUT_ATTR, False) is True

    @property
    def _det_spine_consumer_timed_out(self) -> bool:
        """Return True if the wrapped internal stream sink aborted due to a stalled consumer timeout (internal marker)."""
        return self.consumer_timed_out

    async def on_event(self, event: AgentEvent) -> None:
        try:
            if self._timeout_seconds is not None:
                async with asyncio.timeout(self._timeout_seconds):
                    await self._inner.on_event(event)
            else:
                await self._inner.on_event(event)
        except Exception as exc:
            if not self._error_logged:
                self._error_logged = True
                logger.warning(
                    'EventSink.on_event failed; continuing run | kind=%s | error=%s',
                    event.kind,
                    type(exc).__name__,
                    exc_info=(type(exc), exc, exc.__traceback__),
                    extra={
                        'run_id': get_current_run_id() or event.run_id or self._run_id,
                        'error_code': 'event_sink_error',
                        'event_kind': event.kind,
                    },
                )
            else:
                self._suppressed_count += 1

    def emit_suppressed_summary(self) -> None:
        """Emit one summary WARNING without traceback if subsequent sink errors were suppressed."""
        if self._suppressed_count <= 0 or self._summary_emitted:
            return

        self._summary_emitted = True
        logger.warning(
            'Suppressed %s additional EventSink.on_event error(s) during run',
            self._suppressed_count,
            extra={
                'run_id': get_current_run_id() or self._run_id,
                'error_code': 'event_sink_errors_suppressed',
                'suppressed_count': self._suppressed_count,
                'agent': self._agent_name,
            },
        )


@contextmanager
def guard_event_sink(
        sink: EventSink,
        *,
        run_id: str,
        agent_name: str | None = None,
        timeout_seconds: float | None = None,
) -> Iterator[EventSink]:
    """
    Wrap ``sink`` for a single run with optional per-event timeouts and fail-open log deduplication.

    CONTRACT:
    - Validates ``sink`` via :func:`validate_event_sink`, ``run_id`` (non-empty ``str``), optional
      ``agent_name`` (non-empty ``str`` or ``None``), and optional ``timeout_seconds`` (positive finite number
      or ``None``) fail-fast before yielding.
    - Idempotent: if ``sink`` is already guarded by an outer :func:`guard_event_sink` scope, yields ``sink``
      unchanged without double-wrapping, without overriding its timeout, and without emitting a duplicate
      summary log on exit.
    - For an unguarded sink, continues invoking ``sink.on_event(event)`` on subsequent events (allowing
      transient recovery), logs only the first ``Exception`` at ``WARNING`` with ``exc_info`` and
      ``error_code='event_sink_error'``, suppresses tracebacks for later ``Exception`` failures in the same
      run, never catches ``asyncio.CancelledError`` or other ``BaseException`` subclasses, and emits a single
      ``WARNING`` without ``exc_info`` (``error_code='event_sink_errors_suppressed'``) in ``finally`` when
      ``suppressed_count > 0``.

    Args:
        sink: Async :class:`EventSink` to guard.
        run_id: Run identifier attached to diagnostic logs.
        agent_name: Optional agent identifier attached to the suppressed-errors summary log.
        timeout_seconds: Optional per-event timeout in seconds enforced via ``asyncio.timeout()``
            (``None`` disables the per-event timeout).

    Yields:
        A guarded :class:`EventSink` for the duration of the run.

    Raises:
        TypeError: If ``sink`` does not expose an async callable ``on_event`` method.
        ValueError: If ``run_id`` is blank/non-string, ``agent_name`` is provided and blank/non-string,
            or ``timeout_seconds`` is provided and is not a positive finite number.
    """
    validated_sink = validate_event_sink(sink)
    if not is_non_empty_str(run_id):
        raise ValueError('run_id must be a non-empty string.')
    if agent_name is not None and not is_non_empty_str(agent_name):
        raise ValueError('agent_name must be a non-empty string when provided.')
    if timeout_seconds is not None:
        validate_positive_finite_number(timeout_seconds, label='timeout_seconds')

    if isinstance(validated_sink, _GuardedEventSink):
        yield validated_sink
        return

    guarded = _GuardedEventSink(
        validated_sink,
        run_id=run_id,
        agent_name=agent_name,
        timeout_seconds=timeout_seconds,
    )
    try:
        yield guarded
    finally:
        guarded.emit_suppressed_summary()


async def emit_agent_event(
        sink: EventSink | None,
        event: AgentEvent,
        *,
        timeout_seconds: float | None = None,
) -> None:
    """
    Deliver a lifecycle ``event`` to ``sink`` fail-open without affecting ``Budget`` or ``Trace``.

    CONTRACT: pure and stateless. Validates ``timeout_seconds`` fail-fast via
    :func:`~det_spine._utils.validate_positive_finite_number` whenever provided (even when ``sink`` is ``None``).
    No-op when ``sink`` is ``None``. When ``timeout_seconds`` is provided, wraps ``await sink.on_event(event)`` in
    ``asyncio.timeout(timeout_seconds)``. Catches ``Exception`` (including ``TimeoutError``, logging at ``WARNING``
    with ``error_code='event_sink_error'``) so a failing or stalled sink never aborts the run, alters ``Budget``,
    or interferes with ``Trace``. Never catches ``asyncio.CancelledError`` (or other ``BaseException`` subclasses)
    so task cancellation and outer timeouts propagate immediately. For per-run error-log deduplication and managed
    timeout enforcement, wrap the sink with :func:`guard_event_sink`.

    Args:
        sink: Target :class:`EventSink`, or ``None`` for a no-op.
        event: Lifecycle :data:`AgentEvent` to deliver.
        timeout_seconds: Optional positive finite per-event timeout in seconds (``None`` disables the timeout).

    Raises:
        ValueError: If ``timeout_seconds`` is provided and is not a positive finite number.
    """
    if timeout_seconds is not None:
        validate_positive_finite_number(timeout_seconds, label='timeout_seconds')

    if sink is None:
        return

    try:
        if timeout_seconds is not None:
            async with asyncio.timeout(timeout_seconds):
                await sink.on_event(event)
        else:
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
