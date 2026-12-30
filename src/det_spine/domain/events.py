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
    """Emitted immediately before each LLM request attempt (1-based `budget.steps`, including retries)."""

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
    """Emitted when a tool call finishes; paired with `ToolStartedEvent` by `tool_call_id`."""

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
    """Zero-PII notification emitted after each `output_schema` or `postcondition` verification attempt."""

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
    """Emitted when a run enters post-`max_steps` finalization."""

    run_id: str
    agent_name: str | None
    step: int
    kind: Literal['finalizing'] = 'finalizing'
    schema_version: int = EVENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class FinishedEvent:
    """
    Terminal lifecycle event emitted once at the end of a run.

    CONTRACT: `status='completed'` requires an `AgentResult` and `error_code=None`;
    `status='failed'` requires `result=None` and a non-empty `error_code` (typically
    `type(exc).__name__`, never raw `str(exc)`); `status='cancelled'` requires both `None`.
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
    Async push consumer for lifecycle `AgentEvent` notifications.

    CONTRACT: `on_event` MUST be fast and non-blocking. Managed runs wrap user sinks via
    `guard_event_sink` with a per-event timeout (default `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`)
    covering both in-loop and boundary events so a stalled sink fails open.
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
    Validate that `event_sink` implements an async `on_event(event)` callable fail-fast.
    Uses `is_async_callable` so sync `def on_event` methods are rejected; returns valid sinks unchanged.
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
        # `consumer_timed_out` attribute never collide with internal stream timeout detection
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
    Wrap `sink` for a single run with optional per-event timeouts and fail-open log deduplication.

    CONTRACT: validates arguments fail-fast; idempotent (an already-guarded sink is yielded unchanged);
    on `Exception` logs the first failure at `WARNING` with `exc_info` and suppresses later
    tracebacks, emitting one summary `WARNING` (`error_code='event_sink_errors_suppressed'`) on exit.
    Never catches `BaseException`. See `docs/manual.md#lifecycle-event-streaming`.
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
    Deliver a lifecycle `event` to `sink` fail-open without affecting `Budget` or `Trace`.

    CONTRACT: pure and stateless; no-op when `sink` is `None`; optional `timeout_seconds` wraps
    `sink.on_event` in `asyncio.timeout`. Catches `Exception` (logs `WARNING` with
    `error_code='event_sink_error'`) so a failing or stalled sink never aborts the run; never catches
    `BaseException`. See `docs/manual.md#lifecycle-event-streaming`.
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
