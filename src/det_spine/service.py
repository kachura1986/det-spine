import asyncio
import logging
import warnings
import weakref
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Literal, Protocol, Self

from pydantic import BaseModel

from ._context import bind_run_id
from ._utils import (
    CONSUMER_TIMED_OUT_ATTR,
    is_non_empty_str,
    is_non_negative_int,
    is_positive_int,
    validate_positive_finite_number,
    validate_positive_int,
)
from .context import DEFAULT_CONTEXT_LIMITS, ContextLimits, PreflightEstimate, estimate_preflight_cost
from .domain import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    MIN_EXPECTED_TOKENS,
    AgentEvent,
    AgentPolicy,
    AgentResult,
    Budget,
    BudgetLimits,
    EventSink,
    FinishedEvent,
    PostconditionInput,
    RunStartedEvent,
    StagedMessagesSnapshot,
    TariffRates,
    Task,
    emit_agent_event,
    guard_event_sink,
    resolve_postcondition_name,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_event_sink,
    validate_output_schema,
    validate_postcondition_input,
)
from .domain.types import UNSET, MessageContent, Unset
from .runner import AgentRunner, StreamingAgentRunner
from .tracing import Trace, TraceWriter

logger = logging.getLogger(__name__)

DEFAULT_EVENT_QUEUE_SIZE: Final[int] = 64
DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS: Final[float] = 30.0


class AgentQueueTimeoutError(TimeoutError):
    """Raised when waiting for a free agent concurrency slot exceeds the configured queue timeout."""


class Message(Protocol):
    """
    Structural contract for client chat messages (only ``user`` and ``assistant`` roles allowed).

    System prompts come from ``Task.system_prompt`` and tool messages are produced exclusively by the internal loop.
    Read-only properties keep the protocol covariant in ``role`` and ``content``, so models declaring
    ``content: str`` or narrower role literals remain valid subtypes alongside multimodal sequences
    (validated via :func:`~det_spine.domain.validate_initial_messages`).
    """

    @property
    def role(self) -> Literal['user', 'assistant']: ...

    @property
    def content(self) -> MessageContent: ...


@dataclass(frozen=True, slots=True)
class _PreparedRunInputs:
    """Validated and snapshotted run inputs prepared before acquiring concurrency slots."""

    history: list[dict[str, Any]] | None
    staged_history: StagedMessagesSnapshot | None
    postcondition: PostconditionInput | None
    postcondition_name: str | None
    postcondition_disabled_for_run: bool
    output_schema: type[BaseModel] | None
    output_schema_name: str | None
    output_schema_disabled_for_run: bool
    budget_limits: BudgetLimits
    metadata: dict[str, Any]


class _StreamEnd:
    """Internal queue sentinel signaling completion of the background stream producer."""


_STREAM_END: Final[_StreamEnd] = _StreamEnd()


@dataclass(slots=True)
class _StreamState:
    """Shared outcome holder letting the background producer avoid strong references to ``AgentEventStream``."""

    run_id: str | None = None
    result: AgentResult | None = None
    error: BaseException | None = None


class _QueueEventSink:
    """Internal :class:`EventSink` pushing lifecycle events onto a bounded queue until closed."""

    __slots__ = ('_queue', '_state', '_put_timeout_seconds', '_closed', '_consumer_timed_out')

    def __init__(
            self,
            queue: asyncio.Queue[AgentEvent | _StreamEnd],
            *,
            state: _StreamState | None = None,
            put_timeout_seconds: float | None = None,
    ) -> None:
        self._queue = queue
        self._state = state
        self._put_timeout_seconds = put_timeout_seconds
        self._closed = False
        self._consumer_timed_out = False

    @property
    def closed(self) -> bool:
        """Return True once :meth:`close` has been called."""
        return self._closed

    @property
    def consumer_timed_out(self) -> bool:
        """Return True once :meth:`on_event` aborted due to ``put_timeout_seconds``."""
        return self._consumer_timed_out

    @property
    def _det_spine_consumer_timed_out(self) -> bool:
        """
        Return True once :meth:`on_event` aborted due to ``put_timeout_seconds`` (internal marker).

        Matches :data:`~det_spine._utils.CONSUMER_TIMED_OUT_ATTR`, checked via
        ``getattr(..., CONSUMER_TIMED_OUT_ATTR, False) is True`` in ``_GuardedEventSink``,
        :class:`AgentService`, and :class:`~det_spine.runtime.PydanticAgentRunner` so it cannot
        collide with a user-defined ``consumer_timed_out`` attribute on custom :class:`EventSink`s.
        """
        return self._consumer_timed_out

    def bind_run_id(self, run_id: str) -> None:
        """Record ``run_id`` on the shared stream state when attached."""
        if self._state is not None:
            self._state.run_id = run_id

    def close(self) -> None:
        """Stop accepting further events so a cancelling producer never blocks on a full queue."""
        self._closed = True

    async def on_event(self, event: AgentEvent) -> None:
        if self._state is not None and self._state.run_id is None:
            self._state.run_id = event.run_id
        if self._closed:
            return
        if self._put_timeout_seconds is None:
            await self._queue.put(event)
            return
        try:
            async with asyncio.timeout(self._put_timeout_seconds):
                await self._queue.put(event)
        except TimeoutError as exc:
            self._consumer_timed_out = True
            self.close()
            if self._state is not None and self._state.error is None:
                timeout_err = TimeoutError(
                    f'Timed out delivering stream event after {self._put_timeout_seconds}s; '
                    'consumer stopped reading the event queue.'
                )
                timeout_err.__cause__ = exc
                self._state.error = timeout_err
            logger.warning(
                'Stream consumer timed out delivering event after %ss; aborting run | kind=%s',
                self._put_timeout_seconds,
                event.kind,
                extra={
                    'run_id': event.run_id,
                    'error_code': 'stream_consumer_timeout',
                    'event_kind': event.kind,
                    'agent': event.agent_name,
                },
            )
            raise asyncio.CancelledError from exc


async def _run_stream_producer(
        *,
        service: 'AgentService',
        prepared: _PreparedRunInputs,
        sink: _QueueEventSink,
        queue: asyncio.Queue[AgentEvent | _StreamEnd],
        state: _StreamState,
        queue_put_timeout_seconds: float | None = None,
) -> None:
    """Run the prepared agent task in isolation and signal stream completion without retaining ``AgentEventStream``."""
    try:
        state.result = await service._execute_prepared_run(
            prepared,
            event_sink=sink,
        )
    except asyncio.CancelledError:
        raise
    except BaseException as exc:  # noqa: BLE001
        state.error = exc
    finally:
        if not sink.closed:
            if queue_put_timeout_seconds is None:
                await queue.put(_STREAM_END)
            else:
                try:
                    async with asyncio.timeout(queue_put_timeout_seconds):
                        await queue.put(_STREAM_END)
                except TimeoutError as exc:
                    sink.close()
                    if state.error is None:
                        timeout_err = TimeoutError(
                            f'Timed out delivering stream end sentinel after {queue_put_timeout_seconds}s; '
                            'consumer stopped reading the event queue.'
                        )
                        timeout_err.__cause__ = exc
                        state.error = timeout_err
                    logger.warning(
                        'Stream consumer timed out delivering stream end sentinel after %ss',
                        queue_put_timeout_seconds,
                        extra={
                            'run_id': state.run_id or (state.result.run_id if state.result is not None else None),
                            'error_code': 'stream_consumer_timeout',
                            'agent': service._agent_name,
                        },
                    )
        if sink.closed and state.error is not None:
            with suppress(asyncio.QueueFull):
                queue.put_nowait(_STREAM_END)


class AgentEventStream(AsyncIterator[AgentEvent]):
    """
    Bounded async lifecycle event stream for a single agent run.

    CONTRACT:
    - Starts the background producer ``asyncio.Task`` lazily on the first :meth:`__anext__` call, so
      closing before iteration never acquires concurrency slots or creates a ``Trace``.
    - Uses ``asyncio.Queue(maxsize=max_queue_size)`` to apply backpressure to the producer without
      dropping the terminal :class:`~det_spine.domain.FinishedEvent` on normal completion.
    - When ``queue_put_timeout_seconds`` is not ``None``, bounds both ``queue.put(event)`` in the internal
      queue sink and the terminal ``queue.put(_STREAM_END)`` sentinel wait: if a stalled consumer fails to
      drain a full queue within the timeout, the producer closes the sink, records ``TimeoutError`` in stream
      state, and aborts via ``asyncio.CancelledError`` (deterministically releasing both semaphores, ``Trace``,
      and ``ContextVar``); the consumer immediately closes the stream and receives that ``TimeoutError`` on its
      next :meth:`__anext__` call.
    - Calling :meth:`aclose` or exiting ``async with`` immediately cancels the producer task and awaits
      full cleanup (releasing both semaphores, ``Trace``, and ``ContextVar`` without attempting to deliver
      ``FinishedEvent`` to an already-closed consumer).
    - If an iterated stream is garbage-collected without calling :meth:`aclose`, a ``weakref.finalize``
      safety net closes the internal sink, cancels the in-flight producer task (releasing semaphores and
      ``Trace``), and emits a diagnostic ``ResourceWarning``.
    - Iteration propagates :class:`AgentQueueTimeoutError`, stalled-consumer ``TimeoutError``,
      ``asyncio.CancelledError``, and unhandled runtime exceptions raised by the producer (see :meth:`__anext__`).
    - Supports both ``async with service.stream(...) as stream:`` and
      ``async with contextlib.aclosing(service.stream(...)) as stream:``.
    """

    def __init__(
            self,
            *,
            service: 'AgentService',
            prepared: _PreparedRunInputs,
            max_queue_size: int,
            queue_put_timeout_seconds: float | None = DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS,
    ) -> None:
        validate_positive_int(max_queue_size, label='max_queue_size')
        if queue_put_timeout_seconds is not None:
            validate_positive_finite_number(
                queue_put_timeout_seconds,
                label='queue_put_timeout_seconds',
            )
        self._service = service
        self._prepared = prepared
        self._queue_put_timeout_seconds = queue_put_timeout_seconds
        self._queue: asyncio.Queue[AgentEvent | _StreamEnd] = asyncio.Queue(maxsize=max_queue_size)
        self._state = _StreamState()
        self._sink = _QueueEventSink(
            self._queue,
            state=self._state,
            put_timeout_seconds=queue_put_timeout_seconds,
        )
        self._task: asyncio.Task[None] | None = None
        self._finalizer: weakref.finalize | None = None
        self._closed: bool = False

    @staticmethod
    def _finalize_unclosed(
            sink: _QueueEventSink,
            task: asyncio.Task[None],
    ) -> None:
        """Close the sink, cancel any in-flight producer task, and emit a diagnostic ``ResourceWarning``."""
        try:
            sink.close()
            if task.done():
                return
            loop = task.get_loop()
            if loop.is_closed():
                return
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is loop:
                task.cancel()
            else:
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass
        finally:
            warnings.warn(
                'AgentEventStream was not closed; consume with async with or await aclose().',
                ResourceWarning,
                stacklevel=2,
            )

    @property
    def result(self) -> AgentResult | None:
        """
        Return the final :class:`AgentResult` once the run completes, or ``None`` otherwise.

        Preserves the completed result even if ``TimeoutError`` occurred while enqueuing the terminal
        end-of-stream sentinel after :class:`~det_spine.domain.FinishedEvent` was already placed on the
        queue; if a timeout aborted delivery of ``FinishedEvent`` itself, remains ``None``.
        """
        return self._state.result

    @property
    def closed(self) -> bool:
        """Return True once the stream has completed or been closed via :meth:`aclose`."""
        return self._closed

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> AgentEvent:
        """
        Return the next lifecycle :data:`~det_spine.domain.AgentEvent` from the background run.

        Raises:
            StopAsyncIteration: Once the stream completes normally or has been closed.
            AgentQueueTimeoutError: If acquiring concurrency slots in the producer exceeded ``queue_timeout_seconds``.
            TimeoutError: If the consumer stalled on a full queue past ``queue_put_timeout_seconds``.
            asyncio.CancelledError: If the consumer task is cancelled while waiting for the next event.
            BaseException: Any unhandled exception raised by the background producer (after emitting
                ``FinishedEvent(status='failed')`` for ``Exception`` subclasses and closing the stream).
        """
        if self._closed:
            raise StopAsyncIteration

        if self._state.error is not None and (self._sink.closed or self._queue.empty()):
            err = self._state.error
            self._state.error = None
            await self.aclose()
            raise err

        if self._task is None:
            task = asyncio.create_task(
                _run_stream_producer(
                    service=self._service,
                    prepared=self._prepared,
                    sink=self._sink,
                    queue=self._queue,
                    state=self._state,
                    queue_put_timeout_seconds=self._queue_put_timeout_seconds,
                )
            )
            self._task = task
            self._finalizer = weakref.finalize(self, self._finalize_unclosed, self._sink, task)

        item = await self._queue.get()
        if isinstance(item, _StreamEnd):
            await self.aclose()
            if self._state.error is not None:
                err = self._state.error
                self._state.error = None
                raise err
            raise StopAsyncIteration

        if isinstance(item, FinishedEvent) and item.result is not None:
            self._state.result = item.result
        return item

    async def aclose(self) -> None:
        """Close the stream, cancel any in-flight background run, and await complete resource cleanup."""
        self._closed = True
        self._sink.close()
        if self._finalizer is not None:
            self._finalizer.detach()
        task = self._task
        if task is None:
            return

        if not task.done():
            task.cancel()

        caller_cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.done():
                    caller_cancelled = True
                    continue
                break
            except BaseException:  # noqa: BLE001
                break

        if task.done() and not task.cancelled():
            task.exception()

        if caller_cancelled:
            raise asyncio.CancelledError

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        await self.aclose()


class AgentService:
    """High-level concurrency-bounded interface for executing agent workflow runs."""

    def __init__(
            self,
            runner: AgentRunner,
            system_prompt: str,
            trace_writer: TraceWriter | None,
            budget_limits: BudgetLimits,
            semaphore: asyncio.Semaphore,
            agent_name: str | None = None,
            queue_timeout_seconds: float | None = None,
            postcondition: PostconditionInput | None = None,
            postcondition_name: str | None = None,
            agent_semaphore: asyncio.Semaphore | None = None,
            *,
            max_attachment_bytes: int | None = None,
            sink_timeout_seconds: float | None | Unset = UNSET,
            output_schema: type[BaseModel] | None = None,
            output_schema_name: str | None = None,
    ) -> None:
        """
        Initialize the service.

        CONTRACT: ``runner``, ``semaphore``, optional ``agent_semaphore``, and ``trace_writer`` are injected by the
        composition root so execution runtime wiring, two-level concurrency limits, and background trace I/O are
        configured in one place and shared across services. ``agent_semaphore`` must be a distinct instance from
        ``semaphore`` (passing the same instance fails fast to prevent double permit consumption or self-deadlock).
        ``AgentService`` owns the per-run ``Trace`` lifecycle. Direct construction defaults ``max_attachment_bytes`` to
        ``None`` for custom runners without a cap; if ``runner`` exposes a non-``None`` ``max_attachment_bytes``
        attribute (such as :class:`~det_spine.runtime.PydanticAgentRunner`), the effective pre-slot ceiling is the
        stricter (minimum) of the service and runner caps so oversized attachments are always rejected before
        semaphore acquisition and trace creation. Omitting ``sink_timeout_seconds`` (``UNSET``) inherits
        ``runner.sink_timeout_seconds`` when present or falls back to :data:`DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`.

        Args:
            runner: Execution backend implementing :class:`AgentRunner` for a single task run.
            system_prompt: System instructions used to build the context window.
            trace_writer: Shared background writer for trace JSONL files. None disables tracing.
            budget_limits: Per-run resource limits.
            semaphore: Shared global concurrency guard for ``run()`` and ``stream()``.
            agent_name: Agent identifier written to every trace record and copied into
                :class:`AgentResult` (``None`` for ad-hoc runs).
            queue_timeout_seconds: Max seconds to wait for free concurrency slots before raising
                :class:`AgentQueueTimeoutError` (``None`` = infinite).
            postcondition: Default final-answer verifier validated per
                :func:`~det_spine.domain.validate_postcondition_input`, applied when ``run()`` / ``stream()``
                does not specify an override (``None`` = unverified).
            postcondition_name: Optional rule identifier for the default ``postcondition``; requires
                ``postcondition`` and must satisfy :func:`~det_spine.domain.validate_postcondition_input`.
            agent_semaphore: Optional per-agent (or agent-group) concurrency guard acquired before
                ``semaphore`` so queued runs for one agent do not starve the global pool.
            max_attachment_bytes: Optional cumulative byte ceiling across binary attachments and
                decoded inline ``data:`` URIs in ``messages`` for a single run (combined via ``min``
                with ``runner.max_attachment_bytes`` when present; ``None`` inherits the runner cap).
            sink_timeout_seconds: Optional per-event timeout in seconds enforced on user ``event_sink``
                deliveries in :meth:`run` (``UNSET`` inherits ``runner.sink_timeout_seconds`` when present
                or :data:`DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`; ``None`` disables the per-event timeout).
            output_schema: Optional default ``BaseModel`` subclass validated per
                :func:`~det_spine.domain.validate_output_schema`, applied when ``run()`` / ``stream()``
                does not specify an override (``None`` = no structured output verification).
            output_schema_name: Optional rule identifier for the default ``output_schema``; requires
                ``output_schema``.

        Raises:
            ValueError: If ``agent_name`` is provided and is not a non-empty string, ``agent_semaphore is semaphore``,
                ``queue_timeout_seconds`` or ``sink_timeout_seconds`` (or ``runner.sink_timeout_seconds``) is not a
                positive finite number, ``max_attachment_bytes`` (or ``runner.max_attachment_bytes``) is not a
                positive ``int``, ``postcondition_name`` is set without ``postcondition`` or fails
                :func:`~det_spine.domain.validate_postcondition_input`, ``output_schema_name`` is set without
                ``output_schema``, or ``output_schema`` fails
                :func:`~det_spine.domain.validate_output_schema`.
            TypeError: If ``system_prompt`` is not a ``str``, ``postcondition`` fails
                :func:`~det_spine.domain.validate_postcondition_input`, or ``output_schema`` is not a
                ``BaseModel`` subclass.
        """
        if not isinstance(system_prompt, str):
            raise TypeError(f'system_prompt must be a str; got {type(system_prompt).__name__}.')

        if agent_name is not None and not is_non_empty_str(agent_name):
            raise ValueError('agent_name must be a non-empty string when provided.')

        if agent_semaphore is semaphore:
            raise ValueError('agent_semaphore must not be the same Semaphore instance as semaphore.')

        if queue_timeout_seconds is not None:
            validate_positive_finite_number(queue_timeout_seconds, label='queue_timeout_seconds')

        if max_attachment_bytes is not None:
            validate_positive_int(max_attachment_bytes, label='max_attachment_bytes')

        runner_max_attachment_bytes = getattr(runner, 'max_attachment_bytes', None)
        if runner_max_attachment_bytes is not None:
            validate_positive_int(runner_max_attachment_bytes, label='runner.max_attachment_bytes')

        if max_attachment_bytes is None:
            effective_max_attachment_bytes: int | None = runner_max_attachment_bytes
        elif runner_max_attachment_bytes is None:
            effective_max_attachment_bytes = max_attachment_bytes
        else:
            effective_max_attachment_bytes = min(max_attachment_bytes, runner_max_attachment_bytes)

        if sink_timeout_seconds is UNSET:
            runner_sink_timeout = getattr(runner, 'sink_timeout_seconds', UNSET)
            if runner_sink_timeout is UNSET:
                effective_sink_timeout_seconds: float | None = DEFAULT_EVENT_SINK_TIMEOUT_SECONDS
            else:
                if runner_sink_timeout is not None:
                    validate_positive_finite_number(
                        runner_sink_timeout,
                        label='runner.sink_timeout_seconds',
                    )
                effective_sink_timeout_seconds = runner_sink_timeout
        else:
            if sink_timeout_seconds is not None:
                validate_positive_finite_number(
                    sink_timeout_seconds,
                    label='sink_timeout_seconds',
                )
            effective_sink_timeout_seconds = sink_timeout_seconds

        self._validate_postcondition_args(
            postcondition,
            postcondition_name,
            missing_postcondition_message='postcondition_name cannot be set when postcondition is None.',
        )

        self._validate_output_schema_args(output_schema, output_schema_name)

        self._runner = runner
        self._system_prompt = system_prompt
        self._trace_writer = trace_writer
        self._budget_limits = budget_limits
        self._semaphore = semaphore
        self._agent_semaphore = agent_semaphore
        self._agent_name = agent_name
        self._queue_timeout_seconds = queue_timeout_seconds
        self._postcondition = postcondition
        self._postcondition_name = postcondition_name
        self._max_attachment_bytes = effective_max_attachment_bytes
        self._sink_timeout_seconds = effective_sink_timeout_seconds
        self._output_schema = output_schema
        self._output_schema_name = output_schema_name
        self._postcondition_disabled_warned: bool = False
        self._output_schema_disabled_warned: bool = False

    @staticmethod
    def _validate_postcondition_args(
            postcondition: PostconditionInput | None,
            postcondition_name: str | None,
            *,
            missing_postcondition_message: str = "postcondition_name requires an explicit postcondition.",
    ) -> None:
        if postcondition_name is not None:
            if not is_non_empty_str(postcondition_name):
                raise ValueError("postcondition_name must be a non-empty string.")
            if postcondition is None:
                raise ValueError(missing_postcondition_message)

        if postcondition is not None:
            validate_postcondition_input(postcondition, name=postcondition_name)

    @staticmethod
    def _validate_output_schema_args(
            output_schema: type[BaseModel] | None,
            output_schema_name: str | None,
    ) -> None:
        if output_schema_name is not None:
            if not is_non_empty_str(output_schema_name):
                raise ValueError('output_schema_name must be a non-empty string.')
            if output_schema is None:
                raise ValueError('output_schema_name cannot be set when output_schema is None.')

        if output_schema is not None:
            validate_output_schema(output_schema, name=output_schema_name)

    def _resolve_budget_limits(self, budget_limits: BudgetLimits | Unset) -> BudgetLimits:
        """Resolve an optional per-run ``budget_limits`` override fail-fast."""
        if budget_limits is UNSET:
            return self._budget_limits

        if not isinstance(budget_limits, BudgetLimits):
            raise TypeError(
                f'budget_limits must be a BudgetLimits instance; got {type(budget_limits).__name__}.'
            )

        if budget_limits.max_tokens < MIN_EXPECTED_TOKENS:
            raise ValueError(
                f'budget_limits.max_tokens={budget_limits.max_tokens} is below '
                f'MIN_EXPECTED_TOKENS={MIN_EXPECTED_TOKENS}; '
                'every LLM step would be rejected by the pre-flight token check.'
            )

        return budget_limits

    def _validate_and_resolve_run_args(
            self,
            messages: Sequence[Message],
            *,
            postcondition: PostconditionInput | None | Unset,
            postcondition_name: str | None,
            output_schema: type[BaseModel] | None | Unset,
            output_schema_name: str | None,
            budget_limits: BudgetLimits | Unset,
            metadata: Mapping[str, Any] | None,
    ) -> tuple[
        list[dict[str, Any]],
        PostconditionInput | None,
        str | None,
        bool,
        type[BaseModel] | None,
        str | None,
        bool,
        BudgetLimits,
        dict[str, Any],
    ]:
        """Validate messages envelope, postcondition/output_schema/budget overrides, and metadata synchronously."""
        if not messages:
            raise ValueError('Messages cannot be empty.')

        for message in messages:
            if message.role not in ('user', 'assistant'):
                raise ValueError(f"unsupported role {message.role!r}; only 'user' and 'assistant' are allowed.")

        postcondition_disabled_for_run = False
        if postcondition is UNSET:
            if postcondition_name is not None:
                if not is_non_empty_str(postcondition_name):
                    raise ValueError("postcondition_name must be a non-empty string.")
                raise ValueError('postcondition_name requires an explicit postcondition override.')
            effective_postcondition: PostconditionInput | None = self._postcondition
            effective_postcondition_name: str | None = self._postcondition_name
        elif postcondition is None:
            if postcondition_name is not None:
                if not is_non_empty_str(postcondition_name):
                    raise ValueError("postcondition_name must be a non-empty string.")
                raise ValueError('postcondition_name cannot be set when postcondition is None.')
            effective_postcondition = None
            effective_postcondition_name = None
            postcondition_disabled_for_run = self._postcondition is not None
        else:
            self._validate_postcondition_args(
                postcondition,
                postcondition_name,
                missing_postcondition_message='postcondition_name requires an explicit postcondition override.',
            )
            effective_postcondition = postcondition
            effective_postcondition_name = postcondition_name

        output_schema_disabled_for_run = False
        if output_schema is UNSET:
            if output_schema_name is not None:
                if not is_non_empty_str(output_schema_name):
                    raise ValueError("output_schema_name must be a non-empty string.")
                raise ValueError('output_schema_name requires an explicit output_schema override.')
            effective_output_schema: type[BaseModel] | None = self._output_schema
            effective_output_schema_name: str | None = self._output_schema_name
        elif output_schema is None:
            if output_schema_name is not None:
                if not is_non_empty_str(output_schema_name):
                    raise ValueError("output_schema_name must be a non-empty string.")
                raise ValueError('output_schema_name cannot be set when output_schema is None.')
            effective_output_schema = None
            effective_output_schema_name = None
            output_schema_disabled_for_run = self._output_schema is not None
        else:
            self._validate_output_schema_args(output_schema, output_schema_name)
            effective_output_schema = output_schema
            effective_output_schema_name = output_schema_name

        effective_budget_limits = self._resolve_budget_limits(budget_limits)

        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError(f'metadata must be a Mapping or None; got {type(metadata).__name__}.')

        metadata_snapshot = dict(metadata) if metadata is not None else {}
        raw_messages = [
            {
                'role': message.role,
                'content': message.content,
            }
            for message in messages
        ]

        return (
            raw_messages,
            effective_postcondition,
            effective_postcondition_name,
            postcondition_disabled_for_run,
            effective_output_schema,
            effective_output_schema_name,
            output_schema_disabled_for_run,
            effective_budget_limits,
            metadata_snapshot,
        )

    async def _prepare_run_inputs(
            self,
            messages: Sequence[Message],
            *,
            postcondition: PostconditionInput | None | Unset,
            postcondition_name: str | None,
            output_schema: type[BaseModel] | None | Unset,
            output_schema_name: str | None,
            budget_limits: BudgetLimits | Unset,
            metadata: Mapping[str, Any] | None,
    ) -> _PreparedRunInputs:
        """Validate and snapshot run arguments asynchronously before acquiring concurrency slots."""
        (
            raw_messages,
            effective_postcondition,
            effective_postcondition_name,
            postcondition_disabled_for_run,
            effective_output_schema,
            effective_output_schema_name,
            output_schema_disabled_for_run,
            effective_budget_limits,
            metadata_snapshot,
        ) = self._validate_and_resolve_run_args(
            messages,
            postcondition=postcondition,
            postcondition_name=postcondition_name,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            budget_limits=budget_limits,
            metadata=metadata,
        )

        history = await snapshot_initial_messages_async(
            raw_messages,
            max_attachment_bytes=self._max_attachment_bytes,
        )

        return _PreparedRunInputs(
            history=history,
            staged_history=None,
            postcondition=effective_postcondition,
            postcondition_name=effective_postcondition_name,
            postcondition_disabled_for_run=postcondition_disabled_for_run,
            output_schema=effective_output_schema,
            output_schema_name=effective_output_schema_name,
            output_schema_disabled_for_run=output_schema_disabled_for_run,
            budget_limits=effective_budget_limits,
            metadata=metadata_snapshot,
        )

    def _prepare_stream_inputs(
            self,
            messages: Sequence[Message],
            *,
            postcondition: PostconditionInput | None | Unset,
            postcondition_name: str | None,
            output_schema: type[BaseModel] | None | Unset,
            output_schema_name: str | None,
            budget_limits: BudgetLimits | Unset,
            metadata: Mapping[str, Any] | None,
    ) -> _PreparedRunInputs:
        """Validate arguments and synchronously stage non-binary structures for :meth:`stream`."""
        (
            raw_messages,
            effective_postcondition,
            effective_postcondition_name,
            postcondition_disabled_for_run,
            effective_output_schema,
            effective_output_schema_name,
            output_schema_disabled_for_run,
            effective_budget_limits,
            metadata_snapshot,
        ) = self._validate_and_resolve_run_args(
            messages,
            postcondition=postcondition,
            postcondition_name=postcondition_name,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            budget_limits=budget_limits,
            metadata=metadata,
        )

        staged_history = stage_initial_messages(
            raw_messages,
            max_attachment_bytes=self._max_attachment_bytes,
        )

        return _PreparedRunInputs(
            history=None,
            staged_history=staged_history,
            postcondition=effective_postcondition,
            postcondition_name=effective_postcondition_name,
            postcondition_disabled_for_run=postcondition_disabled_for_run,
            output_schema=effective_output_schema,
            output_schema_name=effective_output_schema_name,
            output_schema_disabled_for_run=output_schema_disabled_for_run,
            budget_limits=effective_budget_limits,
            metadata=metadata_snapshot,
        )

    @asynccontextmanager
    async def _acquire_slot(self) -> AsyncIterator[None]:
        """Acquire optional per-agent and global semaphore slots in fixed order within ``queue_timeout_seconds``."""
        # Fixed order (agent_semaphore -> semaphore) prevents one agent's queue from starving the global pool
        # and avoids lock-order deadlocks; release any partially acquired permit on timeout or cancellation
        agent_acquired = False
        global_acquired = False
        try:
            async with asyncio.timeout(self._queue_timeout_seconds):
                if self._agent_semaphore is not None:
                    await self._agent_semaphore.acquire()
                    agent_acquired = True
                await self._semaphore.acquire()
                global_acquired = True
        except TimeoutError as exc:
            if global_acquired:
                self._semaphore.release()
            if agent_acquired:
                assert self._agent_semaphore is not None
                self._agent_semaphore.release()
            raise AgentQueueTimeoutError(
                f"Timed out waiting for a free agent slot after {self._queue_timeout_seconds}s."
            ) from exc
        except BaseException:
            if global_acquired:
                self._semaphore.release()
            if agent_acquired:
                assert self._agent_semaphore is not None
                self._agent_semaphore.release()
            raise

        try:
            yield
        finally:
            self._semaphore.release()
            if self._agent_semaphore is not None:
                self._agent_semaphore.release()

    async def _run_non_streaming_with_events(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink,
    ) -> AgentResult:
        """Execute a plain :class:`AgentRunner` with service-level ``RunStartedEvent`` / ``FinishedEvent`` emission."""
        await emit_agent_event(
            event_sink,
            RunStartedEvent(
                run_id=trace.run_id,
                agent_name=trace.agent_name,
            ),
        )
        finished_event_attempted = False

        def _record_consumer_timeout() -> None:
            if getattr(event_sink, CONSUMER_TIMED_OUT_ATTR, False) is True and not trace.finished:
                trace.error(
                    step=0,
                    kind='stream_consumer_timeout',
                    message='TimeoutError',
                    latency_ms=0,
                    budget=Budget(limits=task.budget_limits),
                )

        try:
            result = await self._runner.run(task, trace=trace)
            finished_event_attempted = True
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
            if not finished_event_attempted:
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
            if not finished_event_attempted:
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

    async def _execute_prepared_run(
            self,
            prepared: _PreparedRunInputs,
            *,
            event_sink: EventSink | None = None,
    ) -> AgentResult:
        """
        Shared resource-management execution core for :meth:`run` and :class:`AgentEventStream`.

        CONTRACT: completes any deferred buffer freezing from :func:`~det_spine.domain.stage_initial_messages`
        before slot acquisition, acquires concurrency slots, creates ``Trace``, binds ``run_id`` strictly inside
        the executing task's ``ContextVar`` scope, opens ``with trace:``, guards ``event_sink`` via
        :func:`~det_spine.domain.guard_event_sink` (using ``timeout_seconds=None`` for the internal stream queue
        sink and ``self._sink_timeout_seconds`` for user sinks), and delegates to ``run_streaming()`` for
        :class:`StreamingAgentRunner` implementations (or ``run()`` with service-level lifecycle events for plain
        :class:`AgentRunner` implementations).
        """
        if prepared.history is not None:
            history = prepared.history
        else:
            assert prepared.staged_history is not None
            history = await prepared.staged_history.finalize_async()

        async with self._acquire_slot():
            task = Task._from_validated(
                system_prompt=self._system_prompt,
                initial_messages=history,
                postcondition=prepared.postcondition,
                postcondition_name=prepared.postcondition_name,
                output_schema=prepared.output_schema,
                output_schema_name=prepared.output_schema_name,
                budget_limits=prepared.budget_limits,
                metadata=prepared.metadata,
            )

            raw_model_name = getattr(self._runner, 'model_name', None)
            runner_model_name = raw_model_name if is_non_empty_str(raw_model_name) else None
            writer_closed = self._trace_writer is not None and self._trace_writer.closed
            if writer_closed:
                trace = Trace(
                    None,
                    agent_name=self._agent_name,
                    model=runner_model_name,
                    budget_limits=prepared.budget_limits,
                )
            else:
                trace = Trace(
                    self._trace_writer,
                    agent_name=self._agent_name,
                    model=runner_model_name,
                    budget_limits=prepared.budget_limits,
                )

            if isinstance(event_sink, _QueueEventSink):
                event_sink.bind_run_id(trace.run_id)

            with bind_run_id(trace.run_id):
                if writer_closed:
                    logger.warning(
                        'Trace writer is closed; continuing without tracing',
                        extra={'run_id': trace.run_id, 'error_code': 'trace_create_failed'},
                    )
                if (
                        prepared.postcondition_disabled_for_run
                        and self._postcondition is not None
                        and not self._postcondition_disabled_warned
                ):
                    self._postcondition_disabled_warned = True
                    rule = resolve_postcondition_name(self._postcondition, self._postcondition_name)
                    logger.warning(
                        'Postcondition disabled for run via explicit postcondition=None '
                        '(agent=%r, rule=%r); further occurrences on this service instance will not be logged.',
                        self._agent_name,
                        rule,
                        extra={
                            'run_id': trace.run_id,
                            'error_code': 'postcondition_disabled_for_run',
                            'agent': self._agent_name,
                            'rule': rule,
                        },
                    )
                if (
                        prepared.output_schema_disabled_for_run
                        and self._output_schema is not None
                        and not self._output_schema_disabled_warned
                ):
                    self._output_schema_disabled_warned = True
                    schema_rule = (
                        f"output_schema:{self._output_schema_name or self._output_schema.__name__}"
                    )
                    logger.warning(
                        'Output schema disabled for run via explicit output_schema=None '
                        '(agent=%r, rule=%r); further occurrences on this service instance will not be logged.',
                        self._agent_name,
                        schema_rule,
                        extra={
                            'run_id': trace.run_id,
                            'error_code': 'output_schema_disabled_for_run',
                            'agent': self._agent_name,
                            'rule': schema_rule,
                        },
                    )
                with trace:
                    try:
                        if event_sink is None:
                            return await self._runner.run(task, trace=trace)

                        sink_timeout = (
                            None
                            if isinstance(event_sink, _QueueEventSink)
                            else self._sink_timeout_seconds
                        )
                        with guard_event_sink(
                                event_sink,
                                run_id=trace.run_id,
                                agent_name=trace.agent_name,
                                timeout_seconds=sink_timeout,
                        ) as guarded_sink:
                            if isinstance(self._runner, StreamingAgentRunner):
                                return await self._runner.run_streaming(
                                    task,
                                    trace=trace,
                                    event_sink=guarded_sink,
                                )

                            return await self._run_non_streaming_with_events(
                                task,
                                trace=trace,
                                event_sink=guarded_sink,
                            )
                    except Exception:
                        logger.error(
                            'Unhandled exception during agent run',
                            exc_info=True,
                            extra={
                                'run_id': trace.run_id,
                                'error_code': 'unexpected_error',
                                'agent': self._agent_name,
                            },
                        )
                        raise

    async def run(
            self,
            messages: Sequence[Message],
            *,
            postcondition: PostconditionInput | None | Unset = UNSET,
            postcondition_name: str | None = None,
            output_schema: type[BaseModel] | None | Unset = UNSET,
            output_schema_name: str | None = None,
            budget_limits: BudgetLimits | Unset = UNSET,
            metadata: Mapping[str, Any] | None = None,
            event_sink: EventSink | None = None,
    ) -> AgentResult:
        """
        Execute the configured runner for the conversation history.

        CONTRACT:
        - Validates ``event_sink``, ``messages``, ``postcondition`` / ``postcondition_name`` (per
          :func:`~det_spine.domain.validate_postcondition_input`), ``output_schema`` / ``output_schema_name`` (per
          :func:`~det_spine.domain.validate_output_schema`), ``budget_limits`` (when not ``UNSET``, must be a
          :class:`BudgetLimits` with ``max_tokens >= MIN_EXPECTED_TOKENS``), and ``metadata`` (shallow-copied per
          :attr:`~det_spine.domain.Task.metadata`), and deep-snapshots ``messages`` via
          :func:`~det_spine.domain.snapshot_initial_messages_async` using the effective ``max_attachment_bytes`` cap
          before acquiring concurrency slots, so invalid inputs never consume a slot and caller mutation while queued
          cannot affect the run.
        - Acquires optional ``agent_semaphore`` then global ``semaphore`` in fixed order under
          ``queue_timeout_seconds``; ``BudgetLimits.max_seconds`` starts inside the acquired slot(s) so queue wait is
          excluded, and a queue timeout raises :class:`AgentQueueTimeoutError` without leaking any permit.
        - When ``event_sink`` is provided, guards it via :func:`~det_spine.domain.guard_event_sink` with
          ``sink_timeout_seconds`` and pushes lifecycle :data:`~det_spine.domain.AgentEvent` notifications via
          ``runner.run_streaming()`` if ``runner`` implements :class:`~det_spine.runner.StreamingAgentRunner`, or
          emits service-level ``RunStartedEvent`` / ``FinishedEvent`` around ``runner.run()`` otherwise.
        - Omitting ``postcondition`` (``UNSET``) inherits the service default; passing ``postcondition=None``
          explicitly disables verification for this run (producing ``TerminationReason.DONE_UNVERIFIED`` on normal
          completion, and emitting a one-shot ``WARNING`` per service instance with
          ``error_code='postcondition_disabled_for_run'`` when a service default ``postcondition`` is configured).
          A per-run ``postcondition`` override without ``postcondition_name`` resets the rule identifier to ``None``
          rather than inheriting the service default.
        - ``output_schema`` follows the same ``UNSET`` / ``None`` / override semantics: ``UNSET`` inherits the
          service default, ``None`` disables structured output verification for this run (one-shot ``WARNING``
          with ``error_code='output_schema_disabled_for_run'`` when a service default is configured), and a
          ``BaseModel`` subclass overrides it (validated pre-slot per
          :func:`~det_spine.domain.validate_output_schema`; ``output_schema_name`` resets to ``None`` unless
          explicitly provided).
        - Omitting ``budget_limits`` (``UNSET``) inherits the service default; passing a :class:`BudgetLimits`
          instance overrides the limits for this run (forwarded to :class:`Task`, ``Trace(..., budget_limits=...)``
          for the ``t='start'`` header, and non-streaming event fallback accounting).
        - Falls back to a no-op ``Trace(None)`` if ``trace_writer`` is already closed. Owns the ``Trace`` lifecycle via
          ``with trace:`` inside a stdlib ``contextvars.ContextVar`` scope (``run_id`` readable via
          :func:`~det_spine.get_current_run_id`, restored on exit); unhandled runner exceptions are recorded as
          ``unexpected_error`` (hashed, PII-minimized) and propagate to the caller.

        Args:
            messages: Non-empty sequence of :class:`Message` objects exposing ``.role`` and ``.content`` attributes
                (not raw ``dict`` mappings).
            postcondition: Optional per-run verifier: ``UNSET`` (default) inherits the service default, ``None``
                disables verification for this run, and any input accepted by
                :func:`~det_spine.domain.validate_postcondition_input` overrides the service default.
            postcondition_name: Optional rule identifier for an explicit per-run ``postcondition`` override
                (validated per :func:`~det_spine.domain.validate_postcondition_input`).
            output_schema: Optional per-run structured output schema: ``UNSET`` (default) inherits the service
                default, ``None`` disables it for this run, and a ``BaseModel`` subclass overrides it.
            output_schema_name: Optional rule identifier for an explicit per-run ``output_schema`` override.
            budget_limits: Optional per-run :class:`BudgetLimits` override: ``UNSET`` (default) inherits the
                service default; explicit overrides require ``max_tokens >= MIN_EXPECTED_TOKENS``.
            metadata: Optional host-supplied run metadata mapping (see :attr:`~det_spine.domain.Task.metadata`).
            event_sink: Optional non-blocking async :class:`~det_spine.domain.EventSink` receiving
                lifecycle events during the run.

        Returns:
            Stable result of the agent run.

        Raises:
            ValueError: If ``messages`` fails :func:`~det_spine.domain.snapshot_initial_messages_async` (including
                effective ``max_attachment_bytes``), ``budget_limits`` (not ``UNSET``) has
                ``max_tokens < MIN_EXPECTED_TOKENS``, or ``postcondition_name`` is passed when ``postcondition``
                is ``UNSET`` or ``None`` or fails :func:`~det_spine.domain.validate_postcondition_input`, or
                ``output_schema_name`` is passed when ``output_schema`` is ``UNSET`` or ``None``, or
                ``output_schema`` (not ``UNSET``/``None``) fails
                :func:`~det_spine.domain.validate_output_schema`.
            TypeError: If ``postcondition`` (not ``UNSET``/``None``) fails
                :func:`~det_spine.domain.validate_postcondition_input`, ``output_schema`` (not
                ``UNSET``/``None``) is not a ``BaseModel`` subclass, ``budget_limits`` (not ``UNSET``) is not a
                :class:`BudgetLimits` instance, ``metadata`` is not a ``Mapping`` or ``None``, or ``event_sink``
                fails :func:`~det_spine.domain.validate_event_sink`.
            AgentQueueTimeoutError: If waiting for free semaphore slots exceeds ``queue_timeout_seconds``.
        """
        validated_sink = validate_event_sink(event_sink, allow_none=True)

        prepared = await self._prepare_run_inputs(
            messages,
            postcondition=postcondition,
            postcondition_name=postcondition_name,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            budget_limits=budget_limits,
            metadata=metadata,
        )
        return await self._execute_prepared_run(prepared, event_sink=validated_sink)

    def stream(
            self,
            messages: Sequence[Message],
            *,
            postcondition: PostconditionInput | None | Unset = UNSET,
            postcondition_name: str | None = None,
            output_schema: type[BaseModel] | None | Unset = UNSET,
            output_schema_name: str | None = None,
            budget_limits: BudgetLimits | Unset = UNSET,
            metadata: Mapping[str, Any] | None = None,
            max_queue_size: int = DEFAULT_EVENT_QUEUE_SIZE,
            queue_put_timeout_seconds: float | None = DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS,
    ) -> AgentEventStream:
        """
        Create a bounded async lifecycle event stream for a single agent run.

        CONTRACT:
        - Synchronously validates ``max_queue_size``, ``queue_put_timeout_seconds``, ``messages``, ``postcondition`` /
          ``postcondition_name`` and ``output_schema`` / ``output_schema_name`` (same ``UNSET`` vs. ``None``
          override semantics as :meth:`run`), ``budget_limits`` (same ``UNSET`` vs. :class:`BudgetLimits` override
          and ``MIN_EXPECTED_TOKENS`` floor as :meth:`run`), and ``metadata``
          (shallow-copied per :attr:`~det_spine.domain.Task.metadata`), and stages ``messages`` via
          :func:`~det_spine.domain.stage_initial_messages` using the effective ``max_attachment_bytes`` cap
          (completing any deferred buffer freezing when iteration starts, before slot acquisition).
        - Shares :meth:`_execute_prepared_run` with :meth:`run` (same semaphore order, ``Trace`` ownership, and
          one-shot ``postcondition_disabled_for_run`` / ``output_schema_disabled_for_run`` warnings) inside a
          dedicated background ``asyncio.Task``,
          binding ``run_id`` strictly in that task's ``ContextVar`` scope. Always consume with
          ``async with service.stream(...) as stream:`` or ``contextlib.aclosing(...)`` so early exit cancels
          the producer and releases concurrency slots, ``Trace``, and ``ContextVar`` immediately.

        Args:
            messages: Non-empty sequence of :class:`Message` objects exposing ``.role`` and ``.content`` attributes
                (not raw ``dict`` mappings).
            postcondition: Optional per-run verifier (same override semantics as :meth:`run`).
            postcondition_name: Optional rule identifier for an explicit per-run ``postcondition`` override
                (validated per :func:`~det_spine.domain.validate_postcondition_input`).
            output_schema: Optional per-run structured output schema (same override semantics as :meth:`run`).
            output_schema_name: Optional rule identifier for an explicit per-run ``output_schema`` override.
            budget_limits: Optional per-run :class:`BudgetLimits` override (same override semantics as :meth:`run`).
            metadata: Optional host-supplied run metadata mapping (see :attr:`~det_spine.domain.Task.metadata`).
            max_queue_size: Maximum buffered events in the internal ``asyncio.Queue`` before applying
                backpressure to the producer. Defaults to :data:`DEFAULT_EVENT_QUEUE_SIZE`.
            queue_put_timeout_seconds: Maximum seconds the producer waits when putting an event (or the
                terminal stream sentinel) onto a full queue before aborting and releasing run resources
                (``None`` waits indefinitely). Defaults to :data:`DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS`.

        Returns:
            Lazy bounded :class:`AgentEventStream` yielding lifecycle :data:`~det_spine.domain.AgentEvent` items.

        Raises:
            ValueError: If ``max_queue_size`` is not a positive ``int``, ``queue_put_timeout_seconds`` is
                provided and is not a positive finite number, ``messages`` fails
                :func:`~det_spine.domain.stage_initial_messages`, ``budget_limits`` (not ``UNSET``) has
                ``max_tokens < MIN_EXPECTED_TOKENS``, or ``postcondition_name`` /
                ``output_schema_name`` is passed when the corresponding override is ``UNSET`` or ``None`` or
                fails :func:`~det_spine.domain.validate_postcondition_input` /
                :func:`~det_spine.domain.validate_output_schema`.
            TypeError: If ``postcondition`` (not ``UNSET``/``None``) fails
                :func:`~det_spine.domain.validate_postcondition_input`, ``output_schema`` (not
                ``UNSET``/``None``) is not a ``BaseModel`` subclass, ``budget_limits`` (not ``UNSET``) is not a
                :class:`BudgetLimits` instance, or ``metadata`` is not a ``Mapping`` or ``None``.
        """
        validate_positive_int(max_queue_size, label='max_queue_size')
        if queue_put_timeout_seconds is not None:
            validate_positive_finite_number(
                queue_put_timeout_seconds,
                label='queue_put_timeout_seconds',
            )
        prepared = self._prepare_stream_inputs(
            messages,
            postcondition=postcondition,
            postcondition_name=postcondition_name,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            budget_limits=budget_limits,
            metadata=metadata,
        )
        return AgentEventStream(
            service=self,
            prepared=prepared,
            max_queue_size=max_queue_size,
            queue_put_timeout_seconds=queue_put_timeout_seconds,
        )

    def estimate(
            self,
            messages: Sequence[Message],
            *,
            budget_limits: BudgetLimits | Unset = UNSET,
    ) -> PreflightEstimate:
        """
        Synchronously estimate context fit, trimming impact, and heuristic token/cost bounds with zero I/O.

        CONTRACT: advisory zero-I/O wrapper over :func:`~det_spine.context.estimate_preflight_cost`.
        Validates ``messages`` and optional ``budget_limits`` using the same rules as :meth:`run` and
        :meth:`stream`, enforces ``self._max_attachment_bytes`` without copying binary buffers or hashing
        payloads, and reads runner metadata via read-only attributes without acquiring concurrency slots,
        opening a ``Trace``, modifying ``ContextVar`` state, or invoking async dynamic toolset resolvers.
        For external runners that do not expose tool schema sizes, ``assumptions`` includes
        ``'tool_schema_chars_unavailable_for_external_runner'``.

        Args:
            messages: Non-empty sequence of :class:`Message` objects exposing ``.role`` and ``.content`` attributes
                (not raw ``dict`` mappings).
            budget_limits: Optional per-run :class:`BudgetLimits` override: ``UNSET`` (default) inherits the
                service default; explicit overrides require ``max_tokens >= MIN_EXPECTED_TOKENS``.

        Returns:
            Frozen :class:`~det_spine.context.PreflightEstimate`.

        Raises:
            ValueError: If ``messages`` is empty, contains an unsupported role, fails attachment or structural
                validation per :func:`~det_spine.domain.project_initial_messages_for_sizing`, or
                ``budget_limits`` (not ``UNSET``) has ``max_tokens < MIN_EXPECTED_TOKENS``.
            TypeError: If ``budget_limits`` (not ``UNSET``) is not a :class:`BudgetLimits` instance.
        """
        if not messages:
            raise ValueError('Messages cannot be empty.')

        for message in messages:
            if message.role not in ('user', 'assistant'):
                raise ValueError(f"unsupported role {message.role!r}; only 'user' and 'assistant' are allowed.")

        effective_budget_limits = self._resolve_budget_limits(budget_limits)
        raw_messages = [
            {
                'role': message.role,
                'content': message.content,
            }
            for message in messages
        ]

        raw_context_limits = getattr(self._runner, 'context_limits', None)
        context_limits = (
            raw_context_limits
            if isinstance(raw_context_limits, ContextLimits)
            else DEFAULT_CONTEXT_LIMITS
        )

        raw_tariff = getattr(self._runner, 'tariff', None)
        tariff = raw_tariff if isinstance(raw_tariff, TariffRates) else None

        raw_policy = getattr(self._runner, 'policy', None)
        policy = raw_policy if isinstance(raw_policy, AgentPolicy) else None

        raw_max_output = getattr(self._runner, 'configured_max_tokens', None)
        max_output_tokens_per_step = raw_max_output if is_positive_int(raw_max_output) else None

        raw_base_chars = getattr(self._runner, 'base_tool_schema_chars', None)
        raw_dynamic_chars = getattr(self._runner, 'dynamic_pool_schema_chars', None)
        if is_non_negative_int(raw_base_chars) and is_non_negative_int(raw_dynamic_chars):
            base_tool_schema_chars: int | None = raw_base_chars
            dynamic_pool_schema_chars: int | None = raw_dynamic_chars
        else:
            base_tool_schema_chars = None
            dynamic_pool_schema_chars = None

        raw_has_dynamic = getattr(self._runner, 'has_dynamic_toolsets', None)
        has_dynamic_toolsets: bool | None = raw_has_dynamic if isinstance(raw_has_dynamic, bool) else None

        return estimate_preflight_cost(
            self._system_prompt,
            raw_messages,
            context_limits=context_limits,
            tariff=tariff,
            budget_limits=effective_budget_limits,
            policy=policy,
            max_output_tokens_per_step=max_output_tokens_per_step,
            base_tool_schema_chars=base_tool_schema_chars,
            dynamic_pool_schema_chars=dynamic_pool_schema_chars,
            has_dynamic_toolsets=has_dynamic_toolsets,
            max_attachment_bytes=self._max_attachment_bytes,
        )
