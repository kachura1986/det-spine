import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, Literal, Protocol

from ._context import bind_run_id
from ._utils import is_non_empty_str
from .domain import (
    AgentResult,
    BudgetLimits,
    Postcondition,
    Task,
    resolve_postcondition_name,
    validate_initial_messages,
    validate_postcondition,
)
from .domain.types import UNSET, MessageContent, Unset
from .runner import AgentRunner
from .tracing import Trace, TraceWriter

logger = logging.getLogger(__name__)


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
            postcondition: Postcondition | None = None,
            postcondition_name: str | None = None,
            agent_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        """
        Initialize the service.

        CONTRACT: ``runner``, ``semaphore``, optional ``agent_semaphore``, and ``trace_writer`` are injected by the
        composition root so execution runtime wiring, two-level concurrency limits, and background trace I/O are
        configured in one place and shared across services. ``agent_semaphore`` must be a distinct instance from
        ``semaphore`` (passing the same instance fails fast to prevent double permit consumption or self-deadlock).
        ``AgentService`` owns the per-run ``Trace`` lifecycle.

        Args:
            runner: Execution backend implementing :class:`AgentRunner` for a single task run.
            system_prompt: System instructions used to build the context window.
            trace_writer: Shared background writer for trace JSONL files. None disables tracing.
            budget_limits: Per-run resource limits.
            semaphore: Shared global concurrency guard for ``run()``.
            agent_name: Agent identifier written to every trace record and copied into
                :class:`AgentResult` (``None`` for ad-hoc runs).
            queue_timeout_seconds: Max seconds to wait for free concurrency slots before raising
                :class:`AgentQueueTimeoutError` (``None`` = infinite).
            postcondition: Default synchronous final-answer verifier applied when
                ``run()`` does not specify an override (``None`` = unverified).
            postcondition_name: Optional rule identifier recorded in postcondition trace events
                for the default ``postcondition``; must be ``None`` when ``postcondition`` is ``None``.
            agent_semaphore: Optional per-agent (or agent-group) concurrency guard acquired before
                ``semaphore`` so queued runs for one agent do not starve the global pool.

        Raises:
            ValueError: If ``agent_semaphore is semaphore``, or ``postcondition_name`` is blank or
                provided without ``postcondition``.
            TypeError: If ``postcondition`` is provided and is not a synchronous callable.
        """
        if agent_semaphore is semaphore:
            raise ValueError('agent_semaphore must not be the same Semaphore instance as semaphore.')

        self._validate_postcondition_args(
            postcondition,
            postcondition_name,
            missing_postcondition_message='postcondition_name cannot be set when postcondition is None.',
        )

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
        self._postcondition_disabled_warned: bool = False

    @staticmethod
    def _validate_postcondition_args(
            postcondition: Postcondition | None,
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
            validate_postcondition(postcondition, name=postcondition_name)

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

    async def run(
            self,
            messages: Sequence[Message],
            *,
            postcondition: Postcondition | None | Unset = UNSET,
            postcondition_name: str | None = None,
            metadata: Mapping[str, Any] | None = None,
    ) -> AgentResult:
        """
        Execute the configured runner for the conversation history.

        CONTRACT:
        - Validates ``messages`` (including multimodal ``content``), ``postcondition``, ``postcondition_name``, and
          ``metadata``; deep-snapshots ``messages`` (including nested multimodal mappings, lists, ``vendor_metadata``,
          and mutable binary buffers) and shallow-snapshots ``metadata`` before acquiring concurrency slots, so a
          queue wait never wastes a slot and caller mutation while queued cannot affect the run. ``metadata`` is
          never serialized into JSONL ``Trace`` files.
        - Omitting ``postcondition`` (``UNSET``) inherits the service default; passing ``postcondition=None``
          explicitly disables verification for this run (producing ``TerminationReason.DONE_UNVERIFIED`` on normal
          completion, and emitting a one-shot ``WARNING`` per service instance with
          ``error_code='postcondition_disabled_for_run'`` when a service default ``postcondition`` is configured).
          A per-run ``postcondition`` override without ``postcondition_name`` resets the rule identifier to ``None``
          rather than inheriting the service default. Execution mechanics — when the verifier runs, retry limits, and
          terminal statuses such as ``BUDGET_*`` / ``POSTCONDITION_FAILED`` / ``POSTCONDITION_ERROR`` — are governed
          by :class:`~det_spine.domain.AgentPolicy` and reported via :class:`~det_spine.domain.AgentResult`.
        - ``BudgetLimits.max_seconds`` starts inside the acquired slot(s), so queue wait is
          excluded; a queue timeout raises :class:`AgentQueueTimeoutError` without leaking any slot.
        - Falls back to a no-op ``Trace(None)`` if ``trace_writer`` is already closed. Owns the ``Trace`` lifecycle via
          ``with trace:`` inside a stdlib ``contextvars.ContextVar`` scope (``run_id`` readable via
          :func:`~det_spine.get_current_run_id`, restored on exit); unhandled runner exceptions are recorded as
          ``unexpected_error`` (hashed, PII-minimized) and propagate to the caller.

        Args:
            messages: Complete conversation history.
            postcondition: Optional per-run final-answer verifier: ``UNSET`` (default) inherits the service default,
                ``None`` explicitly disables verification for this run, and a synchronous callable overrides the
                service default.
            postcondition_name: Optional rule identifier for the per-run ``postcondition`` override;
                requires an explicit callable ``postcondition`` override.
            metadata: Optional host-supplied run metadata passed read-only to context-aware tools
                and toolset resolvers (never written to JSONL traces).

        Returns:
            Stable result of the agent run.

        Raises:
            ValueError: If ``messages`` is empty or fails validation per ``Task`` /
                :func:`~det_spine.domain.validate_initial_messages`, or ``postcondition_name`` is blank or
                passed without an explicit callable ``postcondition`` override.
            TypeError: If ``postcondition`` is provided (not ``UNSET``/``None``) and is not a synchronous callable,
                or ``metadata`` is provided and is not a ``Mapping``.
            AgentQueueTimeoutError: If waiting for free semaphore slots exceeds ``queue_timeout_seconds``.
        """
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
            effective_postcondition: Postcondition | None = self._postcondition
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

        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError(f'metadata must be a Mapping or None; got {type(metadata).__name__}.')

        metadata_snapshot = dict(metadata) if metadata is not None else {}

        history = validate_initial_messages([
            {
                'role': message.role,
                'content': message.content,
            }
            for message in messages
        ])

        async with self._acquire_slot():
            task = Task._from_validated(
                system_prompt=self._system_prompt,
                initial_messages=history,
                postcondition=effective_postcondition,
                postcondition_name=effective_postcondition_name,
                budget_limits=self._budget_limits,
                metadata=metadata_snapshot,
            )

            writer_closed = self._trace_writer is not None and self._trace_writer.closed
            if writer_closed:
                trace = Trace(None, agent_name=self._agent_name)
            else:
                trace = Trace(self._trace_writer, agent_name=self._agent_name)

            with bind_run_id(trace.run_id):
                if writer_closed:
                    logger.warning(
                        'Trace writer is closed; continuing without tracing',
                        extra={'run_id': trace.run_id, 'error_code': 'trace_create_failed'},
                    )
                if (
                        postcondition_disabled_for_run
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
                with trace:
                    return await self._runner.run(task, trace=trace)
