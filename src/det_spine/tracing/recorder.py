import json
import logging
import secrets
import time
import warnings
import weakref
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Final, Literal, Self

from .._utils import (
    UNKNOWN_TOOL_PLACEHOLDER,
    is_non_empty_str,
    stable_hash,
    validate_non_negative_finite_number,
    validate_non_negative_int,
    validate_positive_finite_number,
    validate_positive_int,
)
from .._version import TRACE_SCHEMA_VERSION as TRACE_SCHEMA_VERSION
from .._version import __version__
from ..domain import Budget, BudgetLimits, Finalization, Reply, TerminationReason
from ..tools import ToolErrorCode, ToolResult
from .retention import MAX_FILE_BYTES as MAX_FILE_BYTES
from .writer import (
    _DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS,
    TraceWriter,
    _format_system_marker,
)

logger = logging.getLogger(__name__)

_INHERIT_MAX_FILE_BYTES: Final[Any] = object()

# Injected by _write(); payloads must not contain these keys or **rec would silently overwrite them
_RESERVED_FIELDS = frozenset({'schema_version', 'run_id', 'agent', 'ts'})


class Trace:
    """
    Records an agent run (start header, every LLM call, tool invocation, postcondition check, error, and final result)
    as versioned JSONL (``schema_version: TRACE_SCHEMA_VERSION``).

    CONTRACT:
        - PII-minimized, pseudonymized tracing (no raw PII) applies to JSONL trace files only; full exception
          details (``exc_info``) go to standard ``logging`` (see ADR 0002,
          ``docs/adr/0002-zero-pii-trace-boundary.md``, for the JSONL vs. ``logging`` boundary).
        - Recording methods and :meth:`close` perform no synchronous filesystem I/O: records are serialized in memory
          and delivered asynchronously via :class:`TraceWriter` (see its docstring for bounded-queue, overflow-marker,
          and buffering mechanics); entering ``with trace:`` emits an initial ``t='start'`` record with worker-side
          ``fh.flush()`` so runs killed mid-flight still leave a trace header, while the post-mortem helper
          :meth:`records` is synchronous and blocking.
        - Per-file size is bounded by ``max_file_bytes`` (inherits ``writer.max_file_bytes`` when omitted,
          or ``MAX_FILE_BYTES`` when ``writer`` is ``None``); once exceeded, further records are dropped
          after a single ``truncated_at_bytes`` marker. Directory retention is managed by
          :class:`TraceWriter` (or out-of-band via :func:`~det_spine.tracing.retention.prune_old_runs` when disabled).

    Lifecycle: ``run_id`` is generated internally; close via :meth:`close` (idempotent) or as a context manager.
    An unclosed trace emits a diagnostic ``ResourceWarning`` via :mod:`weakref.finalize` (no cleanup guarantee).
    ``agent_name``, ``model``, ``budget_limits``, and ``max_file_bytes`` are fixed at construction.
    """

    def __init__(
            self,
            writer: TraceWriter | None,
            *,
            agent_name: str | None = None,
            max_file_bytes: int = _INHERIT_MAX_FILE_BYTES,
            model: str | None = None,
            budget_limits: BudgetLimits | None = None,
    ) -> None:
        """
        Initialize a new run trace backed by ``writer`` (or act as no-op if ``writer`` is ``None``).

        CONTRACT: If ``writer`` is ``None``, tracing is entirely disabled. No commands are enqueued, no finalizer is
        attached, and ``ResourceWarning`` is suppressed. If ``writer`` rejects the open command (e.g. closing or
        data queue full), the trace degrades to the same no-op state (``path`` is ``None``, no finalizer).
        Omitting ``max_file_bytes`` inherits ``writer.max_file_bytes`` (or ``MAX_FILE_BYTES`` when ``writer`` is
        ``None``); passing an explicit value (including invalid values such as ``None``), ``agent_name``, ``model``,
        or ``budget_limits`` is validated fail-fast before opening the file or registering ``weakref.finalize``.

        Args:
            writer: Background trace writer owning the target directory. ``None`` disables tracing.
            agent_name: Name of the agent producing this trace; written to ``agent`` on every
                regular record (``None`` for ad-hoc traces created outside :class:`~det_spine.service.AgentService`).
            max_file_bytes: Maximum accepted payload size in bytes for this trace file before
                emitting ``truncated_at_bytes`` and dropping further records. Defaults to
                ``writer.max_file_bytes`` when ``writer`` is provided, or ``MAX_FILE_BYTES`` otherwise.
            model: Optional model identifier recorded in the ``t='start'`` header upon entering
                ``with trace:``.
            budget_limits: Optional run :class:`~det_spine.domain.BudgetLimits` recorded in the
                ``t='start'`` header upon entering ``with trace:``.

        Raises:
            ValueError: If ``agent_name`` or ``model`` is provided and is not a non-empty string, or
                ``max_file_bytes`` is not a positive ``int``.
            TypeError: If ``budget_limits`` is provided and is not a :class:`~det_spine.domain.BudgetLimits`
                instance.
        """
        if agent_name is not None and not is_non_empty_str(agent_name):
            raise ValueError('agent_name must be a non-empty string when provided.')

        if model is not None and not is_non_empty_str(model):
            raise ValueError('model must be a non-empty string when provided.')

        if budget_limits is not None and not isinstance(budget_limits, BudgetLimits):
            raise TypeError(
                f'budget_limits must be a BudgetLimits instance or None; got {type(budget_limits).__name__}.'
            )

        if max_file_bytes is _INHERIT_MAX_FILE_BYTES:
            resolved_max_file_bytes = writer.max_file_bytes if writer is not None else MAX_FILE_BYTES
        else:
            validate_positive_int(max_file_bytes, label='max_file_bytes')
            resolved_max_file_bytes = max_file_bytes

        self._writer = writer
        self._agent_name = agent_name
        self._model = model
        self._budget_limits = budget_limits
        self._max_file_bytes = resolved_max_file_bytes
        self._run_id = self.generate_run_id()
        self._started = False
        self._finished = False
        self._closed = False
        self._capped = False
        self._bytes_written = 0

        if writer is None:
            self.path: Path | None = None
            self._finalizer = None
            return

        path = writer.runs_dir / f'{self._run_id}.jsonl'
        if not writer._open(self._run_id, path):
            self._writer = None
            self.path = None
            self._finalizer = None
            return

        self.path = path
        self._finalizer = weakref.finalize(self, self._warn_unclosed, self.path)

    @staticmethod
    def generate_run_id() -> str:
        """Generate a filename-safe UTC run identifier (``YYYYMMDD_HHMMSS_<hex8>``)."""
        timestamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
        suffix = secrets.token_hex(4)

        return f'{timestamp}_{suffix}'

    @staticmethod
    def _warn_unclosed(path: Path) -> None:
        """Emit a diagnostic ``ResourceWarning`` for a trace garbage-collected unclosed."""
        warnings.warn(f"Trace {path} was not closed", ResourceWarning, stacklevel=2)

    def close(self) -> None:
        """
        Schedule closing the underlying trace file on the background writer.

        CONTRACT: idempotent, non-blocking, and never raises — a close failure must not mask the original agent error.
        """
        if self._closed:
            return

        self._closed = True

        # Detach before closing so a close failure does not trigger a spurious ResourceWarning
        if self._finalizer is not None:
            self._finalizer.detach()

        if self._writer is not None:
            try:
                self._writer._close(self._run_id)
            except Exception:
                logger.debug(
                    'Failed to schedule trace close on TraceWriter',
                    exc_info=True,
                    extra={'run_id': self._run_id},
                )

    @property
    def closed(self) -> bool:
        """True once :meth:`close` has been called."""
        return self._closed

    @property
    def finished(self) -> bool:
        """
        True once :meth:`finish` has been called on an active trace.

        CONTRACT: latched immediately after the ``_is_active`` check in :meth:`finish` — before
        ``_max_file_bytes`` enforcement and ``TraceWriter`` queue enqueueing — so post-finish exit
        handlers know termination was already initiated even if the record is capped or dropped.
        """
        return self._finished

    @property
    def _is_active(self) -> bool:
        """True when this trace can still accept and enqueue records."""
        return self._writer is not None and not self._closed and not self._capped

    @property
    def run_id(self) -> str:
        """Public run identifier; matches the trace file stem."""
        return self._run_id

    @property
    def agent_name(self) -> str | None:
        """
        Name of the agent that produced this trace (``None`` for ad-hoc runs).

        CONTRACT: read-only property; independent of ``_closed`` — safe to read after :meth:`close`.
        """
        return self._agent_name

    def records(self, *, flush_timeout: float = _DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS) -> list[dict[str, Any]]:
        """
        Flush pending background writes and read back all JSONL records in file order (post-mortem and test helper).

        CONTRACT: synchronous blocking API — NOT safe to call from an asyncio event loop because flushing the
        writer and reading the file (up to ``max_file_bytes`` plus markers) block the calling thread. If the
        background worker is still alive and does not flush within ``flush_timeout`` (e.g. hung storage or an
        incomplete shutdown), raises ``TimeoutError`` rather than returning stale or partial file contents.
        Returns ``[]`` if tracing is disabled or the trace file was never created.

        Args:
            flush_timeout: Maximum seconds to wait for :meth:`TraceWriter.flush` when the worker is alive.

        Returns:
            Parsed records in file order.

        Raises:
            ValueError: If ``flush_timeout`` is not a positive finite number.
            TimeoutError: If the active :class:`TraceWriter` fails to flush within ``flush_timeout``.
            OSError: If reading the trace file fails with an I/O error other than ``FileNotFoundError``.
            json.JSONDecodeError: If the trace file contains malformed or truncated JSONL lines.
        """
        validate_positive_finite_number(flush_timeout, label='flush_timeout')

        if self.path is None:
            return []

        if self._writer is not None and self._writer.is_alive():
            if not self._writer.flush(timeout=flush_timeout) and self._writer.is_alive():
                raise TimeoutError(
                    f'TraceWriter did not flush within {flush_timeout}s; trace records may be incomplete.'
                )

        try:
            text = self.path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return []

        return [
            json.loads(line)
            for line in text.splitlines()
            if line.strip()
        ]

    def __enter__(self) -> Self:
        if not self._started and self._is_active:
            self._started = True
            self._write(
                {
                    't': 'start',
                    'det_spine_version': __version__,
                    'model': self._model,
                    'budget_limits': (
                        self._budget_limits.model_dump()
                        if self._budget_limits is not None
                        else None
                    ),
                },
                flush=True,
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """
        Close the trace on context exit and record unhandled exceptions best-effort.

        CONTRACT: diagnostic write never masks the original exception; returns ``None`` so exceptions propagate.
        Never persists raw ``str(exc)``: writes ``message_hash`` (of the full ``str(exc)`` via
        :func:`~det_spine._utils.stable_hash`) and ``message_chars``; correlate with structured application logs
        via ``run_id`` for full diagnostics.
        """
        if exc_type is not None and self._is_active and not self._finished:
            try:
                msg = str(exc)
                self._write({
                    't': 'unexpected_error',
                    'kind': exc_type.__name__,
                    'message_hash': stable_hash(msg),
                    'message_chars': len(msg),
                })
            except Exception:  # noqa: BLE001
                pass
        self.close()

    def _write(self, rec: dict[str, Any], *, flush: bool = False) -> None:
        """Serialize and enqueue one JSONL record while enforcing ``_RESERVED_FIELDS`` and ``_max_file_bytes``.

        Reserved-key validation runs even when ``_writer is None``; ``_bytes_written`` counts only accepted records.
        """
        if self._closed:
            return

        if self._capped:
            return

        overlap = _RESERVED_FIELDS & rec.keys()
        if overlap:
            raise ValueError(
                f"Trace._write: payload contains reserved keys: {sorted(overlap)}; reserved: {sorted(_RESERVED_FIELDS)}"
            )

        if self._writer is None:
            return

        ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        rec = {
            'schema_version': TRACE_SCHEMA_VERSION,
            'run_id': self._run_id,
            'agent': self._agent_name,
            'ts': ts,
            **rec,
        }

        line = json.dumps(rec, ensure_ascii=False, default=str) + '\n'
        line_bytes = len(line.encode())

        # Hard size cap: once exceeded, discard the serialized record above and emit a separate
        # truncated_at_bytes marker (without the 'agent' field) via _writer._truncate(...) without
        # accounting for it in self._bytes_written below
        if self._bytes_written + line_bytes > self._max_file_bytes:
            self._capped = True
            self._writer._truncate(
                self._run_id,
                _format_system_marker(
                    self._run_id,
                    'truncated_at_bytes',
                    ts=ts,
                    limit_bytes=self._max_file_bytes,
                ),
            )
            return

        if self._writer._write(self._run_id, line, flush=flush):
            self._bytes_written += line_bytes

    def _record_llm_call(
            self,
            record_type: Literal['step', 'finalize'],
            n: int,
            window: list[dict[str, Any]],
            reply: Reply,
            budget: Budget,
            latency_ms: int,
            *,
            system_prompt: str,
            known_tools: Collection[str] | None = None,
            dropped_msgs: int = 0,
            window_chars: int = 0,
            tool_schema_chars: int = 0,
            multimodal_parts: int = 0,
    ) -> None:
        """Record a ``'step'`` or ``'finalize'`` call (priority: ``incomplete`` > ``tool_call`` > ``answer`` > ``empty``)."""
        validate_non_negative_int(dropped_msgs, label='dropped_msgs')
        validate_non_negative_int(window_chars, label='window_chars')
        validate_non_negative_int(tool_schema_chars, label='tool_schema_chars')
        validate_non_negative_int(multimodal_parts, label='multimodal_parts')

        if not self._is_active:
            return

        if reply.incomplete_reason is not None:
            decision = 'incomplete'
        elif reply.tool_calls:
            decision = 'tool_call'
        elif reply.text.strip():
            decision = 'answer'
        else:
            decision = 'empty'

        tools = [
            c['name']
            if (known_tools is None or c['name'] in known_tools)
            else f'<unknown:{stable_hash(c["name"])}>'
            for c in reply.tool_calls
        ]
        visible_tools = sorted(set(known_tools)) if known_tools is not None else None

        self._write({
            't': record_type,
            'step': n,
            'model': reply.model,
            'in_tokens': reply.in_tokens,
            'out_tokens': reply.out_tokens,
            'cached_tokens': reply.cached_tokens,
            'cache_write_tokens': reply.cache_write_tokens,
            'reasoning_tokens': reply.reasoning_tokens,
            'cost': round(reply.cost, 6),
            'latency_ms': latency_ms,
            'window_hash': stable_hash(window),
            'window_msgs': len(window),
            'window_chars': window_chars,
            'multimodal_parts': multimodal_parts,
            'dropped_msgs': dropped_msgs,
            'system_hash': stable_hash(system_prompt),
            'system_chars': len(system_prompt),
            'tool_schema_chars': tool_schema_chars,
            'decision': decision,
            'incomplete_reason': reply.incomplete_reason.value if reply.incomplete_reason is not None else None,
            'tools': tools,
            'visible_tools': visible_tools,
            'budget': budget.snapshot(),
        })

    def step(
            self,
            n: int,
            window: list[dict[str, Any]],
            reply: Reply,
            budget: Budget,
            latency_ms: int,
            *,
            system_prompt: str,
            known_tools: Collection[str] | None = None,
            dropped_msgs: int = 0,
            window_chars: int = 0,
            tool_schema_chars: int = 0,
            multimodal_parts: int = 0,
    ) -> None:
        """Record one LLM decision step without writing raw prompt or message text.

        Args:
            n: Step number.
            window: Canonical context-window projection; stored as ``window_hash`` + ``window_msgs``.
            reply: Model reply (tokens, cost, tool calls).
            budget: Budget snapshot after the call.
            latency_ms: Call latency in milliseconds.
            system_prompt: Effective system prompt sent this step; stored as hash + length.
            known_tools: Optional collection of tool names visible on this step; recorded as sorted unique
                ``visible_tools`` (or ``None`` when omitted, distinguishing ``[]`` from an unspecified toolset).
                When provided, any requested tool name not in ``known_tools`` is redacted as ``'<unknown:<hash>>'``.
                Callers pass only the tools actually sent to the model, so names of hidden (e.g. deferred,
                not-yet-activated) tools are masked the same way.
            dropped_msgs: Number of canonical history messages dropped by context trimming on this step.
            window_chars: Cumulative estimated character weight of ``window`` messages on this step.
            tool_schema_chars: Serialized character weight of visible tool schemas sent on this step.
            multimodal_parts: Total count of non-text multimodal content parts present in ``window`` on this step.

        Raises:
            ValueError: If ``dropped_msgs``, ``window_chars``, ``tool_schema_chars``, or ``multimodal_parts`` is
                negative or not a strict ``int``.
        """
        self._record_llm_call(
            'step',
            n,
            window,
            reply,
            budget,
            latency_ms,
            system_prompt=system_prompt,
            known_tools=known_tools,
            dropped_msgs=dropped_msgs,
            window_chars=window_chars,
            tool_schema_chars=tool_schema_chars,
            multimodal_parts=multimodal_parts,
        )

    def finalize(
            self,
            n: int,
            window: list[dict[str, Any]],
            reply: Reply,
            budget: Budget,
            latency_ms: int,
            *,
            system_prompt: str,
            known_tools: Collection[str] | None = None,
            dropped_msgs: int = 0,
            window_chars: int = 0,
            tool_schema_chars: int = 0,
            multimodal_parts: int = 0,
    ) -> None:
        """
        Record the finalization call (tagged ``t='finalize'`` to separate it from decision steps in post-mortem).

        Same signature as :meth:`step`; ``known_tools`` is normally ``()`` and ``tool_schema_chars`` is ``0``
        because finalization runs with tools disabled.

        Raises:
            ValueError: If ``dropped_msgs``, ``window_chars``, ``tool_schema_chars``, or ``multimodal_parts`` is
                negative or not a strict ``int``.
        """
        self._record_llm_call(
            'finalize',
            n,
            window,
            reply,
            budget,
            latency_ms,
            system_prompt=system_prompt,
            known_tools=known_tools,
            dropped_msgs=dropped_msgs,
            window_chars=window_chars,
            tool_schema_chars=tool_schema_chars,
            multimodal_parts=multimodal_parts,
        )

    def tool(self, n: int, call: Any, res: ToolResult, ms: int) -> None:
        """Record one tool invocation without leaking raw argument values or unredacted field names.

        CONTRACT: stores only ``args_hash`` + redacted ``args_keys`` (see :func:`~det_spine._utils.stable_hash`
        for hash properties); ``hint`` is intentionally omitted because ``validation``/``extra_forbidden`` errors
        embed the raw field name, which would re-introduce the leak ``args_keys`` prevents. For
        ``ToolErrorCode.UNKNOWN_TOOL``, the hallucinated tool name is redacted from both ``tool``
        (``'<unknown>'`` + ``tool_name_hash``) and ``message`` (``'Tool is not registered.'``). For user-sourced
        errors (``ToolError.is_user_message=True``, including ``ToolDomainError`` / ``DOMAIN_REFUSED``), ``message``
        is redacted to ``None`` and recorded only as ``error_hash`` + ``error_chars`` computed from the model-facing
        ``ToolError.message`` after its 2000-character truncation in ``ToolError.__post_init__`` (unlike
        :meth:`__exit__` and :meth:`postcondition_error`, which hash the full ``str(exc)``), so free-text business
        errors cannot leak PII into JSONL. Tolerates malformed ``call`` objects.

        Args:
            n: Step number the tool belongs to.
            call: Tool call mapping (name + arguments) or malformed payload.
            res: Tool result (status, error fields, truncation, redacted arg keys).
            ms: Duration in milliseconds.
        """
        if not self._is_active:
            return

        if isinstance(call, Mapping):
            raw_name = call.get('name')
            tool_name = raw_name if is_non_empty_str(raw_name) else '?'
            args = call.get('arguments', {})
        else:
            raw_name = None
            tool_name = '?'
            args = call

        is_unknown_tool = res.error is not None and res.error.error_code is ToolErrorCode.UNKNOWN_TOOL
        is_user_error = res.error is not None and not is_unknown_tool and res.error.is_user_message
        if is_unknown_tool:
            error_message: str | None = 'Tool is not registered.'
        elif is_user_error:
            error_message = None
        else:
            error_message = res.error.message if res.error else None

        rec: dict[str, Any] = {
            't': 'tool',
            'step': n,
            'tool': UNKNOWN_TOOL_PLACEHOLDER if is_unknown_tool else tool_name,
            'args_hash': stable_hash(args),
            'args_keys': list(res.args_keys),
            'status': res.status.value,

            'error_code': res.error.error_code.value if res.error else None,
            'message': error_message,
            'retryable': res.error.retryable if res.error else None,
            'retry_after': res.error.retry_after if res.error else None,

            'truncated': res.truncated,
            'bytes_out': len(res.content.encode()),
            'duration_ms': ms,
        }
        if is_unknown_tool:
            rec['tool_name_hash'] = stable_hash(raw_name)
        elif is_user_error:
            assert res.error is not None
            rec['error_hash'] = stable_hash(res.error.message)
            rec['error_chars'] = len(res.error.message)

        self._write(rec)

    def postcondition(
            self,
            step: int,
            *,
            rule: str,
            status: Literal['passed', 'failed'],
            attempt: int,
            retries: int,
            remaining_retries: int,
            note: str,
            latency_ms: int,
            budget: Budget,
    ) -> None:
        """Record a normal postcondition verification outcome without persisting raw diagnostic text.

        CONTRACT: ``note`` is never written to disk; only ``diag_hash`` (via :func:`~det_spine._utils.stable_hash`)
        and ``diag_chars`` are stored. Emits ``t='postcondition'`` with ``kind='postcondition_passed'`` or
        ``'postcondition_failed'`` so error-only monitors on ``t='error'`` are unaffected.

        Args:
            step: LLM step number that produced the candidate answer.
            rule: Postcondition rule identifier.
            status: Verification outcome.
            attempt: 1-based verification attempt number within the run.
            retries: Number of prior verification retries in the run (``attempt - 1``).
            remaining_retries: Remaining retry budget for further verification attempts (bounded by
                ``budget.remaining_steps()`` and, when configured, ``policy.postcondition_limit - retries``).
            note: Diagnostic note returned by the postcondition; stored as hash + length only.
            latency_ms: Verification duration in milliseconds.
            budget: Current budget snapshot source.

        Raises:
            ValueError: If ``status`` is neither ``'passed'`` nor ``'failed'``.
        """
        if status == 'passed':
            kind = 'postcondition_passed'
        elif status == 'failed':
            kind = 'postcondition_failed'
        else:
            raise ValueError(
                f"Trace.postcondition: status must be 'passed' or 'failed', got {status!r}."
            )

        if not self._is_active:
            return

        self._write({
            't': 'postcondition',
            'kind': kind,
            'step': step,
            'rule': rule,
            'status': status,
            'attempt': attempt,
            'retries': retries,
            'remaining_retries': remaining_retries,
            'diag_hash': stable_hash(note),
            'diag_chars': len(note),
            'latency_ms': latency_ms,
            'budget': budget.snapshot(),
        })

    def postcondition_error(
            self,
            step: int,
            *,
            rule: str,
            attempt: int,
            retries: int,
            remaining_retries: int,
            exc: Exception,
            latency_ms: int,
            budget: Budget,
    ) -> None:
        """Record a postcondition exception event without persisting raw ``str(exc)``.

        CONTRACT: writes ``t='error'`` with ``kind='postcondition_error'``, ``message=type(exc).__name__``,
        verification metadata (``rule``, ``status='error'``, ``attempt``, ``retries``,
        ``remaining_retries``), and hashed diagnostics (``diag_hash``, ``diag_chars`` computed from
        ``str(exc)``). Raw ``str(exc)`` is never written to JSONL.

        Args:
            step: LLM step number that produced the candidate answer.
            rule: Postcondition rule identifier.
            attempt: 1-based verification attempt number within the run.
            retries: Number of prior verification retries in the run (``attempt - 1``).
            remaining_retries: Remaining retry budget available at verification time (bounded by
                ``budget.remaining_steps()`` and, when configured, ``policy.postcondition_limit - retries``).
            exc: Exception raised during postcondition evaluation or return-shape validation.
            latency_ms: Verification duration in milliseconds.
            budget: Current budget snapshot source.
        """
        if not self._is_active:
            return

        diag = str(exc)
        self._write({
            't': 'error',
            'step': step,
            'kind': 'postcondition_error',
            'message': type(exc).__name__,
            'rule': rule,
            'status': 'error',
            'attempt': attempt,
            'retries': retries,
            'remaining_retries': remaining_retries,
            'diag_hash': stable_hash(diag),
            'diag_chars': len(diag),
            'latency_ms': latency_ms,
            'budget': budget.snapshot(),
        })

    def error(self, step: int, kind: str, message: str, latency_ms: int, budget: Budget) -> None:
        """
        Record a diagnostic or terminal error event.

        CONTRACT: ``message`` must be a machine-readable code (type name, reason string, or
        ``ContextOverflow.code``), never ``str(exc)`` which may contain PII (log details separately).

        Args:
            step: Step number when the error occurred.
            kind: Error kind, e.g. ``'llm_error'``, ``'context_overflow'``.
            message: Machine-readable error code.
            latency_ms: Latency in milliseconds.
            budget: Current budget.
        """
        if not self._is_active:
            return

        self._write({
            't': 'error',
            'step': step,
            'kind': kind,
            'message': message,
            'latency_ms': latency_ms,
            'budget': budget.snapshot(),
        })

    def finish(
            self,
            reason: TerminationReason,
            budget: Budget,
            answer: str | None,
            *,
            finalization: Finalization = Finalization.NONE,
            elapsed_seconds: float | None = None,
    ) -> None:
        """
        Record the terminal run record.

        CONTRACT: only the answer's length (``answer_chars``) is stored — the answer text is never written to disk.
        Writes numeric run totals (``steps``, ``tokens``, ``in_tokens``, ``out_tokens``, ``cached_tokens``,
        ``cache_write_tokens``, ``reasoning_tokens``, ``cost``, ``seconds``) alongside the stringified
        ``budget`` snapshot so downstream JSONL queries do not need string parsing.

        Args:
            reason: Why the run ended.
            budget: Final budget snapshot.
            answer: Final answer; only its length is stored.
            finalization: How the answer was produced. Defaults to ``NONE``.
            elapsed_seconds: Optional pre-sampled wall-clock duration in seconds (defaults to ``budget.elapsed()``)
                so callers can keep ``seconds`` consistent between the trace record and ``AgentResult``.

        Raises:
            ValueError: If ``elapsed_seconds`` is provided and is not a non-negative finite number.
        """
        if elapsed_seconds is not None:
            validate_non_negative_finite_number(elapsed_seconds, label='elapsed_seconds')

        if not self._is_active:
            return

        elapsed = budget.elapsed() if elapsed_seconds is None else float(elapsed_seconds)
        self._finished = True
        self._write({
            't': 'finish',
            'reason': reason.value,
            'steps': budget.steps,
            'tokens': budget.tokens,
            'in_tokens': budget.in_tokens,
            'out_tokens': budget.out_tokens,
            'cached_tokens': budget.cached_tokens,
            'cache_write_tokens': budget.cache_write_tokens,
            'reasoning_tokens': budget.reasoning_tokens,
            'cost': round(budget.cost, 6),
            'seconds': round(elapsed, 2),
            'budget': budget.snapshot(elapsed_seconds=elapsed),
            'answer_chars': len(answer or ''),
            'finalization': finalization.value,
        })
