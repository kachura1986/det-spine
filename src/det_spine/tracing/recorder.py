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
    Records an agent run as versioned JSONL (`schema_version: TRACE_SCHEMA_VERSION`).

    CONTRACT: PII-minimized pseudonymized traces (see `docs/adr/0002-zero-pii-trace-boundary.md`); recording
    methods and `close` perform no synchronous filesystem I/O — records go through `TraceWriter`'s bounded
    queue, and entering `with trace:` emits `t='start'` with worker-side `fh.flush()` so killed runs still
    leave a header (see `docs/adr/0004-external-durable-orchestration.md` §4). See
    `docs/manual.md#jsonl-trace-anatomy--tracewriter-limits` for record anatomy and writer limits.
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
        Initialize a new run trace backed by `writer` (or act as no-op if `writer` is `None`).

        CONTRACT: `writer=None` disables tracing entirely (no commands, no finalizer); a rejected open
        degrades to the same no-op state. Omitting `max_file_bytes` inherits `writer.max_file_bytes`
        (or `MAX_FILE_BYTES` when `writer` is `None`); explicit values, `agent_name`, `model`,
        and `budget_limits` are validated fail-fast before opening the file.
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
        """Generate a filename-safe UTC run identifier (`YYYYMMDD_HHMMSS_<hex8>`)."""
        timestamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
        suffix = secrets.token_hex(4)

        return f'{timestamp}_{suffix}'

    @staticmethod
    def _warn_unclosed(path: Path) -> None:
        """Emit a diagnostic `ResourceWarning` for a trace garbage-collected unclosed."""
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
        """True once `close` has been called."""
        return self._closed

    @property
    def finished(self) -> bool:
        """
        True once `finish` has been called on an active trace.

        CONTRACT: latched immediately after the `_is_active` check in `finish` — before
        `_max_file_bytes` enforcement and `TraceWriter` queue enqueueing — so post-finish exit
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
        Name of the agent that produced this trace (`None` for ad-hoc runs).

        CONTRACT: read-only property; independent of `_closed` — safe to read after `close`.
        """
        return self._agent_name

    def records(self, *, flush_timeout: float = _DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS) -> list[dict[str, Any]]:
        """
        Flush pending background writes and read back all JSONL records in file order (post-mortem helper).

        CONTRACT: synchronous blocking API — NOT safe to call from an asyncio event loop. Raises
        `TimeoutError` if the writer does not flush within `flush_timeout`; returns `[]` when
        tracing is disabled or the file was never created.

        Raises:
            TimeoutError: If the active `TraceWriter` fails to flush within `flush_timeout`.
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

        CONTRACT: diagnostic write never masks the original exception; returns `None` so exceptions propagate.
        Never persists raw `str(exc)`: writes `message_hash` (of the full `str(exc)` via
        `stable_hash`) and `message_chars`; correlate with structured application logs
        via `run_id` for full diagnostics.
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
        """Serialize and enqueue one JSONL record while enforcing `_RESERVED_FIELDS` and `_max_file_bytes`.

        Reserved-key validation runs even when `_writer is None`; `_bytes_written` counts only accepted records.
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
        """Record a `'step'` or `'finalize'` call (priority: `incomplete` > `tool_call` > `answer` > `empty`)."""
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
        """
        Record one LLM decision step as `t='step'` without writing raw prompt or message text.
        `window` is stored as `window_hash` + `window_msgs`; `known_tools` is recorded as sorted
        `visible_tools` and unknown requested names are redacted as `'<unknown:<hash>>'`.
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
        Record the finalization call as `t='finalize'` to separate it from decision steps in post-mortem.
        Same signature as `step`; `known_tools` is normally `()` and `tool_schema_chars` is `0`
        because finalization runs with tools disabled.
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
        """
        Record one tool invocation as `t='tool'` without leaking raw argument values or unredacted field names.

        CONTRACT: stores only `args_hash` + redacted `args_keys`; `hint` is omitted because
        validation errors embed the raw field name. For `UNKNOWN_TOOL` the hallucinated name is
        redacted (`'<unknown>'` + `tool_name_hash`); for user-sourced errors `message` is redacted
        to `None` and only `error_hash` + `error_chars` of the 2000-char-truncated
        `ToolError.message` are stored. Tolerates malformed `call` objects.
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
        """
        Record a normal verification outcome as `t='postcondition'` (`kind='postcondition_passed'`
        or `'postcondition_failed'`) for the domain postcondition or `output_schema` check
        (`rule='output_schema:<name>'`). `note` is never written; only `diag_hash` + `diag_chars`
        are stored, so error-only monitors on `t='error'` are unaffected.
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
        """
        Record a verification exception as `t='error'` with `kind='postcondition_error'` for the
        domain postcondition or `output_schema` check (`rule='output_schema:<name>'`).
        `message` is `type(exc).__name__`; raw `str(exc)` is never written — only `diag_hash`
        + `diag_chars` are stored.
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
        Record a diagnostic or terminal `t='error'` event.

        CONTRACT: `message` must be a machine-readable code (type name, reason string, or
        `ContextOverflow.code`), never `str(exc)` which may contain PII (log details separately).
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
        Record the terminal `t='finish'` run record.

        CONTRACT: only the answer's length (`answer_chars`) is stored — the answer text is never
        written to disk. Writes numeric run totals alongside the stringified `budget` snapshot so
        downstream JSONL queries do not need string parsing.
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
