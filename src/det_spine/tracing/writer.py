import atexit
import functools
import json
import logging
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Self, TextIO

from .._utils import validate_positive_finite_number, validate_positive_int
from .._version import TRACE_SCHEMA_VERSION
from ._tracker import _CloseCmd, _RunMarkerTracker, _TruncateCmd
from .retention import (
    MAX_FILE_BYTES,
    MAX_TRACE_FILES,
    TRACE_TTL_DAYS,
    RetentionIndex,
    validate_retention_limits,
)

logger = logging.getLogger(__name__)

_DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS: Final[float] = 5.0


def _format_system_marker(
        run_id: str,
        marker_type: str,
        *,
        ts: str | None = None,
        **fields: Any,
) -> str:
    """Format an in-band system JSONL marker (without ``agent``) terminated by a newline."""
    marker: dict[str, Any] = {
        'schema_version': TRACE_SCHEMA_VERSION,
        'run_id': run_id,
        'ts': ts if ts is not None else time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        't': marker_type,
        **fields,
    }
    return json.dumps(marker, ensure_ascii=False) + '\n'


@dataclass(frozen=True, slots=True)
class _OpenCmd:
    run_id: str
    path: Path


@dataclass(frozen=True, slots=True)
class _WriteCmd:
    run_id: str
    line: str
    dropped_before: int = 0
    flush: bool = False


@dataclass(frozen=True, slots=True)
class _FlushCmd:
    done: threading.Event


@dataclass(frozen=True, slots=True)
class _StopCmd:
    pass


type _Cmd = _OpenCmd | _WriteCmd | _TruncateCmd | _CloseCmd | _FlushCmd | _StopCmd


@dataclass(slots=True)
class _WorkerState:
    """Worker-thread-local file handles, failed-run tracking, and retention index."""

    retention: RetentionIndex
    handles: dict[str, TextIO] = field(default_factory=dict)
    failed_runs: set[str] = field(default_factory=set)


def _atexit_close_writer(writer_ref: weakref.ReferenceType['TraceWriter']) -> None:
    """Best-effort interpreter-exit fallback to drain and stop a still-running TraceWriter."""
    writer = writer_ref()

    if writer is not None and writer.is_alive():
        try:
            writer.close(timeout=_DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS)
        except Exception:  # noqa: BLE001
            pass


class TraceWriter:
    """
    Bounded-queue single-thread background writer for JSONL trace files.

    CONTRACT:
        - Decouples filesystem I/O (``mkdir``, ``open``, buffered ``write``, ``flush``, ``close``, and
          retention ``unlink``) from the asyncio event loop via one bounded FIFO queue and one daemon worker thread.
        - Hot-path recording and close scheduling are non-blocking and bounded in memory: queue overflow drops
          records with a one-shot warning and emits in-band ``records_dropped`` markers in FIFO order; a
          ``truncated_at_bytes`` marker triggered while saturated is preserved once per run; overflowing close
          requests are deferred via bounded per-open-run state so file descriptors never leak.
        - Automatic retention (``max_files`` and ``ttl_days``, ``None`` disables each bound) protects every open
          handle owned by this writer (see :class:`RetentionIndex`). Assumes a single ``TraceWriter`` instance owns
          ``runs_dir``; when multiple processes share one directory without external coordination, disable automatic
          retention (``max_files=None, ttl_days=None``) and run
          :func:`~det_spine.tracing.retention.prune_old_runs` out-of-band.
        - Writes rely on standard ``TextIO`` buffering by default (with opt-in per-write ``fh.flush()``, used for
          ``t='start'``); buffers are otherwise flushed on file close, explicit :meth:`flush`, clean :meth:`close`,
          or best-effort ``atexit`` shutdown. Unflushed tail records may be lost on ``SIGKILL``/OOM.
    """

    def __init__(
            self,
            runs_dir: Path,
            *,
            max_queue_size: int = 4096,
            max_files: int | None = MAX_TRACE_FILES,
            ttl_days: float | None = TRACE_TTL_DAYS,
            max_file_bytes: int = MAX_FILE_BYTES,
    ) -> None:
        """
        Initialize and start the background trace writer thread.

        Args:
            runs_dir: Directory where ``*.jsonl`` trace files are written.
            max_queue_size: Maximum number of pending open/write commands (and independent cap on queued
                close commands) in the queue.
            max_files: Maximum number of trace files to retain in ``runs_dir``, or ``None`` to disable
                count-based retention. Defaults to ``MAX_TRACE_FILES``.
            ttl_days: Retention window in days for closed trace files, or ``None`` to disable
                age-based retention. Defaults to ``TRACE_TTL_DAYS``.
            max_file_bytes: Default per-run payload byte limit inherited by
                :class:`~det_spine.tracing.recorder.Trace` instances created with this writer unless overridden
                explicitly. Defaults to ``MAX_FILE_BYTES``.

        Raises:
            ValueError: If ``max_queue_size`` or ``max_file_bytes`` is not a positive ``int``,
                ``max_files`` is not a non-negative ``int``, or ``ttl_days`` is not a non-negative
                finite number.
        """
        validate_positive_int(max_queue_size, label='max_queue_size')
        validate_positive_int(max_file_bytes, label='max_file_bytes')
        validate_retention_limits(max_files=max_files, ttl_days=ttl_days)

        self._runs_dir = runs_dir
        self._max_queue_size = max_queue_size
        self._max_files = max_files
        self._ttl_days = ttl_days
        self._max_file_bytes = max_file_bytes
        self._queue: deque[_Cmd] = deque()
        self._data_count = 0
        self._close_count = 0
        self._tracker = _RunMarkerTracker()
        self._flush_pending = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._flush_cond = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._closing = False
        self._stop_enqueued = False
        self._queue_full_warned = False
        self._close_full_warned = False

        self._thread = threading.Thread(
            target=self._worker,
            name='det-spine-trace-writer',
            daemon=True,
        )
        self._thread.start()

        self._atexit_callback = functools.partial(_atexit_close_writer, weakref.ref(self))
        atexit.register(self._atexit_callback)

    @property
    def runs_dir(self) -> Path:
        """Directory where trace files are stored."""
        return self._runs_dir

    @property
    def max_file_bytes(self) -> int:
        """Default per-run byte limit inherited by :class:`~det_spine.tracing.recorder.Trace` instances."""
        return self._max_file_bytes

    @property
    def closed(self) -> bool:
        """True once :meth:`close` has been initiated or completed (no new traces should be opened)."""
        return self._closing

    @property
    def _active_runs(self) -> frozenset[str]:
        """Thread-safe snapshot of active run IDs tracked by ``_tracker``."""
        with self._lock:
            return frozenset(self._tracker.active_runs)

    def is_alive(self) -> bool:
        """Return True if the background worker thread is still running."""
        return self._thread.is_alive()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Drain queued commands and block waiting for worker shutdown within the default :meth:`close` timeout."""
        self.close()

    def _enqueue_data(self, cmd: _OpenCmd | _WriteCmd) -> bool:
        """Enqueue an open or write command without blocking; drop on data-cap overflow or once closing."""
        warn_full = False

        with self._lock:
            if self._closing:
                return False

            if isinstance(cmd, _WriteCmd) and not self._tracker.can_accept_write(cmd.run_id):
                return False

            if self._data_count >= self._max_queue_size:
                if isinstance(cmd, _WriteCmd):
                    self._tracker.record_dropped(cmd.run_id)
                if not self._queue_full_warned:
                    self._queue_full_warned = True
                    warn_full = True
            else:
                if isinstance(cmd, _WriteCmd):
                    dropped = self._tracker.on_write_enqueued(cmd.run_id)
                    if dropped:
                        cmd = _WriteCmd(
                            run_id=cmd.run_id,
                            line=cmd.line,
                            dropped_before=dropped,
                            flush=cmd.flush,
                        )
                else:
                    self._tracker.on_open_enqueued(cmd.run_id)

                self._queue.append(cmd)
                self._data_count += 1
                self._cond.notify()
                return True

        if warn_full:
            logger.warning(
                'Trace writer queue full; dropping trace events',
                extra={'error_code': 'trace_queue_full'},
            )
        return False

    def _open(self, run_id: str, path: Path) -> bool:
        """Schedule opening the trace file for ``run_id``; return True if enqueued, False if dropped."""
        return self._enqueue_data(_OpenCmd(run_id=run_id, path=path))

    def _write(self, run_id: str, line: str, *, flush: bool = False) -> bool:
        """Schedule appending one pre-serialized JSONL line for ``run_id``; return True if enqueued."""
        return self._enqueue_data(_WriteCmd(run_id=run_id, line=line, flush=flush))

    def _truncate(self, run_id: str, line: str) -> None:
        """Enqueue the terminal ``truncated_at_bytes`` marker, or latch it per active run if the queue is full."""
        with self._lock:
            if self._closing or not self._tracker.can_accept_write(run_id):
                return

            if self._data_count < self._max_queue_size:
                dropped = self._tracker.on_truncate_enqueued(run_id)
                self._queue.append(_WriteCmd(run_id=run_id, line=line, dropped_before=dropped))
                self._data_count += 1
                self._cond.notify()
                return

            if self._tracker.latch_truncation(run_id, line):
                self._cond.notify()

    def _close(self, run_id: str) -> None:
        """Schedule closing the trace file for ``run_id`` without blocking, deferring if the close queue is full."""
        warn_full = False

        with self._lock:
            if self._stop_enqueued or not self._thread.is_alive():
                return

            close_cmd = self._tracker.take_on_close(run_id)
            if close_cmd is None:
                return

            if self._close_count < self._max_queue_size:
                self._queue.append(close_cmd)
                self._close_count += 1
                self._cond.notify()
                return

            if self._tracker.defer_close(close_cmd):
                self._cond.notify()

            if not self._close_full_warned:
                self._close_full_warned = True
                warn_full = True

        if warn_full:
            logger.warning(
                'Trace close queue full; deferring descriptor close',
                extra={'run_id': run_id, 'error_code': 'trace_close_dropped'},
            )

    def flush(self, timeout: float = _DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS) -> bool:
        """
        Block until all commands, drop/truncation markers, and deferred closes queued so far are processed and flushed.

        CONTRACT: synchronous barrier intended for tests and post-mortem tooling — do NOT call on a hot asyncio
        event loop, as waiting on slow storage will block the caller thread up to ``timeout``. At most one flush
        barrier may be in flight at a time; concurrent callers wait for the in-flight flush within their remaining
        ``timeout`` before enqueueing their own barrier, so hung storage cannot accumulate unbounded ``_FlushCmd``
        entries in memory.

        Args:
            timeout: Maximum seconds to wait for the flush barrier to complete.

        Returns:
            ``True`` if flushed within ``timeout``; ``False`` if closing, stopped, or timed out.

        Raises:
            ValueError: If ``timeout`` is not a positive finite number.
        """
        validate_positive_finite_number(timeout, label='timeout')

        deadline = time.monotonic() + timeout
        done = threading.Event()

        with self._lock:
            while self._flush_pending:
                if self._closing or not self._thread.is_alive():
                    return False

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False

                self._flush_cond.wait(timeout=remaining)

            if self._closing or not self._thread.is_alive():
                return False

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False

            self._flush_pending = True
            self._queue.append(_FlushCmd(done=done))
            self._cond.notify()

        return done.wait(remaining)

    def close(self, timeout: float = _DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS) -> bool:
        """
        Stop the background worker after draining queued commands, pending markers, and open files.

        CONTRACT: returns ``True`` only when the worker thread has actually terminated, and ``False`` if
        ``timeout`` expires while joining the thread. Never short-circuits solely on ``_closing``: if a prior
        ``close()`` timed out while the worker remained alive, a subsequent ``close()`` waits again for worker
        termination. Unregisters the ``atexit`` fallback once worker termination is confirmed. ``_StopCmd`` is
        enqueued under ``_lock`` before releasing the lock to join the thread.

        Args:
            timeout: Maximum time in seconds to wait for worker termination.

        Returns:
            ``True`` if the worker thread stopped, ``False`` if ``timeout`` expired while still alive.

        Raises:
            ValueError: If ``timeout`` is not a positive finite number.
        """
        validate_positive_finite_number(timeout, label='timeout')

        with self._close_lock:
            with self._lock:
                if not self._thread.is_alive():
                    self._closing = True
                    self._flush_cond.notify_all()
                    atexit.unregister(self._atexit_callback)
                    return True

                self._closing = True
                self._flush_cond.notify_all()

                if not self._stop_enqueued:
                    self._queue.append(_StopCmd())
                    self._stop_enqueued = True
                    self._cond.notify()

            self._thread.join(timeout=timeout)

            if self._thread.is_alive():
                logger.warning(
                    'Timed out waiting for trace writer worker to stop',
                    extra={'error_code': 'trace_close_timeout'},
                )
                return False

            atexit.unregister(self._atexit_callback)
            return True

    @staticmethod
    def _format_dropped_marker(run_id: str, dropped_count: int) -> str:
        """Format an in-band JSONL marker recording the count of dropped trace events."""
        return _format_system_marker(run_id, 'records_dropped', dropped_count=dropped_count)

    @staticmethod
    def _fail_run_handle(
            run_id: str,
            fh: TextIO,
            state: _WorkerState,
            message: str,
            exc: OSError,
    ) -> None:
        """Isolate a failed run, close its descriptor best-effort, and log the original OSError."""
        state.failed_runs.add(run_id)
        state.handles.pop(run_id, None)
        try:
            fh.close()
        except Exception:
            logger.debug(
                'Failed to close trace handle after I/O error',
                exc_info=True,
                extra={'run_id': run_id},
            )
        logger.warning(
            message,
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={'run_id': run_id, 'error_code': 'trace_write_failed'},
        )

    @staticmethod
    def _write_line(run_id: str, line: str, state: _WorkerState) -> bool:
        """Write one line to an open run handle; on OSError mark the run failed and close its descriptor."""
        if run_id in state.failed_runs:
            return False

        fh = state.handles.get(run_id)
        if fh is None:
            return False

        try:
            fh.write(line)
            return True
        except OSError as exc:
            TraceWriter._fail_run_handle(
                run_id,
                fh,
                state,
                'Trace write failed; diagnostics may be incomplete',
                exc,
            )
            return False

    @staticmethod
    def _flush_handle(run_id: str, fh: TextIO, state: _WorkerState) -> bool:
        """Flush an open trace handle; on OSError mark the run failed and close its descriptor."""
        try:
            fh.flush()
            return True
        except OSError as exc:
            TraceWriter._fail_run_handle(
                run_id,
                fh,
                state,
                'Trace flush failed; diagnostics may be incomplete',
                exc,
            )
            return False

    @staticmethod
    def _close_handle(run_id: str, fh: TextIO) -> None:
        """Close a trace file handle, logging any buffered-flush OSError without raising."""
        try:
            fh.close()
        except OSError:
            logger.warning(
                'Trace close failed while flushing buffer; diagnostics may be incomplete',
                exc_info=True,
                extra={'run_id': run_id, 'error_code': 'trace_write_failed'},
            )
        except Exception:
            logger.debug(
                'Unexpected error closing trace handle',
                exc_info=True,
                extra={'run_id': run_id},
            )

    def _emit_deferred_markers(
            self,
            run_id: str,
            dropped_before: int,
            truncation_line: str | None,
            state: _WorkerState,
    ) -> None:
        """Write any deferred ``records_dropped`` and ``truncated_at_bytes`` markers in FIFO order."""
        ok = True
        if dropped_before > 0:
            ok = self._write_line(
                run_id,
                self._format_dropped_marker(run_id, dropped_before),
                state,
            )
        if ok and truncation_line is not None:
            self._write_line(run_id, truncation_line, state)

    def _close_run(
            self,
            run_id: str,
            dropped_before: int,
            truncation_line: str | None,
            state: _WorkerState,
    ) -> None:
        """Write any trailing markers, close the file handle, update the retention index, and evict stale runs."""
        self._emit_deferred_markers(run_id, dropped_before, truncation_line, state)

        state.failed_runs.discard(run_id)
        fh = state.handles.pop(run_id, None)
        if fh is not None:
            self._close_handle(run_id, fh)

        state.retention.record_close(run_id, state.handles)

    def _next_cmd(self) -> _Cmd:
        """Wait for and pop the next worker command, prioritizing ready deferred closes and truncations."""
        with self._lock:
            while True:
                # ready_closes and ready_truncations contain only runs with zero queued/in-flight commands,
                # so draining them ahead of _queue preserves per-run FIFO and drains before _FlushCmd/_StopCmd
                ready_cmd = self._tracker.pop_ready_cmd()
                if ready_cmd is not None:
                    return ready_cmd

                if self._queue:
                    cmd = self._queue.popleft()
                    if isinstance(cmd, (_OpenCmd, _WriteCmd)):
                        self._data_count -= 1
                    elif isinstance(cmd, _CloseCmd):
                        self._close_count -= 1
                    return cmd

                self._cond.wait()

    def _handle_open(self, cmd: _OpenCmd, state: _WorkerState) -> None:
        """Open the JSONL file for ``cmd.run_id`` (creating ``runs_dir`` on demand) and update retention."""
        if cmd.run_id in state.failed_runs:
            return

        existing = state.handles.pop(cmd.run_id, None)
        if existing is not None:
            self._close_handle(cmd.run_id, existing)

        try:
            try:
                fh = cmd.path.open('a', encoding='utf-8')
            except FileNotFoundError:
                self._runs_dir.mkdir(parents=True, exist_ok=True)
                state.retention.reset()
                fh = cmd.path.open('a', encoding='utf-8')
        except OSError:
            state.failed_runs.add(cmd.run_id)
            logger.warning(
                'Trace open failed; diagnostics may be incomplete',
                exc_info=True,
                extra={'run_id': cmd.run_id, 'error_code': 'trace_open_failed'},
            )
            return

        state.handles[cmd.run_id] = fh
        state.retention.record_open(cmd.run_id, cmd.path, state.handles)

    def _handle_write(self, cmd: _WriteCmd, state: _WorkerState) -> None:
        """Write any preceding ``records_dropped`` marker followed by ``cmd.line``, flushing when requested."""
        ok = True
        if cmd.dropped_before > 0:
            ok = self._write_line(
                cmd.run_id,
                self._format_dropped_marker(cmd.run_id, cmd.dropped_before),
                state,
            )
        if ok and self._write_line(cmd.run_id, cmd.line, state) and cmd.flush:
            fh = state.handles.get(cmd.run_id)
            if fh is not None:
                self._flush_handle(cmd.run_id, fh, state)

    def _dispatch_data_cmd(self, cmd: _OpenCmd | _WriteCmd, state: _WorkerState) -> None:
        """
        Execute an open or write command and flush any deferred close or truncation once in-flight reaches zero.

        CONTRACT: ``_tracker.inflight_counts`` covers both queued ``_OpenCmd``/``_WriteCmd`` items and the command
        currently executing I/O in ``_worker``, and is decremented under ``_lock`` only after I/O finishes so a
        deferred close (``close_requested``) or latched truncation (``pending_truncations``) never races ahead of
        an active write.
        """
        deferred_close: _CloseCmd | None = None
        deferred_trunc_drops = 0
        deferred_trunc_line: str | None = None

        try:
            if isinstance(cmd, _OpenCmd):
                self._handle_open(cmd, state)
            else:
                self._handle_write(cmd, state)
        finally:
            with self._lock:
                deferred_close, deferred_trunc_drops, deferred_trunc_line = (
                    self._tracker.on_data_finished(cmd.run_id)
                )

        if deferred_close is not None:
            self._close_run(
                cmd.run_id,
                deferred_close.dropped_before,
                deferred_close.truncation_line,
                state,
            )
        elif deferred_trunc_line is not None:
            self._emit_deferred_markers(
                cmd.run_id,
                deferred_trunc_drops,
                deferred_trunc_line,
                state,
            )

    def _handle_flush(self, cmd: _FlushCmd, state: _WorkerState) -> None:
        """Emit pending markers for idle open runs, flush all open handles, and release waiting callers."""
        try:
            with self._lock:
                flush_pending = self._tracker.take_idle_flush_markers(list(state.handles))

            for run_id, dropped_count, trunc_line in flush_pending:
                self._emit_deferred_markers(run_id, dropped_count, trunc_line, state)

            for run_id, fh in list(state.handles.items()):
                self._flush_handle(run_id, fh, state)
        finally:
            with self._lock:
                self._flush_pending = False
                self._flush_cond.notify_all()
            cmd.done.set()

    def _drain_on_shutdown(self, state: _WorkerState) -> None:
        """Flush deferred markers, close remaining file handles, and reset shared state on worker exit."""
        with self._lock:
            pending_drops, pending_truncations = self._tracker.drain_all()

        for run_id in list(state.handles):
            try:
                self._close_run(
                    run_id,
                    pending_drops.pop(run_id, 0),
                    pending_truncations.pop(run_id, None),
                    state,
                )
            except Exception:
                logger.warning(
                    'Unexpected error draining trace run on shutdown; closing handle best-effort',
                    exc_info=True,
                    extra={'run_id': run_id, 'error_code': 'trace_shutdown_drain_failed'},
                )
                fh = state.handles.pop(run_id, None)
                if fh is not None:
                    self._close_handle(run_id, fh)

        state.handles.clear()
        state.failed_runs.clear()
        with self._lock:
            self._tracker.clear()
            self._flush_pending = False
            self._flush_cond.notify_all()

    def _worker(self) -> None:
        """
        Single consumer loop owning all file handles, retention index, and disk I/O.

        CONTRACT: state checks and command enqueueing synchronize under ``_lock`` (never held across disk I/O or
        thread join) so no command can be enqueued after ``_StopCmd`` and every command category stays bounded:
        ``_OpenCmd`` + ``_WriteCmd`` <= ``max_queue_size``, ``_CloseCmd`` <= ``max_queue_size`` (overflowing closes
        defer into ``_tracker.close_requested`` / ``_tracker.ready_closes``), ``_FlushCmd`` <= 1, and ``_StopCmd``
        <= 1. Latched truncation markers in ``_tracker.ready_truncations`` drain eagerly in O(1) as ``_TruncateCmd``
        (with preceding ``dropped_counts``) once a run's ``inflight_counts`` is 0, while ``truncated_runs`` remains
        latched until ``_close`` so subsequent direct ``_write`` / ``_truncate`` calls stay rejected.
        """
        state = _WorkerState(
            retention=RetentionIndex(
                self._runs_dir,
                max_files=self._max_files,
                ttl_days=self._ttl_days,
            ),
        )

        try:
            while True:
                cmd = self._next_cmd()

                try:
                    if isinstance(cmd, _StopCmd):
                        return
                    if isinstance(cmd, (_OpenCmd, _WriteCmd)):
                        self._dispatch_data_cmd(cmd, state)
                    elif isinstance(cmd, _TruncateCmd):
                        self._emit_deferred_markers(cmd.run_id, cmd.dropped_before, cmd.line, state)
                    elif isinstance(cmd, _CloseCmd):
                        self._close_run(cmd.run_id, cmd.dropped_before, cmd.truncation_line, state)
                    elif isinstance(cmd, _FlushCmd):
                        self._handle_flush(cmd, state)
                except Exception:
                    logger.error(
                        'Unexpected error in trace writer worker',
                        exc_info=True,
                        extra={'error_code': 'trace_worker_error'},
                    )
        finally:
            self._drain_on_shutdown(state)
