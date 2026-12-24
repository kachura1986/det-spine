from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class _TruncateCmd:
    run_id: str
    line: str
    dropped_before: int = 0


@dataclass(frozen=True, slots=True)
class _CloseCmd:
    run_id: str
    dropped_before: int = 0
    truncation_line: str | None = None


@dataclass(slots=True)
class _RunMarkerTracker:
    """
    Non-thread-safe state machine tracking active runs, in-flight commands, and deferred markers.

    CONTRACT: owned exclusively under ``TraceWriter._lock`` (never accessed across disk I/O or thread join).
    Splits latched truncation markers into ``pending_truncations`` (runs with ``inflight_counts > 0``) and
    ``ready_truncations`` (runs with ``inflight_counts == 0``) so worker drain selection in :meth:`pop_ready_cmd`
    is strictly O(1) while preserving ``ready_closes -> ready_truncations -> _queue`` priority and
    ``records_dropped -> truncated_at_bytes`` FIFO ordering. Keeps ``run_id`` in ``truncated_runs`` after marker
    extraction until :meth:`take_on_close` so subsequent direct writes and truncations stay rejected.
    """

    active_runs: set[str] = field(default_factory=set)
    # Includes both queued _OpenCmd/_WriteCmd items and the command currently executing I/O in _worker
    inflight_counts: dict[str, int] = field(default_factory=dict)
    dropped_counts: dict[str, int] = field(default_factory=dict)
    truncated_runs: set[str] = field(default_factory=set)
    # Disjoint maps: pending_truncations holds runs with inflight > 0; ready_truncations holds inflight == 0
    pending_truncations: dict[str, str] = field(default_factory=dict)
    ready_truncations: dict[str, str] = field(default_factory=dict)
    close_requested: dict[str, _CloseCmd] = field(default_factory=dict)
    ready_closes: dict[str, _CloseCmd] = field(default_factory=dict)

    def can_accept_write(self, run_id: str) -> bool:
        """Return True if ``run_id`` is active and has not been truncated."""
        return run_id in self.active_runs and run_id not in self.truncated_runs

    def on_open_enqueued(self, run_id: str) -> None:
        """Register ``run_id`` as active and account for its queued open command."""
        self.active_runs.add(run_id)
        self.inflight_counts[run_id] = self.inflight_counts.get(run_id, 0) + 1

    def on_write_enqueued(self, run_id: str) -> int:
        """Account for an enqueued write command and return any preceding dropped-record count."""
        dropped = self.dropped_counts.pop(run_id, 0)
        self.inflight_counts[run_id] = self.inflight_counts.get(run_id, 0) + 1
        return dropped

    def record_dropped(self, run_id: str) -> None:
        """Increment the dropped-record counter for ``run_id`` on data-queue overflow."""
        self.dropped_counts[run_id] = self.dropped_counts.get(run_id, 0) + 1

    def on_truncate_enqueued(self, run_id: str) -> int:
        """Mark ``run_id`` truncated and account for its directly enqueued truncation marker."""
        self.truncated_runs.add(run_id)
        dropped = self.dropped_counts.pop(run_id, 0)
        self.inflight_counts[run_id] = self.inflight_counts.get(run_id, 0) + 1
        return dropped

    def latch_truncation(self, run_id: str, line: str) -> bool:
        """Latch a truncation marker while the queue is saturated; return True if ready for immediate drain."""
        self.truncated_runs.add(run_id)
        if self.inflight_counts.get(run_id, 0) == 0:
            self.ready_truncations[run_id] = line
            return True

        self.pending_truncations[run_id] = line
        return False

    def take_on_close(self, run_id: str) -> _CloseCmd | None:
        """Deactivate ``run_id`` and atomically collect any pending drop/truncation markers into ``_CloseCmd``."""
        if run_id not in self.active_runs:
            return None

        self.active_runs.discard(run_id)
        self.truncated_runs.discard(run_id)
        pending_trunc = self.pending_truncations.pop(run_id, None)
        ready_trunc = self.ready_truncations.pop(run_id, None)
        trunc_line = pending_trunc if pending_trunc is not None else ready_trunc
        return _CloseCmd(
            run_id=run_id,
            dropped_before=self.dropped_counts.pop(run_id, 0),
            truncation_line=trunc_line,
        )

    def defer_close(self, close_cmd: _CloseCmd) -> bool:
        """Defer ``close_cmd`` into ``close_requested`` or ``ready_closes``; return True if ready immediately."""
        if self.inflight_counts.get(close_cmd.run_id, 0) > 0:
            self.close_requested[close_cmd.run_id] = close_cmd
            return False

        self.ready_closes[close_cmd.run_id] = close_cmd
        return True

    def pop_ready_cmd(self) -> _CloseCmd | _TruncateCmd | None:
        """Pop the next ready deferred close or truncation command in O(1), prioritizing closes."""
        if self.ready_closes:
            ready_run_id = next(iter(self.ready_closes))
            return self.ready_closes.pop(ready_run_id)

        if self.ready_truncations:
            ready_run_id = next(iter(self.ready_truncations))
            trunc_line = self.ready_truncations.pop(ready_run_id)
            dropped_before = self.dropped_counts.pop(ready_run_id, 0)
            return _TruncateCmd(
                run_id=ready_run_id,
                line=trunc_line,
                dropped_before=dropped_before,
            )

        return None

    def on_data_finished(self, run_id: str) -> tuple[_CloseCmd | None, int, str | None]:
        """
        Decrement in-flight count for ``run_id`` and return any deferred close or truncation ready to execute.

        When ``inflight_counts`` reaches zero, a deferred close from ``close_requested`` takes precedence
        over standalone truncation emission so markers are written strictly before closing the handle.
        """
        remaining_inflight = self.inflight_counts.get(run_id, 1) - 1
        if remaining_inflight > 0:
            self.inflight_counts[run_id] = remaining_inflight
            return None, 0, None

        self.inflight_counts.pop(run_id, None)
        deferred_close = self.close_requested.pop(run_id, None)
        if deferred_close is not None:
            return deferred_close, 0, None

        trunc_line = self.pending_truncations.pop(run_id, None)
        if trunc_line is not None:
            return None, self.dropped_counts.pop(run_id, 0), trunc_line

        return None, 0, None

    def take_idle_flush_markers(
            self,
            open_run_ids: Iterable[str],
    ) -> list[tuple[str, int, str | None]]:
        """Atomically pop pending drop and ready truncation markers for currently idle open runs."""
        flush_pending: list[tuple[str, int, str | None]] = []
        for run_id in open_run_ids:
            if self.inflight_counts.get(run_id, 0) != 0:
                continue
            if run_id in self.dropped_counts or run_id in self.ready_truncations:
                flush_pending.append((
                    run_id,
                    self.dropped_counts.pop(run_id, 0),
                    self.ready_truncations.pop(run_id, None),
                ))
        return flush_pending

    def drain_all(self) -> tuple[dict[str, int], dict[str, str]]:
        """Collect all pending drop/truncation markers and clear marker and close deferral maps on shutdown."""
        pending_drops = dict(self.dropped_counts)
        pending_truncations = {**self.pending_truncations, **self.ready_truncations}
        for close_map in (self.close_requested, self.ready_closes):
            for run_id, close_cmd in close_map.items():
                pending_drops[run_id] = pending_drops.get(run_id, 0) + close_cmd.dropped_before
                if close_cmd.truncation_line is not None:
                    pending_truncations[run_id] = close_cmd.truncation_line
        self.dropped_counts.clear()
        self.pending_truncations.clear()
        self.ready_truncations.clear()
        self.close_requested.clear()
        self.ready_closes.clear()
        return pending_drops, pending_truncations

    def clear(self) -> None:
        """Reset all tracking collections on worker shutdown."""
        self.active_runs.clear()
        self.inflight_counts.clear()
        self.dropped_counts.clear()
        self.truncated_runs.clear()
        self.pending_truncations.clear()
        self.ready_truncations.clear()
        self.close_requested.clear()
        self.ready_closes.clear()
