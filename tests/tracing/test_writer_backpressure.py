"""Backpressure and deferred-close tests for TraceWriter under queue saturation."""
import json
import logging
import threading
from pathlib import Path

from _testing import assert_no_resource_warnings
from tracing._io_faults import _patch_jsonl_open, _wait_until, measure_trace_record_bytes

from det_spine import Trace, TraceWriter
from det_spine.tools import ToolResult, ToolStatus


def _emit_tool(trace: Trace, name: str, *, step: int = 1) -> None:
    """Emit a deterministic public tool record."""
    trace.tool(step, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


# ---------------------------------------------------------------------------
# Backpressure, markers, and deferred closes
# ---------------------------------------------------------------------------

def test_trace_writer_backpressure_drops_writes_with_single_warning_and_inband_markers(
        tmp_path, install_write_gate, caplog,
):
    """At max_queue_size=1, dropped writes emit one warning and exact FIFO records_dropped markers across waves."""
    gate = install_write_gate(tmp_path, armed=False)

    writer = TraceWriter(tmp_path, max_queue_size=1)
    try:
        t = Trace(writer, agent_name='classifier_agent')
        assert writer.flush()

        gate.arm()
        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            _emit_tool(t, 'item', step=1)  # picked up by worker and blocks inside write()
            assert gate.entered.wait(timeout=5.0)

            _emit_tool(t, 'item', step=2)  # fills the single data slot
            _emit_tool(t, 'item', step=3)  # dropped (wave 1)
            _emit_tool(t, 'item', step=4)  # dropped (wave 1, no duplicate warning)

        warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_logged) == 1
        assert warnings_logged[0].error_code == 'trace_queue_full'

        # Drain wave 1 naturally without flush() so the next _WriteCmd carries dropped_before=2
        gate.disarm()

        def _wave1_drained() -> bool:
            with writer._lock:
                return writer._data_count == 0 and t.run_id not in writer._tracker.inflight_counts

        _wait_until(_wave1_drained, message='Timed out waiting for wave 1 to drain')

        _emit_tool(t, 'item', step=5)  # accepted after wave 1
        assert writer.flush()

        # Wave 2: overflow followed immediately by Trace.close()
        gate.arm()
        _emit_tool(t, 'item', step=6)
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t, 'item', step=7)
        _emit_tool(t, 'item', step=8)  # dropped (wave 2)
        t.close()

        gate.disarm()
        records = t.records()
        assert [(r['t'], r.get('step'), r.get('dropped_count')) for r in records] == [
            ('tool', 1, None),
            ('tool', 2, None),
            ('records_dropped', None, 2),
            ('tool', 5, None),
            ('tool', 6, None),
            ('tool', 7, None),
            ('records_dropped', None, 1),
        ]
        for marker in (records[2], records[6]):
            assert 'agent' not in marker
            assert marker['run_id'] == t.run_id
    finally:
        gate.disarm()
        assert writer.close()


def test_size_cap_under_queue_saturation_latches_truncation_marker_and_ignores_rejected_bytes(
        tmp_path, install_write_gate,
):
    """Rejected writes do not inflate _bytes_written, and truncated_at_bytes is preserved when the queue is full."""
    gate = install_write_gate(tmp_path)

    small_bytes = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'e1'), agent_name='ag')
    dropped_bytes = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'dropped_small'), agent_name='ag')
    cap_bytes = small_bytes * 2 + dropped_bytes
    oversized_name = 'oversized_' + ('z' * 250)

    writer = TraceWriter(tmp_path, max_queue_size=1)
    t: Trace | None = None
    try:
        t = Trace(writer, agent_name='ag', max_file_bytes=cap_bytes)
        assert writer.flush()

        _emit_tool(t, 'e1')  # enters worker and blocks
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t, 'e2')  # fills queue (1/1); _bytes_written == small_bytes * 2

        # Queue is full: each write fits individually under cap_bytes, is rejected, and must NOT inflate _bytes_written
        for _ in range(5):
            _emit_tool(t, 'dropped_small')
        assert t._capped is False

        # Exceed max_file_bytes while the data queue is still full: truncated_at_bytes must be latched, not lost
        _emit_tool(t, oversized_name)
        assert t._capped is True

        # Subsequent calls after _capped are no-ops and must not increment dropped_count
        _emit_tool(t, 'after_cap')

        gate.disarm()
        records = t.records()
        assert [(r['t'], r.get('tool'), r.get('dropped_count'), r.get('limit_bytes')) for r in records] == [
            ('tool', 'e1', None, None),
            ('tool', 'e2', None, None),
            ('records_dropped', None, 5, None),
            ('truncated_at_bytes', None, None, cap_bytes),
        ]
    finally:
        gate.disarm()
        if t is not None:
            t.close()
        assert writer.close()


def test_idle_open_run_drains_truncated_marker_immediately_under_foreign_queue_saturation(
        tmp_path, install_write_gate,
):
    """An idle open run (inflight_counts == 0) drains ready_truncations immediately in O(1) without close()/flush() and blocks later direct writes."""
    writes_lock = threading.Lock()
    written_events: list[tuple[Path, str, str | None, int | None, int | None]] = []

    def _record_write(path: Path, data: str) -> None:
        rec = json.loads(data)
        with writes_lock:
            written_events.append((
                path,
                rec['t'],
                rec.get('tool'),
                rec.get('dropped_count'),
                rec.get('limit_bytes'),
            ))

    gate = install_write_gate(tmp_path, once=True, armed=False, on_write=_record_write)

    other_cap = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'other_1'), agent_name='other') * 2
    idle_cap = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'idle_drop_1'), agent_name='idle')

    writer = TraceWriter(tmp_path, max_queue_size=1)
    t_other: Trace | None = None
    t_idle: Trace | None = None
    try:
        t_other = Trace(writer, agent_name='other', max_file_bytes=other_cap)
        assert writer.flush()
        t_idle = Trace(writer, agent_name='idle', max_file_bytes=idle_cap)
        assert writer.flush()
        assert t_other.path is not None
        assert t_idle.path is not None

        gate.arm()
        _emit_tool(t_other, 'other_1')  # blocks inside worker
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t_other, 'other_2')  # fills the single queue slot (_data_count == 1)

        # Truncate t_other first (inflight == 2 > 0) -> pending_truncations (no busy-spin)
        _emit_tool(t_other, 'other_oversized_' + ('z' * 50))
        assert t_other._capped is True

        # t_idle has inflight_counts == 0 while the queue is saturated by t_other -> ready_truncations
        _emit_tool(t_idle, 'idle_drop_1')
        _emit_tool(t_idle, 'idle_drop_2')
        _emit_tool(t_idle, 'idle_oversized_' + ('w' * 50))
        assert t_idle._capped is True

        with writer._lock:
            tracker = writer._tracker
            assert tracker.inflight_counts.get(t_idle.run_id, 0) == 0
            assert tracker.inflight_counts.get(t_other.run_id, 0) == 2
            assert t_idle.run_id in tracker.truncated_runs
            assert t_idle.run_id in tracker.ready_truncations
            assert t_idle.run_id not in tracker.pending_truncations
            assert t_other.run_id in tracker.truncated_runs
            assert t_other.run_id in tracker.pending_truncations
            assert t_other.run_id not in tracker.ready_truncations
            assert tracker.dropped_counts[t_idle.run_id] == 2

        # Release other_1 without calling close() or flush(): t_idle drains ahead of other_2
        gate.disarm()

        def _all_five_written() -> bool:
            with writes_lock:
                return len(written_events) >= 5

        _wait_until(_all_five_written, message='Timed out waiting for idle truncation drain')

        with writes_lock:
            snapshot = list(written_events)

        assert snapshot == [
            (t_other.path, 'tool', 'other_1', None, None),
            (t_idle.path, 'records_dropped', None, 2, None),
            (t_idle.path, 'truncated_at_bytes', None, None, idle_cap),
            (t_other.path, 'tool', 'other_2', None, None),
            (t_other.path, 'truncated_at_bytes', None, None, other_cap),
        ]

        # Both runs remain open, yet direct writer._write() / writer._truncate() stay blocked until _close()
        assert t_idle.closed is False
        assert writer._write(t_idle.run_id, '{"t": "late_direct_write"}\n') is False
        writer._truncate(t_idle.run_id, '{"t": "duplicate_trunc"}\n')
        with writer._lock:
            assert t_idle.run_id in writer._tracker.truncated_runs
            assert t_idle.run_id not in writer._tracker.pending_truncations
            assert t_idle.run_id not in writer._tracker.ready_truncations
            assert t_idle.run_id not in writer._tracker.dropped_counts

        t_idle.close()
        t_other.close()
        with writer._lock:
            assert t_idle.run_id not in writer._tracker.truncated_runs
            assert t_other.run_id not in writer._tracker.truncated_runs

        assert [(r['t'], r.get('tool'), r.get('dropped_count'), r.get('limit_bytes')) for r in t_idle.records()] == [
            ('records_dropped', None, 2, None),
            ('truncated_at_bytes', None, None, idle_cap),
        ]
        assert [(r['t'], r.get('tool'), r.get('dropped_count'), r.get('limit_bytes')) for r in t_other.records()] == [
            ('tool', 'other_1', None, None),
            ('tool', 'other_2', None, None),
            ('truncated_at_bytes', None, None, other_cap),
        ]
    finally:
        gate.disarm()
        if t_idle is not None:
            t_idle.close()
        if t_other is not None:
            t_other.close()
        assert writer.close()


def test_close_atomically_claims_pending_and_ready_truncation_without_duplicates(
        tmp_path, install_write_gate,
):
    """_close() atomically pops latched markers from pending_truncations and ready_truncations without duplicating truncated_at_bytes."""
    gate = install_write_gate(tmp_path, armed=False)

    pending_one = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'p1'), agent_name='pending')
    pending_drop = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'p_drop'), agent_name='pending')
    pending_cap = pending_one * 2 + pending_drop
    ready_cap = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'r_drop'), agent_name='ready')

    writer = TraceWriter(tmp_path, max_queue_size=1)
    t_pending: Trace | None = None
    t_ready: Trace | None = None
    try:
        t_pending = Trace(writer, agent_name='pending', max_file_bytes=pending_cap)
        assert writer.flush()
        t_ready = Trace(writer, agent_name='ready', max_file_bytes=ready_cap)
        assert writer.flush()

        gate.arm()
        _emit_tool(t_pending, 'p1')  # blocks inside worker (inflight=1)
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t_pending, 'p2')  # fills data slot (inflight=2)

        _emit_tool(t_pending, 'p_drop')
        _emit_tool(t_pending, 'p_over_' + ('z' * 50))  # latched in pending_truncations

        _emit_tool(t_ready, 'r_drop')
        _emit_tool(t_ready, 'r_over_' + ('w' * 50))  # latched in ready_truncations

        with writer._lock:
            assert t_pending.run_id in writer._tracker.pending_truncations
            assert t_ready.run_id in writer._tracker.ready_truncations

        # Close t_ready first (fills single close-queue slot) and t_pending second (defers into close_requested)
        t_ready.close()
        t_pending.close()

        with writer._lock:
            assert t_ready.run_id not in writer._tracker.ready_truncations
            assert t_pending.run_id not in writer._tracker.pending_truncations
            assert t_pending.run_id in writer._tracker.close_requested

        gate.disarm()
        assert writer.flush()

        assert [(r['t'], r.get('tool'), r.get('dropped_count'), r.get('limit_bytes')) for r in t_pending.records()] == [
            ('tool', 'p1', None, None),
            ('tool', 'p2', None, None),
            ('records_dropped', None, 1, None),
            ('truncated_at_bytes', None, None, pending_cap),
        ]
        assert [(r['t'], r.get('tool'), r.get('dropped_count'), r.get('limit_bytes')) for r in t_ready.records()] == [
            ('records_dropped', None, 1, None),
            ('truncated_at_bytes', None, None, ready_cap),
        ]
    finally:
        gate.disarm()
        if t_ready is not None:
            t_ready.close()
        if t_pending is not None:
            t_pending.close()
        assert writer.close()


def test_trace_writer_close_cmd_bypasses_data_cap_and_defers_when_close_cap_is_full(
        tmp_path, monkeypatch, caplog,
):
    """_CloseCmd bypasses a saturated data queue and defers closing cleanly for both inflight and idle runs when full."""
    close_entered = threading.Event()
    release_close = threading.Event()
    closed_paths: list[Path] = []
    block_closes = False

    class _TrackingHandle:
        def __init__(self, inner, path: Path) -> None:
            self._inner = inner
            self._path = path

        def write(self, data: str) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            if block_closes:
                close_entered.set()
                release_close.wait(timeout=5.0)
            self._inner.close()
            closed_paths.append(self._path)

    _patch_jsonl_open(monkeypatch, tmp_path, _TrackingHandle)

    writer = TraceWriter(tmp_path, max_queue_size=1, max_files=None, ttl_days=None)
    try:
        t0 = Trace(writer)
        assert writer.flush()
        t1 = Trace(writer)
        assert writer.flush()
        t_inflight = Trace(writer)
        assert writer.flush()
        t_idle = Trace(writer)
        assert writer.flush()

        block_closes = True
        # t0 enters worker close() and blocks
        t0.close()
        assert close_entered.wait(timeout=5.0)

        # Saturate data queue (cap = 1) with t_inflight, plus drop 1 record on each of t_inflight and t_idle
        _emit_tool(t_inflight, 'queued_data')
        _emit_tool(t_inflight, 'dropped_inflight')
        _emit_tool(t_idle, 'dropped_idle')

        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            # t1 fills the independent close queue slot (cap = 1) despite saturated data queue
            t1.close()
            assert t1.run_id not in writer._active_runs

            # Close queue is now full: t_inflight (inflight=1) defers via close_requested; t_idle (inflight=0) via ready_closes
            t_inflight.close()
            t_idle.close()
            assert t_inflight.run_id in writer._tracker.close_requested
            assert t_idle.run_id in writer._tracker.ready_closes

        close_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_close_dropped']
        assert len(close_warnings) == 1

        block_closes = False
        release_close.set()
        assert writer.flush()

        # Every closed Trace freed its descriptor without waiting for writer.close()
        assert set(closed_paths) == {t0.path, t1.path, t_inflight.path, t_idle.path}
        assert [(r['t'], r.get('tool'), r.get('dropped_count')) for r in t_inflight.records()] == [
            ('tool', 'queued_data', None),
            ('records_dropped', None, 1),
        ]
        assert [(r['t'], r.get('dropped_count')) for r in t_idle.records()] == [
            ('records_dropped', 1),
        ]
    finally:
        block_closes = False
        release_close.set()
        assert writer.close()


def test_trace_degrades_to_noop_when_open_dropped_on_full_queue(tmp_path, install_write_gate, caplog):
    """When TraceWriter._open() drops on a full queue, Trace degrades to no-op with path=None and no ResourceWarning."""
    gate = install_write_gate(tmp_path, once=True)

    writer = TraceWriter(tmp_path, max_queue_size=1)
    t1: Trace | None = None
    try:
        t1 = Trace(writer)
        assert writer.flush()

        _emit_tool(t1, 'hold')  # blocks inside worker
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t1, 'fill_slot')  # fills the single data slot

        with assert_no_resource_warnings():
            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                def _make_dropped_trace() -> None:
                    dropped = Trace(writer)
                    assert dropped.path is None
                    assert dropped._writer is None
                    assert dropped._finalizer is None
                    _emit_tool(dropped, 'ignored')
                    assert dropped.records() == []

                _make_dropped_trace()

        warnings_logged = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_queue_full']
        assert len(warnings_logged) == 1

        gate.disarm()
        t1.close()
        assert writer.flush()
        assert list(tmp_path.glob('*.jsonl')) == [t1.path]
    finally:
        gate.disarm()
        if t1 is not None:
            t1.close()
        assert writer.close()
