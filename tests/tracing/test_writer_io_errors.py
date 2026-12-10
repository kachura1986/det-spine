"""I/O error isolation and recovery tests for TraceWriter.

CONTRACT: det_spine/tracing/writer.py isolates OSError failures on open(), write(), close(), and drop-marker writes
per run without killing the background worker, and recreates a deleted runs_dir on the next open.
"""
import logging
import shutil
from pathlib import Path

import pytest
from tracing.conftest import _patch_jsonl_open, emit_all_trace_events

from det_spine import Trace, TraceWriter

# ---------------------------------------------------------------------------
# I/O error isolation and recovery
# ---------------------------------------------------------------------------

def test_trace_writer_shutdown_flushes_pending_drops_and_isolates_marker_oserror(tmp_path, install_write_gate):
    """writer.close() flushes pending drops on still-open traces, and OSError on records_dropped does not crash worker."""
    fail_marker_for: Path | None = None

    def _fail_marker(path: Path, data: str) -> None:
        if fail_marker_for == path and '"records_dropped"' in data:
            raise OSError('disk full on drop marker')

    gate = install_write_gate(tmp_path, armed=False, on_write=_fail_marker)

    writer = TraceWriter(tmp_path, max_queue_size=1)
    bad = Trace(writer)
    assert writer.flush()
    open_on_stop = Trace(writer)
    try:
        assert writer.flush()
        fail_marker_for = bad.path

        gate.arm()
        open_on_stop._write({'t': 's1'})
        assert gate.entered.wait(timeout=5.0)
        open_on_stop._write({'t': 's2'})  # fills data slot
        bad._write({'t': 'dropped_bad'})  # dropped -> _dropped_counts[bad] = 1
        open_on_stop._write({'t': 'dropped_stop'})  # dropped -> _dropped_counts[open_on_stop] = 1

        gate.disarm()
        # Flush writes records_dropped on bad (raising OSError and isolating bad) and on open_on_stop
        assert writer.flush()

        # Subsequent write to failed `bad` is ignored while `open_on_stop` stays healthy
        bad._write({'t': 'ignored_after_marker_fail'})
        assert writer.flush()
        assert bad.records() == []

        gate.arm()
        open_on_stop._write({'t': 's3'})
        assert gate.entered.wait(timeout=5.0)
        open_on_stop._write({'t': 's4'})
        open_on_stop._write({'t': 'dropped_before_shutdown'})  # flushed during writer.close() finally block
        gate.disarm()

        assert writer.close()
        assert [(r['t'], r.get('dropped_count')) for r in open_on_stop.records()] == [
            ('s1', None),
            ('s2', None),
            ('records_dropped', 1),
            ('s3', None),
            ('s4', None),
            ('records_dropped', 1),
        ]
    finally:
        gate.disarm()
        bad.close()
        open_on_stop.close()
        writer.close()


def test_trace_writer_close_swallows_handle_close_oserror(tmp_path, monkeypatch, caplog):
    """A handle close OSError in TraceWriter logs trace_write_failed and keeps the worker alive."""

    class _FailingCloseHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data: str) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            self._inner.close()
            raise OSError('simulated close failure')

    _patch_jsonl_open(monkeypatch, tmp_path, lambda fh, _p: _FailingCloseHandle(fh))

    writer = TraceWriter(tmp_path)
    try:
        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            t = Trace(writer)
            t._write({'t': 'step'})
            t.close()  # must not raise
            assert t.closed is True
            assert t._finalizer.alive is False
            assert writer.flush()

        assert writer.is_alive() is True
        warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_logged) == 1
        assert warnings_logged[0].error_code == 'trace_write_failed'
    finally:
        assert writer.close()


def test_write_swallows_oserror_across_record_methods_and_cap(tmp_path, monkeypatch, caplog):
    """TraceWriter isolates write OSError (one warning per failed run), while reserved keys still raise in Trace._write."""
    fail_writes = True

    class _FailingWriteHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, _data: str) -> int:
            raise OSError('No space left on device')

        def flush(self) -> None:
            raise OSError('No space left on device')

        def close(self) -> None:
            self._inner.close()

    _patch_jsonl_open(monkeypatch, tmp_path, lambda fh, _p: _FailingWriteHandle(fh) if fail_writes else fh)

    writer = TraceWriter(tmp_path)
    try:
        t = Trace(writer, max_file_bytes=4096)
        try:
            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                # None of the public writers or the size-cap marker branch may raise OSError
                emit_all_trace_events(t)

                t._write({'t': 'overflow_probe', 'pad': 'x' * 4096})

                # Reserved-field validation runs in memory before enqueueing and still raises ValueError
                t._capped = False
                with pytest.raises(ValueError, match='run_id'):
                    t._write({'t': 'step', 'run_id': 'override'})

                assert writer.flush()

            warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert len(warnings_logged) == 1
            assert warnings_logged[0].error_code == 'trace_write_failed'
        finally:
            t.close()

        # Worker remains healthy for subsequent traces once storage recovers
        fail_writes = False
        with Trace(writer) as recovered:
            recovered._write({'t': 'ok'})
        assert [r['t'] for r in recovered.records()] == ['ok']
    finally:
        assert writer.close()


def test_trace_writer_recovers_after_open_oserror_and_recreates_deleted_dir(tmp_path, monkeypatch, caplog):
    """Open OSError isolates only the failing run; deleting runs_dir mid-flight self-heals on the next open."""
    runs_dir = tmp_path / 'runs'
    writer = TraceWriter(runs_dir)
    try:
        # 1. Establish initial directory and file
        with Trace(writer) as first:
            first._write({'t': 'first'})
        assert [r['t'] for r in first.records()] == ['first']

        # 2. Delete runs_dir externally — next Trace must recover from FileNotFoundError and recreate it
        shutil.rmtree(runs_dir)
        assert not runs_dir.exists()

        with Trace(writer) as recreated:
            recreated._write({'t': 'recreated'})
        assert [r['t'] for r in recreated.records()] == ['recreated']

        # 3. Transient OSError on open() logs trace_open_failed without killing the worker
        real_open = Path.open
        fail_once = True

        def flaky_open(self, mode='r', *args, **kwargs):
            nonlocal fail_once
            if fail_once and mode == 'a' and self.parent == runs_dir and self.suffix == '.jsonl':
                fail_once = False
                raise PermissionError('simulated open failure')
            return real_open(self, mode, *args, **kwargs)

        monkeypatch.setattr(Path, 'open', flaky_open)

        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            with Trace(writer) as failed:
                failed._write({'t': 'lost'})
            assert writer.flush()

        assert any(getattr(r, 'error_code', None) == 'trace_open_failed' for r in caplog.records)
        assert failed.records() == []

        with Trace(writer) as healthy:
            healthy._write({'t': 'healthy'})
        assert [r['t'] for r in healthy.records()] == ['healthy']
    finally:
        assert writer.close()
