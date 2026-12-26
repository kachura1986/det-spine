"""I/O error isolation, ENOSPC/EIO fault injection, and recovery tests for TraceWriter and retention."""
import asyncio
import errno
import logging
import os
import shutil
from pathlib import Path
from typing import Literal

import pytest
from _testing import (
    assert_free_slots,
    assert_no_resource_warnings,
    echo_tool,
    make_budget_limits,
    read_jsonl,
    user_msg,
)
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from tracing.conftest import _patch_jsonl_open, emit_all_trace_events

from det_spine import (
    TRACE_SCHEMA_VERSION,
    AgentPolicy,
    AgentService,
    FinishedEvent,
    TerminationReason,
    ToolRegistry,
    Trace,
    TraceWriter,
    build_pydantic_runner,
    get_current_run_id,
    prune_old_runs,
)

_DISK_ERRNOS = (errno.ENOSPC, errno.EIO)
_DISK_ERRNO_IDS = ('ENOSPC', 'EIO')


def _assert_logged_errno(record: logging.LogRecord, expected_errno: int) -> None:
    """Assert ``record.exc_info`` captures an ``OSError`` carrying ``expected_errno``."""
    assert record.exc_info is not None
    exc = record.exc_info[1]
    assert isinstance(exc, OSError)
    assert exc.errno == expected_errno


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
        stop_records = open_on_stop.records()
        assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in stop_records)
        assert [(r['t'], r.get('dropped_count')) for r in stop_records] == [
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


def test_trace_writer_drain_on_shutdown_logs_warning_and_closes_fd_on_unexpected_error(
        tmp_path: Path,
        install_io_fault_injector,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Unexpected exception in _close_run during _drain_on_shutdown logs WARNING, closes fallback FD, and stops worker cleanly."""
    faults = install_io_fault_injector(tmp_path)

    with assert_no_resource_warnings():
        writer = TraceWriter(tmp_path)
        t = Trace(writer, agent_name='drain_err_agent')
        try:
            t._write({'t': 'evt'})
            assert writer.flush() is True
            assert len(faults.open_handles) == 1
            assert t.path is not None

            def _failing_close_run(*_args, **_kwargs) -> None:
                raise RuntimeError('simulated shutdown close_run failure')

            monkeypatch.setattr(writer, '_close_run', _failing_close_run)

            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                assert writer.close() is True

            assert writer.is_alive() is False
            assert faults.open_handles == set()
            assert t.path in faults.closed_paths

            drain_warnings = [
                r for r in caplog.records
                if r.levelno == logging.WARNING and getattr(r, 'error_code', None) == 'trace_shutdown_drain_failed'
            ]
            assert len(drain_warnings) == 1
            assert drain_warnings[0].run_id == t.run_id
        finally:
            t.close()
            writer.close()


def test_trace_writer_handle_open_defensive_reopen_and_failed_run_branches(
        tmp_path: Path,
        install_io_fault_injector,
) -> None:
    """_handle_open closes the previous handle on duplicate run_id open and ignores run_ids already in failed_runs."""
    faults = install_io_fault_injector(tmp_path)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path) as writer:
            # 1. Re-opening an already open run_id closes the old descriptor without leaking FDs
            reopen_id = '20261225_120000_aaaa0001'
            path_v1 = tmp_path / f'{reopen_id}_v1.jsonl'
            path_v2 = tmp_path / f'{reopen_id}_v2.jsonl'

            assert writer._open(reopen_id, path_v1) is True
            assert writer._write(reopen_id, '{"t": "first"}\n') is True
            assert writer.flush() is True
            assert len(faults.open_handles) == 1

            assert writer._open(reopen_id, path_v2) is True
            assert writer._write(reopen_id, '{"t": "second"}\n') is True
            assert writer.flush() is True
            assert path_v1 in faults.closed_paths
            assert len(faults.open_handles) == 1
            assert read_jsonl(path_v1) == [{'t': 'first'}]
            assert read_jsonl(path_v2) == [{'t': 'second'}]

            writer._close(reopen_id)
            assert writer.flush() is True
            assert faults.open_handles == set()

            # 2. Re-opening a run_id already recorded in state.failed_runs is ignored without opening a new FD
            failed_id = '20261225_120000_bbbb0002'
            failed_path_1 = tmp_path / f'{failed_id}_1.jsonl'
            failed_path_2 = tmp_path / f'{failed_id}_2.jsonl'

            faults.fail_on_open(errno.EIO, paths={failed_path_1})
            assert writer._open(failed_id, failed_path_1) is True
            assert writer.flush() is True
            assert faults.open_handles == set()

            faults.clear()
            assert writer._open(failed_id, failed_path_2) is True
            assert writer._write(failed_id, '{"t": "ignored"}\n') is True
            assert writer.flush() is True
            assert faults.open_handles == set()
            assert not failed_path_2.exists()

            writer._close(failed_id)
            assert writer.flush() is True

    assert faults.open_handles == set()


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
        assert [r['t'] for r in recovered.records()] == ['start', 'ok']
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
        assert [r['t'] for r in first.records()] == ['start', 'first']

        # 2. Delete runs_dir externally — next Trace must recover from FileNotFoundError and recreate it
        shutil.rmtree(runs_dir)
        assert not runs_dir.exists()

        with Trace(writer) as recreated:
            recreated._write({'t': 'recreated'})
        assert [r['t'] for r in recreated.records()] == ['start', 'recreated']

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
        assert [r['t'] for r in healthy.records()] == ['start', 'healthy']
    finally:
        assert writer.close()


# ---------------------------------------------------------------------------
# Cross-platform ENOSPC / EIO fault-injection matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('open_phase', ['mkdir', 'open'], ids=['mkdir_fail', 'open_fail'])
def test_fault_injection_open_and_mkdir_fail_open_and_recover(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
        open_phase: Literal['mkdir', 'open'],
) -> None:
    """ENOSPC/EIO on mkdir or open('a') logs trace_open_failed, leaks no descriptors, and recovers once cleared."""
    runs_dir = tmp_path / 'runs_missing' if open_phase == 'mkdir' else tmp_path
    faults = install_io_fault_injector(runs_dir)
    if open_phase == 'mkdir':
        faults.fail_on_mkdir(err_code)
    else:
        faults.fail_on_open(err_code)

    with TraceWriter(runs_dir) as writer:
        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            with Trace(writer, agent_name='open_fail_agent') as failed:
                failed._write({'t': 'lost'})
            assert writer.flush()

        assert writer.is_alive() is True
        assert faults.open_handles == set()
        assert failed.records() == []

        open_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_open_failed']
        assert len(open_warnings) == 1
        assert open_warnings[0].run_id == failed.run_id
        _assert_logged_errno(open_warnings[0], err_code)

        # Storage recovers -> subsequent Trace succeeds cleanly
        faults.clear()
        with Trace(writer, agent_name='recovered_agent') as recovered:
            recovered._write({'t': 'ok'})
        assert writer.flush()
        assert [r['t'] for r in recovered.records()] == ['start', 'ok']

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
def test_fault_injection_start_header_flush_isolates_run_without_leaking_fd(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
) -> None:
    """ENOSPC/EIO during the immediate t='start' fh.flush() closes the FD, logs once, and keeps the writer alive."""
    faults = install_io_fault_injector(tmp_path)
    faults.fail_on_flush(err_code, on_nth=1)

    with TraceWriter(tmp_path) as writer:
        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            with Trace(writer, agent_name='start_flush_fail') as failed:
                failed._write({'t': 'ignored_after_start_flush_fail'})
                failed._write({'t': 'also_ignored'})
            assert writer.flush()

        assert writer.is_alive() is True
        assert faults.open_handles == set()
        assert failed.path in faults.closed_paths

        write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
        assert len(write_warnings) == 1
        assert write_warnings[0].run_id == failed.run_id
        _assert_logged_errno(write_warnings[0], err_code)

        faults.clear()
        with Trace(writer, agent_name='healthy_after_start_fail') as healthy:
            healthy._write({'t': 'ok'})
        assert writer.flush()
        assert [r['t'] for r in healthy.records()] == ['start', 'ok']

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
def test_fault_injection_mid_run_kth_write_isolates_only_failed_run_and_closes_fd(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
) -> None:
    """ENOSPC/EIO on the k-th write isolates that run_id in failed_runs, closes its FD immediately, and spares sibling runs."""
    faults = install_io_fault_injector(tmp_path)

    with TraceWriter(tmp_path) as writer:
        bad = Trace(writer, agent_name='bad_agent')
        sibling = Trace(writer, agent_name='sibling_agent')
        try:
            assert bad.path is not None and sibling.path is not None
            # Fail strictly on the 3rd write of `bad` (write 1=start, 2=evt1, 3=evt2)
            faults.fail_on_write(err_code, on_nth=3, paths={bad.path})

            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                bad.__enter__()
                sibling.__enter__()
                bad._write({'t': 'evt', 'n': 1})
                sibling._write({'t': 'evt', 'n': 1})
                bad._write({'t': 'evt', 'n': 2})  # triggers ENOSPC/EIO
                bad._write({'t': 'evt', 'n': 3})  # ignored without extra warning
                sibling._write({'t': 'evt', 'n': 2})
                assert writer.flush()

            # `bad`'s FD must already be closed before bad.close() is even called, while `sibling` stays open and intact
            assert bad.path in faults.closed_paths
            assert len(faults.open_handles) == 1
            assert writer.is_alive() is True

            write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
            assert len(write_warnings) == 1
            assert write_warnings[0].run_id == bad.run_id
            _assert_logged_errno(write_warnings[0], err_code)

            assert [(r['t'], r.get('n')) for r in sibling.records()] == [
                ('start', None),
                ('evt', 1),
                ('evt', 2),
            ]
        finally:
            bad.close()
            sibling.close()

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('marker_kind', ['records_dropped', 'truncated_at_bytes'])
def test_fault_injection_marker_write_isolates_failed_run_and_keeps_worker_alive(
        tmp_path: Path,
        install_write_gate,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
        marker_kind: Literal['records_dropped', 'truncated_at_bytes'],
) -> None:
    """ENOSPC/EIO while emitting records_dropped or truncated_at_bytes isolates only the affected run without leaking FDs."""
    gate = install_write_gate(tmp_path, armed=False)
    faults = install_io_fault_injector(tmp_path)

    with TraceWriter(tmp_path, max_queue_size=1) as writer:
        bad = Trace(writer, max_file_bytes=300 if marker_kind == 'truncated_at_bytes' else 4096)
        assert writer.flush()
        healthy = Trace(writer)
        try:
            assert writer.flush()
            assert bad.path is not None and healthy.path is not None
            faults.fail_on_write(err_code, matching=f'"{marker_kind}"', paths={bad.path})

            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                if marker_kind == 'records_dropped':
                    gate.arm()
                    healthy._write({'t': 'h1'})
                    assert gate.entered.wait(timeout=5.0)
                    healthy._write({'t': 'h2'})  # saturates queue
                    bad._write({'t': 'dropped_item'})  # increments dropped_counts[bad]
                    gate.disarm()
                    assert writer.flush()
                else:
                    bad._write({'t': 'before_cap'})
                    assert writer.flush()
                    bad._write({'t': 'oversized', 'pad': 'x' * 350})  # triggers truncated_at_bytes
                    assert writer.flush()
                    healthy._write({'t': 'h1'})
                    assert writer.flush()
                    healthy._write({'t': 'h2'})
                    assert writer.flush()

                bad._write({'t': 'ignored_after_marker_error'})
                assert writer.flush()
                healthy._write({'t': 'h3'})
                assert writer.flush()

            assert writer.is_alive() is True
            assert bad.path in faults.closed_paths
            write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
            assert len(write_warnings) == 1
            assert write_warnings[0].run_id == bad.run_id
            _assert_logged_errno(write_warnings[0], err_code)
            assert [r['t'] for r in healthy.records()] == ['h1', 'h2', 'h3']
        finally:
            gate.disarm()
            bad.close()
            healthy.close()

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('phase', ['writer_flush', 'handle_close'])
def test_fault_injection_writer_flush_and_handle_close_fail_open_and_recover(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
        phase: Literal['writer_flush', 'handle_close'],
) -> None:
    """ENOSPC/EIO in writer.flush() or fh.close() logs trace_write_failed without blocking or crashing the worker."""
    faults = install_io_fault_injector(tmp_path)

    with TraceWriter(tmp_path) as writer:
        t = Trace(writer)
        assert t.path is not None
        if phase == 'writer_flush':
            faults.fail_on_flush(err_code, paths={t.path})
        else:
            faults.fail_on_close(err_code, paths={t.path})

        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            t._write({'t': 'evt', 'n': 1})
            if phase == 'writer_flush':
                assert writer.flush() is True
                t._write({'t': 'ignored_after_flush_error'})
                t.close()
                assert writer.flush() is True
            else:
                t.close()
                assert writer.flush() is True

        assert writer.is_alive() is True
        assert faults.open_handles == set()
        write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
        assert len(write_warnings) == 1
        assert write_warnings[0].run_id == t.run_id
        _assert_logged_errno(write_warnings[0], err_code)

        faults.clear()
        with Trace(writer) as recovered:
            recovered._write({'t': 'ok'})
        assert writer.flush() is True
        assert [r['t'] for r in recovered.records()] == ['start', 'ok']

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('retention_fault', ['scandir', 'stat', 'unlink'])
def test_fault_injection_retention_index_and_prune_old_runs_are_fail_open(
        tmp_path: Path,
        install_io_fault_injector,
        err_code: int,
        retention_fault: Literal['scandir', 'stat', 'unlink'],
) -> None:
    """ENOSPC/EIO on scandir, stat, or unlink inside RetentionIndex and prune_old_runs never crashes writer or cleanup."""
    # (A) RetentionIndex inside TraceWriter (record_open -> _seed / evict_stale, record_close -> evict_stale)
    writer_dir = tmp_path / 'writer_ret'
    writer_dir.mkdir()
    stale_a = writer_dir / '20240101_000000_aaaa0000.jsonl'
    stale_b = writer_dir / '20240101_000001_bbbb0000.jsonl'
    stale_a.write_text('{}\n', encoding='utf-8')
    stale_b.write_text('{}\n', encoding='utf-8')
    os.utime(stale_a, (0, 0))
    os.utime(stale_b, (100, 100))

    faults_writer = install_io_fault_injector(writer_dir)
    if retention_fault == 'scandir':
        faults_writer.fail_on_scandir(err_code)
    elif retention_fault == 'stat':
        faults_writer.fail_on_stat(err_code, paths={stale_a})
    else:
        faults_writer.fail_on_unlink(err_code, paths={stale_a})

    with TraceWriter(writer_dir, max_files=1, ttl_days=7) as writer:
        with Trace(writer) as first:
            first._write({'t': 'live_1'})
        assert writer.flush() is True
        assert writer.is_alive() is True
        assert [r['t'] for r in first.records()] == ['start', 'live_1']

        if retention_fault in ('stat', 'unlink'):
            entries_after_first = set(os.listdir(writer_dir))
            assert stale_a.name in entries_after_first
            assert stale_b.name not in entries_after_first

        # Second run triggers record_open + record_close eviction under the same fault
        with Trace(writer) as second:
            second._write({'t': 'live_2'})
        assert writer.flush() is True
        assert writer.is_alive() is True
        assert [r['t'] for r in second.records()] == ['start', 'live_2']

    assert faults_writer.open_handles == set()
    faults_writer.clear()

    # (B) Standalone prune_old_runs()
    prune_dir = tmp_path / 'prune_ret'
    prune_dir.mkdir()
    p_a = prune_dir / '20240101_000000_cccc0000.jsonl'
    p_b = prune_dir / '20240101_000001_dddd0000.jsonl'
    p_a.write_text('{}\n', encoding='utf-8')
    p_b.write_text('{}\n', encoding='utf-8')
    os.utime(p_a, (0, 0))
    os.utime(p_b, (100, 100))

    faults_prune = install_io_fault_injector(prune_dir)
    if retention_fault == 'scandir':
        faults_prune.fail_on_scandir(err_code)
    elif retention_fault == 'stat':
        faults_prune.fail_on_stat(err_code, paths={p_a})
    else:
        faults_prune.fail_on_unlink(err_code, paths={p_a})

    prune_old_runs(prune_dir, max_files=1, ttl_days=7)
    faults_prune.clear()
    if retention_fault in ('stat', 'unlink'):
        assert p_a.exists()
        assert not p_b.exists()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('exec_mode', ['run', 'stream'])
async def test_fault_injection_agent_service_run_and_stream_stay_fail_open_and_recover(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
        exec_mode: Literal['run', 'stream'],
) -> None:
    """Under ENOSPC/EIO, AgentService.run() and stream() complete cleanly, free semaphores/ContextVar, and resume tracing once storage recovers."""

    def _two_step_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        has_tool_return = any(
            isinstance(part, ToolReturnPart)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'probe'}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        return ModelResponse(
            parts=[TextPart(content='service-ok')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    tool = echo_tool()
    limits = make_budget_limits(max_steps=4, max_seconds=10.0, max_tokens=10_000, max_cost=0.0)
    runner = build_pydantic_runner(
        model=FunctionModel(_two_step_handler, model_name='fault-service-model'),
        tools=[tool],
        registry=ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000),
        policy=AgentPolicy(empty_limit=2, repeat_limit=3),
        max_steps=limits.max_steps,
    )

    runs_dir = tmp_path / f'service_{exec_mode}'
    runs_dir.mkdir()
    faults = install_io_fault_injector(runs_dir)
    faults.fail_on_write(err_code, on_nth=2)  # fail mid-run on first t='step' after t='start'

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)

    with assert_no_resource_warnings():
        with TraceWriter(runs_dir) as writer:
            service = AgentService(
                runner=runner,
                system_prompt='You are a test agent.',
                trace_writer=writer,
                budget_limits=limits,
                semaphore=global_sem,
                agent_semaphore=agent_sem,
                agent_name=f'fault_{exec_mode}_agent',
            )

            async def _execute() -> object:
                if exec_mode == 'run':
                    return await service.run([user_msg('go')])
                async with service.stream([user_msg('go')]) as stream:
                    events = [ev async for ev in stream]
                assert isinstance(events[-1], FinishedEvent)
                assert events[-1].status == 'completed'
                return stream.result

            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                res_faulted = await _execute()

            assert res_faulted is not None
            assert res_faulted.reason is TerminationReason.DONE_UNVERIFIED
            assert res_faulted.answer == 'service-ok'
            assert res_faulted.steps == 2
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush() is True
            assert not writer._active_runs
            assert faults.open_handles == set()
            assert writer.is_alive() is True

            write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
            assert len(write_warnings) == 1
            _assert_logged_errno(write_warnings[0], err_code)

            # Clear disk fault -> next run via the same service and writer persists a full JSONL trace
            faults.clear()
            res_recovered = await _execute()
            assert res_recovered is not None
            assert res_recovered.reason is TerminationReason.DONE_UNVERIFIED
            assert res_recovered.answer == 'service-ok'
            assert res_recovered.trace_path is not None
            assert writer.flush() is True
            assert not writer._active_runs

            records = read_jsonl(res_recovered.trace_path)
            assert [r['t'] for r in records] == ['start', 'step', 'tool', 'step', 'finish']
            assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)

    assert faults.open_handles == set()
