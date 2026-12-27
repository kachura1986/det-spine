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
from tracing._io_faults import (
    _patch_jsonl_open,
    create_stale_jsonl,
    emit_all_trace_events,
    measure_trace_record_bytes,
)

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
from det_spine.tools import ToolResult, ToolStatus

_DISK_ERRNOS = (errno.ENOSPC, errno.EIO)
_DISK_ERRNO_IDS = ('ENOSPC', 'EIO')


def _emit_tool(trace: Trace, name: str, *, step: int = 1) -> None:
    """Emit a deterministic public tool record."""
    trace.tool(step, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


def _assert_logged_errno(record: logging.LogRecord, expected_errno: int) -> None:
    """Assert ``record.exc_info`` captures an ``OSError`` carrying ``expected_errno``."""
    assert record.exc_info is not None
    exc = record.exc_info[1]
    assert isinstance(exc, OSError)
    assert exc.errno == expected_errno


# ---------------------------------------------------------------------------
# Worker shutdown, handle open/close diagnostics & directory self-healing
# ---------------------------------------------------------------------------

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
            _emit_tool(t, 'evt')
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


def test_trace_writer_close_handle_and_fail_run_handle_log_debug_on_close_error(
        tmp_path: Path,
        install_io_fault_injector,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Unexpected non-OSError in TraceWriter._close_handle() and secondary close error in TraceWriter._fail_run_handle() emit DEBUG logs without crashing the worker."""
    # (A) TraceWriter._close_handle(): non-OSError raised by fh.close() emits DEBUG without WARNING
    close_dir = tmp_path / 'close_handle_debug'
    close_dir.mkdir()

    class _UnexpectedCloseErrorHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data: str) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            self._inner.close()
            raise RuntimeError('unexpected close boom')

    _patch_jsonl_open(monkeypatch, close_dir, lambda fh, _p: _UnexpectedCloseErrorHandle(fh))

    with assert_no_resource_warnings():
        with TraceWriter(close_dir) as writer_close:
            t_close = Trace(writer_close, agent_name='close_handle_debug')
            try:
                assert writer_close.flush() is True
                with caplog.at_level(logging.DEBUG, logger='det_spine.tracing'):
                    t_close.close()
                    assert writer_close.flush() is True

                assert writer_close.is_alive() is True
                assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
                close_handle_debug = [
                    r for r in caplog.records
                    if r.levelno == logging.DEBUG and r.name == 'det_spine.tracing.writer'
                ]
                assert len(close_handle_debug) == 1
                assert close_handle_debug[0].run_id == t_close.run_id
                assert close_handle_debug[0].exc_info is not None
                assert close_handle_debug[0].exc_info[0] is RuntimeError
            finally:
                t_close.close()

    # (B) TraceWriter._fail_run_handle(): write fails with ENOSPC, then secondary close raises EIO -> DEBUG log
    caplog.clear()
    fail_dir = tmp_path / 'fail_run_handle_debug'
    fail_dir.mkdir()
    faults = install_io_fault_injector(fail_dir)

    with assert_no_resource_warnings():
        with TraceWriter(fail_dir) as writer_fail:
            t = Trace(writer_fail, agent_name='fail_close_debug')
            try:
                assert writer_fail.flush() is True
                assert t.path is not None
                faults.fail_on_write(errno.ENOSPC, on_nth=1, paths={t.path})
                faults.fail_on_close(errno.EIO, paths={t.path})

                with caplog.at_level(logging.DEBUG, logger='det_spine.tracing'):
                    _emit_tool(t, 'boom')
                    assert writer_fail.flush() is True

                assert writer_fail.is_alive() is True
                assert t.path in faults.closed_paths

                write_warnings = [
                    r for r in caplog.records
                    if r.levelno == logging.WARNING and getattr(r, 'error_code', None) == 'trace_write_failed'
                ]
                assert len(write_warnings) == 1
                assert write_warnings[0].run_id == t.run_id
                _assert_logged_errno(write_warnings[0], errno.ENOSPC)

                fail_handle_debug = [
                    r for r in caplog.records
                    if r.levelno == logging.DEBUG and r.name == 'det_spine.tracing.writer'
                ]
                assert len(fail_handle_debug) == 1
                assert fail_handle_debug[0].run_id == t.run_id
                _assert_logged_errno(fail_handle_debug[0], errno.EIO)
            finally:
                faults.clear()
                t.close()

    assert faults.open_handles == set()


def test_trace_writer_recreates_deleted_dir_on_next_open(tmp_path: Path) -> None:
    """Deleting runs_dir externally mid-flight self-heals via FileNotFoundError recovery on the next open."""
    runs_dir = tmp_path / 'runs'
    with TraceWriter(runs_dir) as writer:
        with Trace(writer) as first:
            _emit_tool(first, 'first')
        assert [(r['t'], r.get('tool')) for r in first.records()] == [('start', None), ('tool', 'first')]

        shutil.rmtree(runs_dir)
        assert not runs_dir.exists()

        with Trace(writer) as recreated:
            _emit_tool(recreated, 'recreated')
        assert [(r['t'], r.get('tool')) for r in recreated.records()] == [('start', None), ('tool', 'recreated')]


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
                _emit_tool(failed, 'lost')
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
            _emit_tool(recovered, 'ok')
        assert writer.flush()
        assert [(r['t'], r.get('tool')) for r in recovered.records()] == [('start', None), ('tool', 'ok')]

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
                _emit_tool(failed, 'ignored_after_start_flush_fail')
                _emit_tool(failed, 'also_ignored')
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
            _emit_tool(healthy, 'ok')
        assert writer.flush()
        assert [(r['t'], r.get('tool')) for r in healthy.records()] == [('start', None), ('tool', 'ok')]

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
def test_fault_injection_mid_run_kth_write_isolates_only_failed_run_and_closes_fd(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
) -> None:
    """ENOSPC/EIO on the k-th write isolates only that run, closes its FD, keeps emit_all_trace_events fail-open, and preserves in-memory _RESERVED_FIELDS validation."""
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
                _emit_tool(bad, 'evt', step=1)
                _emit_tool(sibling, 'evt', step=1)
                _emit_tool(bad, 'evt', step=2)  # triggers ENOSPC/EIO
                _emit_tool(bad, 'evt', step=3)  # ignored without extra warning
                _emit_tool(sibling, 'evt', step=2)
                assert writer.flush()

                # After disk failure, every public Trace recording method stays fail-open without extra warnings
                emit_all_trace_events(bad)

                # Reserved-field validation runs in memory before enqueueing and still raises ValueError
                with pytest.raises(ValueError, match='run_id'):
                    bad._write({'t': 'step', 'run_id': 'override'})

                assert writer.flush()

            # `bad`'s FD must already be closed before bad.close() is even called, while `sibling` stays open and intact
            assert bad.path in faults.closed_paths
            assert len(faults.open_handles) == 1
            assert writer.is_alive() is True

            write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
            assert len(write_warnings) == 1
            assert write_warnings[0].run_id == bad.run_id
            _assert_logged_errno(write_warnings[0], err_code)

            assert [(r['t'], r.get('step')) for r in sibling.records()] == [
                ('start', None),
                ('tool', 1),
                ('tool', 2),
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
    """ENOSPC/EIO on records_dropped/truncated_at_bytes isolates only the affected run, and writer.close() drains pending drops on still-open traces."""
    gate = install_write_gate(tmp_path, armed=False)
    faults = install_io_fault_injector(tmp_path)

    cap_bytes = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'before_cap'))
    bad_cap = cap_bytes if marker_kind == 'truncated_at_bytes' else cap_bytes * 20

    bad: Trace | None = None
    healthy: Trace | None = None
    try:
        with TraceWriter(tmp_path, max_queue_size=1) as writer:
            bad = Trace(writer, max_file_bytes=bad_cap)
            assert writer.flush()
            healthy = Trace(writer)
            assert writer.flush()
            assert bad.path is not None and healthy.path is not None
            faults.fail_on_write(err_code, matching=f'"{marker_kind}"', paths={bad.path})

            with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
                if marker_kind == 'records_dropped':
                    gate.arm()
                    _emit_tool(healthy, 'h1')
                    assert gate.entered.wait(timeout=5.0)
                    _emit_tool(healthy, 'h2')  # saturates queue
                    _emit_tool(bad, 'dropped_bad')  # increments dropped_counts[bad]
                    _emit_tool(healthy, 'dropped_h')  # increments dropped_counts[healthy]
                    gate.disarm()
                    assert writer.flush()
                else:
                    _emit_tool(bad, 'before_cap')
                    assert writer.flush()
                    _emit_tool(bad, 'oversized_' + ('x' * 50))  # triggers truncated_at_bytes
                    assert writer.flush()
                    _emit_tool(healthy, 'h1')
                    assert writer.flush()
                    _emit_tool(healthy, 'h2')
                    assert writer.flush()

                _emit_tool(bad, 'ignored_after_marker_error')
                assert writer.flush()
                _emit_tool(healthy, 'h3')
                assert writer.flush()

                assert writer.is_alive() is True
                assert bad.path in faults.closed_paths
                write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
                assert len(write_warnings) == 1
                assert write_warnings[0].run_id == bad.run_id
                _assert_logged_errno(write_warnings[0], err_code)

                if marker_kind == 'records_dropped':
                    # Leave `healthy` open with a pending drop so writer.close() drains it on shutdown
                    gate.arm()
                    _emit_tool(healthy, 'h4')
                    assert gate.entered.wait(timeout=5.0)
                    _emit_tool(healthy, 'h5')
                    _emit_tool(healthy, 'dropped_before_shutdown')
                    gate.disarm()

        healthy_records = healthy.records()
        assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in healthy_records)
        if marker_kind == 'records_dropped':
            assert [(r['t'], r.get('tool'), r.get('dropped_count')) for r in healthy_records] == [
                ('tool', 'h1', None),
                ('tool', 'h2', None),
                ('records_dropped', None, 1),
                ('tool', 'h3', None),
                ('tool', 'h4', None),
                ('tool', 'h5', None),
                ('records_dropped', None, 1),
            ]
        else:
            assert [(r['t'], r.get('tool')) for r in healthy_records] == [
                ('tool', 'h1'),
                ('tool', 'h2'),
                ('tool', 'h3'),
            ]
    finally:
        gate.disarm()
        if bad is not None:
            bad.close()
        if healthy is not None:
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
    """ENOSPC/EIO in writer.flush() or fh.close() logs trace_write_failed, detaches finalizer, and keeps the worker alive."""
    faults = install_io_fault_injector(tmp_path)

    with TraceWriter(tmp_path) as writer:
        t = Trace(writer)
        assert t.path is not None
        if phase == 'writer_flush':
            faults.fail_on_flush(err_code, paths={t.path})
        else:
            faults.fail_on_close(err_code, paths={t.path})

        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            _emit_tool(t, 'evt', step=1)
            if phase == 'writer_flush':
                assert writer.flush() is True
                _emit_tool(t, 'ignored_after_flush_error', step=2)
                t.close()
                assert writer.flush() is True
            else:
                t.close()
                assert t.closed is True
                assert t._finalizer is not None and t._finalizer.alive is False
                assert writer.flush() is True

        assert writer.is_alive() is True
        assert faults.open_handles == set()
        write_warnings = [r for r in caplog.records if getattr(r, 'error_code', None) == 'trace_write_failed']
        assert len(write_warnings) == 1
        assert write_warnings[0].run_id == t.run_id
        _assert_logged_errno(write_warnings[0], err_code)

        faults.clear()
        with Trace(writer) as recovered:
            _emit_tool(recovered, 'ok')
        assert writer.flush() is True
        assert [(r['t'], r.get('tool')) for r in recovered.records()] == [('start', None), ('tool', 'ok')]

    assert faults.open_handles == set()


@pytest.mark.parametrize('err_code', _DISK_ERRNOS, ids=_DISK_ERRNO_IDS)
@pytest.mark.parametrize('retention_fault', ['scandir', 'stat', 'unlink'])
def test_fault_injection_retention_index_and_prune_old_runs_are_fail_open(
        tmp_path: Path,
        install_io_fault_injector,
        caplog: pytest.LogCaptureFixture,
        err_code: int,
        retention_fault: Literal['scandir', 'stat', 'unlink'],
) -> None:
    """ENOSPC/EIO on scandir, stat, or unlink stays fail-open across RetentionIndex (logging one-shot warning) and prune_old_runs."""
    # (A) RetentionIndex inside TraceWriter (record_open -> _seed / evict_stale, record_close -> evict_stale)
    writer_dir = tmp_path / 'writer_ret'
    writer_dir.mkdir()
    stale_a = create_stale_jsonl(writer_dir / '20240101_000000_aaaa0000.jsonl', mtime=0.0)
    stale_b = create_stale_jsonl(writer_dir / '20240101_000001_bbbb0000.jsonl', mtime=100.0)

    faults_writer = install_io_fault_injector(writer_dir)
    if retention_fault == 'scandir':
        faults_writer.fail_on_scandir(err_code)
    elif retention_fault == 'stat':
        faults_writer.fail_on_stat(err_code, paths={stale_a})
    else:
        faults_writer.fail_on_unlink(err_code, paths={stale_a})

    with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
        with TraceWriter(writer_dir, max_files=1, ttl_days=7) as writer:
            with Trace(writer) as first:
                _emit_tool(first, 'live_1')
            assert writer.flush() is True
            assert writer.is_alive() is True
            assert [(r['t'], r.get('tool')) for r in first.records()] == [('start', None), ('tool', 'live_1')]

            entries_after_first = set(os.listdir(writer_dir))
            if retention_fault == 'scandir':
                assert stale_a.name in entries_after_first
                assert stale_b.name in entries_after_first
            else:
                assert stale_a.name in entries_after_first
                assert stale_b.name not in entries_after_first

            # Second run triggers record_open + record_close eviction under the same fault
            with Trace(writer) as second:
                _emit_tool(second, 'live_2')
            assert writer.flush() is True
            assert writer.is_alive() is True
            assert [(r['t'], r.get('tool')) for r in second.records()] == [('start', None), ('tool', 'live_2')]

    retention_warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and getattr(r, 'error_code', None) == 'trace_retention_failed'
    ]
    assert len(retention_warnings) == 1
    _assert_logged_errno(retention_warnings[0], err_code)
    assert faults_writer.open_handles == set()
    faults_writer.clear()

    # (B) Standalone prune_old_runs()
    prune_dir = tmp_path / 'prune_ret'
    prune_dir.mkdir()
    p_a = create_stale_jsonl(prune_dir / '20240101_000000_cccc0000.jsonl', mtime=0.0)
    p_b = create_stale_jsonl(prune_dir / '20240101_000001_dddd0000.jsonl', mtime=100.0)

    faults_prune = install_io_fault_injector(prune_dir)
    if retention_fault == 'scandir':
        faults_prune.fail_on_scandir(err_code)
    elif retention_fault == 'stat':
        faults_prune.fail_on_stat(err_code, paths={p_a})
    else:
        faults_prune.fail_on_unlink(err_code, paths={p_a})

    prune_old_runs(prune_dir, max_files=1, ttl_days=7)
    faults_prune.clear()
    if retention_fault == 'scandir':
        assert p_a.exists()
        assert p_b.exists()
    else:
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
