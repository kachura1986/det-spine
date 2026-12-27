"""Lifecycle tests for TraceWriter: FIFO ordering, flush barriers, shutdown, atexit, no-op degradation, and validation."""
import logging
import threading
import weakref

import pytest
from _testing import assert_no_resource_warnings
from tracing._io_faults import _wait_until

import det_spine.tracing.writer as writer_mod
from det_spine import Trace, TraceWriter
from det_spine.tools import ToolResult, ToolStatus
from det_spine.tracing import MAX_FILE_BYTES


def _emit_tool(trace: Trace, name: str, *, step: int = 1) -> None:
    """Emit a deterministic public tool record."""
    trace.tool(step, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


# ---------------------------------------------------------------------------
# Ordering and flush
# ---------------------------------------------------------------------------

def test_trace_writer_preserves_order_and_flushes_buffered_records(trace_writer):
    """Records land on disk in exact FIFO order once flush() completes, even before Trace.close()."""
    t = Trace(trace_writer)
    try:
        for i in range(10):
            _emit_tool(t, f'seq_{i}', step=i)

        assert trace_writer.flush()
        raw_lines = [line for line in t.path.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(raw_lines) == 10
        records = t.records()
        assert [r['step'] for r in records] == list(range(10))
        assert [r['tool'] for r in records] == [f'seq_{i}' for i in range(10)]
    finally:
        t.close()


def test_trace_writer_active_runs_returns_thread_safe_frozenset_snapshot(trace_writer):
    """TraceWriter._active_runs returns an immutable frozenset snapshot detached from subsequent open/close mutations."""
    assert trace_writer._active_runs == frozenset()
    assert isinstance(trace_writer._active_runs, frozenset)

    t1 = Trace(trace_writer)
    t2 = Trace(trace_writer)
    try:
        snapshot = trace_writer._active_runs
        assert isinstance(snapshot, frozenset)
        assert snapshot == frozenset({t1.run_id, t2.run_id})

        t1.close()
        assert snapshot == frozenset({t1.run_id, t2.run_id})
        assert trace_writer._active_runs == frozenset({t2.run_id})
    finally:
        t1.close()
        t2.close()

    assert trace_writer._active_runs == frozenset()


def test_trace_writer_concurrent_flush_and_records_wait_for_inflight_flush(
        tmp_path, install_write_gate, monkeypatch,
):
    """Concurrent records()/flush() waits for the in-flight flush within timeout while keeping _FlushCmd <= 1."""
    gate = install_write_gate(tmp_path, once=True)

    writer = TraceWriter(tmp_path)
    t1 = Trace(writer)
    t2 = Trace(writer)
    try:
        assert writer.flush()

        waiting_started = threading.Event()
        real_flush_wait = writer._flush_cond.wait

        def _spy_flush_wait(timeout: float | None = None) -> bool:
            waiting_started.set()
            return real_flush_wait(timeout=timeout)

        monkeypatch.setattr(writer._flush_cond, 'wait', _spy_flush_wait)

        _emit_tool(t1, 'first')
        assert gate.entered.wait(timeout=5.0)
        _emit_tool(t2, 'second')

        results: dict[str, list[dict]] = {}
        errors: list[BaseException] = []

        def _read_records(key: str, trace_obj: Trace) -> None:
            try:
                results[key] = trace_obj.records(flush_timeout=5.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        th1 = threading.Thread(target=_read_records, args=('t1', t1))
        th1.start()

        # Wait deterministically until th1 has enqueued the single in-flight flush barrier
        def _flush_pending() -> bool:
            with writer._lock:
                return writer._flush_pending

        _wait_until(
            _flush_pending,
            message='Timed out waiting for first flush barrier to enter pending state',
        )

        th2 = threading.Thread(target=_read_records, args=('t2', t2))
        th2.start()

        # Wait deterministically until th2 has released writer._lock inside _flush_cond.wait();
        # at most one _FlushCmd may exist in the queue at any time
        def _second_flush_waiting() -> bool:
            with writer._lock:
                return waiting_started.is_set()

        _wait_until(
            _second_flush_waiting,
            message='Timed out waiting for second flush thread to block on _flush_cond',
        )
        assert th2.is_alive()
        with writer._lock:
            queued_flushes = sum(isinstance(cmd, writer_mod._FlushCmd) for cmd in writer._queue)
        assert queued_flushes == 1

        gate.disarm()
        th1.join(timeout=5.0)
        th2.join(timeout=5.0)

        assert not th1.is_alive()
        assert not th2.is_alive()
        assert errors == []
        assert [r['tool'] for r in results['t1']] == ['first']
        assert [r['tool'] for r in results['t2']] == ['second']
    finally:
        gate.disarm()
        t1.close()
        t2.close()
        assert writer.close(timeout=5.0)


def test_trace_writer_waiting_flush_wakes_on_close(tmp_path, install_write_gate, monkeypatch):
    """A flush() waiting on an in-flight barrier wakes immediately with False when close() is initiated."""
    gate = install_write_gate(tmp_path)

    writer = TraceWriter(tmp_path)
    t = Trace(writer)
    try:
        assert writer.flush()

        waiting_started = threading.Event()
        real_flush_wait = writer._flush_cond.wait

        def _spy_flush_wait(timeout: float | None = None) -> bool:
            waiting_started.set()
            return real_flush_wait(timeout=timeout)

        monkeypatch.setattr(writer._flush_cond, 'wait', _spy_flush_wait)

        _emit_tool(t, 'slow')
        assert gate.entered.wait(timeout=5.0)

        first_outcomes: list[bool] = []
        second_outcomes: list[bool] = []

        th1 = threading.Thread(target=lambda: first_outcomes.append(writer.flush(timeout=5.0)))
        th1.start()

        def _flush_pending() -> bool:
            with writer._lock:
                return writer._flush_pending

        _wait_until(
            _flush_pending,
            message='Timed out waiting for first flush barrier to enter pending state',
        )

        th2 = threading.Thread(target=lambda: second_outcomes.append(writer.flush(timeout=5.0)))
        th2.start()

        def _second_flush_waiting() -> bool:
            with writer._lock:
                return waiting_started.is_set()

        _wait_until(
            _second_flush_waiting,
            message='Timed out waiting for second flush thread to block on _flush_cond',
        )
        assert th2.is_alive()

        # Initiating close() wakes th2 immediately instead of blocking it for the full 5.0s flush timeout
        assert writer.close(timeout=0.05) is False
        th2.join(timeout=1.0)
        assert not th2.is_alive()
        assert second_outcomes == [False]

        gate.disarm()
        th1.join(timeout=5.0)
        assert not th1.is_alive()
        assert first_outcomes == [True]
        assert writer.close(timeout=5.0) is True
    finally:
        gate.disarm()
        t.close()
        writer.close(timeout=5.0)


def test_records_raises_timeout_error_on_unflushed_writer_and_reads_after_close(tmp_path, install_write_gate):
    """records() raises TimeoutError if an active writer cannot flush in time, and reads without flush after close()."""
    gate = install_write_gate(tmp_path)

    writer = TraceWriter(tmp_path)
    try:
        t = Trace(writer)
        assert writer.flush()

        _emit_tool(t, 'pending')
        assert gate.entered.wait(timeout=5.0)

        with pytest.raises(TimeoutError, match='did not flush'):
            t.records(flush_timeout=0.05)

        # A concurrent flush while the first flush barrier is still pending times out cleanly without queueing another
        assert writer.flush(timeout=0.05) is False

        gate.disarm()
        t.close()
        assert writer.close(timeout=5.0) is True
        assert writer.is_alive() is False

        # Once the worker has cleanly stopped, records() reads directly from disk without flushing
        assert [(r['t'], r.get('tool')) for r in t.records()] == [('tool', 'pending')]
    finally:
        gate.disarm()
        writer.close(timeout=5.0)


# ---------------------------------------------------------------------------
# Shutdown, atexit, and degradation to no-op
# ---------------------------------------------------------------------------

def test_trace_writer_close_timeout_retry_and_atexit_fallback(tmp_path, install_write_gate, caplog):
    """close() returns False on timeout while worker is stuck; _atexit_close_writer still joins and stops it."""
    gate = install_write_gate(tmp_path)

    writer = TraceWriter(tmp_path)
    try:
        t = Trace(writer)
        assert writer.flush()

        _emit_tool(t, 'slow')
        assert gate.entered.wait(timeout=5.0)

        with caplog.at_level(logging.WARNING, logger='det_spine.tracing'):
            assert writer.close(timeout=0.05) is False

        assert writer.closed is True
        assert writer.is_alive() is True
        assert any(getattr(r, 'error_code', None) == 'trace_close_timeout' for r in caplog.records)

        # Unblock worker: _atexit_close_writer must not short-circuit on writer.closed=True and must join the thread
        gate.disarm()
        writer_mod._atexit_close_writer(weakref.ref(writer))
        assert writer.is_alive() is False

        # Subsequent close() is idempotent and returns True
        assert writer.close(timeout=5.0) is True
        t.close()
    finally:
        gate.disarm()
        writer.close(timeout=5.0)


def test_trace_writer_write_after_close_is_noop(tmp_path):
    """Using a closed TraceWriter degrades Trace to no-op (path=None, no finalizer) and flush() returns False."""
    writer = TraceWriter(tmp_path)
    assert writer.close() is True
    assert writer.closed is True
    assert writer.flush() is False

    with assert_no_resource_warnings():
        def _make_unclosed_on_closed_writer() -> None:
            t = Trace(writer)
            assert t.path is None
            assert t._writer is None
            assert t._finalizer is None
            _emit_tool(t, 'ignored')
            assert t.records() == []

        _make_unclosed_on_closed_writer()

    assert list(tmp_path.glob('*.jsonl')) == []


# ---------------------------------------------------------------------------
# Fail-fast validation & max_file_bytes
# ---------------------------------------------------------------------------

def test_trace_writer_max_file_bytes_default_custom_and_read_only(tmp_path):
    with TraceWriter(tmp_path / 'default') as default_writer:
        assert default_writer.max_file_bytes == MAX_FILE_BYTES

    with TraceWriter(tmp_path / 'custom', max_file_bytes=512) as custom_writer:
        assert custom_writer.max_file_bytes == 512
        with pytest.raises(AttributeError):
            custom_writer.max_file_bytes = 1024  # type: ignore[misc]


@pytest.mark.parametrize(
    'bad_limit',
    [0, -1, 1.5, True, False, None, float('nan'), float('inf'), float('-inf'), '1024'],
    ids=['zero', 'neg', 'float', 'bool_true', 'bool_false', 'none', 'nan', 'inf', 'neg_inf', 'str'],
)
def test_trace_writer_rejects_invalid_max_file_bytes_without_starting_thread(
        tmp_path, monkeypatch, bad_limit,
):
    started = False

    def _forbid_start(_self):
        nonlocal started
        started = True

    monkeypatch.setattr(writer_mod.threading.Thread, 'start', _forbid_start)

    with pytest.raises(ValueError, match='max_file_bytes'):
        TraceWriter(tmp_path, max_file_bytes=bad_limit)

    assert started is False


@pytest.mark.parametrize(
    'bad_size',
    [0, -1, 1.5, True, False, float('nan'), float('inf'), float('-inf')],
    ids=['zero', 'neg', 'float', 'bool_true', 'bool_false', 'nan', 'inf', 'neg_inf'],
)
def test_trace_writer_rejects_non_positive_max_queue_size(tmp_path, bad_size):
    with pytest.raises(ValueError, match='max_queue_size'):
        TraceWriter(tmp_path, max_queue_size=bad_size)


@pytest.mark.parametrize(
    'bad_timeout',
    [0, -0.5, True, False, float('nan'), float('inf'), float('-inf'), 10 ** 400],
    ids=['zero', 'neg', 'bool_true', 'bool_false', 'nan', 'inf', 'neg_inf', 'overflow_int'],
)
def test_trace_writer_rejects_non_positive_timeouts(trace_writer, bad_timeout):
    with Trace(trace_writer) as t:
        with pytest.raises(ValueError, match='flush_timeout'):
            t.records(flush_timeout=bad_timeout)

    with pytest.raises(ValueError, match='timeout'):
        trace_writer.flush(timeout=bad_timeout)

    with pytest.raises(ValueError, match='timeout'):
        trace_writer.close(timeout=bad_timeout)
