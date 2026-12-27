"""High-contention ordering and cleanup stress tests for TraceWriter and _RunMarkerTracker."""
import itertools
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from _testing import assert_no_resource_warnings
from tracing._io_faults import _patch_jsonl_open, measure_trace_record_bytes

from det_spine import TRACE_SCHEMA_VERSION, Trace, TraceWriter
from det_spine.tools import ToolResult, ToolStatus


def _emit_tool(trace: Trace, name: str = 'evt', *, step: int = 0) -> None:
    """Emit a deterministic public tool record."""
    trace.tool(step, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


@dataclass(frozen=True, slots=True)
class _RunSpec:
    """Expected accounting metadata for one opened run in the stress workload."""

    run_id: str
    path: Path
    agent_name: str | None
    max_file_bytes: int
    sent_events: int
    expect_truncated: bool


@pytest.mark.stress
def test_trace_writer_concurrent_ordering_and_cleanup_stress(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1,200 overlapping runs under max_queue_size=2 with I/O delays and concurrent flush()/close() preserve all ordering and cleanup invariants."""
    total_runs = 1_200
    num_producers = 8
    runs_per_producer = total_runs // num_producers
    max_queue_size = 2
    runs_dir = tmp_path / 'writer_stress'

    # Deterministic unique run_id generator eliminates birthday collisions across 1,200 sub-second runs
    id_counter = itertools.count(1)
    id_lock = threading.Lock()

    def _unique_run_id() -> str:
        with id_lock:
            seq = next(id_counter)
        return f'20261222_120000_{seq:08x}'

    monkeypatch.setattr(Trace, 'generate_run_id', staticmethod(_unique_run_id))

    small_tool_bytes = measure_trace_record_bytes(
        lambda tr: _emit_tool(tr, 'evt', step=9),
        agent_name='agent_0',
    )
    trunc_cap_bytes = small_tool_bytes * 3
    burst_tool_name = 'burst_' + ('a' * 32)
    oversized_x_name = 'oversized_' + ('x' * trunc_cap_bytes)
    oversized_y_name = 'oversized_' + ('y' * trunc_cap_bytes)

    # Inject thread yields on every write/close plus sparse real pauses so queues saturate without slow Windows CI
    io_counts = {'writes': 0, 'closes': 0}

    def _wrap_delayed_handle(inner: Any, _path: Path) -> Any:
        class _DelayedHandle:
            def write(self, data: str) -> int:
                io_counts['writes'] += 1
                if io_counts['writes'] % 160 == 0:
                    time.sleep(0.002)
                else:
                    time.sleep(0)
                return inner.write(data)

            def flush(self) -> None:
                inner.flush()

            def close(self) -> None:
                io_counts['closes'] += 1
                if io_counts['closes'] % 100 == 0:
                    time.sleep(0.002)
                else:
                    time.sleep(0)
                inner.close()

        return _DelayedHandle()

    _patch_jsonl_open(monkeypatch, runs_dir, _wrap_delayed_handle)

    specs_lock = threading.Lock()
    opened_specs: list[_RunSpec] = []
    errors: list[BaseException] = []
    stop_flushing = threading.Event()
    start_barrier = threading.Barrier(num_producers + 1)

    with assert_no_resource_warnings():
        writer = TraceWriter(
            runs_dir,
            max_queue_size=max_queue_size,
            max_files=None,
            ttl_days=None,
            max_file_bytes=1024 * 1024,
        )
        try:
            def _flusher() -> None:
                try:
                    start_barrier.wait(timeout=10.0)
                    while not stop_flushing.is_set():
                        writer.flush(timeout=5.0)
                        time.sleep(0.005)
                except BaseException as exc:  # noqa: BLE001
                    with specs_lock:
                        errors.append(exc)

            def _producer(worker_idx: int) -> None:
                try:
                    start_barrier.wait(timeout=10.0)
                    base = worker_idx * runs_per_producer
                    for offset in range(runs_per_producer):
                        run_idx = base + offset
                        bucket = run_idx % 4
                        agent_name = f'agent_{worker_idx}' if (run_idx % 3 != 0) else None

                        if bucket == 0:
                            # Normal run
                            t = Trace(writer, agent_name=agent_name)
                            sent = 0
                            try:
                                if t.path is not None:
                                    for seq in range(4):
                                        _emit_tool(t, 'evt', step=seq)
                                        sent += 1
                            finally:
                                t.close()
                            if t.path is not None:
                                with specs_lock:
                                    opened_specs.append(_RunSpec(
                                        run_id=t.run_id,
                                        path=t.path,
                                        agent_name=agent_name,
                                        max_file_bytes=writer.max_file_bytes,
                                        sent_events=sent,
                                        expect_truncated=False,
                                    ))

                        elif bucket == 1:
                            # Burst run driving data-queue overflow
                            t = Trace(writer, agent_name=agent_name)
                            sent = 0
                            try:
                                if t.path is not None:
                                    for seq in range(6):
                                        _emit_tool(t, burst_tool_name, step=seq)
                                        sent += 1
                            finally:
                                t.close()
                            if t.path is not None:
                                with specs_lock:
                                    opened_specs.append(_RunSpec(
                                        run_id=t.run_id,
                                        path=t.path,
                                        agent_name=agent_name,
                                        max_file_bytes=writer.max_file_bytes,
                                        sent_events=sent,
                                        expect_truncated=False,
                                    ))

                        elif bucket == 2:
                            # Truncation while commands are in flight (inflight > 0 -> pending_truncations)
                            t = Trace(writer, agent_name=agent_name, max_file_bytes=trunc_cap_bytes)
                            try:
                                if t.path is not None:
                                    _emit_tool(t, 'evt', step=0)
                                    _emit_tool(t, 'evt', step=1)
                                    _emit_tool(t, 'evt', step=2)
                                    _emit_tool(t, oversized_x_name, step=3)
                                    _emit_tool(t, 'evt', step=4)
                                    _emit_tool(t, 'evt', step=5)
                            finally:
                                t.close()
                            if t.path is not None:
                                with specs_lock:
                                    opened_specs.append(_RunSpec(
                                        run_id=t.run_id,
                                        path=t.path,
                                        agent_name=agent_name,
                                        max_file_bytes=trunc_cap_bytes,
                                        sent_events=0,
                                        expect_truncated=True,
                                    ))

                        elif (run_idx // 4) % 2 == 0:
                            # Idle truncation (inflight == 0 after flush -> ready_truncations)
                            t = Trace(writer, agent_name=agent_name, max_file_bytes=trunc_cap_bytes)
                            try:
                                if t.path is not None:
                                    assert writer.flush(timeout=5.0)
                                    _emit_tool(t, oversized_y_name, step=0)
                                    _emit_tool(t, 'evt', step=1)
                            finally:
                                t.close()
                            if t.path is not None:
                                with specs_lock:
                                    opened_specs.append(_RunSpec(
                                        run_id=t.run_id,
                                        path=t.path,
                                        agent_name=agent_name,
                                        max_file_bytes=trunc_cap_bytes,
                                        sent_events=0,
                                        expect_truncated=True,
                                    ))

                        else:
                            # Early close under close-queue pressure (including idempotent second close)
                            t = Trace(writer, agent_name=agent_name)
                            sent = 0
                            try:
                                if t.path is not None:
                                    _emit_tool(t, 'evt', step=0)
                                    sent += 1
                                    _emit_tool(t, 'evt', step=1)
                                    sent += 1
                            finally:
                                t.close()
                                t.close()
                            if t.path is not None:
                                with specs_lock:
                                    opened_specs.append(_RunSpec(
                                        run_id=t.run_id,
                                        path=t.path,
                                        agent_name=agent_name,
                                        max_file_bytes=writer.max_file_bytes,
                                        sent_events=sent,
                                        expect_truncated=False,
                                    ))
                except BaseException as exc:  # noqa: BLE001
                    with specs_lock:
                        errors.append(exc)

            flusher_thread = threading.Thread(target=_flusher, name='stress-flusher')
            producer_threads = [
                threading.Thread(target=_producer, args=(i,), name=f'stress-producer-{i}')
                for i in range(num_producers)
            ]

            flusher_thread.start()
            for th in producer_threads:
                th.start()

            for th in producer_threads:
                th.join(timeout=30.0)
                assert not th.is_alive(), f'{th.name} did not finish within timeout'

            stop_flushing.set()
            flusher_thread.join(timeout=10.0)
            assert not flusher_thread.is_alive(), 'stress-flusher did not finish within timeout'
        finally:
            stop_flushing.set()
            assert writer.close(timeout=10.0)

    assert errors == [], f'Stress threads raised errors: {errors!r}'

    # All 8 _RunMarkerTracker collections and queue counters must be completely drained after close()
    tracker = writer._tracker
    assert tracker.active_runs == set()
    assert tracker.inflight_counts == {}
    assert tracker.dropped_counts == {}
    assert tracker.truncated_runs == set()
    assert tracker.pending_truncations == {}
    assert tracker.ready_truncations == {}
    assert tracker.close_requested == {}
    assert tracker.ready_closes == {}
    assert writer._data_count == 0
    assert writer._close_count == 0
    assert not writer._queue

    assert opened_specs, 'Expected opened runs in stress workload'
    on_disk_paths = set(runs_dir.glob('*.jsonl'))
    assert {spec.path for spec in opened_specs} == on_disk_paths

    total_dropped_records = 0
    truncated_runs_seen = 0

    for spec in opened_specs:
        raw_lines = [line for line in spec.path.read_text(encoding='utf-8').splitlines() if line.strip()]
        records = [json.loads(line) for line in raw_lines]

        assert all(rec['run_id'] == spec.run_id for rec in records)
        assert all(rec['schema_version'] == TRACE_SCHEMA_VERSION for rec in records)

        evt_records = [rec for rec in records if rec['t'] == 'tool']
        drop_indices = [idx for idx, rec in enumerate(records) if rec['t'] == 'records_dropped']
        trunc_indices = [idx for idx, rec in enumerate(records) if rec['t'] == 'truncated_at_bytes']

        # Regular records preserve FIFO order and carry agent
        seqs = [rec['step'] for rec in evt_records]
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))
        assert all(rec['agent'] == spec.agent_name for rec in evt_records)

        # Markers never carry 'agent' and records_dropped counts are positive ints
        for idx in drop_indices:
            marker = records[idx]
            assert 'agent' not in marker
            assert isinstance(marker['dropped_count'], int) and marker['dropped_count'] > 0
            total_dropped_records += marker['dropped_count']

        assert len(trunc_indices) <= 1
        if spec.expect_truncated:
            assert len(trunc_indices) == 1
            trunc_idx = trunc_indices[0]
            trunc_marker = records[trunc_idx]
            assert 'agent' not in trunc_marker
            assert trunc_marker['limit_bytes'] == spec.max_file_bytes
            # Zero records after truncated_at_bytes and strict records_dropped -> truncated_at_bytes order
            assert trunc_idx == len(records) - 1
            assert all(drop_idx < trunc_idx for drop_idx in drop_indices)
            truncated_runs_seen += 1
        else:
            assert trunc_indices == []
            run_dropped = sum(records[idx]['dropped_count'] for idx in drop_indices)
            assert len(evt_records) + run_dropped == spec.sent_events

    assert truncated_runs_seen > 0
    assert total_dropped_records > 0
