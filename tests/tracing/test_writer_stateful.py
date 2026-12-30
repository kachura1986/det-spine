"""Hypothesis RuleBasedStateMachine tests for _RunMarkerTracker and TraceWriter."""
import gc
import json
import tempfile
import warnings
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from tracing._io_faults import _resolve_path, _WriteGate, measure_trace_record_bytes

from det_spine import TRACE_SCHEMA_VERSION, Trace, TraceWriter
from det_spine.tools import ToolResult, ToolStatus
from det_spine.tracing._tracker import _CloseCmd, _RunMarkerTracker, _TruncateCmd


def _emit_tool(trace: Trace, name: str = 'evt', *, step: int = 0) -> None:
    """Emit a deterministic public tool record."""
    trace.tool(step, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


# ---------------------------------------------------------------------------
# Level 1: Pure in-memory _RunMarkerTracker state machine against reference oracle
# ---------------------------------------------------------------------------

@dataclass
class _OracleRun:
    """Reference accounting model for one run inside RunMarkerTrackerStateMachine."""

    active: bool = True
    truncated_requested: bool = False
    handle_open: bool = False
    handle_closed: bool = False
    attempted_writes: int = 0
    emitted: list[tuple[str, int]] = field(default_factory=list)


class RunMarkerTrackerStateMachine(RuleBasedStateMachine):
    """Pure O(1) stateful model checking _RunMarkerTracker invariants against a reference oracle."""

    runs = Bundle('runs')

    def __init__(self) -> None:
        super().__init__()
        self._tracker = _RunMarkerTracker()
        self._max_queue_size = 1
        self._cmd_queue: deque[tuple[str, Any]] = deque()
        self._data_count = 0
        self._close_count = 0
        self._open_handles: set[str] = set()
        self._oracle: dict[str, _OracleRun] = {}
        self._run_seq = 0

    @initialize(max_queue_size=st.integers(min_value=1, max_value=3))
    def init_caps(self, max_queue_size: int) -> None:
        self._max_queue_size = max_queue_size

    @rule(target=runs)
    @precondition(lambda self: self._data_count < self._max_queue_size)
    def open_run(self) -> str:
        """Enqueue a new run open command."""
        self._run_seq += 1
        run_id = f'run_{self._run_seq:04d}'
        self._tracker.on_open_enqueued(run_id)
        self._cmd_queue.append(('open', run_id))
        self._data_count += 1
        self._oracle[run_id] = _OracleRun()
        return run_id

    @rule(run_id=runs)
    def write_run(self, run_id: str) -> None:
        """Attempt a write for `run_id`, dropping when the data queue is saturated."""
        oracle = self._oracle[run_id]
        can_accept = self._tracker.can_accept_write(run_id)
        assert can_accept is (oracle.active and not oracle.truncated_requested)
        if not can_accept:
            return

        oracle.attempted_writes += 1
        if self._data_count >= self._max_queue_size:
            self._tracker.record_dropped(run_id)
        else:
            dropped = self._tracker.on_write_enqueued(run_id)
            self._cmd_queue.append(('write', (run_id, dropped)))
            self._data_count += 1

    @rule(run_id=runs)
    def truncate_run(self, run_id: str) -> None:
        """Attempt truncation for `run_id`, enqueueing directly or latching under saturation."""
        oracle = self._oracle[run_id]
        can_accept = self._tracker.can_accept_write(run_id)
        assert can_accept is (oracle.active and not oracle.truncated_requested)
        if not can_accept:
            return

        oracle.truncated_requested = True
        if self._data_count < self._max_queue_size:
            dropped = self._tracker.on_truncate_enqueued(run_id)
            self._cmd_queue.append(('trunc_write', (run_id, dropped)))
            self._data_count += 1
        else:
            expected_ready = self._tracker.inflight_counts.get(run_id, 0) == 0
            is_ready = self._tracker.latch_truncation(run_id, f'TRUNC:{run_id}')
            assert is_ready is expected_ready

    @rule(run_id=runs)
    def close_run(self, run_id: str) -> None:
        """Close `run_id` directly or defer when the close queue is saturated."""
        oracle = self._oracle[run_id]
        close_cmd = self._tracker.take_on_close(run_id)
        if not oracle.active:
            assert close_cmd is None
            return

        assert close_cmd is not None
        oracle.active = False
        if self._close_count < self._max_queue_size:
            self._cmd_queue.append(('close', close_cmd))
            self._close_count += 1
        else:
            expected_ready = self._tracker.inflight_counts.get(run_id, 0) == 0
            is_ready = self._tracker.defer_close(close_cmd)
            assert is_ready is expected_ready

    @rule()
    @precondition(
        lambda self: bool(
            self._tracker.ready_closes
            or self._tracker.ready_truncations
            or self._cmd_queue
        )
    )
    def worker_step(self) -> None:
        """Execute one worker iteration matching TraceWriter._next_cmd() priority."""
        had_ready_closes = bool(self._tracker.ready_closes)
        ready_cmd = self._tracker.pop_ready_cmd()
        if ready_cmd is not None:
            if had_ready_closes:
                assert isinstance(ready_cmd, _CloseCmd)
            if isinstance(ready_cmd, _CloseCmd):
                self._apply_close(ready_cmd)
            else:
                assert isinstance(ready_cmd, _TruncateCmd)
                self._apply_markers(ready_cmd.run_id, ready_cmd.dropped_before, ready_cmd.line)
            return

        kind, payload = self._cmd_queue.popleft()
        if kind == 'open':
            self._data_count -= 1
            run_id: str = payload
            self._open_handles.add(run_id)
            self._oracle[run_id].handle_open = True
            self._finish_data(run_id)
        elif kind == 'write':
            self._data_count -= 1
            run_id, dropped = payload
            self._apply_markers(run_id, dropped, None)
            self._emit_event(run_id, ('write', 1))
            self._finish_data(run_id)
        elif kind == 'trunc_write':
            self._data_count -= 1
            run_id, dropped = payload
            self._apply_markers(run_id, dropped, f'TRUNC:{run_id}')
            self._finish_data(run_id)
        elif kind == 'close':
            self._close_count -= 1
            self._apply_close(payload)

    @rule()
    @precondition(lambda self: bool(self._open_handles))
    def idle_flush(self) -> None:
        """Exercise take_idle_flush_markers() for currently open idle runs."""
        flushed = self._tracker.take_idle_flush_markers(list(self._open_handles))
        for run_id, dropped, trunc_line in flushed:
            assert self._tracker.inflight_counts.get(run_id, 0) == 0
            self._apply_markers(run_id, dropped, trunc_line)

    def _emit_event(self, run_id: str, event: tuple[str, int]) -> None:
        oracle = self._oracle[run_id]
        assert run_id in self._open_handles, f'Emit on unopened/closed handle: {run_id}'
        if oracle.emitted:
            assert oracle.emitted[-1][0] != 'truncated', (
                f'Event {event} emitted after truncated_at_bytes for {run_id}: {oracle.emitted}'
            )
        oracle.emitted.append(event)

    def _apply_markers(self, run_id: str, dropped_before: int, trunc_line: str | None) -> None:
        if dropped_before > 0:
            self._emit_event(run_id, ('dropped', dropped_before))
        if trunc_line is not None:
            self._emit_event(run_id, ('truncated', 1))

    def _apply_close(self, close_cmd: _CloseCmd) -> None:
        self._apply_markers(close_cmd.run_id, close_cmd.dropped_before, close_cmd.truncation_line)
        self._open_handles.discard(close_cmd.run_id)
        self._oracle[close_cmd.run_id].handle_closed = True

    def _finish_data(self, run_id: str) -> None:
        deferred_close, trunc_drops, trunc_line = self._tracker.on_data_finished(run_id)
        if deferred_close is not None:
            self._apply_close(deferred_close)
        elif trunc_line is not None:
            self._apply_markers(run_id, trunc_drops, trunc_line)

    @invariant()
    def check_tracker_invariants(self) -> None:
        """Verify disjoint maps, inflight invariants, truncation latching, and strict marker ordering."""
        t = self._tracker
        assert all(cnt > 0 for cnt in t.inflight_counts.values())
        assert t.pending_truncations.keys().isdisjoint(t.ready_truncations.keys())
        assert all(t.inflight_counts.get(rid, 0) > 0 for rid in t.pending_truncations)
        assert all(t.inflight_counts.get(rid, 0) == 0 for rid in t.ready_truncations)

        assert t.close_requested.keys().isdisjoint(t.ready_closes.keys())
        assert all(t.inflight_counts.get(rid, 0) > 0 for rid in t.close_requested)
        assert all(t.inflight_counts.get(rid, 0) == 0 for rid in t.ready_closes)

        assert t.truncated_runs.issubset(t.active_runs)
        assert set(t.pending_truncations).issubset(t.truncated_runs)
        assert set(t.ready_truncations).issubset(t.truncated_runs)
        for rid in t.truncated_runs:
            assert t.can_accept_write(rid) is False

    def teardown(self) -> None:
        """Drain all queued and deferred markers/closes and assert exact per-run accounting."""
        while self._tracker.ready_closes or self._tracker.ready_truncations or self._cmd_queue:
            self.worker_step()

        pending_drops, pending_truncs = self._tracker.drain_all()
        for run_id in list(self._open_handles):
            self._apply_markers(
                run_id,
                pending_drops.pop(run_id, 0),
                pending_truncs.pop(run_id, None),
            )
            self._open_handles.discard(run_id)
            self._oracle[run_id].handle_closed = True

        self._tracker.clear()

        assert self._data_count == 0
        assert self._close_count == 0
        assert not self._open_handles
        assert self._tracker.active_runs == set()
        assert self._tracker.inflight_counts == {}
        assert self._tracker.dropped_counts == {}
        assert self._tracker.truncated_runs == set()
        assert self._tracker.pending_truncations == {}
        assert self._tracker.ready_truncations == {}
        assert self._tracker.close_requested == {}
        assert self._tracker.ready_closes == {}

        for run_id, oracle in self._oracle.items():
            assert oracle.handle_open is True
            assert oracle.handle_closed is True
            writes = sum(cnt for kind, cnt in oracle.emitted if kind == 'write')
            dropped = sum(cnt for kind, cnt in oracle.emitted if kind == 'dropped')
            truncs = [idx for idx, (kind, _) in enumerate(oracle.emitted) if kind == 'truncated']

            assert writes + dropped == oracle.attempted_writes, (
                f'Accounting mismatch for {run_id}: {writes} + {dropped} != {oracle.attempted_writes}'
            )
            if oracle.truncated_requested:
                assert len(truncs) == 1
                assert truncs[0] == len(oracle.emitted) - 1
            else:
                assert truncs == []


# ---------------------------------------------------------------------------
# Level 2: Integration TraceWriter + Trace state machine with real worker thread
# ---------------------------------------------------------------------------

@dataclass
class _LiveTraceSpec:
    """Expected on-disk accounting for one opened Trace in TraceWriterStateMachine."""

    trace: Trace
    run_id: str
    path: Path
    agent_name: str | None
    max_file_bytes: int
    oversized_pad_len: int
    sent_events: int = 0
    next_seq: int = 0
    expect_truncated: bool = False


class TraceWriterStateMachine(RuleBasedStateMachine):
    """Integration state machine driving a real TraceWriter worker thread under small queues and write gating."""

    traces = Bundle('traces')

    def __init__(self) -> None:
        super().__init__()
        self._stack: ExitStack | None = None
        self._runs_dir: Path | None = None
        self._caught_warnings: list[warnings.WarningMessage] = []
        self._gate = _WriteGate(armed=False)
        self._writer: TraceWriter | None = None
        self._specs: dict[str, _LiveTraceSpec] = {}
        self._noop_traces: dict[str, Trace] = {}
        self._tight_caps: dict[str | None, int] = {}

    @initialize(max_queue_size=st.integers(min_value=1, max_value=3))
    def init_writer(self, max_queue_size: int) -> None:
        stack = ExitStack()
        try:
            caught_warnings = stack.enter_context(warnings.catch_warnings(record=True))
            warnings.simplefilter('always')
            # Run GC while catch_warnings is still active so leaked ResourceWarnings are captured
            stack.callback(gc.collect)
            stack.callback(gc.collect)

            tmp_dir_name = stack.enter_context(tempfile.TemporaryDirectory(prefix='det_spine_writer_sm_'))
            runs_dir = Path(tmp_dir_name)
            resolved_runs_dir = _resolve_path(runs_dir)

            real_open = Path.open

            def _patched_open(path_self: Path, mode: str = 'r', *args: Any, **kwargs: Any) -> Any:
                fh = real_open(path_self, mode, *args, **kwargs)
                if (
                        mode == 'a'
                        and _resolve_path(path_self.parent) == resolved_runs_dir
                        and path_self.suffix == '.jsonl'
                ):
                    return self._gate.wrap(fh, path_self)
                return fh

            stack.enter_context(patch.object(Path, 'open', _patched_open))
            stack.callback(self._gate.disarm)

            writer = TraceWriter(
                runs_dir,
                max_queue_size=max_queue_size,
                max_files=None,
                ttl_days=None,
                max_file_bytes=64 * 1024,
            )
            stack.callback(writer.close, 5.0)
        except BaseException:
            stack.close()
            raise

        self._stack = stack
        self._runs_dir = runs_dir
        self._caught_warnings = caught_warnings
        self._writer = writer
        self._tight_caps = {
            agent: (
                    measure_trace_record_bytes(agent_name=agent, enter_context=True)
                    + measure_trace_record_bytes(lambda tr: _emit_tool(tr, 'evt', step=99), agent_name=agent) * 2
            )
            for agent in (None, 'agent_a', 'agent_b')
        }

    @rule(
        target=traces,
        agent_name=st.sampled_from([None, 'agent_a', 'agent_b']),
        tight_cap=st.booleans(),
        enter_context=st.booleans(),
    )
    @precondition(lambda self: self._writer is not None)
    def open_trace(self, agent_name: str | None, tight_cap: bool, enter_context: bool) -> str:
        """Open a new Trace (which may degrade to no-op if the queue is saturated or writer is closed)."""
        assert self._writer is not None
        tight_cap_bytes = self._tight_caps[agent_name]
        cap_bytes = tight_cap_bytes if tight_cap else self._writer.max_file_bytes
        trace = Trace(self._writer, agent_name=agent_name, max_file_bytes=cap_bytes)

        if trace.path is None:
            assert trace._writer is None
            assert trace._finalizer is None
            trace.close()
            # Always add to bundle so Hypothesis generation stays independent of worker timing
            self._noop_traces[trace.run_id] = trace
            return trace.run_id

        spec = _LiveTraceSpec(
            trace=trace,
            run_id=trace.run_id,
            path=trace.path,
            agent_name=agent_name,
            max_file_bytes=cap_bytes,
            oversized_pad_len=tight_cap_bytes,
        )
        if enter_context:
            trace.__enter__()
            if not self._writer.closed:
                spec.sent_events += 1

        self._specs[trace.run_id] = spec
        return trace.run_id

    @rule(run_id=traces, oversized=st.booleans())
    @precondition(lambda self: self._writer is not None)
    def write_event(self, run_id: str, oversized: bool) -> None:
        """Write a normal or cap-exceeding event to `run_id`."""
        assert self._writer is not None
        spec = self._specs.get(run_id)
        if spec is None:
            _emit_tool(self._noop_traces[run_id], 'evt', step=999_999)
            return
        if spec.trace.closed or spec.trace._capped:
            _emit_tool(spec.trace, 'evt', step=999_999)
            return

        writer_was_open = not self._writer.closed
        tool_name = f'oversized_{"x" * spec.oversized_pad_len}' if oversized else 'evt'
        _emit_tool(spec.trace, tool_name, step=spec.next_seq)

        if spec.trace._capped:
            if writer_was_open:
                spec.expect_truncated = True
        elif writer_was_open:
            spec.next_seq += 1
            spec.sent_events += 1

    @rule(run_id=traces)
    def close_trace(self, run_id: str) -> None:
        """Close `run_id` (safe to invoke repeatedly for idempotence)."""
        spec = self._specs.get(run_id)
        if spec is None:
            self._noop_traces[run_id].close()
            return
        spec.trace.close()

    @rule()
    @precondition(lambda self: self._writer is not None and not self._writer.closed and not self._gate._armed)
    def arm_gate(self) -> None:
        """Arm the write gate so the next worker write blocks and queues saturate."""
        self._gate.arm()

    @rule()
    @precondition(lambda self: self._gate._armed)
    def disarm_gate(self) -> None:
        """Release any blocked worker write and let queues drain."""
        self._gate.disarm()

    @rule()
    @precondition(lambda self: self._writer is not None)
    def flush_writer(self) -> None:
        """Invoke writer.flush() under both gated and ungated states."""
        assert self._writer is not None
        if self._writer.closed:
            assert self._writer.flush(timeout=1.0) is False
        elif self._gate._armed:
            # May time out cleanly if worker is currently paused in _WriteGate
            self._writer.flush(timeout=0.01)
        else:
            assert self._writer.flush(timeout=5.0) is True

    @rule()
    @precondition(lambda self: self._writer is not None and not self._writer.closed)
    def close_writer_early(self) -> None:
        """Stop the writer mid-sequence to exercise shutdown draining and post-close no-ops."""
        assert self._writer is not None
        self._gate.disarm()
        assert self._writer.close(timeout=5.0) is True

    @invariant()
    def check_live_tracker_invariants(self) -> None:
        """Check internal _RunMarkerTracker structural invariants safely under writer._lock."""
        if self._writer is None:
            return
        with self._writer._lock:
            t = self._writer._tracker
            assert all(cnt > 0 for cnt in t.inflight_counts.values())
            assert t.pending_truncations.keys().isdisjoint(t.ready_truncations.keys())
            assert t.close_requested.keys().isdisjoint(t.ready_closes.keys())
            assert t.truncated_runs.issubset(t.active_runs)
            assert self._writer._data_count >= 0
            assert self._writer._close_count >= 0

    def teardown(self) -> None:
        """Release gates, stop writer, verify full tracker cleanup and every JSONL file on disk."""
        try:
            self._gate.disarm()
            for spec in self._specs.values():
                spec.trace.close()

            if self._writer is not None:
                assert self._writer.close(timeout=5.0) is True
                tracker = self._writer._tracker
                assert tracker.active_runs == set()
                assert tracker.inflight_counts == {}
                assert tracker.dropped_counts == {}
                assert tracker.truncated_runs == set()
                assert tracker.pending_truncations == {}
                assert tracker.ready_truncations == {}
                assert tracker.close_requested == {}
                assert tracker.ready_closes == {}
                assert self._writer._data_count == 0
                assert self._writer._close_count == 0
                assert not self._writer._queue

            if self._runs_dir is not None:
                on_disk = set(self._runs_dir.glob('*.jsonl'))
                assert {spec.path for spec in self._specs.values()} == on_disk

            for spec in self._specs.values():
                raw_lines = [
                    line for line in spec.path.read_text(encoding='utf-8').splitlines() if line.strip()
                ]
                records = [json.loads(line) for line in raw_lines]

                assert all(r['run_id'] == spec.run_id for r in records)
                assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)

                regular = [r for r in records if r['t'] in ('start', 'tool')]
                evts = [r for r in records if r['t'] == 'tool']
                drop_indices = [idx for idx, r in enumerate(records) if r['t'] == 'records_dropped']
                trunc_indices = [idx for idx, r in enumerate(records) if r['t'] == 'truncated_at_bytes']

                seqs = [r['step'] for r in evts]
                assert seqs == sorted(seqs)
                assert len(seqs) == len(set(seqs))
                assert all(r['agent'] == spec.agent_name for r in regular)

                for idx in drop_indices:
                    marker = records[idx]
                    assert 'agent' not in marker
                    assert isinstance(marker['dropped_count'], int) and marker['dropped_count'] > 0

                assert len(trunc_indices) <= 1
                if spec.expect_truncated:
                    assert len(trunc_indices) == 1
                    trunc_idx = trunc_indices[0]
                    assert 'agent' not in records[trunc_idx]
                    assert records[trunc_idx]['limit_bytes'] == spec.max_file_bytes
                    assert trunc_idx == len(records) - 1
                    assert all(d < trunc_idx for d in drop_indices)
                else:
                    assert trunc_indices == []
                    run_dropped = sum(records[idx]['dropped_count'] for idx in drop_indices)
                    assert len(regular) + run_dropped == spec.sent_events
        finally:
            self._gate.disarm()
            for spec in self._specs.values():
                spec.trace.close()
            if self._writer is not None:
                self._writer.close(timeout=5.0)
            self._specs.clear()
            self._noop_traces.clear()
            self._writer = None
            self._runs_dir = None
            if self._stack is not None:
                self._stack.close()
                self._stack = None

        leaked_warnings = [
            w for w in self._caught_warnings if issubclass(w.category, ResourceWarning)
        ]
        assert not leaked_warnings, (
            f'Unexpected ResourceWarning: {[str(w.message) for w in leaked_warnings]}'
        )


@pytest.mark.invariant
def test_stateful_run_marker_tracker() -> None:
    """Run Hypothesis stateful verification of _RunMarkerTracker against its reference oracle."""
    run_state_machine_as_test(
        RunMarkerTrackerStateMachine,
        settings=settings(max_examples=80, stateful_step_count=25, deadline=None),
    )


@pytest.mark.invariant
def test_stateful_trace_writer() -> None:
    """Run Hypothesis integration stateful verification of TraceWriter and Trace."""
    run_state_machine_as_test(
        TraceWriterStateMachine,
        settings=settings(max_examples=30, stateful_step_count=15, deadline=None),
    )
