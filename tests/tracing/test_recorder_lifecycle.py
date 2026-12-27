"""File lifecycle, start-header flush, size-cap, exit handling, serialization, and no-op Trace(None) tests for Trace."""
import asyncio
import gc
import json
import logging
import re
import threading
import warnings
from pathlib import Path
from typing import Any

import pytest
from _testing import FakeRunner, assert_no_resource_warnings, make_budget_limits, user_msg
from tracing._io_faults import (
    _patch_jsonl_open,
    _wait_until,
    emit_all_trace_events,
    measure_trace_record_bytes,
)

import det_spine
import det_spine.tracing as tracing_mod
import det_spine.tracing.recorder as recorder_mod
import det_spine.tracing.retention as retention_mod
from det_spine import TRACE_SCHEMA_VERSION, AgentService, Budget, TerminationReason, Trace, TraceWriter
from det_spine._utils import stable_hash
from det_spine.tools import ToolResult, ToolStatus
from det_spine.tracing import MAX_FILE_BYTES


def _emit_tool(trace: Trace, name: str = 'probe') -> None:
    """Emit a deterministic public tool record with invariant serialized byte length."""
    trace.tool(1, {'name': name, 'arguments': {}}, ToolResult(status=ToolStatus.OK), 0)


# ---------------------------------------------------------------------------
# Lifecycle: close / finished / context manager / t='start'
# ---------------------------------------------------------------------------

def test_close_is_idempotent(trace_writer):
    t = Trace(trace_writer)
    t.close()
    assert t.closed is True

    t.close()  # must not raise
    assert t.closed is True


def test_trace_finished_state_transitions(trace_writer):
    """Trace.finished latches True on active finish() (including cap-on-finish) and stays False on inactive traces."""
    budget = Budget(limits=make_budget_limits(max_seconds=60.0, max_tokens=1000, max_cost=1.0))

    # (A) Active trace: False before finish(), True after finish() and after close()
    t_active = Trace(trace_writer)
    try:
        assert t_active.finished is False
        t_active.finish(TerminationReason.DONE, budget, 'ok')
        assert t_active.finished is True
        t_active.close()
        assert t_active.finished is True
    finally:
        t_active.close()

    # (B) Active trace where the finish() record itself exceeds max_file_bytes: finished still latches True
    finish_bytes = measure_trace_record_bytes(lambda tr: tr.finish(TerminationReason.DONE, budget, 'ok'))
    t_cap_on_finish = Trace(trace_writer, max_file_bytes=max(1, finish_bytes // 2))
    try:
        assert t_cap_on_finish.finished is False
        t_cap_on_finish.finish(TerminationReason.DONE, budget, 'ok')
        assert t_cap_on_finish.finished is True
        assert t_cap_on_finish._capped is True
        assert [r['t'] for r in t_cap_on_finish.records()] == ['truncated_at_bytes']
    finally:
        t_cap_on_finish.close()

    # (C) No-op Trace(None): finish() leaves finished=False
    t_noop = Trace(None)
    try:
        assert t_noop.finished is False
        t_noop.finish(TerminationReason.DONE, budget, 'ok')
        assert t_noop.finished is False
    finally:
        t_noop.close()

    # (D) Closed trace: finish() after close() leaves finished=False
    t_closed = Trace(trace_writer)
    t_closed.close()
    t_closed.finish(TerminationReason.DONE, budget, 'ok')
    assert t_closed.finished is False

    # (E) Previously capped trace (_capped=True before finish()): finish() leaves finished=False
    tool_bytes = measure_trace_record_bytes(_emit_tool)
    t_prev_capped = Trace(trace_writer, max_file_bytes=tool_bytes - 1)
    try:
        _emit_tool(t_prev_capped)
        assert t_prev_capped._capped is True
        assert t_prev_capped.finished is False
        t_prev_capped.finish(TerminationReason.DONE, budget, 'ok')
        assert t_prev_capped.finished is False
    finally:
        t_prev_capped.close()


def test_write_after_close_is_noop(trace_writer):
    t = Trace(trace_writer)
    t.close()
    assert trace_writer.flush()

    size_before = t.path.stat().st_size
    _emit_tool(t)
    assert trace_writer.flush()
    size_after = t.path.stat().st_size

    assert size_after == size_before


def test_close_detaches_finalizer_and_swallows_writer_close_error(trace_writer, monkeypatch, caplog):
    """Trace.close() detaches _finalizer before writer._close(), logs at DEBUG, and swallows unexpected writer._close() failures."""
    t = Trace(trace_writer)
    assert trace_writer.flush()
    monkeypatch.setattr(trace_writer, '_close', lambda _run_id: (_ for _ in ()).throw(RuntimeError('close boom')))

    with caplog.at_level(logging.DEBUG, logger='det_spine.tracing'):
        t.close()  # must not raise

    assert t.closed is True
    assert t._finalizer.alive is False
    debug_records = [
        r for r in caplog.records
        if r.levelno == logging.DEBUG and r.name == 'det_spine.tracing.recorder'
    ]
    assert len(debug_records) == 1
    assert debug_records[0].exc_info is not None
    assert debug_records[0].exc_info[0] is RuntimeError


def test_context_manager_closes_on_normal_exit(trace_writer):
    """Entering ``with Trace(...)`` emits a single ``t='start'`` record, whereas an unentered Trace stays empty."""
    unentered = Trace(trace_writer)
    try:
        assert unentered.records() == []
    finally:
        unentered.close()
    assert unentered.records() == []

    with Trace(trace_writer) as t:
        assert t.closed is False
        assert [r['t'] for r in t.records()] == ['start']

    assert t.closed is True
    records = t.records()
    assert [r['t'] for r in records] == ['start']
    assert records[0]['schema_version'] == TRACE_SCHEMA_VERSION
    assert records[0]['det_spine_version'] == det_spine.__version__
    assert records[0]['model'] is None
    assert records[0]['budget_limits'] is None


def test_trace_enter_flushes_start_record_to_disk_immediately_and_only_once(tmp_path, monkeypatch):
    """Entering ``with Trace(...)`` writes and flushes ``t='start'`` with metadata to disk before writer.flush()/close()."""
    flushed = threading.Event()

    class _FlushTrackingHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data: str) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()
            flushed.set()

        def close(self) -> None:
            self._inner.close()

    _patch_jsonl_open(monkeypatch, tmp_path, lambda fh, _p: _FlushTrackingHandle(fh))

    limits = make_budget_limits(max_steps=4, max_seconds=25.0, max_tokens=5_000, max_cost=0.25)
    with TraceWriter(tmp_path) as writer:
        with Trace(writer, agent_name='ops_agent', model='gpt-4o-mini', budget_limits=limits) as t:
            assert t.path is not None
            _wait_until(flushed.is_set, message="Timed out waiting for t='start' fh.flush()")

            # Read directly from disk without calling writer.flush() or t.close()
            raw_lines = [line for line in t.path.read_text(encoding='utf-8').splitlines() if line.strip()]
            assert len(raw_lines) == 1
            start_rec = json.loads(raw_lines[0])
            assert start_rec['schema_version'] == TRACE_SCHEMA_VERSION
            assert start_rec['run_id'] == t.run_id
            assert start_rec['agent'] == 'ops_agent'
            assert start_rec['t'] == 'start'
            assert start_rec['det_spine_version'] == det_spine.__version__
            assert start_rec['model'] == 'gpt-4o-mini'
            assert start_rec['budget_limits'] == limits.model_dump()

            # Repeated __enter__ on the same Trace does not emit a duplicate start record
            t.__enter__()

        assert [r['t'] for r in t.records()] == ['start']


# ---------------------------------------------------------------------------
# run_id
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('agent_name', [None, 'classifier_agent'])
def test_run_id_matches_documented_shape_and_filename_stem(trace_writer, agent_name):
    """run_id is 'YYYYMMDD_HHMMSS_<hex8>' regardless of agent_name — safe as a filename and equal to the trace file stem."""
    with Trace(trace_writer, agent_name=agent_name) as t:
        if agent_name is not None:
            assert agent_name not in t.run_id
        assert re.fullmatch(r'\d{8}_\d{6}_[0-9a-f]{8}', t.run_id), t.run_id
        assert t.path.stem == t.run_id


def test_all_records_share_one_run_id(trace_writer):
    t = Trace(trace_writer)
    try:
        _emit_tool(t, 'a')
        _emit_tool(t, 'b')
        _emit_tool(t, 'c')
        records = t.records()
        assert len(records) == 3
        assert all(r['run_id'] == t.run_id for r in records)
    finally:
        t.close()


# ---------------------------------------------------------------------------
# Size cap (max_file_bytes), writer inheritance & constructor validation
# ---------------------------------------------------------------------------

def test_max_file_bytes_reexports_match_retention_constant():
    assert retention_mod.MAX_FILE_BYTES == 10 * 1024 * 1024
    assert recorder_mod.MAX_FILE_BYTES == retention_mod.MAX_FILE_BYTES
    assert tracing_mod.MAX_FILE_BYTES == retention_mod.MAX_FILE_BYTES
    assert recorder_mod.TRACE_SCHEMA_VERSION == 1
    assert tracing_mod.TRACE_SCHEMA_VERSION == 1
    assert det_spine.TRACE_SCHEMA_VERSION == 1


@pytest.mark.parametrize('use_disk', [True, False], ids=['disk', 'noop'])
@pytest.mark.parametrize(
    'bad_agent_name',
    ['', '   ', '\n\t ', 123, ['agent']],
    ids=['empty', 'spaces', 'whitespace', 'int', 'list'],
)
def test_trace_rejects_invalid_agent_name_without_creating_files_or_warnings(
        trace_writer,
        use_disk: bool,
        bad_agent_name: Any,
):
    writer = trace_writer if use_disk else None

    with assert_no_resource_warnings():
        with pytest.raises(ValueError, match='agent_name'):
            Trace(writer, agent_name=bad_agent_name)

    if use_disk:
        assert trace_writer.flush()
        assert list(trace_writer.runs_dir.glob('*.jsonl')) == []


@pytest.mark.parametrize('use_disk', [True, False], ids=['disk', 'noop'])
@pytest.mark.parametrize(
    ('kwargs', 'expected_exc', 'expected_match'),
    [
        ({'model': ''}, ValueError, 'model'),
        ({'model': '   '}, ValueError, 'model'),
        ({'model': 123}, ValueError, 'model'),
        ({'budget_limits': {'max_steps': 1}}, TypeError, 'budget_limits'),
        ({'budget_limits': 'invalid'}, TypeError, 'budget_limits'),
    ],
    ids=['model_empty', 'model_blank', 'model_int', 'budget_limits_dict', 'budget_limits_str'],
)
def test_trace_rejects_invalid_model_and_budget_limits_without_creating_files_or_warnings(
        trace_writer,
        use_disk: bool,
        kwargs: dict[str, Any],
        expected_exc: type[Exception],
        expected_match: str,
):
    writer = trace_writer if use_disk else None

    with assert_no_resource_warnings():
        with pytest.raises(expected_exc, match=expected_match):
            Trace(writer, **kwargs)

    if use_disk:
        assert trace_writer.flush()
        assert list(trace_writer.runs_dir.glob('*.jsonl')) == []


@pytest.mark.parametrize('use_disk', [True, False], ids=['disk', 'noop'])
@pytest.mark.parametrize(
    'bad_limit',
    [0, -1, None, True, False, 1.5, '512'],
    ids=['zero', 'neg', 'none', 'bool_true', 'bool_false', 'float', 'str'],
)
def test_trace_rejects_invalid_max_file_bytes_without_creating_files_or_warnings(
        trace_writer,
        use_disk: bool,
        bad_limit: Any,
):
    writer = trace_writer if use_disk else None

    with assert_no_resource_warnings():
        with pytest.raises(ValueError, match='max_file_bytes'):
            Trace(writer, max_file_bytes=bad_limit)

    if use_disk:
        assert trace_writer.flush()
        assert list(trace_writer.runs_dir.glob('*.jsonl')) == []


def test_trace_inherits_writer_max_file_bytes_and_allows_explicit_override(tmp_path):
    """Trace(writer) inherits writer.max_file_bytes, Trace(None) uses MAX_FILE_BYTES, and explicit max_file_bytes overrides both ways."""
    assert Trace(None)._max_file_bytes == MAX_FILE_BYTES

    start_inherited = measure_trace_record_bytes(agent_name='inherited_agent', enter_context=True)
    tool_inherited = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 't00'), agent_name='inherited_agent')
    start_anon = measure_trace_record_bytes(enter_context=True)
    tool_anon = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 't00'))

    writer_cap = start_inherited + tool_inherited * 2
    tighter_cap = start_anon + tool_anon
    looser_cap = start_anon + tool_anon * 5
    assert tighter_cap < writer_cap < looser_cap

    with TraceWriter(tmp_path, max_file_bytes=writer_cap) as writer:
        # Inherited limit caps writes at writer.max_file_bytes
        with Trace(writer, agent_name='inherited_agent') as t_inherited:
            assert t_inherited._max_file_bytes == writer_cap
            for i in range(6):
                _emit_tool(t_inherited, f't{i:02d}')

        # Explicit tighter override (< writer_cap)
        with Trace(writer, max_file_bytes=tighter_cap) as t_tighter:
            assert t_tighter._max_file_bytes == tighter_cap
            for i in range(5):
                _emit_tool(t_tighter, f't{i:02d}')

        # Explicit looser override (> writer_cap) writes past writer's default without truncating
        with Trace(writer, max_file_bytes=looser_cap) as t_looser:
            assert t_looser._max_file_bytes == looser_cap
            for i in range(5):
                _emit_tool(t_looser, f't{i:02d}')

        assert writer.flush()
        inherited_recs = t_inherited.records()
        tighter_recs = t_tighter.records()
        looser_recs = t_looser.records()

    assert [r['limit_bytes'] for r in inherited_recs if r['t'] == 'truncated_at_bytes'] == [writer_cap]
    assert [r['limit_bytes'] for r in tighter_recs if r['t'] == 'truncated_at_bytes'] == [tighter_cap]
    assert [r['t'] for r in looser_recs] == ['start', *(['tool'] * 5)]


async def test_trace_inherits_max_file_bytes_via_agent_service(tmp_path):
    """AgentService creates Trace(writer, agent_name=...) which inherits writer.max_file_bytes automatically."""
    budget_limits = make_budget_limits(max_steps=1, max_seconds=10, max_tokens=1000, max_cost=0)
    start_bytes = measure_trace_record_bytes(
        agent_name='capped_agent',
        budget_limits=budget_limits,
        enter_context=True,
    )
    tool_bytes = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 't00'), agent_name='capped_agent')
    cap_bytes = start_bytes + tool_bytes

    observed_limits: list[int] = []

    async def _write_records(*, task, trace: Trace) -> None:
        del task
        observed_limits.append(trace._max_file_bytes)
        for i in range(5):
            _emit_tool(trace, f't{i:02d}')

    runner = FakeRunner(_write_records)
    with assert_no_resource_warnings():
        with TraceWriter(tmp_path, max_file_bytes=cap_bytes) as writer:
            service = AgentService(
                runner=runner,
                system_prompt='sys',
                trace_writer=writer,
                budget_limits=budget_limits,
                semaphore=asyncio.Semaphore(1),
                agent_name='capped_agent',
            )
            await service.run([user_msg('hi')])
            assert writer.flush()
            records = runner.calls[0]['trace'].records()

    assert observed_limits == [cap_bytes]
    markers = [r for r in records if r['t'] == 'truncated_at_bytes']
    assert len(markers) == 1
    assert markers[0]['schema_version'] == TRACE_SCHEMA_VERSION
    assert markers[0]['limit_bytes'] == cap_bytes
    assert 'agent' not in markers[0]


def test_size_cap_emits_single_marker(trace_writer):
    """Overflow writes a single truncated_at_bytes marker (without 'agent') while preserving prior records and dropping later writes."""
    tool_bytes = measure_trace_record_bytes(lambda tr: _emit_tool(tr, 't00'), agent_name='classifier_agent')
    cap_bytes = tool_bytes * 2

    t = Trace(trace_writer, agent_name='classifier_agent', max_file_bytes=cap_bytes)
    try:
        for i in range(10):
            _emit_tool(t, f't{i:02d}')

        assert trace_writer.flush()
        size_at_cap = t.path.stat().st_size
        records = t.records()
        markers = [r for r in records if r['t'] == 'truncated_at_bytes']
        assert len(markers) == 1
        assert markers[0]['schema_version'] == TRACE_SCHEMA_VERSION
        assert markers[0]['limit_bytes'] == cap_bytes
        assert 'agent' not in markers[0]
        assert records[-1] == markers[0]
        assert size_at_cap >= cap_bytes

        tool_records = [r for r in records if r['t'] == 'tool']
        assert len(tool_records) == 2  # exactly two fit before the cap

        for i in range(10):
            _emit_tool(t, f'u{i:02d}')

        assert trace_writer.flush()
        assert t.path.stat().st_size == size_at_cap
        assert t.records() == records
    finally:
        t.close()


def test_write_exactly_at_max_bytes_is_allowed(trace_writer):
    """A write landing exactly on max_file_bytes passes (strict ``>`` boundary, no truncation marker)."""
    one_record_size = measure_trace_record_bytes(_emit_tool)

    t = Trace(trace_writer, max_file_bytes=one_record_size * 2)
    try:
        _emit_tool(t)
        _emit_tool(t)
        records = t.records()
        assert [r['t'] for r in records] == ['tool', 'tool']
        assert not any(r['t'] == 'truncated_at_bytes' for r in records)
    finally:
        t.close()


# ---------------------------------------------------------------------------
# Unclosed warning (weakref.finalize)
# ---------------------------------------------------------------------------

def test_unclosed_trace_emits_resource_warning(trace_writer):
    path_holder: dict[str, Path] = {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        def _make_unclosed() -> None:
            t = Trace(trace_writer)
            path_holder['path'] = t.path

        _make_unclosed()
        gc.collect()
        gc.collect()

    assert any(
        issubclass(w.category, ResourceWarning)
        and 'was not closed' in str(w.message)
        and str(path_holder['path']) in str(w.message)
        for w in caught
    ), f"expected ResourceWarning for {path_holder['path']}, got {[str(w.message) for w in caught]}"


# ---------------------------------------------------------------------------
# __exit__ on exception
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('exc_cls,raw_msg', [
    (ValueError, 'SECRET-PII-BOOM'),
    (RuntimeError, 'SECRET-PII-' + 'x' * 1000),
])
def test_exit_with_exception_writes_hashed_unexpected_error_without_raw_text(
        trace_writer, exc_cls, raw_msg,
):
    """An unhandled exception writes unexpected_error with hash/length of full str(exc) and never persists raw text."""
    with pytest.raises(exc_cls):
        with Trace(trace_writer) as t:
            raise exc_cls(raw_msg)

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    assert 'SECRET-PII' not in raw
    assert raw_msg not in raw

    records = t.records()
    unexpected = [r for r in records if r['t'] == 'unexpected_error']
    assert len(unexpected) == 1
    assert unexpected[0]['schema_version'] == TRACE_SCHEMA_VERSION
    assert unexpected[0]['kind'] == exc_cls.__name__
    assert 'message' not in unexpected[0]
    assert unexpected[0]['message_hash'] == stable_hash(raw_msg)
    assert len(unexpected[0]['message_hash']) == 12
    assert unexpected[0]['message_chars'] == len(raw_msg)


@pytest.mark.parametrize(
    'exc_factory',
    [
        lambda: RuntimeError('post-finish boom'),
        lambda: asyncio.CancelledError(),
    ],
    ids=['runtime_error', 'cancelled_error'],
)
def test_exit_with_exception_after_finish_does_not_append_unexpected_error(
        trace_writer, exc_factory,
):
    """Exiting ``with trace:`` with an exception or CancelledError after finish() leaves t='finish' as the last record."""
    budget = Budget(limits=make_budget_limits(max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    exc = exc_factory()

    with pytest.raises(type(exc)):
        with Trace(trace_writer) as t:
            t.finish(TerminationReason.DONE, budget, 'ok')
            assert t.finished is True
            raise exc

    assert t.closed is True
    assert t.finished is True
    records = t.records()
    assert [r['t'] for r in records] == ['start', 'finish']
    assert records[-1]['t'] == 'finish'


def test_exit_with_exception_after_dropped_finish_on_saturated_queue_skips_unexpected_error(
        tmp_path,
        install_write_gate,
):
    """When t='finish' is dropped on a saturated queue, trace.finished is still True so __exit__ skips unexpected_error and records_dropped is emitted."""
    gate = install_write_gate(tmp_path, armed=False)
    budget = Budget(limits=make_budget_limits(max_seconds=60.0, max_tokens=1000, max_cost=1.0))

    writer = TraceWriter(tmp_path, max_queue_size=1)
    t: Trace | None = None
    try:
        t = Trace(writer)
        assert writer.flush()
        with pytest.raises(RuntimeError, match='post-finish boom'):
            with t:
                assert writer.flush()

                gate.arm()
                _emit_tool(t, 'in_worker')  # picked up by worker and blocks inside write()
                assert gate.entered.wait(timeout=5.0)
                _emit_tool(t, 'fills_queue')  # fills the single data queue slot

                t.finish(TerminationReason.DONE, budget, 'ok')  # dropped into records_dropped
                assert t.finished is True
                raise RuntimeError('post-finish boom')

        gate.disarm()
        assert writer.flush()
        assert t.closed is True
        assert t.finished is True

        records = t.records()
        assert [(r['t'], r.get('tool'), r.get('dropped_count')) for r in records] == [
            ('start', None, None),
            ('tool', 'in_worker', None),
            ('tool', 'fills_queue', None),
            ('records_dropped', None, 1),
        ]
        assert not any(r['t'] == 'unexpected_error' for r in records)
        assert not any(r['t'] == 'finish' for r in records)
    finally:
        gate.disarm()
        if t is not None:
            t.close()
        assert writer.close()


@pytest.mark.parametrize('use_disk', [True, False], ids=['disk', 'noop'])
def test_exit_does_not_mask_original_exception(trace_writer, use_disk):
    """__exit__ returns None for both disk and no-op traces: the original exception propagates unchanged."""

    class CustomError(Exception):
        pass

    writer = trace_writer if use_disk else None
    with pytest.raises(CustomError, match='original'):
        with Trace(writer) as t:
            raise CustomError('original')

    assert t.closed is True
    if not use_disk:
        assert t.records() == []


def test_exit_swallows_write_failure_and_closes_trace(trace_writer, monkeypatch):
    """A failing diagnostic write in __exit__ must not mask the original exception or leak the FD."""

    class CustomError(Exception):
        pass

    t = Trace(trace_writer)

    def failing_write(_rec, *, flush=False):
        del flush
        raise OSError('disk full')

    with pytest.raises(CustomError, match='original'):
        with t:
            monkeypatch.setattr(t, '_write', failing_write)
            raise CustomError('original')

    assert t.closed is True


def test_exit_skips_write_when_already_closed(trace_writer, monkeypatch):
    """__exit__ short-circuits before _write() when the trace is already closed."""
    t = Trace(trace_writer)
    write_calls = []
    real_write = t._write

    def spy(rec, *, flush=False):
        write_calls.append(rec)
        return real_write(rec, flush=flush)

    monkeypatch.setattr(t, '_write', spy)

    t.close()
    with pytest.raises(RuntimeError):
        with t:
            raise RuntimeError('boom')

    assert write_calls == []


# ---------------------------------------------------------------------------
# records() and serialization
# ---------------------------------------------------------------------------

def test_ts_is_iso8601_utc(trace_writer):
    t = Trace(trace_writer)
    try:
        _emit_tool(t)
        ts = t.records()[0]['ts']
        assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', ts)
    finally:
        t.close()


def test_unicode_preserved_and_non_json_objects_coerced_to_str(tmp_path, trace_writer):
    """ensure_ascii=False preserves Unicode verbatim and default=str serializes non-JSON types."""
    t = Trace(trace_writer)
    try:
        sample_path = tmp_path / 'nested' / 'artifact.txt'
        t._write({'t': 'custom', 'label': 'café', 'path': sample_path})
        assert trace_writer.flush()

        raw = t.path.read_text(encoding='utf-8')
        assert 'café' in raw
        assert '\\u' not in raw

        record = t.records()[0]
        assert record['label'] == 'café'
        assert record['path'] == str(sample_path)
    finally:
        t.close()


def test_records_raises_json_decode_error_on_truncated_last_line(trace_writer):
    """Trace.records() enforces strict JSONL parsing and raises json.JSONDecodeError on a truncated tail line."""
    with Trace(trace_writer) as t:
        _emit_tool(t)

    assert trace_writer.flush()
    assert t.path is not None

    with t.path.open('a', encoding='utf-8') as fh:
        fh.write('{"t": "step"')

    with pytest.raises(json.JSONDecodeError):
        t.records()


# ---------------------------------------------------------------------------
# No-op Trace (writer=None)
# ---------------------------------------------------------------------------

def test_noop_trace_lifecycle_methods_and_no_resource_warning(monkeypatch):
    """Trace(None) creates no directories/files, handles all methods safely, and emits no ResourceWarning."""
    mkdir_calls = []
    monkeypatch.setattr(Path, 'mkdir', lambda *a, **kw: mkdir_calls.append(1))

    with assert_no_resource_warnings():
        def _make_unclosed_noop() -> None:
            t = Trace(None)
            assert t.path is None
            assert t._writer is None
            assert t._finalizer is None

        _make_unclosed_noop()

    assert mkdir_calls == []

    t = Trace(None, agent_name='default_agent')
    emit_all_trace_events(t)
    assert t.records() == []
    t.close()
    assert t.closed is True
