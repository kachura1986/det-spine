"""File lifecycle, size-cap, exit handling, serialization, and no-op Trace(None) tests for Trace.

CONTRACT: det_spine/tracing/recorder.py manages per-run trace file lifecycle — asserts idempotent close,
finalizer detachment, run_id shape, single truncated_at_bytes cap, unclosed ResourceWarning, __exit__ error
hashing, records() serialization, and no-op Trace(None) behavior.
"""
import gc
import re
import warnings
from pathlib import Path

import pytest
from _testing import assert_no_resource_warnings
from tracing.conftest import emit_all_trace_events

from det_spine import Trace
from det_spine._utils import stable_hash

# ---------------------------------------------------------------------------
# Lifecycle: close / context manager
# ---------------------------------------------------------------------------

def test_close_is_idempotent(trace_writer):
    """close() is idempotent: a second call neither raises nor flips ``closed`` back."""
    t = Trace(trace_writer)
    t.close()
    assert t.closed is True

    t.close()  # must not raise
    assert t.closed is True


def test_write_after_close_is_noop(trace_writer):
    """_write() after close() is a no-op — the file size does not change."""
    t = Trace(trace_writer)
    t.close()
    assert trace_writer.flush()

    size_before = t.path.stat().st_size
    t._write({'t': 'step', 'n': 1})
    assert trace_writer.flush()
    size_after = t.path.stat().st_size

    assert size_after == size_before


def test_close_detaches_finalizer_and_swallows_writer_close_error(trace_writer, monkeypatch):
    """Trace.close() detaches _finalizer before writer._close() and swallows unexpected writer._close() failures."""
    t = Trace(trace_writer)
    monkeypatch.setattr(trace_writer, '_close', lambda _run_id: (_ for _ in ()).throw(RuntimeError('close boom')))

    t.close()  # must not raise
    assert t.closed is True
    assert t._finalizer.alive is False


def test_context_manager_closes_on_normal_exit(trace_writer):
    """__exit__ closes the trace on a clean exit; records() returns [] on an empty file both before and after close."""
    with Trace(trace_writer) as t:
        assert t.closed is False
        assert t.records() == []

    assert t.closed is True
    assert t.records() == []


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
    """Every record in one file carries the same run_id — the trace is one coherent run."""
    t = Trace(trace_writer)
    try:
        t._write({'t': 'a'})
        t._write({'t': 'b'})
        t._write({'t': 'c'})
        assert all(r['run_id'] == t.run_id for r in t.records())
    finally:
        t.close()


# ---------------------------------------------------------------------------
# Size cap (max_file_bytes)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_limit', [0, -1])
def test_trace_rejects_non_positive_max_file_bytes(trace_writer, bad_limit):
    """Trace fails fast on non-positive max_file_bytes."""
    with pytest.raises(ValueError, match='max_file_bytes'):
        Trace(trace_writer, max_file_bytes=bad_limit)


def test_size_cap_emits_single_marker(trace_writer):
    """Overflow writes a single truncated_at_bytes marker (without 'agent'); further writes are no-ops.

    Also pins that records() parses a truncated file whose trailing marker
    pushes size >= max_file_bytes, and that prior records are preserved.
    """
    t = Trace(trace_writer, agent_name='classifier_agent', max_file_bytes=500)
    try:
        for i in range(20):
            t._write({'t': 'step', 'n': i, 'data': 'x' * 100})

        assert trace_writer.flush()
        size_at_cap = t.path.stat().st_size
        records = t.records()
        markers = [r for r in records if r['t'] == 'truncated_at_bytes']
        assert len(markers) == 1
        assert markers[0]['limit_bytes'] == 500
        assert 'agent' not in markers[0]
        assert records[-1] == markers[0]
        assert size_at_cap >= 500

        step_records = [r for r in records if r['t'] == 'step']
        assert len(step_records) == 2  # exactly two fit before the cap

        for i in range(10):
            t._write({'t': 'step', 'n': i, 'data': 'y' * 100})

        assert trace_writer.flush()
        assert t.path.stat().st_size == size_at_cap
        assert t.records() == records
    finally:
        t.close()


def test_write_exactly_at_max_bytes_is_allowed(trace_writer):
    """A write landing exactly on max_file_bytes passes — the cap check is strict ``>``.

    Guards against an off-by-one regression (> vs >=): if the cap fires on
    exact equality, the second write is dropped and test fails with a truncated_at_bytes marker.
    """
    with Trace(trace_writer) as probe:
        probe._write({'t': 'probe'})
        assert trace_writer.flush()
        one_record_size = probe.path.stat().st_size

    t = Trace(trace_writer, max_file_bytes=one_record_size * 2)
    try:
        t._write({'t': 'probe'})
        t._write({'t': 'probe'})  # exactly at boundary — must pass
        records = t.records()
        assert [r['t'] for r in records] == ['probe', 'probe']
        assert not any(r['t'] == 'truncated_at_bytes' for r in records)
    finally:
        t.close()


# ---------------------------------------------------------------------------
# Unclosed warning (weakref.finalize)
# ---------------------------------------------------------------------------

def test_unclosed_trace_emits_resource_warning(trace_writer):
    """A GC'd unclosed Trace emits a ResourceWarning — diagnostic only, no cleanup guarantee.

    Uses a nested function because the pytest frame's f_locals retains variables across ``del``. The assertion matches
    the exact path so an unrelated unclosed Trace collected by ``gc.collect()`` does not turn this test green.
    """
    path_holder: dict[str, Path] = {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        def _make_unclosed() -> None:
            t = Trace(trace_writer)
            path_holder['path'] = t.path
            # t leaves scope here → refcount drops to 0 → finalizer fires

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
    assert unexpected[0]['kind'] == exc_cls.__name__
    assert 'message' not in unexpected[0]
    assert unexpected[0]['message_hash'] == stable_hash(raw_msg)
    assert len(unexpected[0]['message_hash']) == 12
    assert unexpected[0]['message_chars'] == len(raw_msg)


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

    def failing_write(_rec):
        raise OSError('disk full')

    monkeypatch.setattr(t, '_write', failing_write)

    with pytest.raises(CustomError, match='original'):
        with t:
            raise CustomError('original')

    assert t.closed is True


def test_exit_skips_write_when_already_closed(trace_writer, monkeypatch):
    """__exit__ short-circuits before _write when already closed.

    Spied directly because _write() itself also no-ops on _closed.
    """
    t = Trace(trace_writer)
    write_calls = []
    real_write = t._write

    def spy(rec):
        write_calls.append(rec)
        return real_write(rec)

    monkeypatch.setattr(t, '_write', spy)

    t.close()
    with pytest.raises(RuntimeError):
        with t:
            raise RuntimeError('boom')

    assert write_calls == []


# ---------------------------------------------------------------------------
# records() and serialization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_timeout', [0, -0.5])
def test_records_rejects_non_positive_flush_timeout(trace_writer, bad_timeout):
    """records() fails fast on non-positive flush_timeout."""
    with Trace(trace_writer) as t:
        with pytest.raises(ValueError, match='flush_timeout'):
            t.records(flush_timeout=bad_timeout)


def test_ts_is_iso8601_utc(trace_writer):
    """The ``ts`` field is ISO-8601 UTC with a 'Z' suffix — parseable across tools."""
    t = Trace(trace_writer)
    try:
        t._write({'t': 'x'})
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
