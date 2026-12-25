"""Retention tests for automatic TraceWriter pruning and standalone prune_old_runs."""
import errno
import os
import time
from pathlib import Path

import pytest

from det_spine import Trace, TraceWriter, prune_old_runs
from det_spine.tracing.retention import RetentionIndex

INVALID_RETENTION_KWARGS = [
    ({'max_files': -1}, 'max_files'),
    ({'max_files': True}, 'max_files'),
    ({'max_files': False}, 'max_files'),
    ({'max_files': 1.5}, 'max_files'),
    ({'ttl_days': -1}, 'ttl_days'),
    ({'ttl_days': -0.01}, 'ttl_days'),
    ({'ttl_days': float('nan')}, 'ttl_days'),
    ({'ttl_days': float('inf')}, 'ttl_days'),
    ({'ttl_days': float('-inf')}, 'ttl_days'),
    ({'ttl_days': True}, 'ttl_days'),
    ({'ttl_days': False}, 'ttl_days'),
]

INVALID_RETENTION_IDS = [
    'neg_max_files',
    'bool_true_max_files',
    'bool_false_max_files',
    'float_max_files',
    'neg_ttl_int',
    'neg_ttl_float',
    'nan_ttl',
    'inf_ttl',
    'neg_inf_ttl',
    'bool_true_ttl',
    'bool_false_ttl',
]


# ---------------------------------------------------------------------------
# Automatic TraceWriter retention
# ---------------------------------------------------------------------------

def test_trace_writer_auto_prunes_by_count_and_protects_open_handles(tmp_path):
    """TraceWriter evicts oldest closed *.jsonl files past max_files while never unlinking open handles."""
    non_jsonl = tmp_path / 'notes.txt'
    non_jsonl.write_text('keep me\n', encoding='utf-8')

    stale = tmp_path / '20240101_000000_abcd0000.jsonl'
    stale.write_text('{}\n', encoding='utf-8')
    os.utime(stale, (0, 0))

    writer = TraceWriter(tmp_path, max_files=2, ttl_days=7)
    pinned = Trace(writer)
    try:
        assert writer.flush()
        # Ancient pre-existing file is evicted on initial seed; non-jsonl is untouched
        assert not stale.exists()
        assert non_jsonl.exists()

        closed_paths: list[Path] = []
        for _ in range(3):
            with Trace(writer) as closed_trace:
                closed_trace._write({'t': 'done'})
                closed_paths.append(closed_trace.path)
            assert writer.flush()

        remaining = {p.name for p in tmp_path.glob('*.jsonl')}
        assert pinned.path.name in remaining
        assert closed_paths[-1].name in remaining
        assert len(remaining) == 2

        # Once pinned closes under max_files=2, the older closed file is evicted on close
        time.sleep(0.01)
        pinned.close()
        assert writer.flush()
        remaining_after = {p.name for p in tmp_path.glob('*.jsonl')}
        assert pinned.path.name in remaining_after
        assert len(remaining_after) == 2
        assert non_jsonl.exists()
    finally:
        pinned.close()
        assert writer.close()


def test_trace_writer_disabled_retention_leaves_files_until_prune_old_runs(tmp_path):
    """TraceWriter(max_files=None, ttl_days=None) performs no automatic pruning; prune_old_runs() cleans up."""
    stale = tmp_path / '20240101_000000_abcd0000.jsonl'
    stale.write_text('{}\n', encoding='utf-8')
    os.utime(stale, (0, 0))

    with TraceWriter(tmp_path, max_files=None, ttl_days=None) as writer:
        with Trace(writer):
            pass
        assert writer.flush()
        assert stale.exists()

    prune_old_runs(tmp_path, max_files=1, ttl_days=7)
    assert not stale.exists()


@pytest.mark.parametrize('kwargs,expected_match', INVALID_RETENTION_KWARGS, ids=INVALID_RETENTION_IDS)
def test_trace_writer_rejects_invalid_max_files_and_ttl_days(tmp_path, kwargs, expected_match):
    """TraceWriter fails fast on negative max_files or negative/non-finite ttl_days."""
    with pytest.raises(ValueError, match=expected_match):
        TraceWriter(tmp_path, **kwargs)


def test_trace_writer_zero_max_files_evicts_on_close(tmp_path):
    """max_files=0 keeps an open Trace alive while active and evicts it immediately once closed."""
    with TraceWriter(tmp_path, max_files=0, ttl_days=None) as writer:
        t = Trace(writer)
        t._write({'t': 'live'})
        assert writer.flush()
        assert t.path.exists()

        t.close()
        assert writer.flush()
        assert not t.path.exists()


# ---------------------------------------------------------------------------
# RetentionIndex transient OSError recovery
# ---------------------------------------------------------------------------

def test_retention_index_seed_retries_after_transient_oserror_and_merges_open_runs(tmp_path, monkeypatch):
    """Transient scandir OSError leaves _seeded=False; subsequent retry merges disk files with in-memory runs."""
    stale_old = tmp_path / '20240101_000000_aaaa0000.jsonl'
    stale_mid = tmp_path / '20240101_000001_bbbb0000.jsonl'
    stale_old.write_text('{}\n', encoding='utf-8')
    stale_mid.write_text('{}\n', encoding='utf-8')
    os.utime(stale_old, (0, 0))
    os.utime(stale_mid, (100, 100))

    fail_scandir = True
    real_scandir = os.scandir

    def flaky_scandir(path='.'):
        if fail_scandir and Path(os.fspath(path)) == tmp_path:
            raise OSError(errno.EMFILE, 'too many open files')
        return real_scandir(path)

    monkeypatch.setattr(os, 'scandir', flaky_scandir)

    index = RetentionIndex(tmp_path, max_files=2, ttl_days=7)
    live_a = tmp_path / '20261224_120000_live0001.jsonl'
    live_a.write_text('{}\n', encoding='utf-8')

    # First open fails to seed -> stays unseeded while still tracking live_a in memory
    index.record_open('20261224_120000_live0001', live_a, {'20261224_120000_live0001'})
    assert index._seeded is False
    assert '20261224_120000_live0001' in index._known_files
    assert stale_old.exists() and stale_mid.exists()

    # Storage recovers before the second open -> _seed() retries, keeps live_a, and evicts stale files
    fail_scandir = False
    live_b = tmp_path / '20261224_120001_live0002.jsonl'
    live_b.write_text('{}\n', encoding='utf-8')
    index.record_open(
        '20261224_120001_live0002',
        live_b,
        {'20261224_120000_live0001', '20261224_120001_live0002'},
    )
    assert index._seeded is True
    assert not stale_old.exists()
    assert not stale_mid.exists()
    assert live_a.exists() and live_b.exists()
    assert list(index._known_files) == ['20261224_120000_live0001', '20261224_120001_live0002']

    # Also verify record_close() retries seeding when the outage clears before close
    stale_c = tmp_path / '20240101_000002_cccc0000.jsonl'
    stale_c.write_text('{}\n', encoding='utf-8')
    os.utime(stale_c, (0, 0))
    index_close = RetentionIndex(tmp_path, max_files=2, ttl_days=7)
    fail_scandir = True
    index_close.record_open('20261224_120000_live0001', live_a, {'20261224_120000_live0001'})
    assert index_close._seeded is False
    assert stale_c.exists()

    fail_scandir = False
    index_close.record_close('20261224_120000_live0001', set())
    assert index_close._seeded is True
    assert not stale_c.exists()


def test_retention_index_seed_treats_missing_dir_as_seeded(tmp_path):
    """FileNotFoundError during _seed() is treated as a clean empty directory without dropping tracked runs."""
    missing_dir = tmp_path / 'does_not_exist'
    index = RetentionIndex(missing_dir, max_files=2, ttl_days=7)

    index.record_open('run_1', missing_dir / 'run_1.jsonl', {'run_1'})
    assert index._seeded is True
    assert 'run_1' in index._known_files


def test_retention_index_evict_stale_retries_after_transient_unlink_oserror(tmp_path, monkeypatch):
    """Non-FileNotFoundError unlink OSError keeps the entry in _known_files for retry; FileNotFoundError pops it."""
    locked_stale = tmp_path / '20240101_000000_locked00.jsonl'
    gone_stale = tmp_path / '20240101_000001_gone0000.jsonl'
    fresh = tmp_path / '20261224_120000_fresh000.jsonl'
    for p in (locked_stale, gone_stale, fresh):
        p.write_text('{}\n', encoding='utf-8')
    os.utime(locked_stale, (0, 0))
    os.utime(gone_stale, (50, 50))

    block_locked = True
    real_unlink = Path.unlink

    def flaky_unlink(self, missing_ok=False):
        if self == locked_stale and block_locked:
            raise PermissionError('file is locked by another process')
        if self == gone_stale:
            real_unlink(self, missing_ok=True)
            raise FileNotFoundError(str(self))
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, 'unlink', flaky_unlink)

    index = RetentionIndex(tmp_path, max_files=1, ttl_days=7)
    index.record_open('20261224_120000_fresh000', fresh, {'20261224_120000_fresh000'})

    # locked_stale failed with PermissionError -> kept at head of _known_files; gone_stale popped on FileNotFoundError
    assert locked_stale.exists()
    assert not gone_stale.exists()
    assert fresh.exists()
    assert list(index._known_files) == ['20240101_000000_locked00', '20261224_120000_fresh000']

    # Lock releases before close -> locked_stale is retried and removed while fresh is preserved
    block_locked = False
    index.record_close('20261224_120000_fresh000', set())
    assert not locked_stale.exists()
    assert fresh.exists()
    assert list(index._known_files) == ['20261224_120000_fresh000']


# ---------------------------------------------------------------------------
# Standalone prune_old_runs
# ---------------------------------------------------------------------------

def test_prune_by_count_keeps_most_recent(tmp_path):
    """At most max_files *.jsonl survive; the oldest by st_mtime (including fresh files in the ordering) are removed."""
    base = time.time() - 10_000
    for i in range(5):
        p = tmp_path / f'20240101_0000{i:02d}_abcd0000.jsonl'
        p.write_text('{}\n', encoding='utf-8')
        os.utime(p, (base + i * 100, base + i * 100))

    fresh = tmp_path / '20261209_120000_ffff0000.jsonl'
    fresh.write_text('{}\n', encoding='utf-8')

    prune_old_runs(tmp_path, max_files=3, ttl_days=3650)

    remaining = {p.name for p in tmp_path.glob('*.jsonl')}

    assert len(remaining) == 3
    assert '20240101_000000_abcd0000.jsonl' not in remaining  # oldest
    assert '20240101_000001_abcd0000.jsonl' not in remaining  # 2nd oldest
    assert '20240101_000002_abcd0000.jsonl' not in remaining  # 3rd oldest
    assert '20240101_000003_abcd0000.jsonl' in remaining
    assert '20240101_000004_abcd0000.jsonl' in remaining
    assert fresh.name in remaining


def test_prune_ignores_non_jsonl_files(tmp_path):
    """Prune only touches *.jsonl — sibling *.txt / *.log files survive."""
    non_jsonl = tmp_path / 'notes.txt'
    non_jsonl.write_text('keep me\n', encoding='utf-8')

    stale_jsonl = tmp_path / '20240101_000000_abcd0000.jsonl'
    stale_jsonl.write_text('{}\n', encoding='utf-8')
    os.utime(stale_jsonl, (0, 0))  # ancient — pruned regardless of count/TTL

    fresh_jsonl = tmp_path / '20261209_120000_ffff0000.jsonl'
    fresh_jsonl.write_text('{}\n', encoding='utf-8')

    prune_old_runs(tmp_path, max_files=1, ttl_days=3650)

    remaining_jsonl = {p.name for p in tmp_path.glob('*.jsonl')}
    assert remaining_jsonl == {fresh_jsonl.name}
    assert non_jsonl.exists()  # not touched by prune


def test_prune_by_ttl_uses_mtime_not_run_id(tmp_path):
    """TTL removes files older than ttl_days by st_mtime while preserving fresh files with ancient run_id names."""
    old = tmp_path / '20240101_000000_abcd0000.jsonl'
    old.write_text('{}\n', encoding='utf-8')
    old_mtime = time.time() - 8 * 86400
    os.utime(old, (old_mtime, old_mtime))

    old_named = tmp_path / '19700101_000000_deadbeef.jsonl'
    old_named.write_text('{}\n', encoding='utf-8')  # mtime ≈ now, despite the epoch-style name

    prune_old_runs(tmp_path, max_files=500, ttl_days=7)

    assert not old.exists()
    assert old_named.exists()


def test_prune_swallows_unlink_error(tmp_path, monkeypatch):
    """Prune is best-effort: an unlink() OSError must not propagate."""
    stale = tmp_path / '20240101_000000_abcd0000.jsonl'
    stale.write_text('{}\n')
    os.utime(stale, (0, 0))  # ancient — a prune target

    real_unlink = Path.unlink

    def selective_unlink(self, missing_ok=False):
        if self == stale:
            raise OSError('simulated unlink failure')
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, 'unlink', selective_unlink)

    # Must not raise.
    prune_old_runs(tmp_path, max_files=500, ttl_days=7)
    assert stale.exists()  # unlink failed, file survived


def test_prune_skips_vanished_file_during_stat(tmp_path, monkeypatch):
    """A file deleted concurrently before stat() is skipped without aborting pruning of other stale files."""
    vanished = tmp_path / '20240101_000000_aaaa0000.jsonl'
    vanished.write_text('{}\n')
    os.utime(vanished, (0, 0))

    stale = tmp_path / '20240101_000001_bbbb0000.jsonl'
    stale.write_text('{}\n')
    os.utime(stale, (0, 0))

    real_stat = Path.stat

    def selective_stat(self, *args, **kwargs):
        if self == vanished:
            raise FileNotFoundError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', selective_stat)

    prune_old_runs(tmp_path, max_files=500, ttl_days=7)

    assert not stale.exists()


@pytest.mark.parametrize('kwargs,expected_match', INVALID_RETENTION_KWARGS, ids=INVALID_RETENTION_IDS)
@pytest.mark.parametrize('use_dir', [True, False], ids=['with_dir', 'none_dir'])
def test_prune_rejects_invalid_max_files_and_ttl_days(tmp_path, use_dir, kwargs, expected_match):
    """prune_old_runs() fails fast on negative max_files or negative/non-finite ttl_days, even when runs_dir is None."""
    target = tmp_path if use_dir else None
    with pytest.raises(ValueError, match=expected_match):
        prune_old_runs(target, **kwargs)


def test_prune_accepts_zero_bounds_and_none_dir(tmp_path):
    """Zero max_files/ttl_days are valid boundary values and runs_dir=None is a no-op."""
    prune_old_runs(None, max_files=0, ttl_days=0.0)

    trace_file = tmp_path / '20240101_000000_abcd0000.jsonl'
    trace_file.write_text('{}\n')

    prune_old_runs(tmp_path, max_files=0, ttl_days=7)
    assert not trace_file.exists()
