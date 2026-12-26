import logging
import os
import time
from collections.abc import Container
from pathlib import Path
from typing import Final

from .._utils import validate_non_negative_finite_number, validate_non_negative_int

logger = logging.getLogger(__name__)

# Per-run disk bound: once exceeded, further records are dropped after one `truncated_at_bytes` marker
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_TRACE_FILES = 500
TRACE_TTL_DAYS = 7

_SECONDS_PER_DAY: Final[int] = 86_400


def validate_retention_limits(*, max_files: int | None, ttl_days: float | None) -> None:
    """
    Validate optional file-count and age retention bounds.

    Raises:
        ValueError: If ``max_files`` is not a non-negative ``int`` or ``ttl_days`` is not a non-negative finite number.
    """
    if max_files is not None:
        validate_non_negative_int(max_files, label='max_files')
    if ttl_days is not None:
        validate_non_negative_finite_number(ttl_days, label='ttl_days')


class RetentionIndex:
    """
    Worker-owned ``st_mtime``-ordered index of ``*.jsonl`` trace files in ``runs_dir``.

    CONTRACT: owned exclusively by the single ``TraceWriter`` worker thread (not thread-safe).
    Seeds lazily via ``os.scandir`` on the first opened run (retrying on subsequent opens/closes if a
    transient ``OSError`` prevented seeding), maintains oldest-first insertion order on run open/close,
    retains entries whose ``unlink()`` fails with a non-``FileNotFoundError`` ``OSError`` for retry on
    subsequent evictions, and never unlinks files whose ``run_id`` is currently open in ``open_runs``.
    """

    def __init__(
            self,
            runs_dir: Path,
            *,
            max_files: int | None = MAX_TRACE_FILES,
            ttl_days: float | None = TRACE_TTL_DAYS,
    ) -> None:
        validate_retention_limits(max_files=max_files, ttl_days=ttl_days)
        self._runs_dir = runs_dir
        self._max_files = max_files
        self._ttl_days = ttl_days
        self._known_files: dict[str, tuple[Path, float]] = {}
        self._seeded = False
        self._error_warned = False

    def _warn_retention_error_once(self) -> None:
        """Log a single WARNING with traceback on the first retention OSError while staying fail-open."""
        if self._error_warned:
            return
        self._error_warned = True
        logger.warning(
            'Trace retention operation failed; continuing without pruning',
            exc_info=True,
            extra={'error_code': 'trace_retention_failed'},
        )

    @property
    def enabled(self) -> bool:
        """True when at least one retention bound (count or age) is configured."""
        return self._max_files is not None or self._ttl_days is not None

    def reset(self) -> None:
        """Clear cached entries and mark the index unseeded (e.g. after recreating ``runs_dir``)."""
        self._known_files.clear()
        self._seeded = False

    def _seed(self) -> bool:
        """Scan ``runs_dir`` for existing ``*.jsonl`` files and merge them into ``_known_files`` oldest-first."""
        entries: list[tuple[str, Path, float]] = []
        try:
            with os.scandir(self._runs_dir) as it:
                for entry in it:
                    if not entry.name.endswith('.jsonl'):
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        mtime = entry.stat().st_mtime
                    except FileNotFoundError:
                        continue
                    except OSError:
                        self._warn_retention_error_once()
                        continue
                    entries.append((entry.name.removesuffix('.jsonl'), Path(entry.path), mtime))
        except FileNotFoundError:
            return True
        except OSError:
            self._warn_retention_error_once()
            return False

        merged: dict[str, tuple[Path, float]] = {
            stem: (path, mtime)
            for stem, path, mtime in entries
        }
        # Preserve runs tracked in memory while earlier _seed() attempts failed
        merged.update(self._known_files)
        self._known_files = dict(sorted(merged.items(), key=lambda item: item[1][1]))
        return True

    def evict_stale(self, open_runs: Container[str]) -> None:
        """Evict closed trace files exceeding ``max_files`` or older than ``ttl_days``."""
        if not self.enabled:
            return

        cutoff = (time.time() - self._ttl_days * _SECONDS_PER_DAY) if self._ttl_days is not None else None
        remaining = len(self._known_files)
        to_remove: list[tuple[str, Path]] = []

        for stem, (path, mtime) in self._known_files.items():
            if stem in open_runs:
                continue
            over_count = self._max_files is not None and remaining > self._max_files
            expired = cutoff is not None and mtime < cutoff
            if over_count or expired:
                to_remove.append((stem, path))
                remaining -= 1
            else:
                break

        for stem, path in to_remove:
            try:
                path.unlink()
            except FileNotFoundError:
                self._known_files.pop(stem, None)
            except OSError:
                self._warn_retention_error_once()
            else:
                self._known_files.pop(stem, None)

    def record_open(self, run_id: str, path: Path, open_runs: Container[str]) -> None:
        """Seed the index if needed, register a newly opened trace file, and evict stale closed files."""
        if not self.enabled:
            return

        if not self._seeded:
            self._seeded = self._seed()

        self._known_files.pop(run_id, None)
        self._known_files[run_id] = (path, time.time())
        self.evict_stale(open_runs)

    def record_close(self, run_id: str, open_runs: Container[str]) -> None:
        """Seed the index if needed, refresh ``run_id`` timestamp on close, and evict stale closed files."""
        if not self.enabled:
            return

        if not self._seeded:
            self._seeded = self._seed()

        existing = self._known_files.pop(run_id, None)
        if existing is not None:
            self._known_files[run_id] = (existing[0], time.time())
        self.evict_stale(open_runs)


def prune_old_runs(runs_dir: Path | None, *, max_files: int | None = None, ttl_days: float | None = None) -> None:
    """
    Keep only the most recent ``max_files`` trace files and drop files older than ``ttl_days``.

    CONTRACT: standalone maintenance utility for offline cleanup and multi-process deployments; best-effort (swallows
    ``OSError`` on directory scan, concurrent file removal, or Windows ``PermissionError`` on open files); TTL uses
    ``st_mtime`` rather than ``run_id`` and is unsynchronized across processes. On POSIX, ``unlink()`` can remove
    directory entries for files still open in :class:`~det_spine.tracing.writer.TraceWriter`, so keep ``max_files``
    well above peak concurrency when running out-of-band.

    Args:
        runs_dir: Directory containing ``*.jsonl`` trace files. ``None`` is a no-op.
        max_files: Maximum number of most recent files to retain; defaults to ``MAX_TRACE_FILES``.
        ttl_days: Retention window in days; defaults to ``TRACE_TTL_DAYS``.

    Raises:
        ValueError: If ``max_files`` is not a non-negative ``int`` or ``ttl_days`` is not a non-negative finite number.
    """
    effective_max_files = MAX_TRACE_FILES if max_files is None else max_files
    effective_ttl_days = TRACE_TTL_DAYS if ttl_days is None else ttl_days
    validate_retention_limits(max_files=effective_max_files, ttl_days=effective_ttl_days)

    if runs_dir is None:
        return

    try:
        candidates = list(runs_dir.glob('*.jsonl'))
    except OSError:
        return

    entries: list[tuple[Path, float]] = []
    for path in candidates:
        try:
            entries.append((path, path.stat().st_mtime))
        except OSError:
            # Skip files removed concurrently (FileNotFoundError) or inaccessible
            continue

    entries.sort(key=lambda item: item[1], reverse=True)

    cutoff = time.time() - effective_ttl_days * _SECONDS_PER_DAY

    for i, (stale, mtime) in enumerate(entries):
        if i >= effective_max_files or mtime < cutoff:
            try:
                stale.unlink()
            except OSError:
                pass
