"""Shared synchronization, event-emission, and I/O fault-injection helpers for Trace and TraceWriter tests."""
import os
import threading
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import pytest
from _testing import make_budget_limits

from det_spine import Budget, Finalization, Reply, TerminationReason, Trace
from det_spine.tools import ToolResult, ToolStatus


def emit_all_trace_events(trace: Trace) -> None:
    """Invoke every public Trace recording method once with minimal valid payloads."""
    budget = Budget(limits=make_budget_limits(max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    rep = Reply(text='ok', model='gpt-4o-mini', in_tokens=1, out_tokens=1, cost=0.0)

    trace.step(1, [{'role': 'user', 'content': 'hi'}], rep, budget, 10, system_prompt='sys')
    trace.tool(1, {'name': 'echo', 'arguments': {}}, ToolResult(status=ToolStatus.OK), 5)
    trace.postcondition(
        1,
        rule='must_be_ok',
        status='failed',
        attempt=1,
        retries=0,
        remaining_retries=4,
        note='retry',
        latency_ms=1,
        budget=budget,
    )
    trace.postcondition(
        2,
        rule='must_be_ok',
        status='passed',
        attempt=2,
        retries=1,
        remaining_retries=3,
        note='ok',
        latency_ms=1,
        budget=budget,
    )
    trace.postcondition_error(
        2,
        rule='must_be_ok',
        attempt=2,
        retries=1,
        remaining_retries=3,
        exc=RuntimeError('boom'),
        latency_ms=1,
        budget=budget,
    )
    trace.finalize(2, [{'role': 'user', 'content': 'hi'}], rep, budget, 12, system_prompt='sys')
    trace.error(1, 'llm_error', 'RuntimeError', 5, budget)
    trace.finish(TerminationReason.DONE, budget, 'ok', finalization=Finalization.NONE)


def _wait_until(
        predicate: Callable[[], bool],
        *,
        timeout: float = 5.0,
        message: str = 'Timed out',
) -> None:
    """Poll ``predicate`` until it returns True or fail the test after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail(message)


def _patch_jsonl_open(
        monkeypatch: pytest.MonkeyPatch,
        target_dir: Path,
        wrapper_factory: Callable[[Any, Path], Any],
) -> None:
    """Wrap append-mode opens of ``*.jsonl`` files in ``target_dir`` with ``wrapper_factory(fh, path)``."""
    real_open = Path.open

    def patched_open(self, mode='r', *args, **kwargs):
        fh = real_open(self, mode, *args, **kwargs)
        if mode == 'a' and self.parent == target_dir and self.suffix == '.jsonl':
            return wrapper_factory(fh, self)
        return fh

    monkeypatch.setattr(Path, 'open', patched_open)


def make_os_error(err_code: int) -> OSError:
    """Build a cross-platform OSError carrying ``err_code`` (e.g. ``errno.ENOSPC`` / ``errno.EIO``)."""
    return OSError(err_code, os.strerror(err_code))


class _FaultDirEntry:
    """``os.DirEntry`` proxy injecting deterministic ``stat()`` OSError faults."""

    def __init__(self, inner: os.DirEntry[Any], injector: '_IOFaultInjector') -> None:
        self._inner = inner
        self._injector = injector

    @property
    def name(self) -> Any:
        return self._inner.name

    @property
    def path(self) -> Any:
        return self._inner.path

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._inner.is_file(follow_symlinks=follow_symlinks)

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        err = self._injector._match_stat_fault(Path(self._inner.path))
        if err is not None:
            raise make_os_error(err)
        return self._inner.stat(follow_symlinks=follow_symlinks)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _FaultScandirIterator:
    """Context-managed ``os.scandir`` iterator proxy wrapping entries with :class:`_FaultDirEntry`."""

    def __init__(self, inner: Any, injector: '_IOFaultInjector') -> None:
        self._inner = inner
        self._injector = injector

    def __enter__(self) -> '_FaultScandirIterator':
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __iter__(self) -> '_FaultScandirIterator':
        return self

    def __next__(self) -> _FaultDirEntry:
        return _FaultDirEntry(next(self._inner), self._injector)

    def close(self) -> None:
        self._inner.close()


class _IOFaultInjector:
    """
    Thread-safe, cross-platform ``OSError`` fault injector scoped to one trace directory.

    Injects deterministic ``errno.ENOSPC`` / ``errno.EIO`` failures across ``Path.mkdir``, ``Path.open('a')``,
    ``fh.write``, ``fh.flush``, ``fh.close``, ``os.scandir``, ``stat``, and ``Path.unlink`` while tracking live
    handles to assert zero descriptor leaks on both POSIX and Windows.
    """

    def __init__(self, target_dir: Path) -> None:
        self._target_dir = target_dir
        self._lock = threading.Lock()
        self.open_handles: set[int] = set()
        self.closed_paths: list[Path] = []
        self.write_counts: dict[Path, int] = {}
        self.flush_counts: dict[Path, int] = {}

        self._mkdir_errno: int | None = None
        self._open_errno: int | None = None
        self._open_paths: set[Path] | None = None
        self._write_errno: int | None = None
        self._write_on_nth: int | None = None
        self._write_matching: str | None = None
        self._write_paths: set[Path] | None = None
        self._flush_errno: int | None = None
        self._flush_on_nth: int | None = None
        self._flush_paths: set[Path] | None = None
        self._close_errno: int | None = None
        self._close_paths: set[Path] | None = None
        self._scandir_errno: int | None = None
        self._stat_errno: int | None = None
        self._stat_paths: set[Path] | None = None
        self._unlink_errno: int | None = None
        self._unlink_paths: set[Path] | None = None

    def clear(self) -> None:
        """Disable all configured fault triggers so subsequent storage operations succeed."""
        with self._lock:
            self._mkdir_errno = None
            self._open_errno = None
            self._open_paths = None
            self._write_errno = None
            self._write_on_nth = None
            self._write_matching = None
            self._write_paths = None
            self._flush_errno = None
            self._flush_on_nth = None
            self._flush_paths = None
            self._close_errno = None
            self._close_paths = None
            self._scandir_errno = None
            self._stat_errno = None
            self._stat_paths = None
            self._unlink_errno = None
            self._unlink_paths = None

    def fail_on_mkdir(self, err_code: int) -> None:
        """Raise ``OSError(err_code)`` when creating ``target_dir``."""
        with self._lock:
            self._mkdir_errno = err_code

    def fail_on_open(self, err_code: int, *, paths: Collection[Path] | None = None) -> None:
        """Raise ``OSError(err_code)`` when opening ``*.jsonl`` files in append mode."""
        with self._lock:
            self._open_errno = err_code
            self._open_paths = set(paths) if paths is not None else None

    def fail_on_write(
            self,
            err_code: int,
            *,
            on_nth: int | None = None,
            matching: str | None = None,
            paths: Collection[Path] | None = None,
    ) -> None:
        """Raise ``OSError(err_code)`` on matching ``fh.write()`` calls (1-based ``on_nth`` per file)."""
        with self._lock:
            self._write_errno = err_code
            self._write_on_nth = on_nth
            self._write_matching = matching
            self._write_paths = set(paths) if paths is not None else None

    def fail_on_flush(
            self,
            err_code: int,
            *,
            on_nth: int | None = None,
            paths: Collection[Path] | None = None,
    ) -> None:
        """Raise ``OSError(err_code)`` on matching ``fh.flush()`` calls (1-based ``on_nth`` per file)."""
        with self._lock:
            self._flush_errno = err_code
            self._flush_on_nth = on_nth
            self._flush_paths = set(paths) if paths is not None else None

    def fail_on_close(self, err_code: int, *, paths: Collection[Path] | None = None) -> None:
        """Raise ``OSError(err_code)`` on ``fh.close()`` after closing the underlying handle."""
        with self._lock:
            self._close_errno = err_code
            self._close_paths = set(paths) if paths is not None else None

    def fail_on_scandir(self, err_code: int) -> None:
        """Raise ``OSError(err_code)`` when scanning ``target_dir`` via ``os.scandir``."""
        with self._lock:
            self._scandir_errno = err_code

    def fail_on_stat(self, err_code: int, *, paths: Collection[Path] | None = None) -> None:
        """Raise ``OSError(err_code)`` on ``Path.stat()`` / ``DirEntry.stat()`` in ``target_dir``."""
        with self._lock:
            self._stat_errno = err_code
            self._stat_paths = set(paths) if paths is not None else None

    def fail_on_unlink(self, err_code: int, *, paths: Collection[Path] | None = None) -> None:
        """Raise ``OSError(err_code)`` on ``Path.unlink()`` for ``*.jsonl`` files in ``target_dir``."""
        with self._lock:
            self._unlink_errno = err_code
            self._unlink_paths = set(paths) if paths is not None else None

    def _match_mkdir_fault(self) -> int | None:
        with self._lock:
            return self._mkdir_errno

    def _match_open_fault(self, path: Path) -> int | None:
        with self._lock:
            if self._open_errno is None:
                return None
            if self._open_paths is not None and path not in self._open_paths:
                return None
            return self._open_errno

    def _match_write_fault(self, path: Path, data: str) -> int | None:
        with self._lock:
            count = self.write_counts.get(path, 0) + 1
            self.write_counts[path] = count
            if self._write_errno is None:
                return None
            if self._write_paths is not None and path not in self._write_paths:
                return None
            if self._write_on_nth is not None and count != self._write_on_nth:
                return None
            if self._write_matching is not None and self._write_matching not in data:
                return None
            return self._write_errno

    def _match_flush_fault(self, path: Path) -> int | None:
        with self._lock:
            count = self.flush_counts.get(path, 0) + 1
            self.flush_counts[path] = count
            if self._flush_errno is None:
                return None
            if self._flush_paths is not None and path not in self._flush_paths:
                return None
            if self._flush_on_nth is not None and count != self._flush_on_nth:
                return None
            return self._flush_errno

    def _match_close_fault(self, path: Path) -> int | None:
        with self._lock:
            if self._close_errno is None:
                return None
            if self._close_paths is not None and path not in self._close_paths:
                return None
            return self._close_errno

    def _match_scandir_fault(self) -> int | None:
        with self._lock:
            return self._scandir_errno

    def _has_stat_fault(self) -> bool:
        with self._lock:
            return self._stat_errno is not None

    def _match_stat_fault(self, path: Path) -> int | None:
        with self._lock:
            if self._stat_errno is None:
                return None
            if self._stat_paths is not None and path not in self._stat_paths:
                return None
            return self._stat_errno

    def _match_unlink_fault(self, path: Path) -> int | None:
        with self._lock:
            if self._unlink_errno is None:
                return None
            if self._unlink_paths is not None and path not in self._unlink_paths:
                return None
            return self._unlink_errno

    def _wrap_handle(self, inner: Any, path: Path) -> Any:
        injector = self
        handle_id = id(inner)
        with self._lock:
            self.open_handles.add(handle_id)

        class _FaultHandle:
            def write(self, data: str) -> int:
                err = injector._match_write_fault(path, data)
                if err is not None:
                    raise make_os_error(err)
                return inner.write(data)

            def flush(self) -> None:
                err = injector._match_flush_fault(path)
                if err is not None:
                    raise make_os_error(err)
                inner.flush()

            def close(self) -> None:
                try:
                    inner.close()
                finally:
                    with injector._lock:
                        injector.open_handles.discard(handle_id)
                        injector.closed_paths.append(path)
                err = injector._match_close_fault(path)
                if err is not None:
                    raise make_os_error(err)

        return _FaultHandle()


@pytest.fixture
def install_io_fault_injector(monkeypatch: pytest.MonkeyPatch):
    """Install a cross-platform :class:`_IOFaultInjector` scoped to ``target_dir`` and clear it on teardown."""
    injectors: list[_IOFaultInjector] = []

    def _install(target_dir: Path) -> _IOFaultInjector:
        injector = _IOFaultInjector(target_dir)
        injectors.append(injector)

        real_open = Path.open
        real_mkdir = Path.mkdir
        real_stat = Path.stat
        real_unlink = Path.unlink
        real_scandir = os.scandir

        def _patched_open(path_self: Path, mode: str = 'r', *args: Any, **kwargs: Any) -> Any:
            if mode == 'a' and path_self.parent == target_dir and path_self.suffix == '.jsonl':
                err = injector._match_open_fault(path_self)
                if err is not None:
                    raise make_os_error(err)
                fh = real_open(path_self, mode, *args, **kwargs)
                return injector._wrap_handle(fh, path_self)
            return real_open(path_self, mode, *args, **kwargs)

        def _patched_mkdir(path_self: Path, *args: Any, **kwargs: Any) -> None:
            if path_self == target_dir:
                err = injector._match_mkdir_fault()
                if err is not None:
                    raise make_os_error(err)
            real_mkdir(path_self, *args, **kwargs)

        def _patched_stat(path_self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
            if path_self.parent == target_dir and path_self.suffix == '.jsonl':
                err = injector._match_stat_fault(path_self)
                if err is not None:
                    raise make_os_error(err)
            return real_stat(path_self, *args, **kwargs)

        def _patched_unlink(path_self: Path, missing_ok: bool = False) -> None:
            if path_self.parent == target_dir and path_self.suffix == '.jsonl':
                err = injector._match_unlink_fault(path_self)
                if err is not None:
                    raise make_os_error(err)
            real_unlink(path_self, missing_ok=missing_ok)

        def _patched_scandir(path: Any = '.') -> Any:
            is_target = False
            if path is not None:
                try:
                    is_target = Path(os.fspath(path)) == target_dir
                except TypeError:
                    is_target = False
            if is_target:
                err = injector._match_scandir_fault()
                if err is not None:
                    raise make_os_error(err)
                raw_it = real_scandir(path)
                if injector._has_stat_fault():
                    return _FaultScandirIterator(raw_it, injector)
                return raw_it
            return real_scandir(path)

        monkeypatch.setattr(Path, 'open', _patched_open)
        monkeypatch.setattr(Path, 'mkdir', _patched_mkdir)
        monkeypatch.setattr(Path, 'stat', _patched_stat)
        monkeypatch.setattr(Path, 'unlink', _patched_unlink)
        monkeypatch.setattr(os, 'scandir', _patched_scandir)
        return injector

    yield _install

    for injector in injectors:
        injector.clear()


class _WriteGate:
    """Reusable write-blocking gate for ``*.jsonl`` handles opened by :class:`TraceWriter`."""

    def __init__(
            self,
            *,
            once: bool = False,
            armed: bool = True,
            on_write: Callable[[Path, str], None] | None = None,
    ) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._once = once
        self._armed = armed
        self._blocked_once = False
        self._on_write = on_write

    def arm(self) -> None:
        """Reset gate events and block subsequent ``write()`` calls until :meth:`disarm`."""
        self.entered.clear()
        self.release.clear()
        self._armed = True

    def disarm(self) -> None:
        """Stop blocking future ``write()`` calls and unblock any currently waiting writer."""
        self._armed = False
        self.release.set()

    def wrap(self, inner: Any, path: Path) -> Any:
        """Wrap ``inner`` file handle so ``write()`` blocks according to the gate state."""
        gate = self

        class _GatedHandle:
            def write(self, data: str) -> int:
                if gate._armed and (not gate._once or not gate._blocked_once):
                    if gate._once:
                        gate._blocked_once = True
                    gate.entered.set()
                    gate.release.wait(timeout=5.0)
                if gate._on_write is not None:
                    gate._on_write(path, data)
                return inner.write(data)

            def flush(self) -> None:
                inner.flush()

            def close(self) -> None:
                inner.close()

        return _GatedHandle()


@pytest.fixture
def install_write_gate(monkeypatch: pytest.MonkeyPatch):
    """Install a :class:`_WriteGate` on append-mode ``*.jsonl`` opens and auto-release on teardown."""
    gates: list[_WriteGate] = []

    def _install(
            target_dir: Path,
            *,
            once: bool = False,
            armed: bool = True,
            on_write: Callable[[Path, str], None] | None = None,
    ) -> _WriteGate:
        gate = _WriteGate(once=once, armed=armed, on_write=on_write)
        gates.append(gate)
        _patch_jsonl_open(monkeypatch, target_dir, gate.wrap)
        return gate

    yield _install

    for gate in gates:
        gate.disarm()
