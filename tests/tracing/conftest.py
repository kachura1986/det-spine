"""Pytest fixtures for write-gating and cross-platform I/O fault injection in TraceWriter tests."""
import glob
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from tracing._io_faults import (
    _FaultScandirIterator,
    _IOFaultInjector,
    _JsonlOpenDispatcher,
    _resolve_path,
    _WriteGate,
    make_os_error,
)


@pytest.fixture
def _jsonl_open_dispatcher(monkeypatch: pytest.MonkeyPatch) -> _JsonlOpenDispatcher:
    """Install one unified ``Path.open`` dispatcher shared across write-gate and fault-injector fixtures."""
    return _JsonlOpenDispatcher(monkeypatch)


@pytest.fixture
def install_io_fault_injector(
        monkeypatch: pytest.MonkeyPatch,
        _jsonl_open_dispatcher: _JsonlOpenDispatcher,
) -> Iterator[Callable[[Path], _IOFaultInjector]]:
    """Install a cross-platform :class:`_IOFaultInjector` scoped to ``target_dir`` and clear it on teardown."""
    injectors: list[_IOFaultInjector] = []
    fs_patched = False

    def _install(target_dir: Path) -> _IOFaultInjector:
        nonlocal fs_patched
        injector = _IOFaultInjector(target_dir)
        injectors.append(injector)
        _jsonl_open_dispatcher.add_fault_injector(injector)

        if not fs_patched:
            fs_patched = True
            real_mkdir = Path.mkdir
            real_stat = Path.stat
            real_unlink = Path.unlink
            real_scandir = os.scandir

            def _patched_mkdir(path_self: Path, *args: Any, **kwargs: Any) -> None:
                resolved = _resolve_path(path_self)
                for active in injectors:
                    if active.target_dir == resolved:
                        err = active.match_mkdir_fault()
                        if err is not None:
                            raise make_os_error(err)
                real_mkdir(path_self, *args, **kwargs)

            def _patched_stat(path_self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
                if path_self.suffix == '.jsonl':
                    resolved_parent = _resolve_path(path_self.parent)
                    for active in injectors:
                        if active.target_dir == resolved_parent:
                            err = active.match_stat_fault(path_self)
                            if err is not None:
                                raise make_os_error(err)
                return real_stat(path_self, *args, **kwargs)

            def _patched_unlink(path_self: Path, missing_ok: bool = False) -> None:
                if path_self.suffix == '.jsonl':
                    resolved_parent = _resolve_path(path_self.parent)
                    for active in injectors:
                        if active.target_dir == resolved_parent:
                            err = active.match_unlink_fault(path_self)
                            if err is not None:
                                raise make_os_error(err)
                real_unlink(path_self, missing_ok=missing_ok)

            def _patched_scandir(path: Any = '.') -> Any:
                resolved_path: Path | None = None
                if path is not None:
                    try:
                        resolved_path = _resolve_path(Path(os.fspath(path)))
                    except TypeError:
                        resolved_path = None
                if resolved_path is not None:
                    for active in injectors:
                        if active.target_dir == resolved_path:
                            err = active.match_scandir_fault()
                            if err is not None:
                                raise make_os_error(err)
                            raw_it = real_scandir(path)
                            if active.has_stat_fault():
                                return _FaultScandirIterator(raw_it, active)
                            return raw_it
                return real_scandir(path)

            monkeypatch.setattr(Path, 'mkdir', _patched_mkdir)
            monkeypatch.setattr(Path, 'stat', _patched_stat)
            monkeypatch.setattr(Path, 'unlink', _patched_unlink)
            monkeypatch.setattr(os, 'scandir', _patched_scandir)
            # Python 3.13's Path.glob() delegates to glob._StringGlobber, which binds
            # scandir = staticmethod(os.scandir) at glob import time.
            string_globber = getattr(glob, '_StringGlobber', None)
            if isinstance(string_globber, type) and getattr(string_globber, 'scandir', None) is real_scandir:
                monkeypatch.setattr(string_globber, 'scandir', staticmethod(_patched_scandir))

        return injector

    yield _install

    for injector in injectors:
        injector.clear()


@pytest.fixture
def install_write_gate(
        _jsonl_open_dispatcher: _JsonlOpenDispatcher,
) -> Iterator[Callable[..., _WriteGate]]:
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
        _jsonl_open_dispatcher.add_write_gate(target_dir, gate)
        return gate

    yield _install

    for gate in gates:
        gate.disarm()
