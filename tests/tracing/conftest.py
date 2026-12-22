"""Shared synchronization, event-emission, and I/O interception helpers for Trace and TraceWriter tests."""
import threading
import time
from collections.abc import Callable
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
