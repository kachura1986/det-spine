"""Unit, property-based, and stress tests for ToolConcurrencyGate in det_spine.runtime.gate."""
import asyncio
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from det_spine.runtime.gate import ToolConcurrencyGate as GateToolConcurrencyGate
from det_spine.runtime.toolset import ToolConcurrencyGate


def test_tool_concurrency_gate_reexport_identity() -> None:
    """det_spine.runtime.toolset.ToolConcurrencyGate is the same object as det_spine.runtime.gate.ToolConcurrencyGate."""
    assert ToolConcurrencyGate is GateToolConcurrencyGate


@pytest.mark.parametrize('bad_limit', [0, -1, True, False], ids=['zero', 'neg', 'true', 'false'])
def test_tool_concurrency_gate_rejects_invalid_max_concurrent(bad_limit: Any) -> None:
    """ToolConcurrencyGate fails fast on non-positive or bool max_concurrent."""
    with pytest.raises(ValueError, match='max_concurrent'):
        ToolConcurrencyGate(bad_limit)


async def test_tool_concurrency_gate_writer_preference_and_cancelled_exclusive_waiter() -> None:
    """An exclusive waiter blocks new safe callers, and cancelling it wakes queued safe callers without deadlock."""
    gate = ToolConcurrencyGate(max_concurrent=2)
    safe1_entered = asyncio.Event()
    safe1_release = asyncio.Event()
    safe2_entered = asyncio.Event()

    async def _safe1() -> None:
        async with gate.slot(concurrency_safe=True):
            safe1_entered.set()
            await safe1_release.wait()

    async def _exclusive() -> None:
        async with gate.slot(concurrency_safe=False):
            await asyncio.sleep(0)

    async def _safe2() -> None:
        async with gate.slot(concurrency_safe=True):
            safe2_entered.set()

    t_safe1 = asyncio.create_task(_safe1())
    await asyncio.wait_for(safe1_entered.wait(), timeout=2.0)

    t_excl = asyncio.create_task(_exclusive())
    await asyncio.sleep(0)
    assert gate._exclusive_waiters == 1

    # Despite active_safe (1) < max_concurrent (2), safe2 must wait behind the exclusive waiter.
    t_safe2 = asyncio.create_task(_safe2())
    await asyncio.sleep(0.02)
    assert not safe2_entered.is_set()

    # Cancelling the waiting exclusive caller decrements _exclusive_waiters and wakes safe2 immediately.
    t_excl.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_excl

    await asyncio.wait_for(safe2_entered.wait(), timeout=2.0)
    await asyncio.wait_for(t_safe2, timeout=2.0)

    safe1_release.set()
    await asyncio.wait_for(t_safe1, timeout=2.0)

    assert gate._active_safe == 0
    assert gate._exclusive_active is False
    assert gate._exclusive_waiters == 0


@pytest.mark.invariant
@settings(max_examples=80, deadline=2000)
@given(
    max_concurrent=st.integers(min_value=1, max_value=6),
    schedule=st.lists(
        st.tuples(
            st.booleans(),  # concurrency_safe
            st.integers(min_value=0, max_value=3),  # yields inside slot
            st.sampled_from(['none', 'cancel_early', 'cancel_late']),
        ),
        min_size=1,
        max_size=18,
    ),
)
def test_property_tool_concurrency_gate_invariants_and_no_deadlocks(
        max_concurrent: int,
        schedule: list[tuple[bool, int, str]],
) -> None:
    """Under arbitrary safe/unsafe schedules and CancelledError injections, RW invariants hold and no deadlocks occur."""

    async def _run_schedule() -> None:
        gate = ToolConcurrencyGate(max_concurrent=max_concurrent)
        active_safe = 0
        active_exclusive = 0

        def _assert_invariant() -> None:
            assert (active_exclusive == 1 and active_safe == 0) or (
                    active_exclusive == 0 and 0 <= active_safe <= max_concurrent
            )
            assert (gate._exclusive_active and gate._active_safe == 0) or (
                    not gate._exclusive_active and 0 <= gate._active_safe <= max_concurrent
            )

        async def _worker(is_safe: bool, yields: int) -> None:
            nonlocal active_safe, active_exclusive
            async with gate.slot(concurrency_safe=is_safe):
                if is_safe:
                    active_safe += 1
                else:
                    active_exclusive += 1
                try:
                    _assert_invariant()
                    for _ in range(yields):
                        await asyncio.sleep(0)
                        _assert_invariant()
                finally:
                    if is_safe:
                        active_safe -= 1
                    else:
                        active_exclusive -= 1
                    _assert_invariant()

        tasks: list[tuple[asyncio.Task[None], str]] = []
        for is_safe, yields, cancel_mode in schedule:
            tasks.append((asyncio.create_task(_worker(is_safe, yields)), cancel_mode))

        # Inject early cancellations (often while tasks are queued in Condition.wait_for)
        await asyncio.sleep(0)
        for task, cancel_mode in tasks:
            if cancel_mode == 'cancel_early' and not task.done():
                task.cancel()

        # Inject late cancellations (often while tasks are active inside the slot)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        for task, cancel_mode in tasks:
            if cancel_mode == 'cancel_late' and not task.done():
                task.cancel()

        outcomes = await asyncio.wait_for(
            asyncio.gather(*(task for task, _ in tasks), return_exceptions=True),
            timeout=5.0,
        )
        for (_, cancel_mode), outcome in zip(tasks, outcomes):
            if cancel_mode == 'none':
                assert outcome is None
            else:
                assert outcome is None or isinstance(outcome, asyncio.CancelledError)

        assert active_safe == 0
        assert active_exclusive == 0
        assert gate._active_safe == 0
        assert gate._exclusive_active is False
        assert gate._exclusive_waiters == 0

        # Final liveness probe: both shared and exclusive slots remain acquirable after cancellations.
        async with gate.slot(concurrency_safe=False):
            assert gate._exclusive_active is True
        async with gate.slot(concurrency_safe=True):
            assert gate._active_safe == 1

    asyncio.run(_run_schedule())


@pytest.mark.stress
async def test_tool_concurrency_gate_high_contention_stress() -> None:
    """High-contention mixed stress test across 120 concurrent safe/unsafe callers preserves RW invariants without deadlocks."""
    max_concurrent = 4
    gate = ToolConcurrencyGate(max_concurrent=max_concurrent)
    active_safe = 0
    active_exclusive = 0
    peak_safe = 0
    completed = 0

    async def _worker(idx: int) -> None:
        nonlocal active_safe, active_exclusive, peak_safe, completed
        is_safe = idx % 5 != 0
        async with gate.slot(concurrency_safe=is_safe):
            if is_safe:
                active_safe += 1
                peak_safe = max(peak_safe, active_safe)
            else:
                active_exclusive += 1
            try:
                assert (active_exclusive == 1 and active_safe == 0) or (
                        active_exclusive == 0 and active_safe <= max_concurrent
                )
                await asyncio.sleep(0.001)
            finally:
                if is_safe:
                    active_safe -= 1
                else:
                    active_exclusive -= 1
                completed += 1

    tasks = [asyncio.create_task(_worker(i)) for i in range(120)]
    await asyncio.sleep(0.003)
    cancelled_indices = {i for i in range(0, 120, 11)}
    for idx in cancelled_indices:
        if not tasks[idx].done():
            tasks[idx].cancel()

    outcomes = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)
    for idx, outcome in enumerate(outcomes):
        if idx in cancelled_indices:
            assert outcome is None or isinstance(outcome, asyncio.CancelledError)
        else:
            assert outcome is None

    assert peak_safe > 1
    assert peak_safe <= max_concurrent
    assert completed >= 120 - len(cancelled_indices)
    assert gate._active_safe == 0
    assert gate._exclusive_active is False
    assert gate._exclusive_waiters == 0
