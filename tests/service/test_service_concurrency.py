"""Tests for AgentService semaphore concurrency limiting, queue timeouts, and two-level slot acquisition."""
import asyncio
import contextlib
from collections.abc import Callable
from typing import Literal

import pytest
from _testing import FakeRunner, assert_free_slots, make_budget_limits, make_pydantic_runner, user_msg
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import AgentPolicy, AgentResult, TerminationReason
from det_spine.service import AgentQueueTimeoutError, AgentService


class _TrackingSemaphore(asyncio.Semaphore):
    """Semaphore signaling an ``asyncio.Event`` whenever a caller finishes ``acquire()``."""

    def __init__(self, value: int = 1) -> None:
        super().__init__(value)
        self.acquired = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        res = await super().acquire()
        self.acquired.set()
        return res


async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 2.0) -> None:
    """Wait until ``predicate()`` becomes True within ``timeout`` seconds."""
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.001)


# ---------------------------------------------------------------------------
# Global semaphore limiting, budget start timing & queue timeouts
# ---------------------------------------------------------------------------

async def test_semaphore_limits_concurrent_runs(service_kwargs):
    """With Semaphore(2), at most 2 of 4 runs execute simultaneously; the rest queue."""
    concurrent = 0
    peak = 0
    gate = asyncio.Event()
    two_entered = asyncio.Event()

    async def _hook(*args, **kwargs):
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        if concurrent == 2:
            two_entered.set()
        try:
            await gate.wait()
        finally:
            concurrent -= 1

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(2)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore)

    tasks = [
        asyncio.create_task(service.run([user_msg()]))
        for _ in range(4)
    ]

    # Deterministically wait until two runs are inside runner.run().
    await asyncio.wait_for(two_entered.wait(), timeout=5.0)
    assert peak == 2

    gate.set()
    await asyncio.gather(*tasks)

    # Peak stayed at 2 across the whole lifetime.
    assert peak == 2


async def test_queue_wait_not_counted_in_budget(service_kwargs):
    """Budget.started is captured at slot acquisition, not at run() entry.

    Capturing it before the semaphore would burn the 0.35s limit on the 0.5s queue wait
    and terminate the run with BUDGET_TIME instead of DONE_UNVERIFIED.
    """
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    call_num = 0

    async def _gated_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_num
        del messages, info
        call_num += 1
        current = call_num
        if current == 1:
            first_entered.set()
            await release_first.wait()
        return ModelResponse(
            parts=[TextPart(content=f"done-{current}")],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    runner = make_pydantic_runner(
        model=FunctionModel(_gated_handler, model_name="fake-gated"),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=1,
    )
    semaphore = asyncio.Semaphore(1)
    # Use the 10s default budget for the slot-holding run so it stays alive across the full 0.5s wait.
    holder_service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
    )
    service = AgentService(
        **{
            **service_kwargs,
            "runner": runner,
            "budget_limits": make_budget_limits(max_steps=1, max_seconds=0.35, max_tokens=1000, max_cost=0),
        },
        semaphore=semaphore,
    )

    # First run holds the slot while its LLM call is blocked.
    first = asyncio.create_task(holder_service.run([user_msg()]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    # Second run queues on the semaphore; the 0.5s wait exceeds its 0.35s max_seconds budget.
    second = asyncio.create_task(service.run([user_msg()]))

    await asyncio.sleep(0.5)
    release_first.set()

    first_res, second_res = await asyncio.gather(first, second)

    assert first_res.reason == TerminationReason.DONE_UNVERIFIED
    assert first_res.answer == "done-1"
    assert second_res.reason == TerminationReason.DONE_UNVERIFIED
    assert second_res.answer == "done-2"


async def test_queue_timeout_raises_and_does_not_leak_slot(service_kwargs):
    """Timing out while waiting for a slot raises AgentQueueTimeoutError without corrupting semaphore capacity."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()

    async def _hook(*args, **kwargs):
        first_entered.set()
        await gate.wait()

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=0.05)

    first = asyncio.create_task(service.run([user_msg(content="first")]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    with pytest.raises(AgentQueueTimeoutError, match="Timed out waiting for a free agent slot"):
        await service.run([user_msg(content="timed_out")])

    assert len(runner.calls) == 1
    assert semaphore.locked() is True

    gate.set()
    await first

    await assert_free_slots(semaphore, 1)


async def test_queued_run_succeeds_when_slot_frees_before_timeout(service_kwargs):
    """A queued run completes normally when the slot frees within queue_timeout_seconds (no false timeout)."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()

    async def _hook(*args, **kwargs):
        first_entered.set()
        await gate.wait()

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=1.0)

    first = asyncio.create_task(service.run([user_msg(content="first")]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    second = asyncio.create_task(service.run([user_msg(content="second")]))
    await asyncio.sleep(0.02)
    gate.set()

    first_res, second_res = await asyncio.gather(first, second)

    assert first_res.answer == "ok"
    assert second_res.answer == "ok"
    await assert_free_slots(semaphore, 1)


async def test_queue_timeout_does_not_abort_running_task(service_kwargs):
    """queue_timeout_seconds bounds only semaphore acquisition, not runner execution once acquired."""

    async def _hook(*args, **kwargs):
        await asyncio.sleep(0.12)

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=0.05)

    result = await service.run([user_msg()])

    assert result.answer == "ok"
    await assert_free_slots(semaphore, 1)


async def test_queue_timeout_storm_preserves_semaphore_balance(service_kwargs):
    """50 concurrent requests with queue_timeout=0.05 must not leak or over-release semaphore permits."""
    total_requests = 50
    max_concurrent = 4
    expected_timeouts = total_requests - max_concurrent
    active = 0
    timed_out_count = 0
    all_slots_taken = asyncio.Event()
    all_queued_timed_out = asyncio.Event()
    release_active = asyncio.Event()

    async def _hook(*args, **kwargs):
        nonlocal active
        try:
            active += 1
            if active == max_concurrent:
                all_slots_taken.set()
            await release_active.wait()
        finally:
            active -= 1

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(max_concurrent)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
    )

    def _on_task_done(task: asyncio.Task[AgentResult]) -> None:
        nonlocal timed_out_count
        if not task.cancelled() and isinstance(task.exception(), AgentQueueTimeoutError):
            timed_out_count += 1
            if timed_out_count == expected_timeouts:
                all_queued_timed_out.set()

    tasks = [asyncio.create_task(service.run([user_msg(content=f"req-{i}")])) for i in range(total_requests)]
    for task in tasks:
        task.add_done_callback(_on_task_done)

    try:
        await asyncio.wait_for(all_slots_taken.wait(), timeout=5.0)
        # Wait deterministically until all 46 queued tasks finish with AgentQueueTimeoutError before releasing slots.
        await asyncio.wait_for(all_queued_timed_out.wait(), timeout=5.0)
    finally:
        release_active.set()

    outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    succeeded = [r for r in outcomes if isinstance(r, AgentResult)]
    timed_out = [r for r in outcomes if isinstance(r, AgentQueueTimeoutError)]

    assert len(succeeded) == max_concurrent
    assert len(timed_out) == expected_timeouts
    await assert_free_slots(semaphore, max_concurrent)


# ---------------------------------------------------------------------------
# Two-level concurrency: agent_semaphore -> global semaphore
# ---------------------------------------------------------------------------

async def test_agent_semaphore_prevents_slow_agent_from_starving_global_pool(service_kwargs):
    """Queued runs on a slow agent wait on agent_semaphore without consuming global semaphore slots."""
    global_sem = asyncio.Semaphore(2)
    slow_sem = asyncio.Semaphore(1)

    slow_entered = asyncio.Event()
    release_slow = asyncio.Event()
    slow_in_flight = 0
    slow_peak = 0

    async def _slow_hook(*args, **kwargs):
        nonlocal slow_in_flight, slow_peak
        slow_in_flight += 1
        slow_peak = max(slow_peak, slow_in_flight)
        slow_entered.set()
        try:
            await release_slow.wait()
        finally:
            slow_in_flight -= 1

    slow_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner(_slow_hook)},
        semaphore=global_sem,
        agent_semaphore=slow_sem,
    )
    fast_runner = FakeRunner()
    fast_service = AgentService(
        **{**service_kwargs, "runner": fast_runner},
        semaphore=global_sem,
    )

    # Launch 3 slow runs: 1 executes, 2 queue on slow_sem without touching the 2nd global slot.
    slow_tasks = [asyncio.create_task(slow_service.run([user_msg(f"slow-{i}")])) for i in range(3)]
    await asyncio.wait_for(slow_entered.wait(), timeout=5.0)
    await asyncio.sleep(0.02)

    assert slow_in_flight == 1
    assert slow_sem.locked() is True
    assert global_sem.locked() is False

    # Fast agent must run immediately using the remaining global slot.
    fast_res = await asyncio.wait_for(fast_service.run([user_msg("fast")]), timeout=1.0)
    assert fast_res.answer == "ok"
    assert len(fast_runner.calls) == 1

    release_slow.set()
    await asyncio.gather(*slow_tasks)

    assert slow_peak == 1
    await assert_free_slots(slow_sem, 1)
    await assert_free_slots(global_sem, 2)


async def test_agent_semaphore_rolls_back_on_global_queue_timeout_and_cancellation(service_kwargs):
    """Timeout or cancellation while waiting on global semaphore releases the already-acquired agent_semaphore."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    runner = FakeRunner()

    timed_service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=0.05,
    )
    cancellable_service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=None,
    )

    await global_sem.acquire()
    try:
        # (A) Acquires agent_sem, times out on global_sem -> agent_sem must be released cleanly.
        with pytest.raises(AgentQueueTimeoutError):
            await timed_service.run([user_msg("timeout")])
        await assert_free_slots(agent_sem, 1)

        # (B) Acquires agent_sem, cancelled while waiting on global_sem -> agent_sem must be released cleanly.
        task = asyncio.create_task(cancellable_service.run([user_msg("cancel")]))
        await _wait_until(agent_sem.locked, timeout=2.0)
        assert agent_sem.locked() is True

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await assert_free_slots(agent_sem, 1)
    finally:
        global_sem.release()

    assert runner.calls == []
    await assert_free_slots(global_sem, 1)
    await assert_free_slots(agent_sem, 1)

    res = await timed_service.run([user_msg("ok-after-rollback")])
    assert res.answer == "ok"
    await assert_free_slots(global_sem, 1)
    await assert_free_slots(agent_sem, 1)


async def test_two_level_queue_timeout_shares_single_deadline_across_both_semaphores(service_kwargs):
    """queue_timeout_seconds bounds the combined wait across agent_semaphore and global semaphore."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = _TrackingSemaphore(1)
    runner = FakeRunner()

    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=0.30,
    )

    await agent_sem.acquire()
    agent_sem.acquired.clear()
    await global_sem.acquire()
    agent_held = True
    global_held = True

    run_task = asyncio.create_task(service.run([user_msg("combined-timeout")]))
    try:
        # Spend 0.15s waiting on agent_sem (well within 0.30s), then hand off to global_sem.
        await asyncio.sleep(0.15)
        assert not run_task.done()
        agent_sem.release()
        agent_held = False

        # Wait deterministically until run_task acquires agent_sem and blocks on global_sem.
        await asyncio.wait_for(agent_sem.acquired.wait(), timeout=1.0)
        assert agent_sem.locked() is True
        assert not run_task.done()

        # Hold global_sem for up to 0.22s (< 0.30s standalone, but 0.15 + 0.22 = 0.37s > 0.30s combined).
        done, _ = await asyncio.wait({run_task}, timeout=0.22)
        global_sem.release()
        global_held = False

        assert run_task in done
        with pytest.raises(AgentQueueTimeoutError):
            await run_task
    finally:
        if not run_task.done():
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run_task
        if agent_held:
            agent_sem.release()
        if global_held:
            global_sem.release()

    assert runner.calls == []
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


async def test_ten_parallel_agents_respect_individual_and_global_semaphores(service_kwargs):
    """Ten parallel agents with individual agent_semaphores and one shared global semaphore enforce both caps without leaking permits."""
    agent_count = 10
    per_agent_cap = 1
    global_cap = 4
    requests_per_agent = 3

    global_sem = asyncio.Semaphore(global_cap)
    agent_sems = [asyncio.Semaphore(per_agent_cap) for _ in range(agent_count)]

    global_active = 0
    global_peak = 0
    per_agent_active = [0] * agent_count
    per_agent_peak = [0] * agent_count

    def _make_hook(agent_idx: int):
        async def _hook(*args, **kwargs):
            nonlocal global_active, global_peak
            global_active += 1
            global_peak = max(global_peak, global_active)
            per_agent_active[agent_idx] += 1
            per_agent_peak[agent_idx] = max(per_agent_peak[agent_idx], per_agent_active[agent_idx])
            try:
                await asyncio.sleep(0.005)
            finally:
                per_agent_active[agent_idx] -= 1
                global_active -= 1

        return _hook

    services = [
        AgentService(
            **{**service_kwargs, "runner": FakeRunner(_make_hook(idx))},
            semaphore=global_sem,
            agent_semaphore=agent_sems[idx],
            agent_name=f"agent_{idx}",
        )
        for idx in range(agent_count)
    ]

    tasks = [
        asyncio.create_task(services[idx].run([user_msg(f"agent-{idx}-req-{req}")]))
        for req in range(requests_per_agent)
        for idx in range(agent_count)
    ]
    results = await asyncio.gather(*tasks)

    assert len(results) == agent_count * requests_per_agent
    assert all(res.answer == "ok" for res in results)
    assert 1 < global_peak <= global_cap
    assert all(peak == per_agent_cap for peak in per_agent_peak)
    await assert_free_slots(global_sem, global_cap)
    for sem in agent_sems:
        await assert_free_slots(sem, per_agent_cap)
