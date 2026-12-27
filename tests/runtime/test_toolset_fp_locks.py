"""Property-based and cancellation tests for per-fingerprint serialization locks (fp_locks) in det_spine.runtime.toolset."""
import asyncio
from collections import Counter, deque
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import EchoArgs, make_run_deps
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic_ai import ModelRetry, ToolFailed

from det_spine import TerminationReason, Tool, ToolRegistry
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.toolset import _make_tool_handler


@pytest.mark.invariant
@settings(max_examples=80, deadline=2000)
@given(
    repeat_limit=st.integers(min_value=1, max_value=4),
    max_concurrent_tools=st.integers(min_value=1, max_value=4),
    failing_keys=st.frozensets(st.sampled_from(['a', 'b', 'c'])),
    calls=st.lists(
        st.tuples(
            st.sampled_from(['a', 'b', 'c']),
            st.integers(min_value=0, max_value=2),
            st.sampled_from(['none', 'cancel_early', 'cancel_late']),
        ),
        min_size=1,
        max_size=14,
    ),
)
def test_property_fp_locks_enforce_repeat_limit_and_failed_actions_invariants(
        repeat_limit: int,
        max_concurrent_tools: int,
        failing_keys: frozenset[str],
        calls: list[tuple[str, int, str]],
) -> None:
    """Under concurrent duplicate/distinct calls and arbitrary CancelledError injections, fp_locks serializes identical fingerprints, enforces invariants, avoids deadlocks, and empties on exit."""

    async def _run_batch() -> None:
        occurrences = Counter(key for key, _, _ in calls)
        has_cancellations = any(cancel_mode != 'none' for _, _, cancel_mode in calls)
        yield_queues: dict[str, deque[int]] = {'a': deque(), 'b': deque(), 'c': deque()}
        for key, yields, _ in calls:
            yield_queues[key].append(yields)

        active_per_key: Counter[str] = Counter()
        peak_per_key: Counter[str] = Counter()
        invocations_per_key: Counter[str] = Counter()

        async def _fn(value: str = 'ok') -> str:
            active_per_key[value] += 1
            peak_per_key[value] = max(peak_per_key[value], active_per_key[value])
            invocations_per_key[value] += 1
            try:
                queue = yield_queues.get(value)
                yields = queue.popleft() if queue else 0
                for _ in range(yields):
                    await asyncio.sleep(0)
                if value in failing_keys:
                    raise RuntimeError(f'boom:{value}')
                return f'OK:{value}'
            finally:
                active_per_key[value] -= 1

        tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
        registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
        handler = _make_tool_handler(tool, registry)
        deps, trace = make_run_deps(
            max_concurrent_tools=max_concurrent_tools,
            repeat_limit=repeat_limit,
        )
        deps.budget.steps = 1

        with trace:
            tasks: list[tuple[asyncio.Task[str], str, str]] = [
                (
                    asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id=f'c{idx}'), value=key)),
                    key,
                    cancel_mode,
                )
                for idx, (key, _, cancel_mode) in enumerate(calls)
            ]

            if has_cancellations:
                # Inject early cancellations (often while tasks are queued in fp_locks or gate)
                await asyncio.sleep(0)
                for task, _, cancel_mode in tasks:
                    if cancel_mode == 'cancel_early' and not task.done():
                        task.cancel()

                # Inject late cancellations (often while tasks are active inside tool invocation)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                for task, _, cancel_mode in tasks:
                    if cancel_mode == 'cancel_late' and not task.done():
                        task.cancel()

            outcomes = await asyncio.wait_for(
                asyncio.gather(*(task for task, _, _ in tasks), return_exceptions=True),
                timeout=5.0,
            )

            assert all(peak <= 1 for peak in peak_per_key.values())
            assert all(cnt == 0 for cnt in active_per_key.values())
            assert all(count <= repeat_limit + 1 for count in deps.tools.action_counts.values())

            if not has_cancellations:
                for key, count in occurrences.items():
                    if key in failing_keys:
                        assert invocations_per_key[key] <= 1
                    else:
                        assert invocations_per_key[key] <= min(count, repeat_limit)

                has_overflow = any(cnt > repeat_limit for cnt in occurrences.values())
                if not has_overflow:
                    assert deps.progress.termination_reason is None
                    for (_, key, _), outcome in zip(tasks, outcomes, strict=True):
                        if key in failing_keys:
                            assert isinstance(outcome, ToolFailed)
                        else:
                            assert outcome == f'OK:{key}'
                    for key, count in occurrences.items():
                        expected_invocations = 1 if key in failing_keys else count
                        assert invocations_per_key[key] == expected_invocations
                else:
                    assert deps.progress.termination_reason is TerminationReason.REPEATED_ACTION
                    assert any(
                        isinstance(o, _TerminationAbort) and o.reason is TerminationReason.REPEATED_ACTION
                        for o in outcomes
                    )
                    for outcome in outcomes:
                        assert isinstance(outcome, (str, ToolFailed)) or (
                                isinstance(outcome, _TerminationAbort)
                                and outcome.reason is TerminationReason.REPEATED_ACTION
                        )
            else:
                for key, count in occurrences.items():
                    assert invocations_per_key[key] <= min(count, repeat_limit)

                if deps.progress.termination_reason is not None:
                    assert deps.progress.termination_reason is TerminationReason.REPEATED_ACTION

                for (_, key, cancel_mode), outcome in zip(tasks, outcomes, strict=True):
                    if cancel_mode == 'none':
                        assert not isinstance(outcome, asyncio.CancelledError)
                    assert (
                            outcome == f'OK:{key}'
                            or isinstance(outcome, (ToolFailed, asyncio.CancelledError))
                            or (
                                    isinstance(outcome, _TerminationAbort)
                                    and outcome.reason is TerminationReason.REPEATED_ACTION
                            )
                    )

            assert deps.tools.fp_locks == {}
            assert deps.tools.gate._active_safe == 0
            assert deps.tools.gate._exclusive_active is False
            assert deps.tools.gate._exclusive_waiters == 0

            # Final liveness probe: gate and fingerprint locks remain acquirable without deadlock after cancellations.
            async with deps.tools.gate.slot(concurrency_safe=False):
                assert deps.tools.gate._exclusive_active is True
            async with deps.tools.gate.slot(concurrency_safe=True):
                assert deps.tools.gate._active_safe == 1
            if deps.progress.termination_reason is None:
                probe_res = await asyncio.wait_for(
                    handler(SimpleNamespace(deps=deps, tool_call_id='probe_ok'), value='probe_live'),
                    timeout=2.0,
                )
                assert probe_res == 'OK:probe_live'
            assert deps.tools.fp_locks == {}

    asyncio.run(_run_batch())


async def test_fp_locks_do_not_accumulate_across_distinct_arguments() -> None:
    """A series of unique tool calls (sequential and concurrent, OK and errors) leaves zero retained entries in fp_locks."""
    deps_holder: list[Any] = []
    observed_in_flight_counts: list[int] = []

    async def _fn(value: str = 'ok') -> str:
        deps = deps_holder[0]
        observed_in_flight_counts.append(len(deps.tools.fp_locks))
        await asyncio.sleep(0)
        if value.startswith('temp_'):
            raise TimeoutError('transient')
        if value.startswith('perm_'):
            raise RuntimeError('permanent')
        return f'OK:{value}'

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    deps.budget.steps = 1
    deps_holder.append(deps)

    with trace:
        for idx in range(30):
            if idx % 5 == 1:
                arg = f'temp_{idx}'
                with pytest.raises(ModelRetry):
                    await handler(SimpleNamespace(deps=deps, tool_call_id=f's{idx}'), value=arg)
            elif idx % 5 == 2:
                arg = f'perm_{idx}'
                with pytest.raises(ToolFailed):
                    await handler(SimpleNamespace(deps=deps, tool_call_id=f's{idx}'), value=arg)
            else:
                arg = f'ok_{idx}'
                res = await handler(SimpleNamespace(deps=deps, tool_call_id=f's{idx}'), value=arg)
                assert res == f'OK:{arg}'

            assert deps.tools.fp_locks == {}

        batch_outcomes = await asyncio.gather(
            *(
                handler(SimpleNamespace(deps=deps, tool_call_id=f'b{idx}'), value=f'batch_{idx}')
                for idx in range(12)
            )
        )

    assert batch_outcomes == [f'OK:batch_{idx}' for idx in range(12)]
    assert observed_in_flight_counts[:30] == [1] * 30
    assert len(deps.tools.action_counts) == 42
    assert deps.tools.fp_locks == {}


async def test_fp_lock_releases_cleanly_when_first_identical_call_is_cancelled() -> None:
    """When the active owner of fp_lock is cancelled, the waiting duplicate acquires the same lock instance and evicts it on exit."""
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release_second = asyncio.Event()
    calls = 0

    async def _fn(value: str = 'ok') -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            await asyncio.Event().wait()
        second_entered.set()
        await release_second.wait()
        return f'second:{value}'

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    fp = registry.fingerprint({'name': 'echo', 'arguments': {'value': 'dup'}})

    with trace:
        t1 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c1'), value='dup'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        assert list(deps.tools.fp_locks) == [fp]
        entry = deps.tools.fp_locks[fp]
        assert entry.ref_count == 1
        assert entry.lock.locked() is True

        t2 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c2'), value='dup'))
        await asyncio.sleep(0)
        assert not t2.done()
        assert calls == 1
        assert deps.tools.fp_locks[fp] is entry
        assert entry.ref_count == 2

        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        await asyncio.wait_for(second_entered.wait(), timeout=2.0)
        assert deps.tools.fp_locks[fp] is entry
        assert entry.ref_count == 1
        assert entry.lock.locked() is True

        release_second.set()
        result = await asyncio.wait_for(t2, timeout=2.0)

    assert result == 'second:dup'
    assert calls == 2
    assert deps.tools.fp_locks == {}


async def test_fp_lock_cancelling_queued_waiter_keeps_owner_lock_until_owner_finishes() -> None:
    """Cancelling a duplicate waiter blocked in acquire() decrements ref_count without releasing or evicting the active owner's lock."""
    owner_entered = asyncio.Event()
    release_owner = asyncio.Event()
    calls = 0

    async def _fn(value: str = 'ok') -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            owner_entered.set()
            await release_owner.wait()
        return f'owner:{value}:{calls}'

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    fp = registry.fingerprint({'name': 'echo', 'arguments': {'value': 'dup'}})

    with trace:
        t_owner = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c1'), value='dup'))
        await asyncio.wait_for(owner_entered.wait(), timeout=2.0)

        entry = deps.tools.fp_locks[fp]
        assert entry.ref_count == 1
        assert entry.lock.locked() is True

        t_waiter = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c2'), value='dup'))
        await asyncio.sleep(0)
        assert not t_waiter.done()
        assert deps.tools.fp_locks[fp] is entry
        assert entry.ref_count == 2

        t_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_waiter

        assert deps.tools.fp_locks[fp] is entry
        assert entry.ref_count == 1
        assert entry.lock.locked() is True
        assert deps.tools.action_counts[fp] == 1

        release_owner.set()
        owner_result = await asyncio.wait_for(t_owner, timeout=2.0)
        assert owner_result == 'owner:dup:1'
        assert deps.tools.fp_locks == {}

        follow_up = await asyncio.wait_for(
            handler(SimpleNamespace(deps=deps, tool_call_id='c3'), value='dup'),
            timeout=2.0,
        )

    assert follow_up == 'owner:dup:2'
    assert calls == 2
    assert deps.tools.action_counts[fp] == 2
    assert deps.tools.fp_locks == {}


async def test_fp_lock_cascades_across_three_identical_calls_when_middle_waiter_is_cancelled() -> None:
    """With three identical calls [t1, t2, t3], cancelling middle waiter t2 hands the same lock from t1 to t3 and empties fp_locks."""
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    third_entered = asyncio.Event()
    release_third = asyncio.Event()
    sim_first_entered = asyncio.Event()
    executed: list[str] = []

    async def _fn(value: str = 'ok') -> str:
        executed.append(value)
        if value == 'dup_a':
            if executed.count('dup_a') == 1:
                first_entered.set()
                await release_first.wait()
                return 'first:dup_a'
            third_entered.set()
            await release_third.wait()
            return 'third:dup_a'

        if executed.count('dup_b') == 1:
            sim_first_entered.set()
            await asyncio.Event().wait()
        return 'third:dup_b'

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    fp_a = registry.fingerprint({'name': 'echo', 'arguments': {'value': 'dup_a'}})
    fp_b = registry.fingerprint({'name': 'echo', 'arguments': {'value': 'dup_b'}})

    with trace:
        # (A) Middle waiter cancelled while t1 still owns the lock, then t1 finishes -> t3 acquires and cleans up.
        t1 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='a1'), value='dup_a'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        entry_a = deps.tools.fp_locks[fp_a]
        assert entry_a.ref_count == 1

        t2 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='a2'), value='dup_a'))
        t3 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='a3'), value='dup_a'))
        await asyncio.sleep(0)
        assert deps.tools.fp_locks[fp_a] is entry_a
        assert entry_a.ref_count == 3
        assert not t2.done() and not t3.done()

        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2

        assert deps.tools.fp_locks[fp_a] is entry_a
        assert entry_a.ref_count == 2
        assert entry_a.lock.locked() is True
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not t3.done()
        assert executed == ['dup_a']

        release_first.set()
        assert await asyncio.wait_for(t1, timeout=2.0) == 'first:dup_a'

        await asyncio.wait_for(third_entered.wait(), timeout=2.0)
        assert deps.tools.fp_locks[fp_a] is entry_a
        assert entry_a.ref_count == 1
        assert entry_a.lock.locked() is True

        release_third.set()
        assert await asyncio.wait_for(t3, timeout=2.0) == 'third:dup_a'
        assert deps.tools.action_counts[fp_a] == 2
        assert deps.tools.fp_locks == {}

        # (B) Simultaneous same-tick cancellation of active t1 and middle waiter t2 still wakes t3 cleanly.
        b1 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='b1'), value='dup_b'))
        await asyncio.wait_for(sim_first_entered.wait(), timeout=2.0)
        entry_b = deps.tools.fp_locks[fp_b]

        b2 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='b2'), value='dup_b'))
        b3 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='b3'), value='dup_b'))
        await asyncio.sleep(0)
        assert entry_b.ref_count == 3

        b1.cancel()
        b2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await b1
        with pytest.raises(asyncio.CancelledError):
            await b2

        assert await asyncio.wait_for(b3, timeout=2.0) == 'third:dup_b'

    assert deps.tools.action_counts[fp_b] == 2
    assert deps.tools.fp_locks == {}
