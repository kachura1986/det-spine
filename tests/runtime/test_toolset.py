"""Unit, property-based, and cancellation tests for ToolConcurrencyGate and toolset handler phases."""
import asyncio
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from _testing import EchoArgs, make_run_deps
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic_ai import ModelRetry, ToolFailed
from pydantic_ai.messages import BinaryContent, ImageUrl, ModelRequest, UserPromptPart

from det_spine import (
    Budget,
    PydanticAgentRunner,
    TerminationReason,
    Tool,
    ToolErrorCode,
    ToolFinishedEvent,
    ToolOutput,
    ToolRegistry,
    ToolSelectContext,
    Toolset,
    ToolStartedEvent,
    Trace,
    TraceWriter,
)
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.toolset import (
    ToolConcurrencyGate,
    _extract_last_user_message,
    _make_tool_handler,
    build_registry_toolset,
)

# ---------------------------------------------------------------------------
# _extract_last_user_message: binary buffer exclusion & multimodal filtering
# ---------------------------------------------------------------------------

def test_extract_last_user_message_skips_memoryview_without_iteration() -> None:
    """_extract_last_user_message ignores bytes, bytearray, and memoryview without iterating over them."""

    def _msg_with_raw_content(raw_content: Any) -> list[ModelRequest]:
        part = UserPromptPart(content='')
        object.__setattr__(part, 'content', raw_content)
        return [ModelRequest(parts=[part])]

    # 1D memoryview, 2D memoryview (iterating raises NotImplementedError), and released memoryview (iterating raises ValueError)
    mv_1d = memoryview(b'raw-binary-payload')
    mv_2d = memoryview(b'abcd').cast('B', (2, 2))
    mv_released = memoryview(bytearray(b'released'))
    mv_released.release()

    assert _extract_last_user_message(_msg_with_raw_content(mv_1d)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(mv_2d)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(mv_released)) == ''
    assert _extract_last_user_message(_msg_with_raw_content(b'raw-bytes')) == ''
    assert _extract_last_user_message(_msg_with_raw_content(bytearray(b'raw-bytearray'))) == ''

    # Controls: plain str and mixed multimodal sequence still extract text items only
    assert _extract_last_user_message([ModelRequest(parts=[UserPromptPart(content='plain text')])]) == 'plain text'
    mixed = [
        ImageUrl(url='https://example.test/a.png'),
        'first line',
        BinaryContent(data=b'png', media_type='image/png'),
        'second line',
    ]
    assert _extract_last_user_message(
        [ModelRequest(parts=[UserPromptPart(content=mixed)])]) == 'first line\nsecond line'


# ---------------------------------------------------------------------------
# ToolConcurrencyGate: validation, writer-preference, cancellation, property
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# _make_tool_handler: fp_locks cancellation, property & Phase 2/3 invariants
# ---------------------------------------------------------------------------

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
        ),
        min_size=1,
        max_size=14,
    ),
)
def test_property_fp_locks_enforce_repeat_limit_and_failed_actions_invariants(
        repeat_limit: int,
        max_concurrent_tools: int,
        failing_keys: frozenset[str],
        calls: list[tuple[str, int]],
) -> None:
    """Under concurrent duplicate/distinct calls, fp_locks serializes identical fingerprints, enforces repeat_limit/failed_actions, and empties on exit."""

    async def _run_batch() -> None:
        occurrences = Counter(key for key, _ in calls)
        yield_queues: dict[str, deque[int]] = {'a': deque(), 'b': deque(), 'c': deque()}
        for key, yields in calls:
            yield_queues[key].append(yields)

        active_per_key: Counter[str] = Counter()
        peak_per_key: Counter[str] = Counter()
        invocations_per_key: Counter[str] = Counter()

        async def _fn(value: str = 'ok') -> str:
            active_per_key[value] += 1
            peak_per_key[value] = max(peak_per_key[value], active_per_key[value])
            invocations_per_key[value] += 1
            try:
                yields = yield_queues[value].popleft() if yield_queues[value] else 0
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
            tasks = [
                asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id=f'c{idx}'), value=key))
                for idx, (key, _) in enumerate(calls)
            ]
            outcomes = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)

        assert all(peak <= 1 for peak in peak_per_key.values())
        assert all(cnt == 0 for cnt in active_per_key.values())
        assert all(count <= repeat_limit + 1 for count in deps.tools.action_counts.values())

        for key, count in occurrences.items():
            if key in failing_keys:
                assert invocations_per_key[key] <= 1
            else:
                assert invocations_per_key[key] <= min(count, repeat_limit)

        has_overflow = any(cnt > repeat_limit for cnt in occurrences.values())
        if not has_overflow:
            assert deps.progress.termination_reason is None
            for (key, _), outcome in zip(calls, outcomes, strict=True):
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

        assert deps.tools.fp_locks == {}
        assert deps.tools.gate._active_safe == 0
        assert deps.tools.gate._exclusive_active is False
        assert deps.tools.gate._exclusive_waiters == 0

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


async def test_invoke_under_gate_registers_active_call_without_lock_and_aborts_on_zero_remaining(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_invoke_under_gate tracks active_tool_calls right after ToolStartedEvent without tools.lock and aborts on remaining <= 0."""
    clock = {'elapsed': 0.0}
    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])

    invoked = False

    async def _fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked = True
        return value

    tool = Tool(name='echo', description='Echo', fn=_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3, max_seconds=10.0)
    deps.budget.steps = 1

    emitted: list[Any] = []
    lock_held_by_sink = False

    class _BackpressureSink:
        async def on_event(self, event: Any) -> None:
            nonlocal lock_held_by_sink
            emitted.append(event)
            if isinstance(event, ToolStartedEvent):
                # Hold tools.lock across return to prove active_tool_calls registration does not re-acquire it,
                # and expire the wall-clock budget to verify remaining <= 0 aborts before registry.invoke(timeout=0.0).
                await deps.tools.lock.acquire()
                lock_held_by_sink = True
                clock['elapsed'] = 15.0

    deps.event_sink = _BackpressureSink()

    with trace:
        try:
            with pytest.raises(_TerminationAbort) as exc_info:
                await asyncio.wait_for(
                    handler(SimpleNamespace(deps=deps, tool_call_id='c_bp'), value='x'),
                    timeout=1.0,
                )
        finally:
            if lock_held_by_sink:
                deps.tools.lock.release()

        assert exc_info.value.reason is TerminationReason.BUDGET_TIME
        assert invoked is False
        assert len(deps.tools.active_tool_calls) == 1

        await PydanticAgentRunner._close_active_tool_calls(
            deps,
            error_code=ToolErrorCode.TEMPORARY_FAILURE.value,
            retryable=True,
        )

    assert deps.tools.active_tool_calls == {}
    assert len(emitted) == 2
    assert isinstance(emitted[0], ToolStartedEvent)
    assert isinstance(emitted[1], ToolFinishedEvent)
    assert emitted[0].tool_call_id == emitted[1].tool_call_id == 'c_bp'
    assert emitted[1].status == 'error'
    assert emitted[1].error_code == ToolErrorCode.TEMPORARY_FAILURE.value
    assert emitted[1].retryable is True


@pytest.mark.parametrize(
    'existing_reason',
    [TerminationReason.BUDGET_COST, TerminationReason.REPEATED_ACTION],
    ids=['budget_cost', 'repeated_action'],
)
async def test_phase2_and_phase3_prioritize_budget_time_over_lower_termination_reason(
        monkeypatch: pytest.MonkeyPatch,
        existing_reason: TerminationReason,
) -> None:
    """Phases 2 and 3 merge termination_reason by priority so BUDGET_TIME supersedes lower-priority reasons."""
    first_entered = asyncio.Event()
    first_release = asyncio.Event()
    second_invoked = False
    clock = {'elapsed': 0.0}

    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])

    async def _first_fn(value: str = 'ok') -> str:
        first_entered.set()
        await first_release.wait()
        return f'first:{value}'

    async def _second_fn(value: str = 'ok') -> str:
        nonlocal second_invoked
        second_invoked = True
        return f'second:{value}'

    first_tool = Tool(name='first', description='First', fn=_first_fn, args_model=EchoArgs, concurrency_safe=True)
    second_tool = Tool(name='second', description='Second', fn=_second_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([first_tool, second_tool], default_timeout_seconds=5.0, max_output_chars=1000)
    h1 = _make_tool_handler(first_tool, registry)
    h2 = _make_tool_handler(second_tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=1, repeat_limit=3, max_seconds=10.0)

    with trace:
        t1 = asyncio.create_task(h1(SimpleNamespace(deps=deps, tool_call_id='c1'), value='a'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        # t2 passes Phase 1 while clock is 0.0 and queues on tools.gate (max_concurrent=1).
        t2 = asyncio.create_task(h2(SimpleNamespace(deps=deps, tool_call_id='c2'), value='b'))
        await asyncio.sleep(0.02)
        assert not t2.done()

        # Simulate a sibling tool setting a lower-priority reason while wall-clock time also expires.
        deps.progress.termination_reason = existing_reason
        clock['elapsed'] = 20.0
        first_release.set()

        with pytest.raises(_TerminationAbort) as exc1:
            await t1
        with pytest.raises(_TerminationAbort) as exc2:
            await t2

    assert exc1.value.reason is TerminationReason.BUDGET_TIME
    assert exc2.value.reason is TerminationReason.BUDGET_TIME
    assert deps.progress.termination_reason is TerminationReason.BUDGET_TIME
    assert second_invoked is False


async def test_phase3_records_trace_and_state_even_when_termination_reason_already_set(
        tmp_path: Path,
) -> None:
    """In-flight parallel tools still record Trace.tool and update run state when a sibling sets termination_reason."""
    both_entered = asyncio.Event()
    release_both = asyncio.Event()
    entered_count = 0

    async def _ok_fn(value: str = 'ok') -> ToolOutput:
        nonlocal entered_count
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await release_both.wait()
        return ToolOutput(content=f'OK:{value}', activate_tools=('extra_tool',))

    async def _fail_fn(value: str = 'ok') -> str:
        nonlocal entered_count
        del value
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await release_both.wait()
        raise RuntimeError('permanent boom')

    ok_tool = Tool(name='ok_tool', description='OK', fn=_ok_fn, args_model=EchoArgs, concurrency_safe=True)
    fail_tool = Tool(name='fail_tool', description='Fail', fn=_fail_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([ok_tool, fail_tool], default_timeout_seconds=5.0, max_output_chars=1000)
    h_ok = _make_tool_handler(ok_tool, registry)
    h_fail = _make_tool_handler(fail_tool, registry)

    with TraceWriter(tmp_path / 'runs_phase3') as writer:
        trace = Trace(writer)
        deps, _ = make_run_deps(
            max_concurrent_tools=4,
            repeat_limit=3,
            trace=trace,
            activatable_tools=frozenset({'extra_tool'}),
        )
        deps.budget.steps = 1
        deps.tools.tool_call_order = {'c_ok': (1, 0), 'c_fail': (1, 1)}

        with trace:
            t_ok = asyncio.create_task(h_ok(SimpleNamespace(deps=deps, tool_call_id='c_ok'), value='one'))
            t_fail = asyncio.create_task(h_fail(SimpleNamespace(deps=deps, tool_call_id='c_fail'), value='two'))
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)

            deps.progress.termination_reason = TerminationReason.BUDGET_COST
            release_both.set()

            with pytest.raises(_TerminationAbort) as exc_ok:
                await t_ok
            with pytest.raises(_TerminationAbort) as exc_fail:
                await t_fail

        assert writer.flush()
        records = trace.records()

    assert exc_ok.value.reason is TerminationReason.BUDGET_COST
    assert exc_fail.value.reason is TerminationReason.BUDGET_COST
    assert deps.tools.has_tool_results is True
    assert deps.tools.last_tool_ok == 'OK:one'
    assert deps.tools.last_tool_ok_order == (1, 0)
    assert 'extra_tool' in deps.tools.activated_tools
    assert registry.fingerprint({'name': 'fail_tool', 'arguments': {'value': 'two'}}) in deps.tools.failed_actions

    tool_records = [r for r in records if r['t'] == 'tool']
    assert {(r['tool'], r['status']) for r in tool_records} == {
        ('ok_tool', 'ok'),
        ('fail_tool', 'error'),
    }


async def test_last_tool_ok_follows_batch_declaration_order_not_completion_order() -> None:
    """When an earlier-declared tool finishes after a later-declared tool, last_tool_ok keeps the later-declared result."""
    second_finished = asyncio.Event()

    async def _ordered_fn(value: str = 'ok') -> str:
        if value == 'first':
            await asyncio.wait_for(second_finished.wait(), timeout=2.0)
            return 'RES:first'
        return 'RES:second'

    tool = Tool(name='echo', description='Echo', fn=_ordered_fn, args_model=EchoArgs, concurrency_safe=True)
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    handler = _make_tool_handler(tool, registry)
    deps, trace = make_run_deps(max_concurrent_tools=4, repeat_limit=3)
    deps.budget.steps = 1
    deps.tools.tool_call_order = {'c0': (1, 0), 'c1': (1, 1)}

    with trace:
        t0 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c0'), value='first'))
        t1 = asyncio.create_task(handler(SimpleNamespace(deps=deps, tool_call_id='c1'), value='second'))

        res1 = await asyncio.wait_for(t1, timeout=2.0)
        second_finished.set()
        res0 = await asyncio.wait_for(t0, timeout=2.0)

    assert res0 == 'RES:first'
    assert res1 == 'RES:second'
    assert deps.tools.last_tool_ok == 'RES:second'
    assert deps.tools.last_tool_ok_order == (1, 1)


async def test_tool_handler_and_dynamic_resolver_use_budget_cm_expired_on_coarse_clock(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiring remaining-budget asyncio.timeout aborts with BUDGET_TIME and skips queued tools even if remaining_seconds() > 0."""
    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.03)
    monkeypatch.setattr(Budget, 'exceeded_without_steps', lambda self: None)

    first_entered = asyncio.Event()
    second_invoked = False

    async def _slow_first(value: str = 'ok') -> str:
        first_entered.set()
        await asyncio.sleep(1.0)
        return value

    async def _fast_second(value: str = 'ok') -> str:
        nonlocal second_invoked
        second_invoked = True
        return value

    t1 = Tool(name='first', description='Slow', fn=_slow_first, args_model=EchoArgs, concurrency_safe=False)
    t2 = Tool(name='second', description='Fast', fn=_fast_second, args_model=EchoArgs, concurrency_safe=False)
    registry = ToolRegistry([t1, t2], default_timeout_seconds=5.0, max_output_chars=1000)
    h1 = _make_tool_handler(t1, registry)
    h2 = _make_tool_handler(t2, registry)
    deps, trace = make_run_deps(max_concurrent_tools=1, repeat_limit=3)
    deps.budget.steps = 1

    with trace:
        task1 = asyncio.create_task(h1(SimpleNamespace(deps=deps, tool_call_id='c1'), value='a'))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        task2 = asyncio.create_task(h2(SimpleNamespace(deps=deps, tool_call_id='c2'), value='b'))
        await asyncio.sleep(0)

        with pytest.raises(_TerminationAbort) as exc1:
            await task1
        with pytest.raises(_TerminationAbort) as exc2:
            await task2

    assert exc1.value.reason is TerminationReason.BUDGET_TIME
    assert exc2.value.reason is TerminationReason.BUDGET_TIME
    assert deps.progress.termination_reason is TerminationReason.BUDGET_TIME
    assert second_invoked is False

    # Dynamic toolset resolver: expiring remaining-budget timeout aborts with BUDGET_TIME instead of fallback,
    # whereas expiring resolve_timeout_seconds while budget remains falls back to fallback_tools.
    async def _slow_resolver(_ctx: ToolSelectContext) -> list[str]:
        await asyncio.sleep(1.0)
        return ['first']

    async def _stub_all_tools(_ctx: Any) -> dict[str, Any]:
        return {'first': 'TOOL_FIRST'}

    dyn_budget_ts = Toolset.dynamic(
        'dyn_budget',
        [t1],
        deferred=False,
        resolver=_slow_resolver,
        resolve_timeout_seconds=5.0,
        fallback_tools=('first',),
        on_resolve_error='fallback',
    )
    wrapped_budget_ts = build_registry_toolset([], registry, max_retries=2, toolsets=[dyn_budget_ts])
    monkeypatch.setattr(wrapped_budget_ts.wrapped, 'get_tools', _stub_all_tools)  # type: ignore[attr-defined]
    deps_res, trace_res = make_run_deps()
    with trace_res:
        with pytest.raises(_TerminationAbort) as exc_res:
            await wrapped_budget_ts.get_tools(SimpleNamespace(deps=deps_res, messages=[]))  # type: ignore[arg-type]

    assert exc_res.value.reason is TerminationReason.BUDGET_TIME

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 10.0)
    dyn_fallback_ts = Toolset.dynamic(
        'dyn_fallback',
        [t1],
        deferred=False,
        resolver=_slow_resolver,
        resolve_timeout_seconds=0.03,
        fallback_tools=('first',),
        on_resolve_error='fallback',
    )
    wrapped_fallback_ts = build_registry_toolset([], registry, max_retries=2, toolsets=[dyn_fallback_ts])
    monkeypatch.setattr(wrapped_fallback_ts.wrapped, 'get_tools', _stub_all_tools)  # type: ignore[attr-defined]
    deps_fb, trace_fb = make_run_deps()
    with trace_fb:
        resolved_tools = await wrapped_fallback_ts.get_tools(
            SimpleNamespace(deps=deps_fb, messages=[]),  # type: ignore[arg-type]
        )

    assert resolved_tools == {'first': 'TOOL_FIRST'}


@pytest.mark.parametrize('on_resolve_error', ['fallback', 'fail'])
@pytest.mark.parametrize(
    'bad_return',
    [None, 123, {'my_tool': True}, 'my_tool', ['my_tool', 123]],
    ids=['none', 'int', 'dict', 'bare_str', 'non_str_item'],
)
async def test_dynamic_toolset_resolver_invalid_return_honors_on_resolve_error(
        trace_writer: TraceWriter,
        monkeypatch: pytest.MonkeyPatch,
        on_resolve_error: Literal['fallback', 'fail'],
        bad_return: Any,
) -> None:
    """Invalid resolver returns (None, int, dict, bare str, or non-str item) route through on_resolve_error and trace toolset_resolve_error."""

    async def _noop(value: str = 'ok') -> str:
        return value

    t_main = Tool(name='my_tool', description='Main', fn=_noop, args_model=EchoArgs)
    t_fb = Tool(name='fallback_tool', description='Fallback', fn=_noop, args_model=EchoArgs)
    registry = ToolRegistry([t_main, t_fb], default_timeout_seconds=5.0, max_output_chars=1000)

    async def _bad_resolver(_ctx: ToolSelectContext) -> Any:
        return bad_return

    async def _stub_all_tools(_ctx: Any) -> dict[str, Any]:
        return {'my_tool': 'TOOL_MAIN', 'fallback_tool': 'TOOL_FALLBACK'}

    dyn_ts = Toolset.dynamic(
        'dyn_invalid',
        [t_main, t_fb],
        deferred=False,
        resolver=_bad_resolver,
        resolve_timeout_seconds=1.0,
        fallback_tools=('fallback_tool',),
        on_resolve_error=on_resolve_error,
    )
    wrapped_ts = build_registry_toolset([], registry, max_retries=2, toolsets=[dyn_ts])
    monkeypatch.setattr(wrapped_ts.wrapped, 'get_tools', _stub_all_tools)  # type: ignore[attr-defined]

    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(trace=trace)
        if on_resolve_error == 'fallback':
            resolved = await wrapped_ts.get_tools(SimpleNamespace(deps=deps, messages=[]))  # type: ignore[arg-type]
            assert resolved == {'fallback_tool': 'TOOL_FALLBACK'}
        else:
            with pytest.raises(_TerminationAbort) as exc_info:
                await wrapped_ts.get_tools(SimpleNamespace(deps=deps, messages=[]))  # type: ignore[arg-type]
            assert exc_info.value.reason is TerminationReason.LLM_ERROR

    records = trace.records()
    assert any(
        r.get('t') == 'error' and r.get('kind') == 'toolset_resolve_error' and r.get('message') == 'dyn_invalid'
        for r in records
    )


@pytest.mark.parametrize('on_resolve_error', ['fallback', 'fail'])
async def test_dynamic_toolset_resolver_accepts_set_of_strings(
        trace_writer: TraceWriter,
        monkeypatch: pytest.MonkeyPatch,
        on_resolve_error: Literal['fallback', 'fail'],
) -> None:
    """Valid set[str] returns from Toolset.resolver resolve matching tools without errors under both error policies."""

    async def _noop(value: str = 'ok') -> str:
        return value

    t_main = Tool(name='my_tool', description='Main', fn=_noop, args_model=EchoArgs)
    t_fb = Tool(name='fallback_tool', description='Fallback', fn=_noop, args_model=EchoArgs)
    registry = ToolRegistry([t_main, t_fb], default_timeout_seconds=5.0, max_output_chars=1000)

    async def _set_resolver(_ctx: ToolSelectContext) -> Any:
        return {'my_tool', 'unknown_ignored'}

    async def _stub_all_tools(_ctx: Any) -> dict[str, Any]:
        return {'my_tool': 'TOOL_MAIN', 'fallback_tool': 'TOOL_FALLBACK'}

    dyn_ts = Toolset.dynamic(
        'dyn_set',
        [t_main, t_fb],
        deferred=False,
        resolver=_set_resolver,
        resolve_timeout_seconds=1.0,
        fallback_tools=('fallback_tool',),
        on_resolve_error=on_resolve_error,
    )
    wrapped_ts = build_registry_toolset([], registry, max_retries=2, toolsets=[dyn_ts])
    monkeypatch.setattr(wrapped_ts.wrapped, 'get_tools', _stub_all_tools)  # type: ignore[attr-defined]

    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(trace=trace)
        resolved = await wrapped_ts.get_tools(SimpleNamespace(deps=deps, messages=[]))  # type: ignore[arg-type]

    assert resolved == {'my_tool': 'TOOL_MAIN'}
    assert not any(r.get('kind') == 'toolset_resolve_error' for r in trace.records())
