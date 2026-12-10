"""Contract tests for tool batch deduplication, parallel concurrency_safe execution, mid-batch budget expiry, and anti-fanout guards."""
import asyncio
from pathlib import Path
from typing import Any

import pytest
from _testing import EchoArgs, make_agent_config, write_agents_yaml
from contract._driver import ScriptStep, run_contract_scenario

from det_spine import (
    DEFAULT_MAX_TOOL_CALLS_PER_STEP,
    Budget,
    Finalization,
    IncompleteReason,
    TerminationReason,
    Tool,
    load_agent_configs,
)
from det_spine.runtime.history import messages_to_canonical_history

# ---------------------------------------------------------------------------
# Identical calls [same, same, same] in a single batch at repeat_limit=1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('concurrency_safe', [False, True], ids=['exclusive', 'concurrency_safe'])
async def test_identical_calls_in_single_batch_trip_repeat_limit_consistently(
        tmp_path: Path,
        concurrency_safe: bool,
) -> None:
    """Three identical calls in one batch with repeat_limit=1 invoke tool.fn once, unwrap to REPEATED_ACTION, and trace once."""
    invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        await asyncio.sleep(0.01)
        return f'OK:{value}'

    echo_tool = Tool(
        name='echo',
        description='Echo value',
        fn=_echo_fn,
        args_model=EchoArgs,
        concurrency_safe=concurrency_safe,
    )
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 1, 'finalize_on_max_steps': True, 'max_concurrent_tools': 4},
        tools=['echo'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'c1', 'name': 'echo', 'arguments': {'value': 'same'}},
                    {'id': 'c2', 'name': 'echo', 'arguments': {'value': 'same'}},
                    {'id': 'c3', 'name': 'echo', 'arguments': {'value': 'same'}},
                ],
            ),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.REPEATED_ACTION
    assert res.answer is None
    assert invocations == 1

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 1
    assert tool_records[0]['status'] == 'ok'


# ---------------------------------------------------------------------------
# Two identical failing calls [failing, failing] in a single batch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('concurrency_safe', [False, True], ids=['exclusive', 'concurrency_safe'])
async def test_identical_failing_calls_in_single_batch_cache_without_reexecution(
        tmp_path: Path,
        concurrency_safe: bool,
) -> None:
    """Two identical irrecoverably failing calls in one batch invoke tool.fn once and answer the second synthetically."""
    invocations = 0

    async def _slow_failing_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        await asyncio.sleep(0.02)
        raise RuntimeError(f'permanent boom: {value}')

    failing = Tool(
        name='failing',
        description='Fails permanently',
        fn=_slow_failing_fn,
        args_model=EchoArgs,
        concurrency_safe=concurrency_safe,
    )
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True, 'max_concurrent_tools': 4},
        tools=['failing'],
    )

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'f1', 'name': 'failing', 'arguments': {'value': 'dup'}},
                    {'id': 'f2', 'name': 'failing', 'arguments': {'value': 'dup'}},
                ],
            ),
            ScriptStep(text='Recovered after failing batch'),
        ],
        config=cfg,
        tools=[failing],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Recovered after failing batch'
    assert invocations == 1

    second_msgs = messages_to_canonical_history(spy.messages[1])

    tool_outputs = [str(m.get('content') or '') for m in second_msgs if m.get('role') == 'tool']
    assert any('previously failed irrecoverably' in out for out in tool_outputs)


# ---------------------------------------------------------------------------
# Parallel concurrency_safe batches, fp_locks serialization, and declaration-order fallback
# ---------------------------------------------------------------------------

async def test_concurrency_safe_batch_runs_in_parallel_bounded_by_max_concurrent_tools(
        tmp_path: Path,
) -> None:
    """concurrency_safe=True tools run in parallel up to max_concurrent_tools and keep last_tool_ok in declaration order."""
    in_flight = 0
    peak_in_flight = 0
    two_running = asyncio.Event()
    fourth_done = asyncio.Event()

    async def _safe_fn(value: str = 'ok') -> str:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        if in_flight == 2:
            two_running.set()
        try:
            if value in ('a', 'b'):
                await asyncio.wait_for(two_running.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
            elif value == 'c':
                # Finish 'c' after 'd' to verify deterministic_fallback follows declaration order
                await asyncio.wait_for(fourth_done.wait(), timeout=2.0)
                await asyncio.sleep(0.01)
            else:
                fourth_done.set()
            return f'SAFE:{value}'
        finally:
            in_flight -= 1

    safe_tool = Tool(
        name='safe_read',
        description='Concurrency-safe read tool',
        fn=_safe_fn,
        args_model=EchoArgs,
        concurrency_safe=True,
    )
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True, 'max_concurrent_tools': 2},
        tools=['safe_read'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 's1', 'name': 'safe_read', 'arguments': {'value': 'a'}},
                    {'id': 's2', 'name': 'safe_read', 'arguments': {'value': 'b'}},
                    {'id': 's3', 'name': 'safe_read', 'arguments': {'value': 'c'}},
                    {'id': 's4', 'name': 'safe_read', 'arguments': {'value': 'd'}},
                ],
            ),
        ],
        finalize_step=ScriptStep(text='   '),
        config=cfg,
        tools=[safe_tool],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None
    assert res.answer.endswith('\nSAFE:d')
    assert peak_in_flight == 2
    assert sum(1 for r in records if r['t'] == 'tool' and r['status'] == 'ok') == 4


async def test_mixed_safe_and_unsafe_batch_preserves_exclusive_isolation(
        tmp_path: Path,
) -> None:
    """In a mixed batch [safe_a, safe_b, unsafe_c], safe tools never overlap with the exclusive unsafe tool."""
    active_safe = 0
    active_unsafe = 0
    overlap_violation = False

    async def _safe_fn(value: str = 'ok') -> str:
        nonlocal active_safe, overlap_violation
        active_safe += 1
        if active_unsafe > 0:
            overlap_violation = True
        try:
            await asyncio.sleep(0.02)
            if active_unsafe > 0:
                overlap_violation = True
            return f'SAFE:{value}'
        finally:
            active_safe -= 1

    async def _unsafe_fn(value: str = 'ok') -> str:
        nonlocal active_unsafe, overlap_violation
        active_unsafe += 1
        if active_safe > 0 or active_unsafe > 1:
            overlap_violation = True
        try:
            await asyncio.sleep(0.02)
            if active_safe > 0 or active_unsafe > 1:
                overlap_violation = True
            return f'UNSAFE:{value}'
        finally:
            active_unsafe -= 1

    safe_tool = Tool(name='safe_read', description='Safe', fn=_safe_fn, args_model=EchoArgs, concurrency_safe=True)
    unsafe_tool = Tool(
        name='unsafe_write',
        description='Unsafe',
        fn=_unsafe_fn,
        args_model=EchoArgs,
        concurrency_safe=False,
    )
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_concurrent_tools': 4},
        tools=['safe_read', 'unsafe_write'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'm1', 'name': 'safe_read', 'arguments': {'value': '1'}},
                    {'id': 'm2', 'name': 'safe_read', 'arguments': {'value': '2'}},
                    {'id': 'm3', 'name': 'unsafe_write', 'arguments': {'value': '3'}},
                ],
            ),
            ScriptStep(text='Mixed batch done'),
        ],
        config=cfg,
        tools=[safe_tool, unsafe_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Mixed batch done'
    assert overlap_violation is False
    assert sum(1 for r in records if r['t'] == 'tool' and r['status'] == 'ok') == 3


async def test_parallel_safe_identical_ok_calls_serialize_on_fp_lock(
        tmp_path: Path,
) -> None:
    """Two identical successful concurrency_safe=True calls serialize on fp_locks without overlapping."""
    same_fp_active = 0
    same_fp_peak = 0
    ok_calls = 0

    async def _safe_ok_fn(value: str = 'ok') -> str:
        nonlocal same_fp_active, same_fp_peak, ok_calls
        same_fp_active += 1
        same_fp_peak = max(same_fp_peak, same_fp_active)
        ok_calls += 1
        try:
            await asyncio.sleep(0.02)
            return f'OK:{value}:{ok_calls}'
        finally:
            same_fp_active -= 1

    safe_ok = Tool(name='safe_ok', description='Safe ok', fn=_safe_ok_fn, args_model=EchoArgs, concurrency_safe=True)
    cfg_ok = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_concurrent_tools': 4},
        tools=['safe_ok'],
    )

    res_ok, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'o1', 'name': 'safe_ok', 'arguments': {'value': 'dup'}},
                    {'id': 'o2', 'name': 'safe_ok', 'arguments': {'value': 'dup'}},
                ],
            ),
            ScriptStep(text='Duplicate ok serialized'),
        ],
        config=cfg_ok,
        tools=[safe_ok],
    )

    assert res_ok.reason is TerminationReason.DONE_UNVERIFIED
    assert ok_calls == 2
    assert same_fp_peak == 1


# ---------------------------------------------------------------------------
# Budget expiry (max_seconds / max_cost) on first tool in a batch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'budget_mode',
    ['time', 'cost'],
    ids=['max_seconds_exceeded', 'max_cost_exceeded'],
)
async def test_mid_batch_budget_expiry_skips_second_tool_execution(
        tmp_path: Path,
        budget_mode: str,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the first tool in a batch exhausts max_seconds or max_cost, the second tool is never invoked."""
    second_invoked = False
    cost_tripped = False

    if budget_mode == 'cost':
        real_exceeded = Budget.exceeded_without_steps

        def _exceeded_with_cost_trip(self: Budget) -> TerminationReason | None:
            if cost_tripped:
                return TerminationReason.BUDGET_COST
            return real_exceeded(self)

        monkeypatch.setattr(Budget, 'exceeded_without_steps', _exceeded_with_cost_trip)

    async def _first_fn(value: str = 'ok') -> str:
        nonlocal cost_tripped
        if budget_mode == 'time':
            await asyncio.sleep(0.25)
        else:
            cost_tripped = True
        return f'first:{value}'

    async def _second_fn(value: str = 'ok') -> str:
        nonlocal second_invoked
        second_invoked = True
        return f'second:{value}'

    first_tool = Tool(name='first', description='First tool', fn=_first_fn, args_model=EchoArgs)
    second_tool = Tool(name='second', description='Second tool', fn=_second_fn, args_model=EchoArgs)

    cfg = make_agent_config(
        budget={
            'max_steps': 4,
            'max_seconds': 0.12 if budget_mode == 'time' else 30.0,
            'max_tokens': 10_000,
            'max_cost': 0.5,
        },
        tool_defaults={'timeout_seconds': 5.0, 'max_output_chars': 5000},
        tools=['first', 'second'],
    )

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'b1', 'name': 'first', 'arguments': {'value': 'one'}},
                    {'id': 'b2', 'name': 'second', 'arguments': {'value': 'two'}},
                ],
            ),
            ScriptStep(text='never reached'),
        ],
        config=cfg,
        tools=[first_tool, second_tool],
    )

    expected_reason = TerminationReason.BUDGET_TIME if budget_mode == 'time' else TerminationReason.BUDGET_COST
    assert res.reason is expected_reason
    assert res.answer is None
    assert second_invoked is False


# ---------------------------------------------------------------------------
# Anti-fanout guard (max_tool_calls_per_step)
# ---------------------------------------------------------------------------

async def test_tool_fanout_single_exceed_recovers_and_resets_no_progress(
        tmp_path: Path,
) -> None:
    """Exceeding max_tool_calls_per_step discards the batch before tool execution, retries via observation, and resets on progress."""
    executed_values: list[str] = []

    async def _echo_fn(value: str = 'ok') -> str:
        executed_values.append(value)
        return f'OK:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 1,
            'repeat_limit': 2,
            'finalize_on_max_steps': True,
            'max_tool_calls_per_step': 2,
        },
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            # Step 1: 3 calls > 2 -> discarded (no-progress=1)
            ScriptStep(
                tool_calls=[
                    {'id': 'f1', 'name': 'echo', 'arguments': {'value': 'drop1'}},
                    {'id': 'f2', 'name': 'echo', 'arguments': {'value': 'drop2'}},
                    {'id': 'f3', 'name': 'echo', 'arguments': {'value': 'drop3'}},
                ],
            ),
            # Step 2: 2 calls <= 2 -> executes normally and resets consecutive_no_progress_steps=0
            ScriptStep(
                tool_calls=[
                    {'id': 'ok1', 'name': 'echo', 'arguments': {'value': 'keep1'}},
                    {'id': 'ok2', 'name': 'echo', 'arguments': {'value': 'keep2'}},
                ],
            ),
            # Step 3: another fan-out (3 calls > 2) stays within empty_limit=1 because step 2 reset the counter
            ScriptStep(
                tool_calls=[
                    {'id': 'f4', 'name': 'echo', 'arguments': {'value': 'drop4'}},
                    {'id': 'f5', 'name': 'echo', 'arguments': {'value': 'drop5'}},
                    {'id': 'f6', 'name': 'echo', 'arguments': {'value': 'drop6'}},
                ],
            ),
            # Step 4: recovers with final answer
            ScriptStep(text='Recovered after fanout'),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Recovered after fanout'
    assert res.steps == 4
    assert executed_values == ['keep1', 'keep2']

    fanout_errors = [r for r in records if r['t'] == 'error' and r['kind'] == 'tool_fanout_exceeded']
    assert len(fanout_errors) == 2
    assert all(r['message'] == 'max_tool_calls_per_step' for r in fanout_errors)
    assert [r['step'] for r in fanout_errors] == [1, 3]

    step_records = [r for r in records if r['t'] == 'step']
    assert step_records[0]['decision'] == 'tool_call'
    assert step_records[0]['tools'] == ['echo', 'echo', 'echo']

    second_msgs = messages_to_canonical_history(spy.messages[1])
    assert any(
        '[observation] Too many tool calls in one step (3 > 2). Issue at most 2 tool calls per step.'
        in str(m.get('content') or '')
        for m in second_msgs
    )


async def test_tool_fanout_default_cap_of_8_and_explicit_null_disable(
        tmp_path: Path,
) -> None:
    """Default max_tool_calls_per_step=8 rejects 9-call bursts and allows 8; explicit None / YAML null disables the cap."""
    executed_values: list[str] = []

    async def _echo_fn(value: str = 'ok') -> str:
        executed_values.append(value)
        return f'OK:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs, concurrency_safe=True)
    nine_calls = [
        {'id': f'n{i}', 'name': 'echo', 'arguments': {'value': f'v{i}'}}
        for i in range(1, DEFAULT_MAX_TOOL_CALLS_PER_STEP + 2)
    ]
    eight_calls = [
        {'id': f'e{i}', 'name': 'echo', 'arguments': {'value': f'ok{i}'}}
        for i in range(1, DEFAULT_MAX_TOOL_CALLS_PER_STEP + 1)
    ]

    # (A) Default policy enforces max_tool_calls_per_step=8: 9 calls discarded, 8 calls execute
    cfg_default = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )
    assert cfg_default.policy.max_tool_calls_per_step == DEFAULT_MAX_TOOL_CALLS_PER_STEP

    res_default, rec_default, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'default_cap',
        steps=[
            ScriptStep(tool_calls=nine_calls),
            ScriptStep(tool_calls=eight_calls),
            ScriptStep(text='Completed within default cap'),
        ],
        config=cfg_default,
        tools=[echo_tool],
    )
    assert res_default.reason is TerminationReason.DONE_UNVERIFIED
    assert res_default.answer == 'Completed within default cap'
    assert len(executed_values) == DEFAULT_MAX_TOOL_CALLS_PER_STEP
    assert sum(1 for r in rec_default if r.get('kind') == 'tool_fanout_exceeded') == 1

    # (B) Explicit max_tool_calls_per_step: null in YAML disables the cap so 9 calls execute immediately
    executed_values.clear()
    yaml_path = write_agents_yaml(
        tmp_path,
        filename='unbounded_fanout.yaml',
        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_tool_calls_per_step': None},
        tools=['echo'],
    )
    cfg_unbounded = load_agent_configs(yaml_path)['default_agent']
    assert cfg_unbounded.policy.max_tool_calls_per_step is None

    res_unbounded, rec_unbounded, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'yaml_null_cap',
        steps=[
            ScriptStep(tool_calls=nine_calls),
            ScriptStep(text='Completed without cap'),
        ],
        config=cfg_unbounded,
        tools=[echo_tool],
    )
    assert res_unbounded.reason is TerminationReason.DONE_UNVERIFIED
    assert res_unbounded.answer == 'Completed without cap'
    assert len(executed_values) == DEFAULT_MAX_TOOL_CALLS_PER_STEP + 1
    assert not any(r.get('kind') == 'tool_fanout_exceeded' for r in rec_unbounded)


async def test_tool_fanout_repeated_exceeds_empty_limit_stops_with_no_progress(
        tmp_path: Path,
) -> None:
    """Consecutive fan-out steps exceeding empty_limit terminate deterministically with NO_PROGRESS and zero tool calls."""
    invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 2,
            'repeat_limit': 3,
            'finalize_on_max_steps': True,
            'max_tool_calls_per_step': 1,
        },
        tools=['echo'],
    )

    fanout_step = ScriptStep(
        tool_calls=[
            {'id': 'a', 'name': 'echo', 'arguments': {'value': '1'}},
            {'id': 'b', 'name': 'echo', 'arguments': {'value': '2'}},
        ],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[fanout_step, fanout_step, fanout_step, ScriptStep(text='never reached')],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.NO_PROGRESS
    assert res.answer is None
    assert res.steps == 3
    assert invocations == 0

    fanout_errors = [r for r in records if r['t'] == 'error' and r['kind'] == 'tool_fanout_exceeded']
    assert len(fanout_errors) == 3
    assert not [r for r in records if r['t'] == 'tool']


@pytest.mark.parametrize(
    ('incomplete_reason', 'expected_reason', 'expected_steps'),
    [
        (IncompleteReason.MAX_OUTPUT_TOKENS, TerminationReason.DONE_UNVERIFIED, 2),
        (IncompleteReason.CONTENT_FILTER, TerminationReason.CONTENT_FILTER, 1),
    ],
    ids=['max_output_tokens_beats_fanout', 'content_filter_beats_fanout'],
)
async def test_incomplete_reason_takes_precedence_over_tool_fanout(
        tmp_path: Path,
        incomplete_reason: Any,
        expected_reason: TerminationReason,
        expected_steps: int,
) -> None:
    """When a response is both incomplete and exceeds max_tool_calls_per_step, incomplete_reason takes priority."""
    invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 2,
            'repeat_limit': 3,
            'finalize_on_max_steps': True,
            'max_tool_calls_per_step': 1,
        },
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'c1', 'name': 'echo', 'arguments': {'value': '1'}},
                    {'id': 'c2', 'name': 'echo', 'arguments': {'value': '2'}},
                ],
                incomplete_reason=incomplete_reason,
            ),
            ScriptStep(text='Recovered after incomplete'),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is expected_reason
    assert res.steps == expected_steps
    assert invocations == 0
    assert not any(r.get('kind') == 'tool_fanout_exceeded' for r in records)

    if incomplete_reason is IncompleteReason.MAX_OUTPUT_TOKENS:
        second_msgs = messages_to_canonical_history(spy.messages[1])
        assert any('truncated at max_output_tokens' in str(m.get('content') or '') for m in second_msgs)
        assert all('Too many tool calls' not in str(m.get('content') or '') for m in second_msgs)
