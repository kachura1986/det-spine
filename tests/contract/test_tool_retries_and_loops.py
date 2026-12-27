"""Contract tests for partial-failure recovery, Retry-After, per-tool timeouts, ToolDomainError, failed_actions, and repeat_limit."""
import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import EchoArgs, failing_tool, make_agent_config
from contract._driver import ScriptStep, assert_zero_pii, run_contract_scenario
from pydantic import BaseModel, ConfigDict
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    RetryFeedbackPart,
    ToolReturnPart,
)

from det_spine import (
    Finalization,
    TerminationReason,
    Tool,
    ToolDomainError,
)
from det_spine._utils import stable_hash
from det_spine.runtime.history import messages_to_canonical_history


class _PairArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    a: int
    b: int


class _RateLimitedToolError(Exception):
    """HTTP 429 tool exception carrying a Retry-After response header."""

    def __init__(self, retry_after: str) -> None:
        super().__init__('too many requests')
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers={'Retry-After': retry_after})


def _has_tool_retry_feedback(messages: Sequence[ModelMessage]) -> bool:
    """Return True if ``messages`` contains a RetryFeedbackPart or retried ToolReturnPart."""
    return any(
        isinstance(part, RetryFeedbackPart)
        or (isinstance(part, ToolReturnPart) and getattr(part, 'outcome', None) == 'retried')
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
    )


# ---------------------------------------------------------------------------
# Multi-tool batches & last_tool_ok preservation across partial failures
# ---------------------------------------------------------------------------

async def test_multi_tool_batch_all_ok_and_partial_failure(
        tmp_path: Path,
) -> None:
    """Multi-tool batches execute all calls; a subsequent failing tool does not overwrite an earlier last_tool_ok."""
    seen_values: list[str] = []

    async def _echo_fn(value: str = 'ok') -> str:
        seen_values.append(value)
        return f'OK:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo', 'failing'],
    )

    # (A) Batch of 3 successful tool calls in one step
    res_ok, records_ok, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'batch_ok',
        steps=[
            ScriptStep(
                tool_calls=[
                    {'id': 'c1', 'name': 'echo', 'arguments': {'value': 'one'}},
                    {'id': 'c2', 'name': 'echo', 'arguments': {'value': 'two'}},
                    {'id': 'c3', 'name': 'echo', 'arguments': {'value': 'three'}},
                ],
            ),
            ScriptStep(text='Got all three'),
        ],
        config=cfg,
        tools=[echo_tool, failing_tool()],
    )
    assert res_ok.reason is TerminationReason.DONE_UNVERIFIED
    assert res_ok.answer == 'Got all three'
    assert set(seen_values) == {'one', 'two', 'three'}
    assert sum(1 for r in records_ok if r['t'] == 'tool' and r['status'] == 'ok') == 3

    # (B) Partial failure: step 1 succeeds, step 2 fails at max_steps -> fallback still uses last_tool_ok
    cfg_partial = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo', 'failing'],
    )
    res_partial, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'partial_fail',
        steps=[
            ScriptStep(tool_calls=[{'id': 'p1', 'name': 'echo', 'arguments': {'value': 'good_data'}}]),
            ScriptStep(tool_calls=[{'id': 'p2', 'name': 'failing', 'arguments': {}}]),
        ],
        finalize_step=ScriptStep(text='   '),
        config=cfg_partial,
        tools=[echo_tool, failing_tool()],
    )
    assert res_partial.reason is TerminationReason.BUDGET_STEPS
    assert res_partial.finalization is Finalization.FALLBACK
    assert res_partial.answer is not None
    assert 'OK:good_data' in res_partial.answer


# ---------------------------------------------------------------------------
# Per-tool timeout dominance, Retry-After (429), ToolDomainError & failed_actions
# ---------------------------------------------------------------------------

async def test_tool_http_429_preserves_retry_after_in_model_message_and_trace(
        tmp_path: Path,
) -> None:
    """HTTP 429 inside a tool surfaces exact retry_after in both the model-facing tool message and trace record."""
    attempts = 0

    async def _rate_limited_fn(value: str = 'ok') -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _RateLimitedToolError('7.5')
        return f'ok:{value}'

    rl_tool = Tool(name='fetch', description='Rate-limited tool', fn=_rate_limited_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['fetch'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'fetch', 'arguments': {'value': 'item'}}]),
            ScriptStep(tool_calls=[{'id': 'c2', 'name': 'fetch', 'arguments': {'value': 'item'}}]),
            ScriptStep(text='Fetched on retry'),
        ],
        config=cfg,
        tools=[rl_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Fetched on retry'
    assert attempts == 2

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 2
    assert tool_records[0]['status'] == 'error'
    assert tool_records[0]['error_code'] == 'temporary_failure'
    assert tool_records[0]['retryable'] is True
    assert tool_records[0]['retry_after'] == pytest.approx(7.5)
    assert tool_records[1]['status'] == 'ok'

    second_msgs = messages_to_canonical_history(spy.messages[1])

    tool_outputs = [str(m.get('content') or '') for m in second_msgs if m.get('role') == 'tool']
    assert any('Retry after 7.5 sec.' in out for out in tool_outputs)


async def test_per_tool_timeout_dominates_and_remains_retryable(
        tmp_path: Path,
) -> None:
    """A per-tool timeout_seconds cap turns hangs into retryable TEMPORARY_FAILURE without caching in failed_actions."""
    attempts = 0

    async def _flaky_slow_fn(value: str = 'ok') -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(0.5)
        return f'fast:{value}'

    flaky_tool = Tool(
        name='flaky',
        description='Hangs on first call',
        fn=_flaky_slow_fn,
        args_model=EchoArgs,
        timeout_seconds=0.05,
    )
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['flaky'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'flaky', 'arguments': {'value': 'same'}}]),
            ScriptStep(tool_calls=[{'id': 'c2', 'name': 'flaky', 'arguments': {'value': 'same'}}]),
            ScriptStep(text='Succeeded on retry'),
        ],
        config=cfg,
        tools=[flaky_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Succeeded on retry'
    assert attempts == 2

    tool_records = [r for r in records if r['t'] == 'tool']
    assert [(r['status'], r['error_code'], r['retryable']) for r in tool_records] == [
        ('error', 'temporary_failure', True),
        ('ok', None, None),
    ]


async def test_tool_domain_error_permanent_caches_in_failed_actions_and_traces_zero_pii(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-retryable ToolDomainError surfaces as ToolFailed, caches in failed_actions, logs no ERROR, and hashes message in JSONL."""
    invocations = 0
    secret_msg = 'SECRET-ORDER-4812-ALREADY-REFUNDED'
    secret_hint = 'SECRET-HINT-CHOOSE-ANOTHER-ORDER'

    async def _refund_fn(value: str = 'ok') -> str:
        nonlocal invocations
        del value
        invocations += 1
        raise ToolDomainError(secret_msg, hint=secret_hint, retryable=False)

    refund_tool = Tool(name='refund', description='Refund order', fn=_refund_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['refund'],
    )

    with caplog.at_level(logging.ERROR, logger='det_spine'):
        res, records, raw_trace, spy = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[
                ScriptStep(tool_calls=[{'id': 'd1', 'name': 'refund', 'arguments': {'value': 'ORD-4812'}}]),
                ScriptStep(tool_calls=[{'id': 'd2', 'name': 'refund', 'arguments': {'value': 'ORD-4812'}}]),
                ScriptStep(text='Explained refusal to user'),
            ],
            config=cfg,
            tools=[refund_tool],
        )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Explained refusal to user'
    assert invocations == 1
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert_zero_pii(raw_trace, [secret_msg, secret_hint, 'ORD-4812'])

    # Step 1 refusal surfaces as ToolFailed (outcome='failed') with the business message visible to the model
    step2_tool_returns = [
        part
        for msg in spy.messages[1]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'd1'
    ]
    assert len(step2_tool_returns) == 1
    assert getattr(step2_tool_returns[0], 'outcome', None) == 'failed'
    assert secret_msg in str(step2_tool_returns[0].content)

    # Step 2 identical call hits failed_actions cache without invoking _refund_fn again
    step3_msgs = messages_to_canonical_history(spy.messages[2])
    step3_tool_outputs = [str(m.get('content') or '') for m in step3_msgs if m.get('role') == 'tool']
    assert any('previously failed irrecoverably' in out for out in step3_tool_outputs)

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 2
    assert tool_records[0]['status'] == 'error'
    assert tool_records[0]['error_code'] == 'domain_refused'
    assert tool_records[0]['message'] is None
    assert tool_records[0]['error_hash'] == stable_hash(secret_msg)
    assert tool_records[0]['error_chars'] == len(secret_msg)
    assert tool_records[0]['retryable'] is False
    assert tool_records[1]['error_code'] == 'execution_failed'


async def test_tool_domain_error_retryable_uses_model_retry_without_caching_and_traces_zero_pii(
        tmp_path: Path,
) -> None:
    """Retryable ToolDomainError surfaces via ModelRetry without caching in failed_actions and hashes message in JSONL."""
    invocations = 0
    secret_msg = 'SECRET-HOLD-ACTIVE-ON-ACCT-99'

    async def _reserve_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        if invocations == 1:
            raise ToolDomainError(secret_msg, hint='Retry shortly', retryable=True, retry_after=1.5)
        return f'reserved:{value}'

    reserve_tool = Tool(name='reserve', description='Reserve stock', fn=_reserve_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['reserve'],
    )

    res, records, raw_trace, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'r1', 'name': 'reserve', 'arguments': {'value': 'SKU-1'}}]),
            ScriptStep(tool_calls=[{'id': 'r2', 'name': 'reserve', 'arguments': {'value': 'SKU-1'}}]),
            ScriptStep(text='Reserved successfully'),
        ],
        config=cfg,
        tools=[reserve_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Reserved successfully'
    assert invocations == 2
    assert_zero_pii(raw_trace, [secret_msg, 'SKU-1'])

    assert _has_tool_retry_feedback(spy.messages[1])
    second_msgs = messages_to_canonical_history(spy.messages[1])
    tool_outputs = [str(m.get('content') or '') for m in second_msgs if m.get('role') == 'tool']
    assert any('Retry after 1.5 sec.' in out for out in tool_outputs)

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 2
    assert tool_records[0]['status'] == 'error'
    assert tool_records[0]['error_code'] == 'domain_refused'
    assert tool_records[0]['message'] is None
    assert tool_records[0]['error_hash'] == stable_hash(secret_msg)
    assert tool_records[0]['error_chars'] == len(secret_msg)
    assert tool_records[0]['retryable'] is True
    assert tool_records[0]['retry_after'] == pytest.approx(1.5)
    assert tool_records[1]['status'] == 'ok'


async def test_failed_actions_cache_scoped_by_arguments_and_respects_repeat_limit(
        tmp_path: Path,
) -> None:
    """Irrecoverable failures cache per (tool, args) fingerprint, trace cached retries, do not block other args, and still trip repeat_limit."""
    invoked_args: list[str] = []

    async def _selective_fail_fn(value: str = 'ok') -> str:
        invoked_args.append(value)
        if value == 'bad':
            raise RuntimeError('permanent boom')
        return f'ok:{value}'

    selective_tool = Tool(
        name='selective',
        description='Fails only on bad',
        fn=_selective_fail_fn,
        args_model=EchoArgs,
    )
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 2, 'finalize_on_max_steps': True},
        tools=['selective'],
    )

    # (A) Failing with 'bad' caches 'bad' (1 real call) while 'good' still executes normally
    res_scoped, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'scoped',
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'selective', 'arguments': {'value': 'bad'}}]),
            ScriptStep(tool_calls=[{'id': 'c2', 'name': 'selective', 'arguments': {'value': 'bad'}}]),
            ScriptStep(tool_calls=[{'id': 'c3', 'name': 'selective', 'arguments': {'value': 'good'}}]),
            ScriptStep(text='Recovered with different arg'),
        ],
        config=cfg,
        tools=[selective_tool],
    )
    assert res_scoped.reason is TerminationReason.DONE_UNVERIFIED
    assert res_scoped.answer == 'Recovered with different arg'
    assert invoked_args == ['bad', 'good']

    # (B) Repeating cached 'bad' past repeat_limit=2 traces cached retries and trips REPEATED_ACTION without re-invoking tool.fn
    invoked_args.clear()
    res_loop, records_loop, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'loop_cached',
        steps=[
            ScriptStep(tool_calls=[{'id': 'r1', 'name': 'selective', 'arguments': {'value': 'bad'}}]),
            ScriptStep(tool_calls=[{'id': 'r2', 'name': 'selective', 'arguments': {'value': 'bad'}}]),
            ScriptStep(tool_calls=[{'id': 'r3', 'name': 'selective', 'arguments': {'value': 'bad'}}]),
        ],
        config=cfg,
        tools=[selective_tool],
    )
    assert res_loop.reason is TerminationReason.REPEATED_ACTION
    assert invoked_args == ['bad']
    tool_records = [r for r in records_loop if r['t'] == 'tool']
    assert len(tool_records) == 2
    assert all(
        r['status'] == 'error' and r['error_code'] == 'execution_failed' and r['retryable'] is False
        for r in tool_records
    )
    assert 'previously failed irrecoverably' in str(tool_records[1]['message'])


@pytest.mark.parametrize('error_kind', ['validation', 'temporary_failure'])
async def test_retryable_tool_errors_use_model_retry_semantics(
        tmp_path: Path,
        error_kind: str,
) -> None:
    """VALIDATION and TEMPORARY_FAILURE surface as RetryFeedbackPart / ToolReturnPart(outcome='retried')."""
    attempts = 0

    async def _tool_fn(value: str = 'ok') -> str:
        nonlocal attempts
        attempts += 1
        if error_kind == 'temporary_failure' and attempts == 1:
            raise TimeoutError('upstream timeout')
        return f'ok:{value}'

    tool = Tool(name='echo', description='Echo value', fn=_tool_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    first_args: dict[str, Any] = {'value': 123} if error_kind == 'validation' else {'value': 'retry'}

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': first_args}]),
            ScriptStep(text='Recovered'),
        ],
        config=cfg,
        tools=[tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert _has_tool_retry_feedback(spy.messages[1])


async def test_execution_failed_tool_uses_tool_failed_without_burning_retry_quota(
        tmp_path: Path,
) -> None:
    """10 distinct EXECUTION_FAILED calls surpass tool_retries==8 via ToolFailed (outcome='failed') without burning retry quota."""
    # max_steps=4, repeat_limit=1 -> _compute_retry_limits sets PydanticAI tool_retries == 8;
    # 10 distinct non-retryable failures across two 5-call batches prove ToolFailed does not consume tool_retries.
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 1, 'finalize_on_max_steps': True},
        tools=['failing'],
    )

    first_batch = [
        {'id': f'c{i}', 'name': 'failing', 'arguments': {'value': f'x{i}'}}
        for i in range(1, 6)
    ]
    second_batch = [
        {'id': f'c{i}', 'name': 'failing', 'arguments': {'value': f'x{i}'}}
        for i in range(6, 11)
    ]

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=first_batch),
            ScriptStep(tool_calls=second_batch),
            ScriptStep(text='Handled all 10 failures'),
        ],
        config=cfg,
        tools=[failing_tool()],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Handled all 10 failures'
    assert res.steps == 3
    assert spy.call_count == 3

    first_returns = [
        part
        for msg in spy.messages[1]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert {part.tool_call_id for part in first_returns} == {f'c{i}' for i in range(1, 6)}
    assert all(getattr(part, 'outcome', None) == 'failed' for part in first_returns)

    all_returns = [
        part
        for msg in spy.messages[2]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(all_returns) == 10
    assert {part.tool_call_id for part in all_returns} == {f'c{i}' for i in range(1, 11)}
    assert all(getattr(part, 'outcome', None) == 'failed' for part in all_returns)

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 10
    assert all(
        r['status'] == 'error' and r['error_code'] == 'execution_failed' and r['retryable'] is False
        for r in tool_records
    )


# ---------------------------------------------------------------------------
# repeat_limit boundaries & key-order-independent fingerprinting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'repeat_limit',
    [1, 3, 6],
    ids=['repeat_limit_1', 'repeat_limit_3', 'repeat_limit_6'],
)
async def test_repeat_limit_exact_boundary(
        tmp_path: Path, repeat_limit: int,
) -> None:
    """Exactly repeat_limit identical calls are allowed; the (repeat_limit + 1)-th call stops with REPEATED_ACTION."""
    invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invocations
        invocations += 1
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': repeat_limit + 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': repeat_limit, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    steps = [
        ScriptStep(tool_calls=[{'id': f'c{i}', 'name': 'echo', 'arguments': {'value': 'same'}}])
        for i in range(1, repeat_limit + 3)
    ]

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=steps,
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.REPEATED_ACTION
    assert invocations == repeat_limit
    assert res.steps == repeat_limit + 1


async def test_alternating_distinct_tools_do_not_false_trip_repeat_limit(
        tmp_path: Path,
) -> None:
    """Alternating A -> B -> A -> B -> A -> B at repeat_limit=3 stays within per-fingerprint cap."""
    calls: list[str] = []

    async def _alpha_fn(value: str = 'ok') -> str:
        calls.append(f'alpha:{value}')
        return f'A:{value}'

    async def _beta_fn(value: str = 'ok') -> str:
        calls.append(f'beta:{value}')
        return f'B:{value}'

    alpha = Tool(name='alpha', description='Alpha tool', fn=_alpha_fn, args_model=EchoArgs)
    beta = Tool(name='beta', description='Beta tool', fn=_beta_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['alpha', 'beta'],
    )

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'a1', 'name': 'alpha', 'arguments': {'value': 'x'}}]),
            ScriptStep(tool_calls=[{'id': 'b1', 'name': 'beta', 'arguments': {'value': 'y'}}]),
            ScriptStep(tool_calls=[{'id': 'a2', 'name': 'alpha', 'arguments': {'value': 'x'}}]),
            ScriptStep(tool_calls=[{'id': 'b2', 'name': 'beta', 'arguments': {'value': 'y'}}]),
            ScriptStep(tool_calls=[{'id': 'a3', 'name': 'alpha', 'arguments': {'value': 'x'}}]),
            ScriptStep(tool_calls=[{'id': 'b3', 'name': 'beta', 'arguments': {'value': 'y'}}]),
            ScriptStep(text='Alternating complete'),
        ],
        config=cfg,
        tools=[alpha, beta],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Alternating complete'
    assert res.steps == 7
    assert calls == ['alpha:x', 'beta:y', 'alpha:x', 'beta:y', 'alpha:x', 'beta:y']


async def test_repeat_limit_key_order_normalization_and_distinct_args(
        tmp_path: Path,
) -> None:
    """Same args in different key order share a fingerprint and trip repeat_limit; distinct args do not."""

    async def _pair_fn(a: int, b: int) -> str:
        return f'{a}:{b}'

    pair_tool = Tool(name='pair', description='Pair ints', fn=_pair_fn, args_model=_PairArgs)
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 1, 'finalize_on_max_steps': True},
        tools=['pair'],
    )

    # (A) Distinct arguments do NOT trip repeat_limit=1
    res_distinct, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'distinct',
        steps=[
            ScriptStep(tool_calls=[{'id': 'd1', 'name': 'pair', 'arguments': {'a': 1, 'b': 2}}]),
            ScriptStep(tool_calls=[{'id': 'd2', 'name': 'pair', 'arguments': {'a': 2, 'b': 1}}]),
            ScriptStep(text='All distinct'),
        ],
        config=cfg,
        tools=[pair_tool],
    )
    assert res_distinct.reason is TerminationReason.DONE_UNVERIFIED
    assert res_distinct.answer == 'All distinct'

    # (B) Identical arguments with reversed dict key order DO trip repeat_limit=1
    res_same, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'reordered_keys',
        steps=[
            ScriptStep(tool_calls=[{'id': 's1', 'name': 'pair', 'arguments': {'a': 1, 'b': 2}}]),
            ScriptStep(tool_calls=[{'id': 's2', 'name': 'pair', 'arguments': {'b': 2, 'a': 1}}]),
        ],
        config=cfg,
        tools=[pair_tool],
    )
    assert res_same.reason is TerminationReason.REPEATED_ACTION
    assert res_same.steps == 2
