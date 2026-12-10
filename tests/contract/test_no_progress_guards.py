"""Contract tests for NO_PROGRESS, OUTPUT_TRUNCATED, and CONTENT_FILTER guards."""
import logging
from pathlib import Path

import pytest
from _testing import EchoArgs, make_agent_config
from contract._driver import ScriptStep, run_contract_scenario

from det_spine import (
    MIN_EXPECTED_TOKENS,
    Finalization,
    IncompleteReason,
    TerminationReason,
    Tool,
)
from det_spine.runtime.history import messages_to_canonical_history

# ---------------------------------------------------------------------------
# NO_PROGRESS: empty_limit, reasoning-only replies, max_output_tokens, content_filter, error, unknown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('empty_limit', 'max_steps'),
    [(2, 6), (5, 7)],
    ids=['empty_limit_2', 'empty_limit_5_upper_bound'],
)
async def test_empty_and_think_only_replies_obey_empty_limit(
        tmp_path: Path,
        empty_limit: int,
        max_steps: int,
) -> None:
    """Blank replies and replies containing only <think>/<reasoning> tags count toward empty_limit."""
    cfg = make_agent_config(
        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': empty_limit, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=[],
    )
    blank_variants = [
        ScriptStep(text='   '),
        ScriptStep(text='<think>only internal thought</think>'),
        ScriptStep(text='<reasoning>more thought</reasoning>'),
        ScriptStep(text='<think>unclosed truncated thought...'),
        ScriptStep(text=''),
        ScriptStep(text=' \n\t '),
    ]

    # (A) empty_limit blank/think-only replies within limit -> recovers on step empty_limit + 1
    res_rec, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'recover',
        steps=[*blank_variants[:empty_limit], ScriptStep(text='actual answer')],
        config=cfg,
        tools=[],
    )
    assert res_rec.reason is TerminationReason.DONE_UNVERIFIED
    assert res_rec.answer == 'actual answer'
    assert res_rec.steps == empty_limit + 1

    # (B) empty_limit + 1 blank/think-only replies exceed limit -> NO_PROGRESS
    res_fail, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'exceed',
        steps=blank_variants[: empty_limit + 1],
        config=cfg,
        tools=[],
    )
    assert res_fail.reason is TerminationReason.NO_PROGRESS
    assert res_fail.answer is None
    assert res_fail.steps == empty_limit + 1


async def test_no_progress_counter_resets_after_tool_progress(
        tmp_path: Path,
) -> None:
    """A valid tool call resets consecutive_no_progress_steps so subsequent empty retries stay within empty_limit."""

    async def _echo_fn(value: str = 'ok') -> str:
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(text=''),
            ScriptStep(text='   '),
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'progress'}}]),
            ScriptStep(text=''),
            ScriptStep(text='   '),
            ScriptStep(text='completed after reset'),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'completed after reset'
    assert res.steps == 6


async def test_incomplete_max_output_tokens_discards_tools_obeys_truncation_limit_and_resets(
        tmp_path: Path,
) -> None:
    """max_output_tokens discards partial text and truncated tool_calls, obeys truncation_limit (0, 1, 3), and resets on progress."""
    tool_invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal tool_invocations
        tool_invocations += 1
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)

    # (A) truncation_limit=0 terminates immediately on the first truncated reply
    cfg_zero = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'truncation_limit': 0, 'finalize_on_max_steps': True},
        tools=[],
    )
    res_zero, _, _, spy_zero = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_0',
        steps=[
            ScriptStep(text='partial 1', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(text='never reached'),
        ],
        config=cfg_zero,
        tools=[],
    )
    assert res_zero.reason is TerminationReason.OUTPUT_TRUNCATED
    assert res_zero.answer is None
    assert res_zero.steps == 1
    assert spy_zero.call_count == 1

    # (B) Default truncation_limit=1 stops on the 2nd consecutive truncated reply with OUTPUT_TRUNCATED
    cfg_default = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_stop, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'exceed_trunc',
        steps=[
            ScriptStep(text='partial 1', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(text='partial 2', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(text='never reached'),
        ],
        config=cfg_default,
        tools=[echo_tool],
    )
    assert res_stop.reason is TerminationReason.OUTPUT_TRUNCATED
    assert res_stop.answer is None
    assert res_stop.steps == 2

    # (C) truncation_limit=3 with empty_limit=1 discards truncated tool calls and reasoning-starvation replies without executing tools
    cfg_high_trunc = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 1, 'repeat_limit': 3, 'truncation_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_three, records_three, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_3_recover',
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'partial'}}],
                incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS,
            ),
            ScriptStep(
                text='',
                out_tokens=256,
                reasoning_tokens=256,
                incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS,
            ),
            ScriptStep(text='p3', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(text='recovered after 3 truncations'),
        ],
        config=cfg_high_trunc,
        tools=[echo_tool],
    )
    assert res_three.reason is TerminationReason.DONE_UNVERIFIED
    assert res_three.answer == 'recovered after 3 truncations'
    assert res_three.steps == 4
    assert tool_invocations == 0
    step_decisions = [r['decision'] for r in records_three if r['t'] == 'step']
    assert step_decisions == ['incomplete', 'incomplete', 'incomplete', 'answer']

    res_empty_still_capped, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_3_empty_cap',
        steps=[
            ScriptStep(text=''),
            ScriptStep(text='   '),
        ],
        config=cfg_high_trunc,
        tools=[echo_tool],
    )
    assert res_empty_still_capped.reason is TerminationReason.NO_PROGRESS
    assert res_empty_still_capped.steps == 2

    # (D) A valid tool step resets truncation_steps_since_progress under truncation_limit=1
    cfg_reset = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'truncation_limit': 1, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_reset, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'reset_on_progress',
        steps=[
            ScriptStep(text='partial before tool', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ok'}}]),
            ScriptStep(text='partial after tool', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
            ScriptStep(text='completed after reset'),
        ],
        config=cfg_reset,
        tools=[echo_tool],
    )
    assert res_reset.reason is TerminationReason.DONE_UNVERIFIED
    assert res_reset.answer == 'completed after reset'
    assert res_reset.steps == 4
    assert tool_invocations == 1


async def test_mixed_empty_and_truncation_series_use_independent_counters(
        tmp_path: Path,
) -> None:
    """E2E smoke: mixed empty and truncation series enforce empty_limit and truncation_limit independently."""
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 1,
            'truncation_limit': 1,
            'repeat_limit': 3,
            'finalize_on_max_steps': True,
        },
        tools=[],
    )
    empty_step = ScriptStep(text='   ')
    trunc_step = ScriptStep(text='partial draft', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS)

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[empty_step, trunc_step, trunc_step, ScriptStep(text='never reached')],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.OUTPUT_TRUNCATED
    assert res.answer is None
    assert res.steps == 3
    assert spy.call_count == 3


async def test_incomplete_unknown_reason_discards_reply_and_recovers(
        tmp_path: Path,
) -> None:
    """incomplete_reason='unknown' discards the partial reply, sends [observation] incomplete (unknown), and recovers on step 2."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(text='discarded unknown partial draft', incomplete_reason=IncompleteReason.UNKNOWN),
            ScriptStep(text='recovered complete answer'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered complete answer'
    assert res.steps == 2
    assert spy.call_count == 2

    second_msgs = messages_to_canonical_history(spy.messages[1])

    assert all('discarded unknown partial draft' not in str(m.get('content') or '') for m in second_msgs)
    assert any(
        m.get('role') == 'user'
        and '[observation]' in str(m.get('content') or '')
        and 'incomplete (unknown)' in str(m.get('content') or '')
        for m in second_msgs
    )

    step_records = [r for r in records if r['t'] == 'step']
    assert [(r['decision'], r['incomplete_reason']) for r in step_records] == [
        ('incomplete', 'unknown'),
        ('answer', None),
    ]


async def test_finish_reason_error_discards_fragment_and_obeys_empty_limit(
        tmp_path: Path,
) -> None:
    """finish_reason='error' discards partial text/tool calls, obeys empty_limit, and triggers finalizer fallback."""
    tool_invocations = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal tool_invocations
        tool_invocations += 1
        return f'PAYLOAD:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    # (A) Partial text and tool call with finish_reason='error' are discarded without executing tools, then recover
    res_rec, rec_rec, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'recover',
        steps=[
            ScriptStep(text='broken partial fragment', incomplete_reason=IncompleteReason.ERROR),
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'truncated'}}],
                incomplete_reason=IncompleteReason.ERROR,
            ),
            ScriptStep(text='clean recovered answer'),
        ],
        config=cfg,
        tools=[echo_tool],
    )
    assert res_rec.reason is TerminationReason.DONE_UNVERIFIED
    assert res_rec.answer == 'clean recovered answer'
    assert res_rec.steps == 3
    assert tool_invocations == 0
    step_records = [r for r in rec_rec if r['t'] == 'step']
    assert [(r['decision'], r['incomplete_reason']) for r in step_records] == [
        ('incomplete', 'error'),
        ('incomplete', 'error'),
        ('answer', None),
    ]

    # (B) Consecutive finish_reason='error' exceeding empty_limit=2 -> NO_PROGRESS
    res_stop, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'exceed',
        steps=[
            ScriptStep(text='frag 1', incomplete_reason=IncompleteReason.ERROR),
            ScriptStep(text='frag 2', incomplete_reason=IncompleteReason.ERROR),
            ScriptStep(text='frag 3', incomplete_reason=IncompleteReason.ERROR),
        ],
        config=cfg,
        tools=[echo_tool],
    )
    assert res_stop.reason is TerminationReason.NO_PROGRESS
    assert res_stop.answer is None
    assert res_stop.steps == 3

    # (C) Finalizer receiving finish_reason='error' falls back deterministically with incomplete_reply
    cfg_fin = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_fin, rec_fin, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'finalize',
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_step=ScriptStep(text='corrupted final fragment', incomplete_reason=IncompleteReason.ERROR),
        config=cfg_fin,
        tools=[echo_tool],
    )
    assert res_fin.reason is TerminationReason.BUDGET_STEPS
    assert res_fin.finalization is Finalization.FALLBACK
    assert res_fin.answer is not None and 'PAYLOAD:saved' in res_fin.answer
    fallbacks = [r for r in rec_fin if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'incomplete_reply'


async def test_content_filter_fails_fast_and_truncated_overrun_drops_draft(
        tmp_path: Path,
) -> None:
    """content_filter terminates immediately on step 1 with CONTENT_FILTER; truncated reply over max_tokens drops draft."""
    # (A) content_filter fails fast regardless of empty_limit=5
    cfg_cf = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 5, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=[],
    )
    res_cf, _, _, spy_cf = await run_contract_scenario(
        tmp_path=tmp_path / 'content_filter',
        steps=[ScriptStep(text='blocked partial', incomplete_reason=IncompleteReason.CONTENT_FILTER)],
        config=cfg_cf,
        tools=[],
    )
    assert res_cf.reason is TerminationReason.CONTENT_FILTER
    assert res_cf.answer is None
    assert res_cf.steps == 1
    assert spy_cf.call_count == 1

    # (B) Truncated reply that also pushes usage over max_tokens -> BUDGET_TOKENS with answer=None
    cfg_overrun = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=[],
    )
    res_over, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'trunc_overrun',
        steps=[
            ScriptStep(
                text='cut off mid sentence',
                in_tokens=MIN_EXPECTED_TOKENS,
                out_tokens=100,
                incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS,
            ),
        ],
        config=cfg_overrun,
        tools=[],
    )
    assert res_over.reason is TerminationReason.BUDGET_TOKENS
    assert res_over.answer is None


async def test_empty_and_incomplete_responses_emit_diagnostic_warnings(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty and incomplete LLM responses emit WARNING logs with token usage and structured extras including run_id."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=[],
    )

    with caplog.at_level(logging.WARNING, logger='det_spine.runtime.instrumentation'):
        res, _, _, _ = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[
                ScriptStep(
                    text='<think>only reasoning</think>',
                    in_tokens=15,
                    out_tokens=40,
                    reasoning_tokens=30,
                ),
                ScriptStep(
                    text='partial draft',
                    in_tokens=25,
                    out_tokens=60,
                    reasoning_tokens=20,
                    incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS,
                ),
                ScriptStep(text='final ok'),
            ],
            config=cfg,
            tools=[],
        )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'final ok'

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2

    assert 'Empty LLM response' in warnings[0].message
    assert 'reasoning_tokens=30' in warnings[0].message
    assert warnings[0].step == 1
    assert warnings[0].run_id == res.run_id

    assert 'Incomplete LLM response discarded' in warnings[1].message
    assert 'reasoning_tokens=20' in warnings[1].message
    assert warnings[1].step == 2
    assert warnings[1].run_id == res.run_id
    assert warnings[1].incomplete_reason == 'max_output_tokens'
