"""Contract tests for Zero-PII tracing, best-effort trace resilience, and finish consistency."""
from pathlib import Path
from typing import Any

import pytest
from _testing import EchoArgs, echo_tool, make_agent_config, user_msg
from contract._driver import ScriptStep, assert_zero_pii, run_contract_scenario

import det_spine
from det_spine import (
    TRACE_SCHEMA_VERSION,
    Budget,
    BudgetLimits,
    Finalization,
    PydanticAgentRunner,
    TerminationReason,
    Tool,
    Trace,
    TraceWriter,
)
from det_spine._utils import stable_hash

# ---------------------------------------------------------------------------
# Comprehensive Zero-PII audit across all trace event types
# ---------------------------------------------------------------------------

async def test_comprehensive_zero_pii_audit_across_all_events(
        tmp_path: Path,
) -> None:
    """No raw secret from system prompt, dialog, tool args/output, postcondition note, or answer leaks to JSONL."""

    async def _secret_tool_fn(value: str = 'ok') -> str:
        return f'SECRET-TOOL-OUTPUT:{value}'

    secret_tool = Tool(name='secret_tool', description='Echoes secret', fn=_secret_tool_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        system_prompt='SECRET-SYSTEM-PROMPT-111',
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['secret_tool'],
    )
    dialog = [
        user_msg('SECRET-USER-TURN-222', role='user'),
        user_msg('SECRET-ASSISTANT-TURN-333', role='assistant'),
        user_msg('SECRET-LATEST-QUESTION-444', role='user'),
    ]

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{
                    'id': 'c1',
                    'name': 'secret_tool',
                    'arguments': {'value': 123, 'secret_extra_field': 'SECRET-EXTRA-VAL-555'},
                }],
            ),
            ScriptStep(
                tool_calls=[{'id': 'c2', 'name': 'secret_tool', 'arguments': {'value': 'SECRET-ARG-VAL-666'}}],
            ),
            ScriptStep(text='SECRET-DRAFT-ANSWER-777'),
            ScriptStep(text='<think>SECRET-THOUGHT-888</think>VALID-SECRET-FINAL-999'),
        ],
        config=cfg,
        tools=[secret_tool],
        dialog=dialog,
        run_postcondition=lambda ans: (
            (True, 'SECRET-PC-PASS-NOTE') if ans.startswith('VALID-') else (False, 'SECRET-PC-FAIL-NOTE')
        ),
        run_postcondition_name='audit_rule',
    )

    assert res.reason is TerminationReason.DONE
    assert res.answer == 'VALID-SECRET-FINAL-999'

    assert_zero_pii(raw_trace, [
        'SECRET-SYSTEM-PROMPT-111',
        'SECRET-USER-TURN-222',
        'SECRET-ASSISTANT-TURN-333',
        'SECRET-LATEST-QUESTION-444',
        'secret_extra_field',
        'SECRET-EXTRA-VAL-555',
        'SECRET-ARG-VAL-666',
        'SECRET-TOOL-OUTPUT',
        'SECRET-DRAFT-ANSWER-777',
        'SECRET-THOUGHT-888',
        'VALID-SECRET-FINAL-999',
        'SECRET-PC-FAIL-NOTE',
        'SECRET-PC-PASS-NOTE',
    ])

    assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)
    assert records[0]['t'] == 'start'
    assert records[0]['det_spine_version'] == det_spine.__version__
    assert records[0]['model'] == cfg.model.model_name
    assert records[0]['budget_limits'] == cfg.budget.model_dump()

    record_types = {r['t'] for r in records}
    assert {'start', 'step', 'tool', 'postcondition', 'finish'}.issubset(record_types)

    step_recs = [r for r in records if r['t'] == 'step']
    assert all(
        r['visible_tools'] == ['secret_tool']
        and r['dropped_msgs'] == 0
        and r['window_chars'] > 0
        and r['tool_schema_chars'] > 0
        for r in step_recs
    )

    ok_tool_rec = [r for r in records if r['t'] == 'tool' and r['status'] == 'ok'][0]
    assert ok_tool_rec['args_hash'] == stable_hash({'value': 'SECRET-ARG-VAL-666'})

    pc_recs = [r for r in records if r['t'] == 'postcondition']
    assert [r['diag_hash'] for r in pc_recs] == [
        stable_hash('SECRET-PC-FAIL-NOTE'),
        stable_hash('SECRET-PC-PASS-NOTE'),
    ]

    finish_rec = [r for r in records if r['t'] == 'finish'][0]
    assert finish_rec['steps'] == res.steps
    assert finish_rec['tokens'] == res.tokens
    assert finish_rec['cost'] == res.cost
    assert finish_rec['seconds'] == res.seconds


# ---------------------------------------------------------------------------
# Trace resilience: Trace.step() / Trace.finalize() failure and finish consistency
# ---------------------------------------------------------------------------

async def test_trace_step_failure_is_best_effort_without_retry_or_double_billing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside Trace.step() is swallowed without retrying the LLM or double-counting tokens."""

    def _boom_step(self: Trace, *args: Any, **kwargs: Any) -> None:
        raise OSError('simulated trace step failure')

    monkeypatch.setattr(Trace, 'step', _boom_step)
    cfg = make_agent_config(tools=[])

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='ok despite trace failure', in_tokens=100, out_tokens=25)],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'ok despite trace failure'
    assert res.steps == 1
    assert res.tokens == 125
    assert spy.call_count == 1


async def test_trace_finalize_failure_is_best_effort_without_losing_answer_or_retrying(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside Trace.finalize() is swallowed without losing the finalized answer or retrying the LLM."""

    def _boom_finalize(self: Trace, *args: Any, **kwargs: Any) -> None:
        raise OSError('simulated trace finalize failure')

    monkeypatch.setattr(Trace, 'finalize', _boom_finalize)

    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}],
                in_tokens=40,
                out_tokens=10,
            ),
        ],
        finalize_steps=[
            ScriptStep(text='finalized despite trace failure', in_tokens=60, out_tokens=20),
            ScriptStep(text='must not retry finalization', in_tokens=60, out_tokens=20),
        ],
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'finalized despite trace failure'
    assert res.steps == 1
    assert res.tokens == 130
    assert spy.call_count == 2


def test_runner_finish_samples_elapsed_once_for_result_and_trace_consistency(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PydanticAgentRunner._finish() shares one elapsed sample across AgentResult, Trace.finish(), and budget.snapshot()."""
    samples = iter([1.24, 1.26, 9.99])
    monkeypatch.setattr(Budget, 'elapsed', lambda self: next(samples))

    budget = Budget(
        limits=BudgetLimits(max_steps=5, max_seconds=30.0, max_tokens=10_000, max_cost=0.5),
        steps=2,
        tokens=150,
        cost=0.0023456,
    )

    with TraceWriter(tmp_path / 'runs_finish_consistency') as writer:
        with Trace(writer, agent_name='ag') as trace:
            result = PydanticAgentRunner._finish(
                trace=trace,
                budget=budget,
                reason=TerminationReason.DONE,
                answer='ok',
                history_len=2,
            )
        assert writer.flush()
        records = trace.records()

    assert [r['t'] for r in records] == ['start', 'finish']
    assert all(r['schema_version'] == TRACE_SCHEMA_VERSION for r in records)
    finish_rec = records[1]
    assert result.seconds == 1.24
    assert finish_rec['seconds'] == 1.24
    assert finish_rec['budget']['seconds'] == '1.2/30.0'
    assert finish_rec['steps'] == result.steps == 2
    assert finish_rec['tokens'] == result.tokens == 150
    assert finish_rec['cost'] == result.cost == round(0.0023456, 6)
    assert next(samples) == 1.26
