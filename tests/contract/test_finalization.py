"""Contract tests for step-budget finalization, deterministic fallback, overrun handling, and tariff billing."""
import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from contract._driver import ScriptStep, run_contract_scenario
from pydantic import BaseModel, ConfigDict
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.context.context_window as cw_mod
import det_spine.runtime.history as history_mod
from det_spine import (
    MIN_EXPECTED_TOKENS,
    Budget,
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
    build_agent_services_from_yaml,
)
from det_spine.runtime.finalizer import _FINALIZE_OUTPUT_SCHEMA_SUFFIX, FINALIZE_ANCHOR
from det_spine.runtime.history import messages_to_canonical_history

# ---------------------------------------------------------------------------
# Step budget & finalization (LLM, FALLBACK, NONE)
# ---------------------------------------------------------------------------

async def test_budget_steps_llm_finalization_skips_postcondition(
        tmp_path: Path,
) -> None:
    """Exhausting max_steps=3 runs 3 tool steps plus 1 synthesis call (Finalization.LLM) and skips postcondition."""
    postcondition_called = False
    executed_values: list[str] = []

    def _never_called(_answer: str) -> tuple[bool, str]:
        nonlocal postcondition_called
        postcondition_called = True
        return False, 'must not run on BUDGET_STEPS'

    async def _recording_echo(value: str = 'ok') -> str:
        executed_values.append(value)
        return f'PAYLOAD:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_recording_echo, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    steps = [
        ScriptStep(tool_calls=[{'id': f'c{i}', 'name': 'echo', 'arguments': {'value': f'v{i}'}}])
        for i in range(1, 5)
    ]

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=steps,
        finalize_step=ScriptStep(text='Synthesized final answer'),
        config=cfg,
        tools=[echo_tool],
        run_postcondition=_never_called,
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Synthesized final answer'
    assert res.steps == 3
    assert spy.call_count == 4
    assert executed_values == ['v1', 'v2', 'v3']
    assert postcondition_called is False
    assert any(r['t'] == 'finalize' for r in records)
    assert not any(r['t'] == 'postcondition' for r in records)


@pytest.mark.parametrize('with_postcondition', [False, True], ids=['without_postcondition', 'with_postcondition'])
async def test_fail_closed_on_budget_skips_finalization_on_budget_steps(
        tmp_path: Path,
        with_postcondition: bool,
) -> None:
    """fail_closed_on_budget=True skips finalize_after_max_steps unconditionally and returns answer=None / Finalization.NONE."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 2,
            'repeat_limit': 3,
            'finalize_on_max_steps': True,
            'fail_closed_on_budget': True,
        },
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_step=ScriptStep(text='must not be called'),
        config=cfg,
        tools=[echo_tool()],
        run_postcondition=(lambda _ans: (False, 'must not run')) if with_postcondition else None,
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.verified is False
    assert res.finalization is Finalization.NONE
    assert res.answer is None
    assert res.steps == 1
    assert spy.call_count == 1
    assert not any(r['t'] == 'finalize' for r in records)
    assert not any(r.get('kind') == 'finalization_fallback' for r in records)


@pytest.mark.parametrize(
    (
            'finalize_on_max_steps',
            'with_tool',
            'expected_finalization',
            'expected_answer',
            'expected_calls',
            'expected_history_len',
    ),
    [
        (False, True, Finalization.NONE, None, 2, 3),
        (True, True, Finalization.LLM, 'Synthesized after retry', 3, 4),
        (True, False, Finalization.NONE, None, 2, 2),
    ],
    ids=[
        'finalize_disabled_after_retry',
        'finalize_enabled_with_tool_after_retry',
        'finalize_enabled_without_tool_after_retry',
    ],
)
async def test_budget_steps_after_transient_retry_respects_finalization_policy(
        tmp_path: Path,
        finalize_on_max_steps: bool,
        with_tool: bool,
        expected_finalization: Finalization,
        expected_answer: str | None,
        expected_calls: int,
        expected_history_len: int,
) -> None:
    """When a transient 429 retry exhausts max_steps=2 ahead of UsageLimits, only finalize_after_max_steps may run."""
    cfg = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': finalize_on_max_steps},
        tools=['echo'],
    )

    second_step = (
        ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'x'}}])
        if with_tool
        else ScriptStep(text='rejected draft')
    )
    steps = [
        ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
        second_step,
        ScriptStep(text='must not be called as regular step'),
    ]

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=steps,
        finalize_step=ScriptStep(text='Synthesized after retry') if (finalize_on_max_steps and with_tool) else None,
        config=cfg,
        tools=[echo_tool()],
        run_postcondition=None if with_tool else (lambda _ans: (False, 'never satisfied')),
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is expected_finalization
    assert res.answer == expected_answer
    assert res.steps == 2
    assert res.history_len == expected_history_len
    assert spy.call_count == expected_calls

    if expected_finalization is Finalization.LLM:
        assert not spy.infos[-1].function_tools
        last_req = spy.messages[-1][-1]
        assert isinstance(last_req, ModelRequest)
        assert last_req.instructions is not None and FINALIZE_ANCHOR in last_req.instructions
        assert not any(
            isinstance(part, UserPromptPart) and FINALIZE_ANCHOR in str(part.content)
            for part in last_req.parts
        )
        assert any(r['t'] == 'finalize' for r in records)
    else:
        assert not any(r['t'] == 'finalize' for r in records)


@pytest.mark.parametrize(
    ('finalize_step', 'expected_finalization', 'expected_snippet'),
    [
        (ScriptStep(text='Synthesized after failed postcondition'), Finalization.LLM, 'Synthesized after failed'),
        (ScriptStep(text='   '), Finalization.FALLBACK, 'PAYLOAD:collected_data'),
    ],
    ids=['llm_synthesis', 'deterministic_fallback'],
)
async def test_postcondition_failure_on_final_step_triggers_finalization_with_observation(
        tmp_path: Path,
        finalize_step: ScriptStep,
        expected_finalization: Finalization,
        expected_snippet: str,
) -> None:
    """Failing postcondition on step == max_steps with tool history enters finalization with the failure observation."""
    postcondition_calls = 0

    def _strict_rule(_answer: str) -> tuple[bool, str]:
        nonlocal postcondition_calls
        postcondition_calls += 1
        return False, 'must include JSON summary'

    cfg = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'collected_data'}}]),
            ScriptStep(text='draft missing required format'),
        ],
        finalize_step=finalize_step,
        config=cfg,
        tools=[echo_tool()],
        run_postcondition=_strict_rule,
        run_postcondition_name='strict_json_rule',
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is expected_finalization
    assert res.answer is not None and expected_snippet in res.answer
    assert postcondition_calls == 1
    assert sum(1 for r in records if r['t'] == 'postcondition' and r['status'] == 'failed') == 1

    # The finalization call must receive the postcondition failure observation in its context window.
    finalize_msgs = messages_to_canonical_history(spy.messages[-1])

    assert any(
        'Postcondition not satisfied: must include JSON summary' in str(msg.get('content') or '')
        for msg in finalize_msgs
    )


class _FinalizeOutputSchema(BaseModel):
    model_config = ConfigDict(extra='forbid')

    intent: str
    priority: str


async def test_output_schema_failure_on_final_step_triggers_finalization_with_observation_and_json_suffix(
        tmp_path: Path,
) -> None:
    """Failing output_schema on step == max_steps with tool history enters finalization carrying both the schema observation and JSON suffix, while keeping verified=False and data=None."""
    cfg = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'collected_data'}}]),
            ScriptStep(text='plain prose draft violating schema'),
        ],
        finalize_step=ScriptStep(text='{"intent": "support", "priority": "high"}'),
        config=cfg,
        tools=[echo_tool()],
        output_schemas={'classification': _FinalizeOutputSchema},
        service_output_schema='classification',
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.verified is False
    assert res.finalization is Finalization.LLM
    assert res.answer == '{"intent": "support", "priority": "high"}'
    assert res.data is None
    assert spy.call_count == 3
    assert any(r['t'] == 'finalize' for r in records)

    pc_records = [r for r in records if r['t'] == 'postcondition']
    assert [(r['rule'], r['status']) for r in pc_records] == [
        ('output_schema:classification', 'failed'),
    ]

    finalize_messages = spy.messages[-1]
    last_req = finalize_messages[-1]
    assert isinstance(last_req, ModelRequest)
    assert last_req.instructions is not None
    assert FINALIZE_ANCHOR in last_req.instructions
    assert _FINALIZE_OUTPUT_SCHEMA_SUFFIX in last_req.instructions

    retry_parts = [part for part in last_req.parts if isinstance(part, RetryFeedbackPart)]
    assert len(retry_parts) == 1
    assert 'Output schema not satisfied:' in str(retry_parts[0].content)


async def test_finalization_cost_semantics_free_and_paid_overrun(
        tmp_path: Path,
) -> None:
    """Exhausted max_cost=0 does not block free-model finalization; paid cost overrun logs finalization_overrun."""
    # (A) Free model (max_cost=0, zero tariff): completes Finalization.LLM without overrun or fallback.
    cfg_free = make_agent_config(
        model={'tariff': {'input_cost_per_million': 0.0, 'output_cost_per_million': 0.0}},
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.0},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_free, rec_free, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'free',
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ok'}}],
                in_tokens=50,
                out_tokens=20,
            ),
        ],
        finalize_step=ScriptStep(text='Free synthesized answer', in_tokens=50, out_tokens=20),
        config=cfg_free,
        tools=[echo_tool()],
    )
    assert res_free.reason is TerminationReason.BUDGET_STEPS
    assert res_free.finalization is Finalization.LLM
    assert res_free.answer == 'Free synthesized answer'
    assert res_free.cost == 0.0
    assert not any(r.get('kind') == 'finalization_overrun' for r in rec_free)
    assert not any(r.get('kind') == 'finalization_fallback' for r in rec_free)

    # (B) Paid model: step 1 leaves enough room for pre-flight input cost ($0.006 >= ~$0.0045),
    #     then actual finalization tokens cross max_cost -> BUDGET_STEPS + overrun record.
    cfg_paid = make_agent_config(
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.01},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_paid, rec_paid, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'paid',
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ok'}}],
                in_tokens=20,
                out_tokens=20,
            ),
        ],
        finalize_step=ScriptStep(text='Paid synthesized answer', in_tokens=50, out_tokens=50),
        config=cfg_paid,
        tools=[echo_tool()],
    )
    assert res_paid.reason is TerminationReason.BUDGET_STEPS
    assert res_paid.finalization is Finalization.LLM
    assert res_paid.answer == 'Paid synthesized answer'
    assert res_paid.cost >= 0.01
    overruns = [r for r in rec_paid if r.get('kind') == 'finalization_overrun']
    assert len(overruns) == 1
    assert overruns[0]['message'] == TerminationReason.BUDGET_COST.value


async def test_finalization_time_expiry_in_request_vs_retry_backoff(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wall-clock expiry inside finalization emits budget_time; expiry during retry backoff emits budget_exhausted."""
    # (A) Expiry during the finalization model request -> finalization_fallback(message='budget_time').
    cfg_timeout = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 0.18, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_timeout, rec_timeout, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'in_request',
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_step=ScriptStep(text='too late', delay=0.35),
        config=cfg_timeout,
        tools=[echo_tool()],
    )
    assert res_timeout.reason is TerminationReason.BUDGET_STEPS
    assert res_timeout.finalization is Finalization.FALLBACK
    assert res_timeout.steps == 1
    assert res_timeout.answer is not None and 'PAYLOAD:saved' in res_timeout.answer
    fb_timeout = [r for r in rec_timeout if r.get('kind') == 'finalization_fallback']
    assert len(fb_timeout) == 1
    assert fb_timeout[0]['message'] == 'budget_time'

    # (B) Expiry during backoff sleep before retry -> second finalize call skipped, message='budget_exhausted'.
    clock = {'elapsed': 0.0}
    real_sleep = asyncio.sleep

    async def _expire_budget_on_backoff(delay: float, *args: Any, **kwargs: Any) -> Any:
        if delay > 0:
            clock['elapsed'] = 15.0
        return await real_sleep(0)

    monkeypatch.setattr(Budget, 'elapsed', lambda self: clock['elapsed'])
    monkeypatch.setattr(asyncio, 'sleep', _expire_budget_on_backoff)

    cfg_backoff = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 10.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_backoff, rec_backoff, _, spy_backoff = await run_contract_scenario(
        tmp_path=tmp_path / 'in_backoff',
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(text='must not be called after backoff expiry'),
        ],
        config=cfg_backoff,
        tools=[echo_tool()],
    )
    assert res_backoff.reason is TerminationReason.BUDGET_STEPS
    assert res_backoff.finalization is Finalization.FALLBACK
    assert res_backoff.steps == 1
    assert spy_backoff.call_count == 2
    assert res_backoff.answer is not None and 'PAYLOAD:saved' in res_backoff.answer
    fb_backoff = [r for r in rec_backoff if r.get('kind') == 'finalization_fallback']
    assert len(fb_backoff) == 1
    assert fb_backoff[0]['message'] == 'budget_exhausted'


@pytest.mark.parametrize(
    ('finalize_step', 'expected_code'),
    [
        (ScriptStep(text='   '), 'empty_reply'),
        (ScriptStep(text='cut off', incomplete_reason='max_output_tokens'), 'incomplete_reply'),
        (
                ScriptStep(tool_calls=[{'id': 'f1', 'name': 'echo', 'arguments': {'value': 'extra'}}]),
                'tool_calls_in_reply',
        ),
        (
                ScriptStep(error=ModelHTTPError(status_code=400, model_name='fake', body='bad')),
                'llm_error',
        ),
    ],
    ids=['empty_reply', 'incomplete_reply', 'tool_calls_in_reply', 'permanent_llm_error'],
)
async def test_finalization_failure_modes_emit_single_fallback_event(
        tmp_path: Path,
        finalize_step: ScriptStep,
        expected_code: str,
) -> None:
    """Invalid or failed finalization replies emit exactly one finalization_fallback event and return last_tool_ok."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_step=finalize_step,
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert res.history_len == 4

    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == expected_code
    assert not any(r['t'] == 'finalize' for r in records)


async def test_finalization_retries_transient_error_without_incrementing_steps(
        tmp_path: Path,
) -> None:
    """Transient 429 during finalization retries once without incrementing budget.steps; 2nd failure falls back."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    tool_step = ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'data'}}])

    # (A) Recover on retry -> Finalization.LLM, steps stays 1, zero finalization_fallback events
    res_ok, rec_ok, _, spy_ok = await run_contract_scenario(
        tmp_path=tmp_path / 'retry_ok',
        steps=[tool_step],
        finalize_steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(text='Recovered final synthesis'),
        ],
        config=cfg,
        tools=[echo_tool()],
    )
    assert res_ok.reason is TerminationReason.BUDGET_STEPS
    assert res_ok.finalization is Finalization.LLM
    assert res_ok.answer == 'Recovered final synthesis'
    assert res_ok.steps == 1
    assert spy_ok.call_count == 3
    assert any(r.get('kind') == 'finalization_retry' for r in rec_ok)
    assert any(r['t'] == 'finalize' for r in rec_ok)
    assert not any(r.get('kind') == 'finalization_fallback' for r in rec_ok)

    # (B) Both finalization attempts fail with 429 -> Finalization.FALLBACK, steps stays 1
    res_fb, rec_fb, _, spy_fb = await run_contract_scenario(
        tmp_path=tmp_path / 'retry_exhausted',
        steps=[tool_step],
        finalize_steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(text='must not be called'),
        ],
        config=cfg,
        tools=[echo_tool()],
    )
    assert res_fb.reason is TerminationReason.BUDGET_STEPS
    assert res_fb.finalization is Finalization.FALLBACK
    assert res_fb.answer is not None and 'PAYLOAD:data' in res_fb.answer
    assert res_fb.steps == 1
    assert spy_fb.call_count == 3
    fallbacks = [r for r in rec_fb if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'llm_transient'


@pytest.mark.parametrize(
    ('config_overrides', 'in_tokens', 'out_tokens'),
    [
        (
                {
                    'budget': {
                        'max_steps': 1,
                        'max_seconds': 30,
                        'max_tokens': MIN_EXPECTED_TOKENS + 100,
                        'max_cost': 0.5,
                    },
                },
                150,
                50,
        ),
        (
                {
                    'model': {'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
                    'budget': {'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.01},
                },
                50,
                40,
        ),
    ],
    ids=['tokens_below_minimum', 'preflight_cost_exceeds_remaining'],
)
async def test_finalization_skips_llm_when_preflight_budget_exhausted(
        tmp_path: Path,
        config_overrides: dict[str, Any],
        in_tokens: int,
        out_tokens: int,
) -> None:
    """If remaining tokens drop below MIN_EXPECTED_TOKENS or pre-flight cost exceeds remaining_cost, skip LLM and emit budget_exhausted."""
    cfg = make_agent_config(
        **config_overrides,
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}],
                in_tokens=in_tokens,
                out_tokens=out_tokens,
            ),
        ],
        finalize_step=ScriptStep(text='must not be called'),
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert spy.call_count == 1
    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'budget_exhausted'
    assert not any(r['t'] == 'finalize' for r in records)
    assert not any(r.get('kind') == 'finalization_overrun' for r in records)


async def test_finalization_accounting_failure_falls_back_without_retry(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """record_llm failure during finalization logs 'Failed to record finalization LLM usage.' and falls back with accounting_failed without retrying."""
    real_record = Budget.record_llm
    record_calls = 0

    def _fail_on_second_record(self: Budget, in_tokens: int, out_tokens: int, cost: float, **kwargs: Any) -> None:
        nonlocal record_calls
        record_calls += 1
        if record_calls == 2:
            raise RuntimeError('accounting failure')
        real_record(self, in_tokens, out_tokens, cost, **kwargs)

    monkeypatch.setattr(Budget, 'record_llm', _fail_on_second_record)
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        res, records, _, spy = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
            finalize_step=ScriptStep(text='unbilled final answer', in_tokens=10, out_tokens=5),
            config=cfg,
            tools=[echo_tool()],
        )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert 'unbilled final answer' not in res.answer
    assert spy.call_count == 2
    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'accounting_failed'

    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
    assert 'Failed to record finalization LLM usage.' in error_logs[0].message
    assert 'Failed to normalize finalization LLM response.' not in error_logs[0].message
    assert error_logs[0].step == 1
    assert error_logs[0].run_id == res.run_id
    assert error_logs[0].exc_info is not None
    assert error_logs[0].exc_info[0] is RuntimeError


async def test_finalization_normalization_failure_falls_back_without_retry_and_logs_distinct_error(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """normalize_model_response failure during finalization logs 'Failed to normalize finalization LLM response.' and falls back with accounting_failed."""

    def _fail_finalizer_normalize(_response: Any) -> Any:
        raise ValueError('finalizer normalization failure')

    monkeypatch.setattr('det_spine.runtime.finalizer.normalize_model_response', _fail_finalizer_normalize)
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        res, records, _, spy = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
            finalize_step=ScriptStep(text='unnormalized final answer', in_tokens=10, out_tokens=5),
            config=cfg,
            tools=[echo_tool()],
        )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert 'unnormalized final answer' not in res.answer
    assert spy.call_count == 2
    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'accounting_failed'
    assert not any(r['t'] == 'finalize' for r in records)

    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
    assert 'Failed to normalize finalization LLM response.' in error_logs[0].message
    assert 'Failed to record finalization LLM usage.' not in error_logs[0].message
    assert error_logs[0].step == 1
    assert error_logs[0].run_id == res.run_id
    assert error_logs[0].exc_info is not None
    assert error_logs[0].exc_info[0] is ValueError


async def test_yaml_optional_tariffs_bill_identically_in_step_and_finalizer_and_trace(
        tmp_path: Path,
) -> None:
    """YAML cached/cache-write/reasoning tariffs flow identically into instrumentation, finalizer, AgentResult, and JSONL trace."""
    yaml_path = write_agents_yaml(
        tmp_path,
        model={
            'tariff': {
                'input_cost_per_million': 2.0,
                'output_cost_per_million': 6.0,
                'cached_input_cost_per_million': 0.2,
                'cache_write_cost_per_million': 2.5,
                'reasoning_output_cost_per_million': 12.0,
            },
        },
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    calls = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            usage = RequestUsage(
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=400,
                cache_write_tokens=100,
                details={'reasoning_tokens': 200},
            )
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'ok'}, tool_call_id='c1')],
                    usage=usage,
                )
            return ModelResponse(
                parts=[TextPart(content='Final synthesized answer')],
                usage=usage,
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_yaml_tariffs') as writer:
            services = build_agent_services_from_yaml(
                yaml_path,
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[echo_tool()],
                max_concurrent_runs=1,
            )
            res = await services['default_agent'].run([user_msg('ping')])
            assert writer.flush()

    # billable_in=500 (@2.0), cached=400 (@0.2), cache_write=100 (@2.5), billable_out=300 (@6.0), reasoning=200 (@12.0)
    single_call_cost = (
                               500 * 2.0 + 400 * 0.2 + 100 * 2.5 + 300 * 6.0 + 200 * 12.0
                       ) / 1_000_000.0
    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Final synthesized answer'
    assert res.tokens == 3000
    assert res.in_tokens == 2000
    assert res.out_tokens == 1000
    assert res.cached_tokens == 800
    assert res.cache_write_tokens == 200
    assert res.reasoning_tokens == 400
    assert res.cost == pytest.approx(round(single_call_cost * 2, 6))
    assert res.trace_path is not None

    records = read_jsonl(res.trace_path)
    step_rec = [r for r in records if r['t'] == 'step'][0]
    fin_rec = [r for r in records if r['t'] == 'finalize'][0]
    finish_rec = [r for r in records if r['t'] == 'finish'][0]

    for rec in (step_rec, fin_rec):
        assert rec['cached_tokens'] == 400
        assert rec['cache_write_tokens'] == 100
        assert rec['reasoning_tokens'] == 200
        assert rec['cost'] == pytest.approx(round(single_call_cost, 6))

    assert finish_rec['tokens'] == 3000
    assert finish_rec['in_tokens'] == 2000
    assert finish_rec['out_tokens'] == 1000
    assert finish_rec['cached_tokens'] == 800
    assert finish_rec['cache_write_tokens'] == 200
    assert finish_rec['reasoning_tokens'] == 400


@pytest.mark.parametrize(
    ('phase', 'bad_details'),
    [
        ('step', {'cached_tokens': -1}),
        ('step', {'cache_write_tokens': -1}),
        ('step', {'reasoning_tokens': -1}),
        ('finalizer', {'cached_tokens': -1}),
        ('finalizer', {'cache_creation_input_tokens': -1}),
        ('finalizer', {'reasoning_tokens': -1}),
    ],
    ids=[
        'step_neg_cached_tokens',
        'step_neg_cache_write_tokens',
        'step_neg_reasoning_tokens',
        'finalizer_neg_cached_tokens',
        'finalizer_neg_cache_creation_tokens',
        'finalizer_neg_reasoning_tokens',
    ],
)
async def test_invalid_usage_metrics_fail_closed_in_step_and_finalizer(
        tmp_path: Path,
        phase: str,
        bad_details: dict[str, int],
) -> None:
    """Negative cache or reasoning token counts fail closed to LLM_ERROR on regular steps and FALLBACK/accounting_failed in finalizer."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    calls = 0

    def _bad_usage_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            if phase == 'step':
                return ModelResponse(
                    parts=[TextPart(content='unbilled answer')],
                    usage=RequestUsage(input_tokens=10, output_tokens=5, details=bad_details),
                )
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'saved'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='unbilled final answer')],
                usage=RequestUsage(input_tokens=10, output_tokens=5, details=bad_details),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_bad_usage_{phase}') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=_bad_usage_factory,
                trace_writer=writer,
                tools=[echo_tool()],
                max_concurrent_runs=1,
            )
            res = await services['agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)
    if phase == 'step':
        assert res.reason is TerminationReason.LLM_ERROR
        assert res.answer is None
        assert res.steps == 1
        assert any(r.get('kind') == 'llm_error' and r.get('message') == 'ValueError' for r in records)
    else:
        assert res.reason is TerminationReason.BUDGET_STEPS
        assert res.finalization is Finalization.FALLBACK
        assert res.answer is not None and 'PAYLOAD:saved' in res.answer
        assert 'unbilled final answer' not in res.answer
        assert calls == 2
        fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
        assert len(fallbacks) == 1
        assert fallbacks[0]['message'] == 'accounting_failed'
        assert not any(r['t'] == 'finalize' for r in records)


async def test_finalization_overrun_preserves_budget_steps_and_traces_overrun(
        tmp_path: Path,
) -> None:
    """A successful finalization pushing over max_tokens keeps BUDGET_STEPS + Finalization.LLM and logs overrun."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS + 200, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ok'}}],
                in_tokens=50,
                out_tokens=50,
            ),
        ],
        finalize_step=ScriptStep(text='Final over tokens', in_tokens=500, out_tokens=500),
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Final over tokens'
    overruns = [r for r in records if r.get('kind') == 'finalization_overrun']
    assert len(overruns) == 1
    assert overruns[0]['message'] == TerminationReason.BUDGET_TOKENS.value


async def test_finalization_context_overflow_falls_back_cleanly(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ContextOverflow during finalization context assembly skips LLM call and falls back with context_overflow."""
    real_prepare_model_history = history_mod.prepare_model_history
    calls = 0

    def _overflow_on_finalize_model_history(
            messages: Any, *, system_prompt: str, warning: str | None = None, **kwargs: Any,
    ) -> Any:
        nonlocal calls
        calls += 1
        if warning is not None and FINALIZE_ANCHOR in warning:
            raise cw_mod.ContextOverflow('finalize_overflow', 'Finalize context too large')
        return real_prepare_model_history(messages, system_prompt=system_prompt, warning=warning, **kwargs)

    monkeypatch.setattr(
        'det_spine.runtime.finalizer.prepare_model_history',
        _overflow_on_finalize_model_history,
    )

    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_step=ScriptStep(text='must not be called'),
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert calls == 1
    assert spy.call_count == 1
    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'context_overflow'
