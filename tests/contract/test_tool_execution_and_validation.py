"""Contract tests for base tool execution, output truncation, schema validation, malformed args, and unknown tools."""
from pathlib import Path
from typing import Any

import pytest
from _testing import EchoArgs, huge_tool, make_agent_config, user_msg
from contract._driver import ScriptStep, assert_zero_pii, run_contract_scenario
from pydantic import BaseModel, ConfigDict

from det_spine import (
    Finalization,
    TerminationReason,
    Tool,
    create_base_tools,
)
from det_spine._utils import stable_hash
from det_spine.runtime.history import messages_to_canonical_history


class _SpecialFieldArgs(BaseModel):
    model_config = ConfigDict(extra='allow')

    ctx: str
    self: str
    args: str
    kwargs: str


# ---------------------------------------------------------------------------
# Base tool execution, multi-turn history, <think> stripping, and zero-PII
# ---------------------------------------------------------------------------

async def test_get_datetime_tool_call_and_think_stripping(
        tmp_path: Path,
) -> None:
    """Executes get_datetime, computes token/cost totals, strips <think>, and keeps trace zero-PII."""
    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'tariff': {
                'input_cost_per_million': 0.43,
                'output_cost_per_million': 2.15,
            },
        },
        budget={'max_steps': 8, 'max_seconds': 120, 'max_tokens': 80_000, 'max_cost': 0.5},
        tools=['get_datetime'],
    )
    dialog = [
        user_msg('Capital of France?', role='user'),
        user_msg('Paris.', role='assistant'),
        user_msg('What time is it in Moscow?', role='user'),
    ]

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'get_datetime', 'arguments': {'timezone': 'Europe/Moscow'}}],
                in_tokens=1000,
                out_tokens=200,
            ),
            ScriptStep(
                text='<think>SECRET-REASONING</think>It is noon in Moscow.',
                in_tokens=1200,
                out_tokens=100,
            ),
        ],
        config=cfg,
        tools=create_base_tools(),
        dialog=dialog,
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'It is noon in Moscow.'
    assert res.steps == 2
    assert res.tokens == 2500
    assert res.cost == round((2200 * 0.43 + 300 * 2.15) / 1_000_000.0, 6)

    assert_zero_pii(raw_trace, ['Paris.', 'Europe/Moscow', 'SECRET-REASONING', 'It is noon in Moscow'])
    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 1
    assert tool_records[0]['tool'] == 'get_datetime'
    assert tool_records[0]['status'] == 'ok'
    assert tool_records[0]['args_keys'] == ['timezone']


# ---------------------------------------------------------------------------
# Output truncation (per-tool cap and fallback)
# ---------------------------------------------------------------------------

async def test_huge_tool_output_truncation_and_fallback_cap(
        tmp_path: Path,
) -> None:
    """Per-tool max_output_chars truncates tool output once and bounds deterministic_fallback without double-truncation."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['huge'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'huge', 'arguments': {}}])],
        finalize_step=ScriptStep(text='   '),
        config=cfg,
        tools=[huge_tool(name='huge', size=50_000, max_output_chars=300)],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None
    assert len(res.answer) < 500
    assert res.answer.count('[truncated ') == 1

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 1
    assert tool_records[0]['truncated'] is True
    assert tool_records[0]['bytes_out'] <= 350


# ---------------------------------------------------------------------------
# Schema validation errors, malformed JSON, special fields & unknown tools
# ---------------------------------------------------------------------------

async def test_tool_validation_error_recovers_without_leaking_extra_keys(
        tmp_path: Path,
) -> None:
    """Invalid tool arguments return a retryable validation error, let the model recover, and never leak raw field names."""
    invocations: list[str] = []

    async def _echo_fn(value: str = 'ok') -> str:
        invocations.append(value)
        return f'ok:{value}'

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{
                    'id': 'c1',
                    'name': 'echo',
                    'arguments': {'value': 123, 'secret_api_token': 'SECRET-VAL-999'},
                }],
            ),
            ScriptStep(
                tool_calls=[{'id': 'c2', 'name': 'echo', 'arguments': {'value': 'fixed'}}],
            ),
            ScriptStep(text='Recovered after validation'),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Recovered after validation'
    assert invocations == ['fixed']
    assert_zero_pii(raw_trace, ['secret_api_token', 'SECRET-VAL-999'])

    tool_records = [r for r in records if r['t'] == 'tool']
    assert any(
        r['status'] == 'error' and r['error_code'] == 'validation' and r['args_keys'] == [] for r in tool_records)
    assert any(r['status'] == 'ok' and r['args_keys'] == ['value'] for r in tool_records)


@pytest.mark.parametrize(
    'configured_tools',
    [('echo',), ()],
    ids=['with_registered_tools', 'without_tools'],
)
async def test_unknown_tool_recovers_on_next_step(
        tmp_path: Path,
        configured_tools: tuple[str, ...],
) -> None:
    """Calling an unregistered tool (with or without registered tools) redacts its name in step/tool traces and recovers."""

    async def _echo_fn(value: str = 'ok') -> str:
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=configured_tools,
    )

    res, records, raw_trace, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'u1', 'name': 'nonexistent_tool', 'arguments': {}}]),
            ScriptStep(text='Recovered from unknown tool'),
        ],
        config=cfg,
        tools=[echo_tool] if configured_tools else [],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Recovered from unknown tool'
    assert res.steps == 2
    assert spy.call_count == 2
    assert_zero_pii(raw_trace, ['nonexistent_tool'])

    expected_hash = stable_hash('nonexistent_tool')
    step_rec = [r for r in records if r['t'] == 'step'][0]
    tool_rec = [r for r in records if r['t'] == 'tool' and r['error_code'] == 'unknown_tool'][0]
    assert step_rec['tools'] == [f'<unknown:{expected_hash}>']
    assert tool_rec['tool'] == '<unknown>'
    assert tool_rec['tool_name_hash'] == expected_hash

    second_msgs = messages_to_canonical_history(spy.messages[1])
    tool_outputs = [str(m.get('content') or '') for m in second_msgs if m.get('role') == 'tool']
    assert len(tool_outputs) == 1
    assert 'nonexistent_tool' in tool_outputs[0]
    if configured_tools:
        assert 'echo' in tool_outputs[0]
    else:
        assert 'echo' not in tool_outputs[0]


async def test_hallucinated_tool_call_on_toolless_agent_finalizes_at_max_steps(
        tmp_path: Path,
) -> None:
    """A hallucinated tool call on a tools=[] agent at max_steps=1 counts as tool history and runs finalization."""
    cfg_max1 = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=(),
    )
    res_fin, rec_fin, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'g1', 'name': 'ghost_tool', 'arguments': {}}])],
        finalize_step=ScriptStep(text='Synthesized after ghost tool'),
        config=cfg_max1,
        tools=[],
    )
    assert res_fin.reason is TerminationReason.BUDGET_STEPS
    assert res_fin.finalization is Finalization.LLM
    assert res_fin.answer == 'Synthesized after ghost tool'
    assert any(r['t'] == 'tool' and r['error_code'] == 'unknown_tool' for r in rec_fin)


@pytest.mark.parametrize(
    'loop_call',
    [
        {'name': 'nonexistent_tool', 'arguments': {}},
        {'name': 'echo', 'arguments': {'value': 123}},
        {'name': 'echo', 'arguments': '{bad-json'},
    ],
    ids=['unknown_tool_loop', 'validation_error_loop', 'malformed_json_loop'],
)
async def test_repeated_unknown_tool_or_validation_error_trips_repeated_action(
        tmp_path: Path,
        loop_call: dict[str, Any],
) -> None:
    """Repeating an unknown tool, invalid schema, or malformed JSON past repeat_limit stops with REPEATED_ACTION on step 3."""

    async def _echo_fn(value: str = 'ok') -> str:
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 2, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    steps = [
        ScriptStep(tool_calls=[{'id': f'c{i}', **loop_call}])
        for i in range(1, 5)
    ]

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=steps,
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.REPEATED_ACTION
    assert res.answer is None
    assert res.steps == 3


@pytest.mark.parametrize(
    'raw_args',
    ['{bad-json', '[1, 2]', '42'],
    ids=['invalid_json', 'json_array', 'json_scalar'],
)
async def test_malformed_tool_arguments_preserve_billing_and_recover(
        tmp_path: Path,
        raw_args: str,
) -> None:
    """Syntactically broken JSON or non-object tool arguments preserve billing, trace validation error, and recover."""

    async def _echo_fn(value: str = 'ok') -> str:
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        model={'tariff': {'input_cost_per_million': 1.0, 'output_cost_per_million': 2.0}},
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': raw_args}],
                in_tokens=100,
                out_tokens=40,
            ),
            ScriptStep(
                text='Recovered after malformed args',
                in_tokens=120,
                out_tokens=30,
            ),
        ],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Recovered after malformed args'
    assert res.steps == 2
    assert res.tokens == 290
    assert res.cost == round((220 * 1.0 + 70 * 2.0) / 1_000_000.0, 6)
    assert spy.call_count == 2

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 1
    assert tool_records[0]['tool'] == 'echo'
    assert tool_records[0]['status'] == 'error'
    assert tool_records[0]['error_code'] == 'validation'
    assert tool_records[0]['args_keys'] == []
    assert tool_records[0]['retryable'] is True


async def test_malformed_tool_arguments_at_max_steps_trigger_finalization(
        tmp_path: Path,
) -> None:
    """A malformed JSON tool call at max_steps=1 sets has_tool_results, traces validation error, and runs finalization."""

    async def _echo_fn(value: str = 'ok') -> str:
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': '{bad-json'}])],
        finalize_step=ScriptStep(text='Synthesized after malformed args'),
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Synthesized after malformed args'
    assert any(r['t'] == 'tool' and r['error_code'] == 'validation' for r in records)
    assert any(r['t'] == 'finalize' for r in records)


async def test_special_tool_field_names_and_extra_allow_redaction(
        tmp_path: Path,
) -> None:
    """Tools declaring ctx/self/args/kwargs execute without signature collision and redact undeclared extra keys."""
    captured_payload: dict[str, Any] = {}

    async def _special_fn(**data: Any) -> str:
        captured_payload.update(data)
        return f"{data['ctx']}|{data['self']}|{data['args']}|{data['kwargs']}"

    special_tool = Tool(
        name='special',
        description='Accepts reserved-looking field names',
        fn=_special_fn,
        args_model=_SpecialFieldArgs,
    )
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['special'],
    )

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{
                    'id': 'sp1',
                    'name': 'special',
                    'arguments': {
                        'ctx': 'c_val',
                        'self': 's_val',
                        'args': 'a_val',
                        'kwargs': 'k_val',
                        'undeclared_secret_key': 'SECRET-EXTRA-PAYLOAD',
                    },
                }],
            ),
            ScriptStep(text='Special fields handled'),
        ],
        config=cfg,
        tools=[special_tool],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Special fields handled'
    assert captured_payload['ctx'] == 'c_val'
    assert captured_payload['self'] == 's_val'
    assert captured_payload['args'] == 'a_val'
    assert captured_payload['kwargs'] == 'k_val'
    assert_zero_pii(raw_trace, ['undeclared_secret_key', 'SECRET-EXTRA-PAYLOAD'])

    tool_records = [r for r in records if r['t'] == 'tool']
    assert len(tool_records) == 1
    assert tool_records[0]['status'] == 'ok'
    assert tool_records[0]['args_keys'] == ['args', 'ctx', 'kwargs', 'self']
