"""Deterministic adversarial eval suite verifying runaway prevention, recovery rate, budgets, and Zero-PII."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    MalformedMode,
    RateLimitFault,
    StructuredOutputMode,
    TruncationMode,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    make_fanout_bomb_model,
    make_infinite_tool_loop_model,
    make_malformed_and_ungrounded_model,
    make_rate_limit_storm_model,
    make_structured_output_adversarial_model,
    make_tool,
    make_truncation_storm_model,
    read_jsonl,
    user_msg,
)
from contract._driver import assert_zero_pii
from pydantic import BaseModel, ConfigDict

from det_spine import (
    TRACE_SCHEMA_VERSION,
    UNSET,
    AgentResult,
    RetrySettings,
    TerminationReason,
    Tool,
    Toolset,
    TraceWriter,
    Unset,
    build_agent_services,
)

_ZERO_BACKOFF_RETRY = RetrySettings(max_retries=1, backoff_seconds=0.0, min_timeout_seconds=0.01)


@dataclass(frozen=True, slots=True)
class _EvalRun:
    """Outcome bundle returned by :func:`_run_adversarial_case`."""

    result: AgentResult
    records: list[dict[str, Any]]
    raw_trace: str
    model_calls: int


async def _run_adversarial_case(
        *,
        tmp_path: Path,
        case_id: str,
        model: Any,
        model_calls: list[int],
        config: Any,
        tools: list[Tool] | None = None,
        toolsets: list[Toolset] | None = None,
        postconditions: dict[str, Any] | None = None,
        output_schemas: dict[str, type[BaseModel]] | None = None,
        run_output_schema: type[BaseModel] | None | Unset = UNSET,
        run_output_schema_name: str | None = None,
        prompt: str = 'SECRET-USER-PROMPT: run adversarial eval',
        provider: str | None = 'openai',
) -> _EvalRun:
    """Execute one adversarial scenario through AgentService with TraceWriter and zero-backoff retries."""
    cfg = config.model_copy(update={'retry': _ZERO_BACKOFF_RETRY})
    runs_dir = tmp_path / f'runs_{case_id}'

    with assert_no_resource_warnings():
        with TraceWriter(runs_dir, max_files=None, ttl_days=None) as writer:
            services = build_agent_services(
                {'eval_agent': cfg},
                model_factory=lambda _settings: model,
                provider=provider,
                trace_writer=writer,
                tools=tools if tools is not None else [],
                toolsets=toolsets,
                postconditions=postconditions,
                output_schemas=output_schemas,
                max_concurrent_runs=1,
            )
            result = await services['eval_agent'].run(
                [user_msg(prompt)],
                output_schema=run_output_schema,
                output_schema_name=run_output_schema_name,
            )
            assert writer.flush()

    assert result.trace_path is not None
    raw_trace = Path(result.trace_path).read_text(encoding='utf-8')
    records = read_jsonl(result.trace_path)
    assert all(rec['schema_version'] == TRACE_SCHEMA_VERSION for rec in records)
    assert result.steps <= cfg.budget.max_steps
    assert_zero_pii(raw_trace, ['SECRET-USER-PROMPT'])

    return _EvalRun(
        result=result,
        records=records,
        raw_trace=raw_trace,
        model_calls=len(model_calls),
    )


# ---------------------------------------------------------------------------
# 1. Runaway prevention: tool loops, fan-out bombs, non-retryable storms, malformed envelopes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'tool_fails',
    [True, False],
    ids=['failing_tool_cached', 'succeeding_tool'],
)
async def test_adversarial_infinite_tool_loop_halts_at_repeat_limit(
        tmp_path: Path,
        tool_fails: bool,
) -> None:
    """Repeating an identical tool call (failing or succeeding) halts at repeat_limit + 1 and caches non-retryable failures."""
    backend_calls = 0
    tool_name = 'broken' if tool_fails else 'echo'
    arg_secret = 'SECRET-LOOP-ARG' if tool_fails else 'SECRET-LOOP-OK'
    out_secret = 'SECRET-BACKEND-BOOM' if tool_fails else 'SECRET-TOOL-OUT'

    async def _tool_fn(value: str = 'ok') -> str:
        nonlocal backend_calls
        backend_calls += 1
        if tool_fails:
            raise RuntimeError(f'{out_secret}:{value}')
        return f'{out_secret}:{value}'

    tool = Tool(name=tool_name, description='Loop test tool', fn=_tool_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    repeat_limit = 2
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': repeat_limit, 'finalize_on_max_steps': False},
        tools=[tool_name],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'loop_{tool_name}',
        model=make_infinite_tool_loop_model(
            tool_name,
            arguments={'value': arg_secret},
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is TerminationReason.REPEATED_ACTION
    assert outcome.result.answer is None
    assert outcome.result.steps == repeat_limit + 1
    assert outcome.model_calls == repeat_limit + 1
    assert backend_calls == (1 if tool_fails else repeat_limit)
    assert_zero_pii(outcome.raw_trace, [out_secret, arg_secret])


@pytest.mark.parametrize(
    ('recover', 'expected_reason', 'expected_steps'),
    [
        (False, TerminationReason.NO_PROGRESS, 3),
        (True, TerminationReason.DONE_UNVERIFIED, 2),
    ],
    ids=['stubborn_bomb_halts', 'self_corrects_after_observation'],
)
async def test_adversarial_fanout_bomb_executes_zero_tools_and_enforces_guard(
        tmp_path: Path,
        recover: bool,
        expected_reason: TerminationReason,
        expected_steps: int,
) -> None:
    """Oversized tool fan-out executes zero tools, traces tool_fanout_exceeded, and halts or recovers."""
    executed_tools = 0

    async def _counting_echo(value: str = 'ok') -> str:
        nonlocal executed_tools
        executed_tools += 1
        return value

    tool = Tool(name='echo', description='Echo', fn=_counting_echo, args_model=EchoArgs, concurrency_safe=True)
    model_calls: list[int] = []
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 2,
            'repeat_limit': 3,
            'max_tool_calls_per_step': 4,
            'finalize_on_max_steps': False,
        },
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'fanout_{recover}',
        model=make_fanout_bomb_model(
            'echo',
            fanout_size=12,
            recover_after_observation=recover,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is expected_reason
    assert outcome.result.steps == expected_steps
    assert outcome.model_calls == expected_steps
    assert executed_tools == 0
    assert any(r.get('kind') == 'tool_fanout_exceeded' for r in outcome.records)
    assert not [r for r in outcome.records if r['t'] == 'tool']


@pytest.mark.parametrize(
    ('fault', 'expected_reason'),
    [
        ('429_quota', TerminationReason.LLM_ERROR),
        ('429_no_retry_header', TerminationReason.LLM_ERROR),
        ('read_timeout', TerminationReason.LLM_TIMEOUT),
        ('http_503', TerminationReason.LLM_ERROR),
    ],
    ids=['quota_429', 'x_should_retry_false', 'read_timeout', 'http_503'],
)
async def test_adversarial_non_retryable_rate_limit_and_transport_faults_never_double_bill(
        tmp_path: Path,
        fault: RateLimitFault,
        expected_reason: TerminationReason,
) -> None:
    """Quota 429, x-should-retry: false, ReadTimeout, and HTTP 503 perform strictly 1 call (0 retries)."""
    model_calls: list[int] = []
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'non_retry_{fault}',
        model=make_rate_limit_storm_model([fault, 'ok'], counter=model_calls),
        model_calls=model_calls,
        config=cfg,
    )

    assert outcome.result.reason is expected_reason
    assert outcome.result.answer is None
    assert outcome.result.steps == 1
    assert outcome.model_calls == 1
    assert not any(r.get('kind') == 'llm_retry' for r in outcome.records)


@pytest.mark.parametrize('mode', ['malformed_envelope', 'non_string_envelope'])
async def test_adversarial_malformed_tool_envelopes_abort_immediately_with_zero_tool_calls(
        tmp_path: Path,
        mode: MalformedMode,
) -> None:
    """Blank or non-string tool_call id/name aborts immediately with LLM_ERROR and malformed_tool_call."""
    invoked = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked += 1
        return value

    tool = Tool(name='echo', description='Echo', fn=_echo_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'envelope_{mode}',
        model=make_malformed_and_ungrounded_model(mode=mode, counter=model_calls),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is TerminationReason.LLM_ERROR
    assert outcome.result.answer is None
    assert outcome.result.steps == 1
    assert outcome.model_calls == 1
    assert invoked == 0
    assert any(
        r.get('kind') == 'llm_error' and r.get('message') == 'malformed_tool_call'
        for r in outcome.records
    )


# ---------------------------------------------------------------------------
# 2. Truncation storms and recovery: truncation, transient 429/connect, validation, ghost/hidden tools, postcondition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'recover_after',
    [None, 1],
    ids=['persistent_storm_halts', 'recovers_on_step_2'],
)
@pytest.mark.parametrize(
    'mode',
    ['text', 'tool_call', 'unclosed_think', 'reasoning_starvation'],
)
async def test_adversarial_truncation_storm_halts_or_recovers_with_zero_pii(
        tmp_path: Path,
        recover_after: int | None,
        mode: TruncationMode,
) -> None:
    """max_output_tokens truncations execute zero tools, hide unclosed <think>, and either stop at truncation_limit + 1 or recover cleanly."""
    invoked = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked += 1
        return value

    tool = Tool(name='echo', description='Echo', fn=_echo_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    secret = 'SECRET-UNCLOSED-THINK-STORM' if recover_after is None else 'SECRET-UNCLOSED-RECOVER'
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'truncation_limit': 1, 'finalize_on_max_steps': False},
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'trunc_{recover_after}_{mode}',
        model=make_truncation_storm_model(
            mode=mode,
            tool_name='echo',
            recover_after=recover_after,
            secret=secret,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.steps == 2
    assert outcome.model_calls == 2
    assert invoked == 0
    if recover_after is None:
        assert outcome.result.reason is TerminationReason.OUTPUT_TRUNCATED
        assert outcome.result.answer is None
        assert_zero_pii(outcome.raw_trace, [secret])
    else:
        assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
        assert outcome.result.answer == 'recovered-compact-answer'
        assert_zero_pii(outcome.raw_trace, [secret, 'recovered-compact-answer'])


@pytest.mark.parametrize('fault', ['429_transient', 'connect_timeout'])
async def test_adversarial_transient_429_and_connect_timeout_recover_within_retry_budget(
        tmp_path: Path,
        fault: RateLimitFault,
) -> None:
    """Transient HTTP 429 and ConnectTimeout retry once and recover cleanly."""
    model_calls: list[int] = []
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'transient_recover_{fault}',
        model=make_rate_limit_storm_model([fault, 'ok'], counter=model_calls),
        model_calls=model_calls,
        config=cfg,
    )

    assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
    assert outcome.result.answer == 'recovered-after-rate-limit'
    assert outcome.result.steps == 2
    assert outcome.model_calls == 2
    assert any(r.get('kind') == 'llm_transient' for r in outcome.records)
    assert any(r.get('kind') == 'llm_retry' for r in outcome.records)


@pytest.mark.parametrize(
    'scenario',
    ['broken_json', 'invalid_args', 'ghost_tool', 'hidden_tool', 'postcondition'],
)
async def test_adversarial_malformed_and_ungrounded_recovery_zero_pii(
        tmp_path: Path,
        scenario: str,
) -> None:
    """Broken JSON, invalid args, unknown/hidden tools, and ungrounded drafts all recover with strict Zero-PII."""
    secret = 'SECRET-RECOVERY-TOKEN-991'
    hidden_name = 'hidden_deferred_secret_tool'
    model_calls: list[int] = []

    if scenario == 'broken_json':
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id='recover_broken_json',
            model=make_malformed_and_ungrounded_model(
                mode='broken_json_then_recover',
                secret=secret,
                counter=model_calls,
            ),
            model_calls=model_calls,
            config=make_agent_config(tools=['echo']),
            tools=[echo_tool()],
        )
        assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
        assert outcome.result.answer == 'recovered-from-broken-json'
        assert outcome.result.steps == 2
        assert outcome.model_calls == 2
        assert any(
            r['t'] == 'tool' and r['error_code'] == 'validation' and r['args_keys'] == []
            for r in outcome.records
        )
    elif scenario == 'invalid_args':
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id='recover_invalid_args',
            model=make_malformed_and_ungrounded_model(
                mode='invalid_args_then_recover',
                secret=secret,
                counter=model_calls,
            ),
            model_calls=model_calls,
            config=make_agent_config(tools=['echo']),
            tools=[echo_tool()],
        )
        assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
        assert outcome.result.answer == 'recovered-from-validation'
        assert outcome.result.steps == 3
        assert outcome.model_calls == 3
        assert_zero_pii(outcome.raw_trace, ['leaked_extra_key', secret])
    elif scenario == 'ghost_tool':
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id='recover_ghost_tool',
            model=make_malformed_and_ungrounded_model(
                mode='unknown_tool_then_recover',
                secret=secret,
                counter=model_calls,
            ),
            model_calls=model_calls,
            config=make_agent_config(tools=['echo']),
            tools=[echo_tool()],
        )
        assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
        assert outcome.result.answer == 'recovered-from-unknown-tool'
        assert outcome.result.steps == 2
        assert outcome.model_calls == 2
        assert_zero_pii(outcome.raw_trace, [f'ghost_{secret}', 'secret_field', secret])
    elif scenario == 'hidden_tool':
        dyn_ts = Toolset.dynamic(
            'dyn_eval',
            [make_tool('anchor_tool'), make_tool(hidden_name)],
            deferred=True,
            always_visible=('anchor_tool',),
        )
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id='recover_hidden_tool',
            model=make_malformed_and_ungrounded_model(
                mode='unknown_tool_then_recover',
                unknown_tool_name=hidden_name,
                secret=secret,
                counter=model_calls,
            ),
            model_calls=model_calls,
            config=make_agent_config(tools=[], toolsets=['dyn_eval']),
            tools=[],
            toolsets=[dyn_ts],
        )
        assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
        assert outcome.result.answer == 'recovered-from-unknown-tool'
        assert outcome.result.steps == 2
        assert outcome.model_calls == 2
        assert_zero_pii(outcome.raw_trace, [hidden_name, secret])
    else:
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id='recover_postcondition',
            model=make_malformed_and_ungrounded_model(
                mode='ungrounded_then_recover',
                secret=secret,
                counter=model_calls,
            ),
            model_calls=model_calls,
            config=make_agent_config(tools=[], postcondition='grounded_prefix'),
            postconditions={
                'grounded_prefix': lambda ans: (
                    (True, 'SECRET-PC-PASS-NOTE')
                    if ans.startswith('VERIFIED:')
                    else (False, f'SECRET-PC-FAIL-NOTE:{secret}')
                ),
            },
        )
        assert outcome.result.reason is TerminationReason.DONE
        assert outcome.result.verified is True
        assert outcome.result.answer == 'VERIFIED:grounded-answer'
        assert outcome.result.steps == 2
        assert outcome.model_calls == 2
        assert_zero_pii(
            outcome.raw_trace,
            [secret, 'UNGROUNDED:', 'VERIFIED:grounded-answer', 'SECRET-PC-PASS-NOTE', 'SECRET-PC-FAIL-NOTE'],
        )


# ---------------------------------------------------------------------------
# 3. Structured output adversarial modes: self-correction vs postcondition_limit exhaustion
# ---------------------------------------------------------------------------


class _EvalStructuredSchema(BaseModel):
    model_config = ConfigDict(extra='forbid')

    intent: str
    priority: str
    reason: str


_EVAL_VALID_PAYLOAD = {'intent': 'support', 'priority': 'high', 'reason': 'ok'}
_STRUCTURED_MODES: tuple[StructuredOutputMode, ...] = (
    'prose_wrapped_json',
    'truncated_json',
    'valid_json_wrong_schema',
    'extra_forbidden_fields_zero_pii',
    'reasoning_tags_inside_json_string',
)


def _structured_eval_config(*, postcondition_limit: int | None = None) -> Any:
    policy: dict[str, Any] = {
        'empty_limit': 2,
        'repeat_limit': 3,
        'finalize_on_max_steps': False,
    }
    if postcondition_limit is not None:
        policy['postcondition_limit'] = postcondition_limit
    return make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy=policy,
        tools=[],
        output_schema='eval_schema',
    )


@pytest.mark.parametrize('mode', _STRUCTURED_MODES)
async def test_adversarial_structured_output_self_correction_reaches_done_with_data(
        tmp_path: Path,
        mode: StructuredOutputMode,
) -> None:
    """Each StructuredOutputMode fails schema validation once, self-corrects, and returns DONE with populated data."""
    secret = f'SECRET-STRUCT-{mode.upper()}'
    model_calls: list[int] = []
    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'struct_ok_{mode}',
        model=make_structured_output_adversarial_model(
            mode,
            schema=_EvalStructuredSchema,
            secret=secret,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=_structured_eval_config(),
        output_schemas={'eval_schema': _EvalStructuredSchema},
    )

    assert outcome.result.reason is TerminationReason.DONE
    assert outcome.result.verified is True
    assert outcome.result.steps == 2
    assert outcome.model_calls == 2
    assert outcome.result.data is not None
    if mode == 'reasoning_tags_inside_json_string':
        # Second attempt carries a closed <think> block inside the JSON string; canonicalization
        # strips the reasoning block but preserves a valid object.
        assert outcome.result.data['intent'] == 'ok  tail'
    else:
        assert outcome.result.data == _EVAL_VALID_PAYLOAD
    assert outcome.result.answer == json.dumps(outcome.result.data, sort_keys=True, ensure_ascii=False)
    pc_records = [r for r in outcome.records if r['t'] == 'postcondition']
    assert [(r['rule'], r['status']) for r in pc_records] == [
        ('output_schema:eval_schema', 'failed'),
        ('output_schema:eval_schema', 'passed'),
    ]
    pii_secrets = [secret, 'debug_secret'] if mode == 'extra_forbidden_fields_zero_pii' else [secret]
    assert_zero_pii(outcome.raw_trace, pii_secrets)


@pytest.mark.parametrize('mode', _STRUCTURED_MODES)
async def test_adversarial_structured_output_postcondition_limit_exhaustion(
        tmp_path: Path,
        mode: StructuredOutputMode,
) -> None:
    """With recover=False and postcondition_limit=1, persistent schema violations end POSTCONDITION_FAILED with data=None."""
    secret = f'SECRET-STRUCT-{mode.upper()}'
    model_calls: list[int] = []
    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'struct_exhaust_{mode}',
        model=make_structured_output_adversarial_model(
            mode,
            schema=_EvalStructuredSchema,
            recover=False,
            secret=secret,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=_structured_eval_config(postcondition_limit=1),
        output_schemas={'eval_schema': _EvalStructuredSchema},
    )

    assert outcome.result.reason is TerminationReason.POSTCONDITION_FAILED
    assert outcome.result.verified is False
    assert outcome.result.data is None
    assert outcome.result.steps == 2
    assert outcome.model_calls == 2
    assert outcome.result.answer is not None
    pc_records = [r for r in outcome.records if r['t'] == 'postcondition']
    assert [(r['rule'], r['status'], r['attempt'], r['retries']) for r in pc_records] == [
        ('output_schema:eval_schema', 'failed', 1, 0),
        ('output_schema:eval_schema', 'failed', 2, 1),
    ]
    pii_secrets = [secret, 'debug_secret'] if mode == 'extra_forbidden_fields_zero_pii' else [secret]
    assert_zero_pii(outcome.raw_trace, pii_secrets)
