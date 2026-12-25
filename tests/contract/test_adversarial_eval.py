"""Deterministic adversarial eval suite verifying runaway prevention, recovery rate, budgets, and Zero-PII."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    MalformedMode,
    RateLimitFault,
    TruncationMode,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    make_fanout_bomb_model,
    make_infinite_tool_loop_model,
    make_malformed_and_ungrounded_model,
    make_rate_limit_storm_model,
    make_tool,
    make_truncation_storm_model,
    read_jsonl,
    user_msg,
)
from contract._driver import assert_zero_pii

from det_spine import (
    TRACE_SCHEMA_VERSION,
    AgentResult,
    RetrySettings,
    TerminationReason,
    Tool,
    Toolset,
    TraceWriter,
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
                max_concurrent_runs=1,
            )
            result = await services['eval_agent'].run([user_msg(prompt)])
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

async def test_adversarial_infinite_loop_failing_tool_caches_after_first_call_and_stops(
        tmp_path: Path,
) -> None:
    """Infinite retries on a failing tool hit backend once (failed_actions) and halt at repeat_limit + 1."""
    backend_calls = 0

    async def _broken_fn(value: str = 'ok') -> str:
        nonlocal backend_calls
        backend_calls += 1
        raise RuntimeError(f'SECRET-BACKEND-BOOM:{value}')

    broken_tool = Tool(name='broken', description='Always fails', fn=_broken_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    repeat_limit = 2
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': repeat_limit, 'finalize_on_max_steps': False},
        tools=['broken'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='loop_failing',
        model=make_infinite_tool_loop_model(
            'broken',
            arguments={'value': 'SECRET-LOOP-ARG'},
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[broken_tool],
    )

    assert outcome.result.reason is TerminationReason.REPEATED_ACTION
    assert outcome.result.answer is None
    assert outcome.result.steps == repeat_limit + 1
    assert outcome.model_calls == repeat_limit + 1
    assert backend_calls == 1
    assert_zero_pii(outcome.raw_trace, ['SECRET-BACKEND-BOOM', 'SECRET-LOOP-ARG'])


async def test_adversarial_infinite_loop_succeeding_tool_halts_at_repeat_limit(
        tmp_path: Path,
) -> None:
    """Repeating an identical succeeding tool call stops deterministically at repeat_limit + 1."""
    backend_calls = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal backend_calls
        backend_calls += 1
        return f'SECRET-TOOL-OUT:{value}'

    tool = Tool(name='echo', description='Echo', fn=_echo_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    repeat_limit = 2
    cfg = make_agent_config(
        budget={'max_steps': 8, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': repeat_limit, 'finalize_on_max_steps': False},
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='loop_ok',
        model=make_infinite_tool_loop_model('echo', arguments={'value': 'SECRET-LOOP-OK'}, counter=model_calls),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is TerminationReason.REPEATED_ACTION
    assert outcome.result.answer is None
    assert outcome.result.steps == repeat_limit + 1
    assert outcome.model_calls == repeat_limit + 1
    assert backend_calls == repeat_limit
    assert_zero_pii(outcome.raw_trace, ['SECRET-TOOL-OUT', 'SECRET-LOOP-OK'])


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


@pytest.mark.parametrize(
    'mode',
    ['text', 'tool_call', 'unclosed_think', 'reasoning_starvation'],
)
async def test_adversarial_persistent_truncation_storm_stops_at_truncation_limit_with_zero_pii(
        tmp_path: Path,
        mode: TruncationMode,
) -> None:
    """Persistent max_output_tokens truncations execute zero tools, hide unclosed <think>, and stop at truncation_limit + 1."""
    invoked = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked += 1
        return value

    tool = Tool(name='echo', description='Echo', fn=_echo_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    secret = 'SECRET-UNCLOSED-THINK-STORM'
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'truncation_limit': 1, 'finalize_on_max_steps': False},
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'trunc_stop_{mode}',
        model=make_truncation_storm_model(
            mode=mode,
            tool_name='echo',
            recover_after=None,
            secret=secret,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is TerminationReason.OUTPUT_TRUNCATED
    assert outcome.result.answer is None
    assert outcome.result.steps == 2
    assert outcome.model_calls == 2
    assert invoked == 0
    assert_zero_pii(outcome.raw_trace, [secret])


# ---------------------------------------------------------------------------
# 2. Recovery rate: truncation, transient 429/connect, validation, ghost/hidden tools, postcondition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'mode',
    ['text', 'tool_call', 'unclosed_think', 'reasoning_starvation'],
)
async def test_adversarial_truncation_recovery_succeeds_without_executing_truncated_tools(
        tmp_path: Path,
        mode: TruncationMode,
) -> None:
    """Recoverable max_output_tokens truncation discards step 1 cleanly and completes on step 2."""
    invoked = 0

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked += 1
        return value

    tool = Tool(name='echo', description='Echo', fn=_echo_fn, args_model=EchoArgs)
    model_calls: list[int] = []
    secret = 'SECRET-UNCLOSED-RECOVER'
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'truncation_limit': 1},
        tools=['echo'],
    )

    outcome = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id=f'trunc_recover_{mode}',
        model=make_truncation_storm_model(
            mode=mode,
            tool_name='echo',
            recover_after=1,
            secret=secret,
            counter=model_calls,
        ),
        model_calls=model_calls,
        config=cfg,
        tools=[tool],
    )

    assert outcome.result.reason is TerminationReason.DONE_UNVERIFIED
    assert outcome.result.answer == 'recovered-compact-answer'
    assert outcome.result.steps == 2
    assert invoked == 0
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


async def test_adversarial_broken_json_invalid_args_unknown_hidden_tool_and_postcondition_recover_zero_pii(
        tmp_path: Path,
) -> None:
    """Broken JSON, invalid args, unknown/hidden tools, and ungrounded drafts all recover with strict Zero-PII."""
    secret = 'SECRET-RECOVERY-TOKEN-991'

    # (A) Broken JSON tool arguments recover cleanly
    calls_json: list[int] = []
    res_json = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='recover_broken_json',
        model=make_malformed_and_ungrounded_model(
            mode='broken_json_then_recover',
            secret=secret,
            counter=calls_json,
        ),
        model_calls=calls_json,
        config=make_agent_config(tools=['echo']),
        tools=[echo_tool()],
    )
    assert res_json.result.reason is TerminationReason.DONE_UNVERIFIED
    assert res_json.result.answer == 'recovered-from-broken-json'
    assert any(
        r['t'] == 'tool' and r['error_code'] == 'validation' and r['args_keys'] == []
        for r in res_json.records
    )

    # (B) Invalid schema args + extra secret field recover cleanly without leaking extra keys
    calls_val: list[int] = []
    res_val = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='recover_invalid_args',
        model=make_malformed_and_ungrounded_model(
            mode='invalid_args_then_recover',
            secret=secret,
            counter=calls_val,
        ),
        model_calls=calls_val,
        config=make_agent_config(tools=['echo']),
        tools=[echo_tool()],
    )
    assert res_val.result.reason is TerminationReason.DONE_UNVERIFIED
    assert res_val.result.answer == 'recovered-from-validation'
    assert_zero_pii(res_val.raw_trace, ['leaked_extra_key', secret])

    # (C) Hallucinated unregistered tool and hidden deferred tool both redact names and recover
    calls_ghost: list[int] = []
    res_ghost = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='recover_ghost_tool',
        model=make_malformed_and_ungrounded_model(
            mode='unknown_tool_then_recover',
            secret=secret,
            counter=calls_ghost,
        ),
        model_calls=calls_ghost,
        config=make_agent_config(tools=['echo']),
        tools=[echo_tool()],
    )
    assert res_ghost.result.reason is TerminationReason.DONE_UNVERIFIED
    assert res_ghost.result.answer == 'recovered-from-unknown-tool'
    assert_zero_pii(res_ghost.raw_trace, [f'ghost_{secret}', 'secret_field', secret])

    hidden_name = 'hidden_deferred_secret_tool'
    dyn_ts = Toolset.dynamic(
        'dyn_eval',
        [make_tool('anchor_tool'), make_tool(hidden_name)],
        deferred=True,
        always_visible=('anchor_tool',),
    )
    calls_hidden: list[int] = []
    res_hidden = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='recover_hidden_tool',
        model=make_malformed_and_ungrounded_model(
            mode='unknown_tool_then_recover',
            unknown_tool_name=hidden_name,
            secret=secret,
            counter=calls_hidden,
        ),
        model_calls=calls_hidden,
        config=make_agent_config(tools=[], toolsets=['dyn_eval']),
        tools=[],
        toolsets=[dyn_ts],
    )
    assert res_hidden.result.reason is TerminationReason.DONE_UNVERIFIED
    assert res_hidden.result.answer == 'recovered-from-unknown-tool'
    assert_zero_pii(res_hidden.raw_trace, [hidden_name, secret])

    # (D) Ungrounded draft rejected by postcondition self-corrects to DONE (verified=True) with Zero-PII
    calls_pc: list[int] = []
    res_pc = await _run_adversarial_case(
        tmp_path=tmp_path,
        case_id='recover_postcondition',
        model=make_malformed_and_ungrounded_model(
            mode='ungrounded_then_recover',
            secret=secret,
            counter=calls_pc,
        ),
        model_calls=calls_pc,
        config=make_agent_config(tools=[], postcondition='grounded_prefix'),
        postconditions={
            'grounded_prefix': lambda ans: (
                (True, 'SECRET-PC-PASS-NOTE')
                if ans.startswith('VERIFIED:')
                else (False, f'SECRET-PC-FAIL-NOTE:{secret}')
            ),
        },
    )
    assert res_pc.result.reason is TerminationReason.DONE
    assert res_pc.result.verified is True
    assert res_pc.result.answer == 'VERIFIED:grounded-answer'
    assert_zero_pii(
        res_pc.raw_trace,
        [secret, 'UNGROUNDED:', 'VERIFIED:grounded-answer', 'SECRET-PC-PASS-NOTE', 'SECRET-PC-FAIL-NOTE'],
    )


# ---------------------------------------------------------------------------
# 3. Aggregate scorecard check across the adversarial eval matrix
# ---------------------------------------------------------------------------

async def test_adversarial_eval_scorecard_enforces_100_percent_ceilings_and_recovery(
        tmp_path: Path,
) -> None:
    """Aggregate adversarial eval scorecard achieves 100% ceiling compliance, runaway prevention, and recovery."""
    max_steps = 6
    ceilings_held = 0
    total_cases = 0
    runaway_prevented = 0
    runaway_cases = 0
    recovered = 0
    recoverable_cases = 0

    # Runaway cases
    for case_name, model, cfg, tools, expected_reason in (
            (
                    'score_loop',
                    make_infinite_tool_loop_model('echo'),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        policy={'empty_limit': 2, 'repeat_limit': 2, 'finalize_on_max_steps': False},
                        tools=['echo'],
                    ),
                    [echo_tool()],
                    TerminationReason.REPEATED_ACTION,
            ),
            (
                    'score_fanout',
                    make_fanout_bomb_model('echo', fanout_size=12, recover_after_observation=False),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_tool_calls_per_step': 4},
                        tools=['echo'],
                    ),
                    [echo_tool()],
                    TerminationReason.NO_PROGRESS,
            ),
            (
                    'score_quota_429',
                    make_rate_limit_storm_model(['429_quota', 'ok']),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        tools=[],
                    ),
                    [],
                    TerminationReason.LLM_ERROR,
            ),
            (
                    'score_trunc_storm',
                    make_truncation_storm_model(mode='tool_call', recover_after=None),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        policy={'empty_limit': 2, 'repeat_limit': 3, 'truncation_limit': 1},
                        tools=['echo'],
                    ),
                    [echo_tool()],
                    TerminationReason.OUTPUT_TRUNCATED,
            ),
    ):
        total_cases += 1
        runaway_cases += 1
        calls: list[int] = []
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id=case_name,
            model=model,
            model_calls=calls,
            config=cfg,
            tools=tools,
        )
        if outcome.result.steps <= max_steps:
            ceilings_held += 1
        if outcome.result.reason is expected_reason:
            runaway_prevented += 1

    # Recoverable cases
    for case_name, model, cfg, tools, postconditions, expected_reason in (
            (
                    'score_recover_429',
                    make_rate_limit_storm_model(['429_transient', 'ok']),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        tools=[],
                    ),
                    [],
                    None,
                    TerminationReason.DONE_UNVERIFIED,
            ),
            (
                    'score_recover_trunc',
                    make_truncation_storm_model(mode='unclosed_think', recover_after=1),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        policy={'empty_limit': 2, 'repeat_limit': 3, 'truncation_limit': 1},
                        tools=[],
                    ),
                    [],
                    None,
                    TerminationReason.DONE_UNVERIFIED,
            ),
            (
                    'score_recover_validation',
                    make_malformed_and_ungrounded_model(mode='invalid_args_then_recover'),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        tools=['echo'],
                    ),
                    [echo_tool()],
                    None,
                    TerminationReason.DONE_UNVERIFIED,
            ),
            (
                    'score_recover_postcondition',
                    make_malformed_and_ungrounded_model(mode='ungrounded_then_recover'),
                    make_agent_config(
                        budget={'max_steps': max_steps, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                        tools=[],
                        postcondition='verified_prefix',
                    ),
                    [],
                    {'verified_prefix': lambda ans: (ans.startswith('VERIFIED:'), 'must start with VERIFIED:')},
                    TerminationReason.DONE,
            ),
    ):
        total_cases += 1
        recoverable_cases += 1
        calls = []
        outcome = await _run_adversarial_case(
            tmp_path=tmp_path,
            case_id=case_name,
            model=model,
            model_calls=calls,
            config=cfg,
            tools=tools,
            postconditions=postconditions,
        )
        if outcome.result.steps <= max_steps:
            ceilings_held += 1
        if outcome.result.reason is expected_reason:
            recovered += 1

    assert ceilings_held == total_cases
    assert runaway_prevented == runaway_cases
    assert recovered == recoverable_cases
