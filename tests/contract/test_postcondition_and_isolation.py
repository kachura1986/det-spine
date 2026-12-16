"""Contract tests for postcondition lifecycle, async PostconditionSpec timeouts, retry limits, error handling, and concurrent service isolation."""
import asyncio
import gc
import warnings
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    assert_no_resource_warnings,
    async_verifier,
    make_agent_config,
    user_msg,
)
from contract._driver import (
    EngineSpy,
    ScriptStep,
    _make_scripted_pydantic_model,
    assert_zero_pii,
    run_contract_scenario,
)
from pydantic_ai.messages import (
    ModelRequest,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from det_spine import (
    AgentResult,
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
)
from det_spine.domain import PostconditionSpec

# ---------------------------------------------------------------------------
# Postcondition lifecycle (retry, tool interleave, override, disable, invalid shape, exception)
# ---------------------------------------------------------------------------

async def test_postcondition_retry_with_tool_interleave_and_override_isolation(
        tmp_path: Path,
) -> None:
    """Postcondition tracks attempt/retries across intermediate tool steps and isolates per-run override names."""

    async def _echo_fn(value: str = 'ok') -> str:
        return f'fetched:{value}'

    local_echo = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    def _per_run_json_check(answer: str) -> tuple[bool, str]:
        return (True, 'SECRET-PASS-NOTE') if answer.startswith('{') else (False, 'SECRET-FAIL-NOTE')

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(text='plain draft'),
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'payload'}}]),
            ScriptStep(text='{"status": "ok"}'),
        ],
        config=cfg,
        tools=[local_echo],
        service_postcondition=lambda _a: (False, 'service default must be overridden'),
        service_postcondition_name='service_default_rule',
        # Explicitly omit run_postcondition_name so the rule resolves to _per_run_json_check, not service_default_rule
        run_postcondition=_per_run_json_check,
        run_postcondition_name=None,
    )

    assert res.reason is TerminationReason.DONE
    assert res.verified is True
    assert res.answer == '{"status": "ok"}'
    assert res.steps == 3
    assert res.history_len == 5
    assert_zero_pii(raw_trace, ['SECRET-PASS-NOTE', 'SECRET-FAIL-NOTE', 'plain draft', '{"status": "ok"}'])

    pc_records = [r for r in records if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule'], r['attempt'], r['retries'], r['step']) for r in pc_records] == [
        ('postcondition_failed', '_per_run_json_check', 1, 0, 1),
        ('postcondition_passed', '_per_run_json_check', 2, 1, 3),
    ]
    assert pc_records[0]['remaining_retries'] == 4
    assert pc_records[1]['remaining_retries'] == 2


async def test_postcondition_none_explicitly_disables_service_default_e2e(
        tmp_path: Path,
) -> None:
    """Passing postcondition=None on a single run skips the service default verifier and returns DONE_UNVERIFIED."""
    verifier_calls = 0

    def _service_verifier(answer: str) -> tuple[bool, str]:
        nonlocal verifier_calls
        verifier_calls += 1
        return answer.startswith('VERIFIED:'), 'must start with VERIFIED:'

    cfg = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    # (A) Explicit run_postcondition=None disables the service default verifier
    res_disabled, rec_disabled, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'disabled',
        steps=[ScriptStep(text='plain unverified answer')],
        config=cfg,
        tools=[],
        service_postcondition=_service_verifier,
        service_postcondition_name='service_rule',
        run_postcondition=None,
    )

    assert res_disabled.reason is TerminationReason.DONE_UNVERIFIED
    assert res_disabled.verified is False
    assert res_disabled.answer == 'plain unverified answer'
    assert verifier_calls == 0
    assert not any(r['t'] == 'postcondition' for r in rec_disabled)

    # (B) Control: omitting run_postcondition (UNSET) runs the service default verifier
    res_default, rec_default, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'inherited',
        steps=[ScriptStep(text='VERIFIED: answer')],
        config=cfg,
        tools=[],
        service_postcondition=_service_verifier,
        service_postcondition_name='service_rule',
    )

    assert res_default.reason is TerminationReason.DONE
    assert res_default.verified is True
    assert verifier_calls == 1
    assert any(r['t'] == 'postcondition' and r['status'] == 'passed' for r in rec_default)


async def test_postcondition_limit_terminates_with_postcondition_failed_and_preserves_candidate(
        tmp_path: Path,
) -> None:
    """postcondition_limit (0, 1 with tool interleave, and final-step priority over BUDGET_STEPS) bounds retries cleanly."""

    async def _echo_fn(value: str = 'ok') -> str:
        return f'fetched:{value}'

    local_echo = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    always_fail = lambda _ans: (False, 'must start with OK:')  # noqa: E731

    # (A) postcondition_limit=0 stops immediately on the first failed check with exact history_len
    cfg_zero = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'postcondition_limit': 0},
        tools=[],
    )
    res_zero, rec_zero, _, spy_zero = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_0',
        steps=[
            ScriptStep(text='first rejected draft'),
            ScriptStep(text='must not be called'),
        ],
        config=cfg_zero,
        tools=[],
        run_postcondition=always_fail,
        run_postcondition_name='strict_rule',
    )
    assert res_zero.reason is TerminationReason.POSTCONDITION_FAILED
    assert res_zero.verified is False
    assert res_zero.finalization is Finalization.NONE
    assert res_zero.answer == 'first rejected draft'
    assert res_zero.steps == 1
    assert res_zero.history_len == 2
    assert spy_zero.call_count == 1
    pc_zero = [r for r in rec_zero if r['t'] == 'postcondition']
    assert [(r['kind'], r['attempt'], r['retries'], r['remaining_retries']) for r in pc_zero] == [
        ('postcondition_failed', 1, 0, 0),
    ]

    # (B) postcondition_limit=1 with intermediate tool call allows 1 retry, tracks remaining_retries, and stops on 2nd failure
    cfg_one = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'postcondition_limit': 1},
        tools=['echo'],
    )
    res_one, rec_one, _, spy_one = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_1_interleave',
        steps=[
            ScriptStep(text='draft 1'),
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'data'}}]),
            ScriptStep(text='draft 2'),
            ScriptStep(text='must not be called'),
        ],
        config=cfg_one,
        tools=[local_echo],
        run_postcondition=always_fail,
        run_postcondition_name='strict_rule',
    )
    assert res_one.reason is TerminationReason.POSTCONDITION_FAILED
    assert res_one.verified is False
    assert res_one.finalization is Finalization.NONE
    assert res_one.answer == 'draft 2'
    assert res_one.steps == 3
    assert res_one.history_len == 5
    assert spy_one.call_count == 3
    pc_one = [r for r in rec_one if r['t'] == 'postcondition']
    assert [(r['kind'], r['attempt'], r['retries'], r['remaining_retries'], r['step']) for r in pc_one] == [
        ('postcondition_failed', 1, 0, 1, 1),
        ('postcondition_failed', 2, 1, 0, 3),
    ]

    # (C) Exhausting postcondition_limit on the final allowed step takes priority over BUDGET_STEPS (no finalizer)
    cfg_final_step = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'postcondition_limit': 1, 'finalize_on_max_steps': True},
        tools=['echo'],
    )
    res_prio, rec_prio, _, spy_prio = await run_contract_scenario(
        tmp_path=tmp_path / 'limit_final_step',
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ctx'}}]),
            ScriptStep(text='draft 1'),
            ScriptStep(text='draft 2 on last step'),
        ],
        finalize_step=ScriptStep(text='must not run finalizer'),
        config=cfg_final_step,
        tools=[local_echo],
        run_postcondition=always_fail,
        run_postcondition_name='strict_rule',
    )
    assert res_prio.reason is TerminationReason.POSTCONDITION_FAILED
    assert res_prio.verified is False
    assert res_prio.finalization is Finalization.NONE
    assert res_prio.answer == 'draft 2 on last step'
    assert res_prio.steps == 3
    assert spy_prio.call_count == 3
    assert not any(r['t'] == 'finalize' for r in rec_prio)


@pytest.mark.parametrize(
    ('bad_verifier', 'expected_exc_type'),
    [
        (lambda _ans: (_ for _ in ()).throw(RuntimeError('SECRET-PC-EXC')), 'RuntimeError'),
        (lambda _ans: 'not-a-tuple', 'TypeError'),  # type: ignore[arg-type,return-value]
        (lambda _ans: (1, 'int-instead-of-bool'), 'TypeError'),  # type: ignore[arg-type,return-value]
    ],
    ids=['raises_runtime_error', 'returns_str', 'returns_int_bool'],
)
async def test_postcondition_error_preserves_answer_and_traces_zero_pii(
        tmp_path: Path,
        bad_verifier: Any,
        expected_exc_type: str,
) -> None:
    """Raising or malformed postconditions preserve the candidate answer and emit zero-PII postcondition_error."""
    cfg = make_agent_config(tools=[])

    res, records, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='SECRET-CANDIDATE-ANSWER')],
        config=cfg,
        tools=[],
        run_postcondition=bad_verifier,
        run_postcondition_name='broken_rule',
    )

    assert res.reason is TerminationReason.POSTCONDITION_ERROR
    assert res.verified is False
    assert res.answer == 'SECRET-CANDIDATE-ANSWER'
    assert res.history_len == 2
    assert_zero_pii(raw_trace, ['SECRET-PC-EXC', 'SECRET-CANDIDATE-ANSWER'])

    errors = [r for r in records if r.get('kind') == 'postcondition_error']
    assert len(errors) == 1
    assert errors[0]['message'] == expected_exc_type
    assert errors[0]['rule'] == 'broken_rule'
    assert errors[0]['status'] == 'error'
    assert errors[0]['attempt'] == 1
    assert errors[0]['retries'] == 0


# ---------------------------------------------------------------------------
# Async postcondition & PostconditionSpec (nested timeouts & stray coroutine)
# ---------------------------------------------------------------------------

async def test_async_postcondition_and_spec_retry_and_name_resolution_e2e(
        tmp_path: Path,
) -> None:
    """Bare async verifiers and PostconditionSpec support retries, trace spec.name, and stay zero-PII."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    async def _async_prefix_check(answer: str) -> tuple[bool, str]:
        await asyncio.sleep(0.01)
        if answer.startswith('OK:'):
            return True, 'SECRET-ASYNC-PASS'
        return False, 'SECRET-ASYNC-FAIL'

    spec = PostconditionSpec(fn=_async_prefix_check, name='async_prefix_spec', timeout_seconds=2.0)

    res_spec, rec_spec, raw_spec, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'spec',
        steps=[
            ScriptStep(text='SECRET-DRAFT'),
            ScriptStep(text='OK:SECRET-FINAL'),
        ],
        config=cfg,
        tools=[],
        run_postcondition=spec,
    )

    assert res_spec.reason is TerminationReason.DONE
    assert res_spec.verified is True
    assert res_spec.answer == 'OK:SECRET-FINAL'
    assert res_spec.steps == 2
    assert_zero_pii(raw_spec, ['SECRET-ASYNC-PASS', 'SECRET-ASYNC-FAIL', 'SECRET-DRAFT', 'OK:SECRET-FINAL'])
    pc_spec = [r for r in rec_spec if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule'], r['attempt'], r['retries']) for r in pc_spec] == [
        ('postcondition_failed', 'async_prefix_spec', 1, 0),
        ('postcondition_passed', 'async_prefix_spec', 2, 1),
    ]

    res_bare, rec_bare, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'bare_async',
        steps=[ScriptStep(text='OK:bare')],
        config=cfg,
        tools=[],
        run_postcondition=_async_prefix_check,
    )
    assert res_bare.reason is TerminationReason.DONE
    assert res_bare.verified is True
    pc_bare = [r for r in rec_bare if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule']) for r in pc_bare] == [('postcondition_passed', '_async_prefix_check')]


async def test_async_postcondition_three_way_timeout_classification_e2e(
        tmp_path: Path,
) -> None:
    """E2E three-way TimeoutError classification distinguishes BUDGET_TIME, spec.timeout_seconds, and internal TimeoutError."""

    async def _slow_verifier(_answer: str) -> tuple[bool, str]:
        await asyncio.sleep(2.0)
        return True, 'unreachable'

    async def _internal_timeout_verifier(_answer: str) -> tuple[bool, str]:
        raise TimeoutError('SECRET-INTERNAL-TIMEOUT')

    # (1) Overall run wall-clock budget expires during async postcondition -> BUDGET_TIME with answer=None
    cfg_short = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 0.08, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    res_budget, rec_budget, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'budget_timeout',
        steps=[ScriptStep(text='SECRET-DROPPED-CANDIDATE')],
        config=cfg_short,
        tools=[],
        run_postcondition=PostconditionSpec(fn=_slow_verifier, name='rule_budget', timeout_seconds=5.0),
    )
    assert res_budget.reason is TerminationReason.BUDGET_TIME
    assert res_budget.verified is False
    assert res_budget.answer is None
    assert any(r.get('kind') == 'budget_time' for r in rec_budget)
    assert not any(r.get('kind') == 'postcondition_error' for r in rec_budget)

    # (2) Individual spec.timeout_seconds expires while run budget remains -> POSTCONDITION_ERROR preserving candidate
    cfg_long = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    res_spec, rec_spec, raw_spec, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'spec_timeout',
        steps=[ScriptStep(text='SECRET-SPEC-CANDIDATE')],
        config=cfg_long,
        tools=[],
        run_postcondition=PostconditionSpec(fn=_slow_verifier, name='rule_spec_timeout', timeout_seconds=0.05),
    )
    assert res_spec.reason is TerminationReason.POSTCONDITION_ERROR
    assert res_spec.verified is False
    assert res_spec.answer == 'SECRET-SPEC-CANDIDATE'
    assert_zero_pii(raw_spec, ['SECRET-SPEC-CANDIDATE'])
    spec_errors = [r for r in rec_spec if r.get('kind') == 'postcondition_error']
    assert len(spec_errors) == 1
    assert spec_errors[0]['rule'] == 'rule_spec_timeout'
    assert spec_errors[0]['message'] == 'TimeoutError'
    assert not any(r.get('kind') == 'budget_time' for r in rec_spec)

    # (3) Verifier raises its own internal TimeoutError before either limit -> POSTCONDITION_ERROR preserving candidate
    res_int, rec_int, raw_int, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'internal_timeout',
        steps=[ScriptStep(text='SECRET-INTERNAL-CANDIDATE')],
        config=cfg_long,
        tools=[],
        run_postcondition=PostconditionSpec(
            fn=_internal_timeout_verifier,
            name='rule_internal_timeout',
            timeout_seconds=5.0,
        ),
    )
    assert res_int.reason is TerminationReason.POSTCONDITION_ERROR
    assert res_int.verified is False
    assert res_int.answer == 'SECRET-INTERNAL-CANDIDATE'
    assert_zero_pii(raw_int, ['SECRET-INTERNAL-TIMEOUT', 'SECRET-INTERNAL-CANDIDATE'])
    int_errors = [r for r in rec_int if r.get('kind') == 'postcondition_error']
    assert len(int_errors) == 1
    assert int_errors[0]['rule'] == 'rule_internal_timeout'
    assert int_errors[0]['message'] == 'TimeoutError'
    assert not any(r.get('kind') == 'budget_time' for r in rec_int)


async def test_sync_postcondition_returning_coroutine_closes_cleanly_e2e(
        tmp_path: Path,
) -> None:
    """A sync verifier dynamically returning a coroutine closes it without RuntimeWarning and maps to POSTCONDITION_ERROR."""

    def _sneaky_sync(answer: str):
        return async_verifier(answer)

    cfg = make_agent_config(tools=[])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res, records, _, _ = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[ScriptStep(text='candidate-answer')],
            config=cfg,
            tools=[],
            run_postcondition=_sneaky_sync,  # type: ignore[arg-type]
            run_postcondition_name='sneaky_rule',
        )
        gc.collect()
        gc.collect()

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert res.reason is TerminationReason.POSTCONDITION_ERROR
    assert res.verified is False
    assert res.answer == 'candidate-answer'
    errors = [r for r in records if r.get('kind') == 'postcondition_error']
    assert len(errors) == 1
    assert errors[0]['rule'] == 'sneaky_rule'
    assert errors[0]['message'] == 'TypeError'


# ---------------------------------------------------------------------------
# Concurrent isolation on a shared AgentService instance
# ---------------------------------------------------------------------------

async def test_concurrent_runs_on_shared_service_stay_isolated(
        tmp_path: Path,
) -> None:
    """Four concurrent runs on one AgentService (Semaphore(2)) keep budgets, tool state, and postconditions isolated."""

    async def _echo_fn(value: str = 'ok') -> str:
        await asyncio.sleep(0.02)
        return f'tool:{value}'

    local_echo = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 2, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    # Stateless prompt-keyed backend so concurrent runs interleave freely without racing on a shared queue
    def _build_steps_for_tag(tag: str) -> list[ScriptStep]:
        return [
            ScriptStep(tool_calls=[{'id': f'c_{tag}', 'name': 'echo', 'arguments': {'value': tag}}]),
            ScriptStep(text=f'ANS:{tag}'),
        ]

    per_tag_queues: dict[str, list[ScriptStep]] = {f'r{i}': _build_steps_for_tag(f'r{i}') for i in range(4)}

    def _tag_from_pydantic_messages(messages: list[Any]) -> str:
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and str(part.content).startswith('tag:'):
                        return str(part.content).split(':', 1)[1]
        raise AssertionError('Missing tag in messages')

    def _concurrent_pydantic_model(settings: ModelSettings):
        async def _handler(messages: list[Any], info: AgentInfo):
            tag = _tag_from_pydantic_messages(messages)
            step = per_tag_queues[tag].pop(0)
            await asyncio.sleep(0.01)
            tmp_model = _make_scripted_pydantic_model(settings, [step], spy=EngineSpy())
            return await tmp_model.function(messages, info)

        return FunctionModel(_handler, model_name=settings.model_name)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_conc') as writer:
            services = build_agent_services(
                {'shared': cfg},
                model_factory=_concurrent_pydantic_model,
                trace_writer=writer,
                tools=[local_echo],
                max_concurrent_runs=2,
            )
            svc = services['shared']

            async def _invoke(idx: int) -> AgentResult:
                tag = f'r{idx}'
                return await svc.run(
                    [user_msg(f'tag:{tag}')],
                    postcondition=(lambda ans, expected=tag: (ans == f'ANS:{expected}', f'expected {expected}')),
                    postcondition_name=f'rule_{tag}',
                )

            results = await asyncio.gather(*(_invoke(i) for i in range(4)))
            assert writer.flush()

    for idx, res in enumerate(results):
        assert res.reason is TerminationReason.DONE
        assert res.verified is True
        assert res.answer == f'ANS:r{idx}'
        assert res.steps == 2
