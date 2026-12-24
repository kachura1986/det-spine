"""Contract tests for token, cost, and time budgets plus pre-flight cost, candidate cleanup, and budget precedence."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    make_tool,
    read_jsonl,
    user_msg,
)
from contract._driver import ScriptStep, assert_zero_pii, run_contract_scenario
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    MIN_EXPECTED_TOKENS,
    AgentPolicy,
    Budget,
    BudgetLimits,
    Finalization,
    ModelSettings,
    PydanticAgentRunner,
    TariffRates,
    Task,
    TerminationReason,
    Tool,
    ToolOutput,
    Toolset,
    Trace,
    TraceWriter,
    build_agent_services,
)
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.deps import LLMRunConfig, PydanticRunDeps
from det_spine.runtime.instrumentation import InstrumentedModel

# ---------------------------------------------------------------------------
# Token budget (pre-flight floor, exact boundary, and post-retry overruns)
# ---------------------------------------------------------------------------

async def test_budget_tokens_preflight_and_exact_boundary(
        tmp_path: Path,
) -> None:
    """Remaining tokens == MIN_EXPECTED_TOKENS is allowed; dropping below MIN_EXPECTED_TOKENS aborts pre-flight."""
    cfg_boundary = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS, 'max_cost': 0.5},
        tools=[],
    )
    res_ok, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'boundary',
        steps=[ScriptStep(text='ok', in_tokens=10, out_tokens=5)],
        config=cfg_boundary,
        tools=[],
    )
    assert res_ok.reason is TerminationReason.DONE_UNVERIFIED
    assert res_ok.answer == 'ok'
    assert res_ok.history_len == 2

    cfg_preflight = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS + 100, 'max_cost': 0.5},
        tools=['echo'],
    )
    res_pre, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path / 'preflight',
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'x'}}],
                in_tokens=150,
                out_tokens=50,
            ),
            ScriptStep(text='never reached'),
        ],
        config=cfg_preflight,
        tools=[make_tool('echo')],
    )
    assert res_pre.reason is TerminationReason.BUDGET_TOKENS
    assert res_pre.answer is None
    assert res_pre.steps == 1
    assert spy.call_count == 1
    assert any(r.get('kind') == 'preflight_tokens' for r in records)


@pytest.mark.parametrize(
    ('mode', 'expected_reason'),
    [
        ('tokens', TerminationReason.BUDGET_TOKENS),
        ('cost', TerminationReason.BUDGET_COST),
    ],
    ids=['overrun_tokens_after_retries', 'overrun_cost_after_retries'],
)
async def test_budget_overrun_on_final_step_after_model_retries_preserves_answer(
        tmp_path: Path,
        mode: str,
        expected_reason: TerminationReason,
) -> None:
    """After K-1 legitimate ModelRetry steps, step K overrunning tokens/cost preserves the valid answer."""
    if mode == 'tokens':
        cfg = make_agent_config(
            budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS + 200, 'max_cost': 0.5},
            tools=[],
        )
        steps = [
            ScriptStep(text='draft 1', in_tokens=50, out_tokens=20),
            ScriptStep(text='draft 2', in_tokens=50, out_tokens=20),
            ScriptStep(text='OK: final over budget', in_tokens=500, out_tokens=100),
        ]
    else:
        cfg = make_agent_config(
            model={'tariff': {'input_cost_per_million': 1000.0, 'output_cost_per_million': 1000.0}},
            budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 1.0},
            tools=[],
        )
        steps = [
            ScriptStep(text='draft 1', in_tokens=200, out_tokens=100),
            ScriptStep(text='draft 2', in_tokens=200, out_tokens=100),
            ScriptStep(text='OK: final over budget', in_tokens=500, out_tokens=500),
        ]

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=steps,
        config=cfg,
        tools=[],
        run_postcondition=lambda ans: (ans.startswith('OK:'), 'must start with OK:'),
    )

    assert res.reason is expected_reason
    assert res.answer == 'OK: final over budget'
    assert res.steps == 3
    assert res.history_len == 4
    assert spy.call_count == 3


@pytest.mark.parametrize(
    ('mode', 'expected_reason'),
    [
        ('tokens', TerminationReason.BUDGET_TOKENS),
        ('cost', TerminationReason.BUDGET_COST),
        ('time', TerminationReason.BUDGET_TIME),
    ],
    ids=['tokens', 'cost', 'time'],
)
async def test_fail_closed_on_budget_drops_unverified_answer_on_tokens_cost_and_time(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
        expected_reason: TerminationReason,
) -> None:
    """With fail_closed_on_budget=True, crossing tokens, cost, or time on a text step always returns answer=None."""
    if mode == 'tokens':
        cfg = make_agent_config(
            budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS, 'max_cost': 0.5},
            policy={'empty_limit': 2, 'repeat_limit': 3, 'fail_closed_on_budget': True},
            tools=[],
        )
        step = ScriptStep(text='unverified over tokens', in_tokens=MIN_EXPECTED_TOKENS, out_tokens=50)
    elif mode == 'cost':
        cfg = make_agent_config(
            model={'tariff': {'input_cost_per_million': 1000.0, 'output_cost_per_million': 1000.0}},
            budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.01},
            policy={'empty_limit': 2, 'repeat_limit': 3, 'fail_closed_on_budget': True},
            tools=[],
        )
        step = ScriptStep(text='unverified over cost', in_tokens=20, out_tokens=5)
    else:
        monkeypatch.setattr(Budget, 'elapsed', lambda self: 2.0 if self.tokens > 0 else 0.0)
        cfg = make_agent_config(
            budget={'max_steps': 3, 'max_seconds': 1.0, 'max_tokens': 10_000, 'max_cost': 0.5},
            policy={'empty_limit': 2, 'repeat_limit': 3, 'fail_closed_on_budget': True},
            tools=[],
        )
        step = ScriptStep(text='unverified over time', in_tokens=20, out_tokens=5)

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[step],
        config=cfg,
        tools=[],
        run_postcondition=lambda _ans: (True, 'ok'),
    )

    assert res.reason is expected_reason
    assert res.verified is False
    assert res.answer is None
    assert res.finalization is Finalization.NONE
    assert res.steps == 1


@pytest.mark.parametrize(
    'second_step',
    [
        ScriptStep(
            tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'retry'}}],
            in_tokens=MIN_EXPECTED_TOKENS,
            out_tokens=50,
        ),
        ScriptStep(
            text='   ',
            in_tokens=MIN_EXPECTED_TOKENS,
            out_tokens=50,
        ),
        ScriptStep(
            text='truncated draft that must not leak',
            in_tokens=MIN_EXPECTED_TOKENS,
            out_tokens=50,
            incomplete_reason='max_output_tokens',
        ),
    ],
    ids=['tool_call_overrun', 'empty_reply_overrun', 'incomplete_reply_overrun'],
)
async def test_rejected_postcondition_candidate_is_not_leaked_on_budget_overrun(
        tmp_path: Path,
        second_step: ScriptStep,
) -> None:
    """After a postcondition rejects step 1's text, a budget overrun on step 2 leaves result.answer=None."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': MIN_EXPECTED_TOKENS + 100, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(text='stale rejected draft', in_tokens=50, out_tokens=50),
            second_step,
        ],
        config=cfg,
        tools=[echo_tool()],
        run_postcondition=lambda _ans: (False, 'rejected draft'),
    )

    assert res.reason is TerminationReason.BUDGET_TOKENS
    assert res.answer is None


@pytest.mark.parametrize(
    ('budget_overrides', 'expected_reason'),
    [
        ({'max_tokens': MIN_EXPECTED_TOKENS, 'max_cost': 10.0}, TerminationReason.BUDGET_TOKENS),
        ({'max_tokens': 10_000, 'max_cost': 0.01}, TerminationReason.BUDGET_COST),
    ],
    ids=['tokens_overrun', 'cost_overrun'],
)
async def test_budget_overrun_with_text_and_tool_calls_drops_answer_and_scrubs_think(
        tmp_path: Path,
        budget_overrides: dict[str, Any],
        expected_reason: TerminationReason,
) -> None:
    """A step returning both text (<think>...) and tool_calls over budget leaves answer=None and skips tool execution."""
    invoked = False

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked = True
        return value

    local_echo = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        model={'tariff': {'input_cost_per_million': 1000.0, 'output_cost_per_million': 1000.0}},
        budget={'max_steps': 3, 'max_seconds': 30, **budget_overrides},
        tools=['echo'],
    )

    res, _, raw_trace, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                text='<think>SECRET-OVER-BUDGET-THOUGHT</think>Calling echo now',
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'x'}}],
                in_tokens=MIN_EXPECTED_TOKENS,
                out_tokens=50,
            ),
        ],
        config=cfg,
        tools=[local_echo],
    )

    assert res.reason is expected_reason
    assert res.answer is None
    assert res.history_len == 1
    assert invoked is False
    assert_zero_pii(raw_trace, ['SECRET-OVER-BUDGET-THOUGHT', 'Calling echo now'])


# ---------------------------------------------------------------------------
# Cost budget, pre-flight cost estimation & budget precedence (time -> tokens -> cost)
# ---------------------------------------------------------------------------

async def test_budget_cost_paid_and_free_model(
        tmp_path: Path,
) -> None:
    """Enforces paid max_cost caps and free-model (max_cost=0) semantics."""
    cfg_paid = make_agent_config(
        model={'tariff': {'input_cost_per_million': 1000.0, 'output_cost_per_million': 1000.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.01},
        tools=[],
    )
    res_paid, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'paid',
        steps=[ScriptStep(text='expensive', in_tokens=20, out_tokens=5)],
        config=cfg_paid,
        tools=[],
    )
    assert res_paid.reason is TerminationReason.BUDGET_COST
    assert res_paid.answer == 'expensive'
    assert res_paid.cost >= 0.01

    cfg_free_ok = make_agent_config(
        model={'tariff': {'input_cost_per_million': 0.0, 'output_cost_per_million': 0.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.0},
        tools=[],
    )
    res_free_ok, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'free_ok',
        steps=[ScriptStep(text='free answer', in_tokens=100, out_tokens=50)],
        config=cfg_free_ok,
        tools=[],
    )
    assert res_free_ok.reason is TerminationReason.DONE_UNVERIFIED
    assert res_free_ok.answer == 'free answer'
    assert res_free_ok.cost == 0.0

    cfg_free_billed = make_agent_config(
        model={'tariff': {'input_cost_per_million': 1.0, 'output_cost_per_million': 1.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.0},
        tools=[],
    )
    res_free_billed, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path / 'free_billed',
        steps=[ScriptStep(text='unexpectedly billed', in_tokens=100, out_tokens=50)],
        config=cfg_free_billed,
        tools=[],
    )
    assert res_free_billed.reason is TerminationReason.BUDGET_COST
    assert res_free_billed.cost > 0.0


async def test_budget_cost_preflight_blocks_step_zero_multimodal_and_mid_run_tool_calls(
        tmp_path: Path,
) -> None:
    """Pre-flight cost check blocks oversized text, multimodal inputs, and tool_calls arguments before calling the model."""
    # (A) Step 0 large text prompt (~1,000 est. tokens @ $100/1M = $0.10 > max_cost $0.05)
    cfg_text = make_agent_config(
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.05},
        tools=[],
    )
    res_text, rec_text, _, spy_text = await run_contract_scenario(
        tmp_path=tmp_path / 'preflight_text',
        steps=[ScriptStep(text='never reached')],
        config=cfg_text,
        tools=[],
        dialog=[user_msg('x' * 4_000)],
    )
    assert res_text.reason is TerminationReason.BUDGET_COST
    assert res_text.answer is None
    assert res_text.steps == 0
    assert spy_text.call_count == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' and r.get('step') == 0 for r in
               rec_text)

    # (B) Step 0 multimodal payload (2 images * 1,000 weight = 2,000 chars -> 500 est. tokens @ $100/1M = $0.05 > $0.02)
    cfg_mm = make_agent_config(
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.02},
        tools=[],
    )
    two_images = [
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}},
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/2.png'}},
    ]
    res_mm, rec_mm, _, spy_mm = await run_contract_scenario(
        tmp_path=tmp_path / 'preflight_mm',
        steps=[ScriptStep(text='never reached')],
        config=cfg_mm,
        tools=[],
        dialog=[user_msg(two_images)],  # type: ignore[arg-type]
    )
    assert res_mm.reason is TerminationReason.BUDGET_COST
    assert res_mm.answer is None
    assert res_mm.steps == 0
    assert spy_mm.call_count == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('step') == 0 for r in rec_mm)

    # (C) Step 2 mid-run via tool_calls arguments weight (tool returns tiny 'ok' so only tool_calls pushes cost over)
    async def _sink_fn(value: str = 'ok') -> str:
        del value
        return 'ok'

    sink_tool = Tool(name='sink', description='Tiny response tool', fn=_sink_fn, args_model=EchoArgs)
    cfg_tool = make_agent_config(
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.05},
        tools=['sink'],
    )
    res_tool, rec_tool, _, spy_tool = await run_contract_scenario(
        tmp_path=tmp_path / 'preflight_tool_calls',
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'sink', 'arguments': {'value': 'z' * 4_000}}],
                in_tokens=10,
                out_tokens=5,
            ),
            ScriptStep(text='never reached'),
        ],
        config=cfg_tool,
        tools=[sink_tool],
    )
    assert res_tool.reason is TerminationReason.BUDGET_COST
    assert res_tool.answer is None
    assert res_tool.steps == 1
    assert res_tool.tokens == 15
    assert spy_tool.call_count == 1
    assert any(r.get('kind') == 'preflight_cost' and r.get('step') == 1 for r in rec_tool)


async def test_budget_cost_preflight_accounts_for_visible_and_dynamically_activated_tool_schemas(
        tmp_path: Path,
) -> None:
    """Pre-flight cost includes serialized visible function_tools schemas (and dynamically activated deferred tools)."""
    heavy_tool = make_tool('heavy_tool', description='D' * 4_000)

    # (A) Static visible heavy tool (> 4,000 chars -> > 1,000 est. tokens @ $100/1M = $0.10 > $0.05) blocks step 0
    cfg_heavy = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.05},
        tools=['heavy_tool'],
    )
    res_heavy, rec_heavy, _, spy_heavy = await run_contract_scenario(
        tmp_path=tmp_path / 'preflight_heavy_tool',
        steps=[ScriptStep(text='never reached')],
        config=cfg_heavy,
        tools=[heavy_tool],
        dialog=[user_msg('hi')],
    )
    assert res_heavy.reason is TerminationReason.BUDGET_COST
    assert res_heavy.answer is None
    assert res_heavy.steps == 0
    assert spy_heavy.call_count == 0
    assert any(
        r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' and r.get('step') == 0
        for r in rec_heavy
    )

    # (B) Dynamic deferred toolset: hidden heavy tool does not trigger preflight_cost on step 1,
    #     but once activated via ToolOutput.activate_tools, step 2 aborts pre-flight with BUDGET_COST.
    async def _discover_fn(value: str = 'ok') -> ToolOutput:
        del value
        return ToolOutput(content='ok', activate_tools=('heavy_deferred',))

    discover_tool = Tool(name='discover', description='Find tools', fn=_discover_fn, args_model=EchoArgs)
    heavy_deferred = make_tool('heavy_deferred', description='H' * 4_000)
    dyn_ts = Toolset.dynamic(
        'dyn_heavy',
        [discover_tool, heavy_deferred],
        deferred=True,
        always_visible=('discover',),
    )

    model_calls = 0

    def _dyn_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal model_calls
            del messages, info
            model_calls += 1
            if model_calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='discover', args={'value': 'go'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                )
            return ModelResponse(
                parts=[TextPart(content='never reached')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg_dyn = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.05},
        tools=[],
        toolsets=['dyn_heavy'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_dyn_preflight') as writer:
            services = build_agent_services(
                {'dyn_agent': cfg_dyn},
                model_factory=_dyn_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[dyn_ts],
                max_concurrent_runs=1,
            )
            res_dyn = await services['dyn_agent'].run([user_msg('hi')])
            assert writer.flush()

    assert res_dyn.reason is TerminationReason.BUDGET_COST
    assert res_dyn.answer is None
    assert res_dyn.steps == 1
    assert model_calls == 1
    assert res_dyn.trace_path is not None
    dyn_records = read_jsonl(res_dyn.trace_path)
    assert any(
        r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' and r.get('step') == 1
        for r in dyn_records
    )


async def test_budget_cost_preflight_respects_custom_chars_per_token_and_remaining_cost_boundary(
        tmp_path: Path,
) -> None:
    """Pre-flight cost uses ContextLimits.chars_per_token (int or float) and allows exact equality estimated_min_cost == remaining_cost."""
    # (A) Cyrillic prompt (2,003 chars): default chars_per_token=4.0 estimates 500 tokens ($0.05 <= $0.075),
    # while chars_per_token=2 estimates 1,001 tokens ($0.1001 > $0.075) and blocks pre-flight.
    cyrillic_dialog = [user_msg('я' * 2_000)]
    cfg_default_cpt = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.075},
        tools=[],
    )
    res_default, rec_default, _, spy_default = await run_contract_scenario(
        tmp_path=tmp_path / 'default_cpt',
        steps=[ScriptStep(text='cyrillic ok', in_tokens=10, out_tokens=5)],
        config=cfg_default_cpt,
        tools=[],
        dialog=cyrillic_dialog,
    )
    assert res_default.reason is TerminationReason.DONE_UNVERIFIED
    assert res_default.answer == 'cyrillic ok'
    assert spy_default.call_count == 1
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_default)

    cfg_cyrillic_cpt = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.075},
        context={'chars_per_token': 2},
        tools=[],
    )
    res_cyrillic, rec_cyrillic, _, spy_cyrillic = await run_contract_scenario(
        tmp_path=tmp_path / 'cyrillic_cpt',
        steps=[ScriptStep(text='never reached')],
        config=cfg_cyrillic_cpt,
        tools=[],
        dialog=cyrillic_dialog,
    )
    assert res_cyrillic.reason is TerminationReason.BUDGET_COST
    assert res_cyrillic.answer is None
    assert res_cyrillic.steps == 0
    assert spy_cyrillic.call_count == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('step') == 0 for r in rec_cyrillic)

    # (B) Fractional chars_per_token=2.5: int(2,003 / 2.5) = 801 est. tokens @ $100/1M = $0.0801.
    # Blocks at max_cost=$0.075 and passes at max_cost=$0.081 (proving 2.5 is not rounded to 2 or 3).
    cfg_frac_block = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.075},
        context={'chars_per_token': 2.5},
        tools=[],
    )
    res_frac_block, rec_frac_block, _, spy_frac_block = await run_contract_scenario(
        tmp_path=tmp_path / 'fractional_cpt_block',
        steps=[ScriptStep(text='never reached')],
        config=cfg_frac_block,
        tools=[],
        dialog=cyrillic_dialog,
    )
    assert res_frac_block.reason is TerminationReason.BUDGET_COST
    assert res_frac_block.answer is None
    assert res_frac_block.steps == 0
    assert spy_frac_block.call_count == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('step') == 0 for r in rec_frac_block)

    cfg_frac_pass = make_agent_config(
        system_prompt='sys',
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.081},
        context={'chars_per_token': 2.5},
        tools=[],
    )
    res_frac_pass, rec_frac_pass, _, spy_frac_pass = await run_contract_scenario(
        tmp_path=tmp_path / 'fractional_cpt_pass',
        steps=[ScriptStep(text='fractional ok', in_tokens=10, out_tokens=5)],
        config=cfg_frac_pass,
        tools=[],
        dialog=cyrillic_dialog,
    )
    assert res_frac_pass.reason is TerminationReason.DONE_UNVERIFIED
    assert res_frac_pass.answer == 'fractional ok'
    assert spy_frac_pass.call_count == 1
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_frac_pass)

    # (C) Exact boundary: 4,000 chars / 4.0 = 1,000 est. tokens @ $125/1M = $0.125 exact binary float.
    # remaining_cost == $0.125 is allowed; remaining_cost == $0.124999 aborts pre-flight.
    boundary_dialog = [user_msg('x' * 3_996)]
    cfg_exact = make_agent_config(
        system_prompt='sys!',
        model={'tariff': {'input_cost_per_million': 125.0, 'output_cost_per_million': 125.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.125},
        tools=[],
    )
    res_exact, rec_exact, _, spy_exact = await run_contract_scenario(
        tmp_path=tmp_path / 'exact_boundary',
        steps=[ScriptStep(text='boundary ok', in_tokens=10, out_tokens=5)],
        config=cfg_exact,
        tools=[],
        dialog=boundary_dialog,
    )
    assert res_exact.reason is TerminationReason.DONE_UNVERIFIED
    assert res_exact.answer == 'boundary ok'
    assert spy_exact.call_count == 1
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_exact)

    cfg_just_below = make_agent_config(
        system_prompt='sys!',
        model={'tariff': {'input_cost_per_million': 125.0, 'output_cost_per_million': 125.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.124999},
        tools=[],
    )
    res_below, rec_below, _, spy_below = await run_contract_scenario(
        tmp_path=tmp_path / 'below_boundary',
        steps=[ScriptStep(text='never reached')],
        config=cfg_just_below,
        tools=[],
        dialog=boundary_dialog,
    )
    assert res_below.reason is TerminationReason.BUDGET_COST
    assert res_below.answer is None
    assert res_below.steps == 0
    assert spy_below.call_count == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('step') == 0 for r in rec_below)


async def test_budget_cost_preflight_skips_free_model_and_none_tariff_and_honors_cached_rate(
        tmp_path: Path,
) -> None:
    """Pre-flight cost skips max_cost=0 and tariff=None, and uses min(base, cached) as a conservative lower bound."""
    # (A) max_cost == 0 (free model): pre-flight is skipped even with high tariff and large prompt
    cfg_free = make_agent_config(
        model={'tariff': {'input_cost_per_million': 100.0, 'output_cost_per_million': 100.0}},
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.0},
        tools=[],
    )
    res_free, rec_free, _, spy_free = await run_contract_scenario(
        tmp_path=tmp_path / 'free_skip',
        steps=[ScriptStep(text='reached model', in_tokens=10, out_tokens=5)],
        config=cfg_free,
        tools=[],
        dialog=[user_msg('x' * 4_000)],
    )
    assert res_free.reason is TerminationReason.BUDGET_COST
    assert res_free.steps == 1
    assert spy_free.call_count == 1
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_free)

    # (B) tariff is None (ad-hoc PydanticAgentRunner): pre-flight is skipped
    calls = 0

    def _ok_handler(_msgs: Any, _info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[TextPart(content='no-tariff-ok')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent: Agent[Any, str] = Agent(FunctionModel(_ok_handler, model_name='fake'), output_type=str)
    runner = PydanticAgentRunner(
        agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=None,
    )
    task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'x' * 4_000}],
        budget_limits=BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=10_000, max_cost=0.0001),
    )
    with Trace(None) as trace:
        res_none_tariff = await runner.run(task, trace=trace)
    assert res_none_tariff.reason is TerminationReason.DONE_UNVERIFIED
    assert res_none_tariff.answer == 'no-tariff-ok'
    assert calls == 1

    # (C) Cached input override ($1/1M) keeps lower bound ($0.001 <= $0.05) below max_cost even though base is $100/1M
    cfg_cached = make_agent_config(
        model={
            'tariff': {
                'input_cost_per_million': 100.0,
                'output_cost_per_million': 100.0,
                'cached_input_cost_per_million': 1.0,
            },
        },
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.05},
        tools=[],
    )
    res_cached, rec_cached, _, spy_cached = await run_contract_scenario(
        tmp_path=tmp_path / 'cached_lower_bound',
        steps=[ScriptStep(text='cached ok', in_tokens=10, out_tokens=5)],
        config=cfg_cached,
        tools=[],
        dialog=[user_msg('x' * 4_000)],
    )
    assert res_cached.reason is TerminationReason.DONE_UNVERIFIED
    assert res_cached.answer == 'cached ok'
    assert spy_cached.call_count == 1
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_cached)


async def test_budget_cost_preflight_and_exhaustion_with_none_tariff(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With tariff=None and max_cost > 0, exhausting cost via response.cost() stops without a 2nd call and pre-flight rejects remaining_cost <= 0."""
    # (A) Ad-hoc runner with tariff=None where response.cost() on step 1 >= max_cost -> BUDGET_COST with 1 call
    monkeypatch.setattr(
        ModelResponse,
        'cost',
        lambda self: SimpleNamespace(total_price=0.05),
    )
    calls = 0

    def _priced_handler(_msgs: Any, _info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[TextPart(content='step-1-draft')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent: Agent[Any, str] = Agent(FunctionModel(_priced_handler, model_name='fake-priced'), output_type=str)
    runner = PydanticAgentRunner(
        agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=None,
    )
    task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        postcondition=lambda _ans: (False, 'would retry if budget remained'),
        budget_limits=BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=10_000, max_cost=0.05),
    )
    with Trace(None) as trace:
        res = await runner.run(task, trace=trace)

    assert res.reason is TerminationReason.BUDGET_COST
    assert res.steps == 1
    assert res.cost == pytest.approx(0.05)
    assert calls == 1

    # (B) Direct unit test of _prepare_step_context with pre-exhausted Budget and tariff=None
    base_model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content='never reached')]),
        model_name='fake-never',
    )
    limits = BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=10_000, max_cost=0.05)
    exhausted_budget = Budget(limits=limits, cost=0.05)

    with TraceWriter(tmp_path / 'runs_none_tariff_preflight') as writer:
        with Trace(writer) as tr:
            deps = PydanticRunDeps.create(
                task=task,
                trace=tr,
                budget=exhausted_budget,
                policy=AgentPolicy(empty_limit=2, repeat_limit=2),
                llm=LLMRunConfig(tariff=None),
            )
            instrumented = InstrumentedModel(base_model, deps)
            with pytest.raises(_TerminationAbort) as exc_info:
                instrumented._prepare_step_context([ModelRequest(parts=[UserPromptPart(content='ping')])])
        assert writer.flush()
        records = tr.records()

    assert exc_info.value.reason is TerminationReason.BUDGET_COST
    assert any(r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' for r in records)


async def test_preflight_precedence_time_tokens_cost(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-flight checks strictly follow time -> tokens -> cost precedence before invoking the model."""
    calls = 0

    def _never_called(_msgs: Any, _info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(content='never reached')])

    agent: Agent[Any, str] = Agent(FunctionModel(_never_called, model_name='fake'), output_type=str)
    runner = PydanticAgentRunner(
        agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=TariffRates(input_cost_per_million=100.0, output_cost_per_million=100.0),
    )

    with TraceWriter(tmp_path / 'runs_preflight_prio') as writer:
        # (A) Time expired + tokens < MIN_EXPECTED_TOKENS + cost exceeded -> BUDGET_TIME wins
        monkeypatch.setattr(Budget, 'elapsed', lambda self: 2.0)
        task_all = Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'x' * 4_000}],
            budget_limits=BudgetLimits(
                max_steps=3,
                max_seconds=1.0,
                max_tokens=MIN_EXPECTED_TOKENS - 1,
                max_cost=0.001,
            ),
        )
        with Trace(writer) as tr_time:
            res_time = await runner.run(task_all, trace=tr_time)

        # (B) Time remaining + tokens < MIN_EXPECTED_TOKENS + cost exceeded -> BUDGET_TOKENS wins
        monkeypatch.setattr(Budget, 'elapsed', lambda self: 0.0)
        with Trace(writer) as tr_tokens:
            res_tokens = await runner.run(task_all, trace=tr_tokens)

        # (C) Time remaining + tokens >= MIN_EXPECTED_TOKENS + cost exceeded -> BUDGET_COST wins
        task_cost_only = Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'x' * 4_000}],
            budget_limits=BudgetLimits(
                max_steps=3,
                max_seconds=10.0,
                max_tokens=10_000,
                max_cost=0.001,
            ),
        )
        with Trace(writer) as tr_cost:
            res_cost = await runner.run(task_cost_only, trace=tr_cost)

        assert writer.flush()
        rec_time = tr_time.records()
        rec_tokens = tr_tokens.records()
        rec_cost = tr_cost.records()

    assert calls == 0

    assert res_time.reason is TerminationReason.BUDGET_TIME
    assert res_time.steps == 0
    assert not any(r.get('kind') in ('preflight_tokens', 'preflight_cost') for r in rec_time)

    assert res_tokens.reason is TerminationReason.BUDGET_TOKENS
    assert res_tokens.steps == 0
    assert any(r.get('kind') == 'preflight_tokens' for r in rec_tokens)
    assert not any(r.get('kind') == 'preflight_cost' for r in rec_tokens)

    assert res_cost.reason is TerminationReason.BUDGET_COST
    assert res_cost.steps == 0
    assert any(r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' for r in rec_cost)


@pytest.mark.parametrize(
    ('exceed_time', 'max_seconds', 'expected_reason', 'expected_text'),
    [
        (False, 30.0, TerminationReason.BUDGET_TOKENS, 'over tokens and cost'),
        (True, 1.0, TerminationReason.BUDGET_TIME, 'over all three limits'),
    ],
    ids=['tokens_over_cost', 'time_over_tokens_and_cost'],
)
async def test_budget_precedence_time_tokens_cost(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        exceed_time: bool,
        max_seconds: float,
        expected_reason: TerminationReason,
        expected_text: str,
) -> None:
    """Budget precedence strictly follows time -> tokens -> cost when multiple limits are crossed in one step."""
    if exceed_time:
        # Elapsed stays 0 before usage is recorded, then exceeds max_seconds right before exceeded_without_steps().
        monkeypatch.setattr(Budget, 'elapsed', lambda self: 2.0 if self.tokens > 0 else 0.0)

    cfg = make_agent_config(
        model={'tariff': {'input_cost_per_million': 1000.0, 'output_cost_per_million': 1000.0}},
        budget={'max_steps': 3, 'max_seconds': max_seconds, 'max_tokens': MIN_EXPECTED_TOKENS, 'max_cost': 0.01},
        tools=[],
    )

    res, _, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text=expected_text, in_tokens=MIN_EXPECTED_TOKENS, out_tokens=100)],
        config=cfg,
        tools=[],
    )

    assert res.reason is expected_reason
    assert res.answer == expected_text
    assert res.tokens > MIN_EXPECTED_TOKENS
    assert res.cost > 0.01


# ---------------------------------------------------------------------------
# Time budget (LLM timeout, tool timeout)
# ---------------------------------------------------------------------------

async def test_budget_time_llm_timeout(
        tmp_path: Path,
) -> None:
    """A slow model exceeding max_seconds terminates with BUDGET_TIME and records budget_time."""
    cfg_time = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 0.15, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    res_timeout, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='too late', delay=0.3)],
        config=cfg_time,
        tools=[],
    )

    assert res_timeout.reason is TerminationReason.BUDGET_TIME
    assert res_timeout.answer is None
    assert any(r.get('kind') == 'budget_time' for r in records)


async def test_budget_time_expires_inside_slow_tool(
        tmp_path: Path,
) -> None:
    """When a slow tool exceeds the remaining run wall-clock budget, the run stops with BUDGET_TIME."""

    async def _slow_fn(value: str = 'ok') -> str:
        await asyncio.sleep(0.35)
        return value

    slow_tool = Tool(name='slow', description='Slow tool', fn=_slow_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 0.15, 'max_tokens': 10_000, 'max_cost': 0.5},
        tool_defaults={'timeout_seconds': 5.0, 'max_output_chars': 5000},
        tools=['slow'],
    )

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(tool_calls=[{'id': 'c1', 'name': 'slow', 'arguments': {'value': 'x'}}]),
            ScriptStep(text='never reached'),
        ],
        config=cfg,
        tools=[slow_tool],
    )

    assert res.reason is TerminationReason.BUDGET_TIME
    assert res.answer is None
    assert spy.call_count == 1
