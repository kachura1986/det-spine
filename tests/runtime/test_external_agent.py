"""Validation and canary contract tests for externally constructed pydantic_ai.Agent instances in PydanticAgentRunner."""
import asyncio
import dataclasses
import gc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import assert_no_resource_warnings, make_tool, read_jsonl
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset, WrapperToolset
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentPolicy,
    BudgetLimits,
    TariffRates,
    Task,
    TerminationReason,
    ToolRegistry,
    Toolset,
    Trace,
    TraceWriter,
)
from det_spine._utils import stable_hash
from det_spine.runtime.deps import PydanticRunDeps
from det_spine.runtime.models import resolve_model_settings
from det_spine.runtime.runner import PydanticAgentRunner
from det_spine.runtime.toolset import _make_tool_prepare, _SpineDynamicToolset, build_registry_toolset

# ---------------------------------------------------------------------------
# Direct PydanticAgentRunner(external_agent) construction, hooks, and canary contracts
# ---------------------------------------------------------------------------

async def test_direct_pydantic_runner_external_agent_configuration_is_idempotent(tmp_path: Path) -> None:
    """Wrapping an externally constructed Agent twice attaches det_spine hooks once and executes normally."""
    seen_instructions: list[str] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        for msg in messages:
            if isinstance(msg, ModelRequest) and msg.instructions:
                seen_instructions.append(msg.instructions)
        return ModelResponse(
            parts=[TextPart(content='<think>internal</think>external ok')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    external_agent: Agent[Any, str] = Agent(FunctionModel(_handler, model_name='ext-model'), output_type=str)
    runner_1 = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
    runner_2 = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))

    task = Task(
        system_prompt='EXTERNAL-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        postcondition=lambda ans: (ans == 'external ok', 'must match'),
        budget_limits=BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=5000, max_cost=0.5),
    )

    with TraceWriter(tmp_path / 'runs_ext') as writer:
        with Trace(writer, agent_name='ext') as trace_1:
            res_1 = await runner_1.run(task, trace=trace_1)
            assert trace_1.closed is False
        with Trace(writer, agent_name='ext') as trace_2:
            res_2 = await runner_2.run(task, trace=trace_2)
            assert trace_2.closed is False
        assert writer.flush()

    assert res_1.reason is TerminationReason.DONE and res_1.answer == 'external ok'
    assert res_2.reason is TerminationReason.DONE and res_2.answer == 'external ok'
    assert seen_instructions == ['EXTERNAL-SYS-PROMPT', 'EXTERNAL-SYS-PROMPT']


async def test_direct_pydantic_runner_configures_fresh_agents_across_gc_cycles() -> None:
    """Per-instance configuration flag survives GC address reuse so every fresh external Agent gets det_spine hooks."""
    task = Task(
        system_prompt='FRESH-AGENT-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        postcondition=lambda ans: (ans == 'fresh ok', 'must match'),
        budget_limits=BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=5000, max_cost=0.5),
    )

    for _ in range(5):
        seen_instructions: list[str] = []

        def _handler(
                messages: list[ModelMessage],
                info: AgentInfo,
                bucket: list[str] = seen_instructions,
        ) -> ModelResponse:
            del info
            for msg in messages:
                if isinstance(msg, ModelRequest) and msg.instructions:
                    bucket.append(msg.instructions)
            return ModelResponse(
                parts=[TextPart(content='<think>internal</think>fresh ok')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        fresh_agent: Agent[Any, str] = Agent(FunctionModel(_handler, model_name='gc-model'), output_type=str)
        runner = PydanticAgentRunner(fresh_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
        assert getattr(fresh_agent, '_det_spine_configured', False) is True

        with Trace(None, agent_name='gc_ext') as trace:
            res = await runner.run(task, trace=trace)

        assert res.reason is TerminationReason.DONE
        assert res.answer == 'fresh ok'
        assert seen_instructions == ['FRESH-AGENT-SYS-PROMPT']

        del runner, fresh_agent
        gc.collect()


async def test_direct_pydantic_runner_external_agent_overrides_default_retries_for_empty_limit() -> None:
    """External Agent with default retries=1 honors policy.empty_limit without failing early in UnexpectedModelBehavior."""
    replies = iter([
        ModelResponse(parts=[TextPart(content='')], usage=RequestUsage(input_tokens=5, output_tokens=1)),
        ModelResponse(parts=[TextPart(content='   ')], usage=RequestUsage(input_tokens=5, output_tokens=1)),
        ModelResponse(parts=[TextPart(content='<think>only</think>')],
                      usage=RequestUsage(input_tokens=5, output_tokens=1)),
        ModelResponse(parts=[TextPart(content='')], usage=RequestUsage(input_tokens=5, output_tokens=1)),
        ModelResponse(parts=[TextPart(content='recovered after 4 empty steps')],
                      usage=RequestUsage(input_tokens=10, output_tokens=5)),
    ])

    external_agent: Agent[Any, str] = Agent(
        FunctionModel(lambda _msgs, _info: next(replies), model_name='ext-empty'),
        output_type=str,
    )
    runner = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=4, repeat_limit=2))
    task = Task(
        system_prompt='EXTERNAL-SYS',
        initial_messages=[{'role': 'user', 'content': 'go'}],
        budget_limits=BudgetLimits(max_steps=6, max_seconds=30.0, max_tokens=5000, max_cost=0.0),
    )

    with Trace(None) as trace:
        res = await runner.run(task, trace=trace)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered after 4 empty steps'
    assert res.steps == 5


def test_direct_pydantic_runner_rejects_external_output_validators() -> None:
    """External Agent with pre-registered output_validators fails fast with guidance to use Task.postcondition."""
    external_agent: Agent[Any, str] = Agent(
        FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='ext-val'),
        output_type=str,
    )

    @external_agent.output_validator
    async def _custom_validator(_ctx: RunContext[Any], output: str) -> str:
        return output

    with pytest.raises(ValueError, match='Task.postcondition'):
        PydanticAgentRunner(external_agent)


@pytest.mark.parametrize(
    'tool_registration',
    ['agent_tool', 'external_toolset', 'dynamic_toolset', 'capability_toolset'],
    ids=[
        'registered_agent_tool',
        'unmanaged_function_toolset',
        'dynamic_toolset',
        'capability_toolset',
    ],
)
def test_direct_pydantic_runner_rejects_unmanaged_external_tools(tool_registration: str) -> None:
    """External Agent carrying @agent.tool, FunctionToolset, @agent.toolset, or capability toolsets fails fast with ValueError."""
    if tool_registration == 'agent_tool':
        external_agent: Agent[Any, str] = Agent(
            FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='ext-tool'),
            output_type=str,
        )

        @external_agent.tool
        async def _external_tool(_ctx: RunContext[Any], x: int) -> int:
            return x + 1

        assert getattr(getattr(external_agent, '_function_toolset', None), 'tools', None)
    elif tool_registration == 'external_toolset':
        ext_toolset: FunctionToolset[Any] = FunctionToolset()

        @ext_toolset.tool
        async def _ts_tool(_ctx: RunContext[Any], x: int) -> int:
            return x

        external_agent = Agent(
            FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='ext-ts'),
            output_type=str,
            toolsets=[ext_toolset],
        )
        assert getattr(external_agent, '_user_toolsets', None)
    elif tool_registration == 'dynamic_toolset':
        external_agent = Agent(
            FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='ext-dyn'),
            output_type=str,
        )

        @external_agent.toolset
        def _dynamic_toolset(_ctx: RunContext[Any]) -> FunctionToolset[Any]:
            return FunctionToolset()

        assert getattr(external_agent, '_dynamic_toolsets', None)
    else:
        class _UnmanagedToolsetCapability(AbstractCapability[Any]):
            def get_toolset(self) -> FunctionToolset[Any]:
                return FunctionToolset()

        external_agent = Agent(
            FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='ext-cap'),
            output_type=str,
            capabilities=[_UnmanagedToolsetCapability()],
        )
        assert getattr(external_agent, '_cap_toolsets', None)

    with pytest.raises(ValueError, match='ToolRegistry'):
        PydanticAgentRunner(external_agent)


def test_private_agent_attrs_contract() -> None:
    """Canary: verify pydantic_ai.Agent still exposes all five private attributes inspected by _validate_external_agent."""
    agent: Agent[Any, str] = Agent(
        FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='canary'),
        output_type=str,
    )
    expected_attrs = (
        '_output_validators',
        '_function_toolset',
        '_user_toolsets',
        '_dynamic_toolsets',
        '_cap_toolsets',
    )
    missing = [attr for attr in expected_attrs if not hasattr(agent, attr)]
    assert not missing, (
        f"pydantic_ai.Agent is missing private attributes {missing} relied on by "
        "_validate_external_agent in det_spine/runtime/instrumentation.py; "
        "update _validate_external_agent to prevent silent fail-open validation."
    )


def test_private_wrapper_model_settings_contract() -> None:
    """Canary: verify WrapperModel exposes _settings and wrapped as relied on by resolve_model_settings."""
    base = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]),
        model_name='canary-base',
        settings={'max_tokens': 654},
    )
    wrapper = WrapperModel(base)

    assert hasattr(wrapper, '_settings'), (
        'pydantic_ai.models.wrapper.WrapperModel is missing private attribute _settings relied on by '
        'resolve_model_settings in det_spine/runtime/models.py.'
    )
    assert hasattr(wrapper, 'wrapped'), (
        'pydantic_ai.models.wrapper.WrapperModel is missing wrapped attribute relied on by '
        'resolve_model_settings in det_spine/runtime/models.py.'
    )
    assert wrapper._settings is None
    assert resolve_model_settings(wrapper) == {'max_tokens': 654}

    class _OverrideWrapperModel(WrapperModel):
        def __init__(self, wrapped_model: Model, override_settings: PydanticModelSettings) -> None:
            super().__init__(wrapped_model)
            self._settings = override_settings

    overridden = _OverrideWrapperModel(base, {'max_tokens': 321})
    assert resolve_model_settings(overridden) == {'max_tokens': 321}


async def test_tool_definition_strict_canary_and_make_tool_prepare_contract() -> None:
    """Canary: verify ToolDefinition.strict exists and _make_tool_prepare forwards strict and normalizes empty schemas."""
    field_names = {f.name for f in dataclasses.fields(ToolDefinition)}
    assert 'strict' in field_names, (
        'pydantic_ai.tools.ToolDefinition is missing dataclass field "strict" relied on by '
        '_make_tool_prepare in det_spine/runtime/toolset.py.'
    )

    class _EmptyStrictArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

    raw_empty_schema = _EmptyStrictArgs.model_json_schema()
    assert 'required' not in raw_empty_schema

    base_def = ToolDefinition(name='get_schema', description='Inspect schema')
    dummy_ctx: Any = SimpleNamespace()

    prepared_strict = await _make_tool_prepare(raw_empty_schema, strict=True)(dummy_ctx, base_def)
    assert prepared_strict.strict is True
    assert prepared_strict.parameters_json_schema['additionalProperties'] is False
    assert prepared_strict.parameters_json_schema['required'] == []
    # Original input schema must not be mutated in place
    assert 'required' not in raw_empty_schema

    prepared_false = await _make_tool_prepare(raw_empty_schema, strict=False)(dummy_ctx, base_def)
    assert prepared_false.strict is False
    assert 'required' not in prepared_false.parameters_json_schema

    prepared_none = await _make_tool_prepare(raw_empty_schema, strict=None)(dummy_ctx, base_def)
    assert prepared_none.strict is None


def test_spine_dynamic_toolset_wrapper_contract_with_validate_external_agent() -> None:
    """Canary: _SpineDynamicToolset(WrapperToolset) passes _validate_external_agent while unmanaged WrapperToolset fails."""
    t_a = make_tool('alpha')
    t_b = make_tool('beta')
    dyn_ts = Toolset.dynamic('dyn', [t_b], deferred=True, always_visible=('beta',))
    registry = ToolRegistry([t_a, t_b], default_timeout_seconds=5.0, max_output_chars=1000)

    managed = build_registry_toolset([t_a], registry, max_retries=4, toolsets=[dyn_ts])
    assert isinstance(managed, _SpineDynamicToolset)
    assert isinstance(managed, WrapperToolset)

    model = FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]), model_name='canary')
    managed_agent: Agent[PydanticRunDeps, str] = Agent(
        model,
        deps_type=PydanticRunDeps,
        output_type=str,
        toolsets=[managed],
    )
    assert managed in getattr(managed_agent, '_user_toolsets', ())
    # Must pass _validate_external_agent without raising ValueError
    PydanticAgentRunner(managed_agent)

    unmanaged_wrapper: WrapperToolset[Any] = WrapperToolset(FunctionToolset())
    unmanaged_agent: Agent[Any, str] = Agent(model, output_type=str, toolsets=[unmanaged_wrapper])
    with pytest.raises(ValueError, match='ToolRegistry'):
        PydanticAgentRunner(unmanaged_agent)


async def test_direct_pydantic_runner_leaves_trace_open_on_unhandled_exception(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PydanticAgentRunner.run() leaves Trace open on unhandled errors so caller's ``with trace:`` records unexpected_error."""
    secret_msg = 'SECRET-PYDANTIC-RUNNER-FAILURE'

    def _crash_pydantic(self: PydanticAgentRunner) -> Any:
        raise RuntimeError(secret_msg)

    monkeypatch.setattr(PydanticAgentRunner, '_resolve_base_model', _crash_pydantic)

    external_agent: Agent[Any, str] = Agent(
        FunctionModel(lambda msgs, info: ModelResponse(parts=[TextPart(content='unused')]), model_name='ext-err'),
        output_type=str,
    )
    runner = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=1, repeat_limit=1))
    task = Task(
        system_prompt='EXTERNAL-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        budget_limits=BudgetLimits(max_steps=2, max_seconds=10.0, max_tokens=1000, max_cost=0.0),
    )

    closed_before_context_exit: bool | None = None
    with TraceWriter(tmp_path / 'runs_ext_err') as writer:
        trace = Trace(writer, agent_name='ext_err')
        with assert_no_resource_warnings():
            with pytest.raises(RuntimeError, match=secret_msg):
                with trace:
                    try:
                        await runner.run(task, trace=trace)
                    finally:
                        closed_before_context_exit = trace.closed
        assert writer.flush()

    assert closed_before_context_exit is False
    assert trace.closed is True
    assert trace.path is not None

    raw = trace.path.read_text(encoding='utf-8')
    assert secret_msg not in raw

    records = read_jsonl(trace.path)
    unexpected = [r for r in records if r['t'] == 'unexpected_error']
    assert len(unexpected) == 1
    assert unexpected[0]['kind'] == 'RuntimeError'
    assert unexpected[0]['message_hash'] == stable_hash(secret_msg)
    assert unexpected[0]['message_chars'] == len(secret_msg)


async def test_direct_pydantic_runner_rejects_model_none_and_uses_fallback_cost_and_stays_concurrent_safe(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct PydanticAgentRunner fails fast on model=None, falls back to response.cost(), and isolates concurrent runs."""
    default_budget = BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=5000, max_cost=1.0)
    base_task = Task(
        system_prompt='EXTERNAL-SYS',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=default_budget,
    )

    # (A) Agent(model=None) raises RuntimeError fail-fast.
    modelless_agent: Agent[Any, str] = Agent(model=None, output_type=str)
    modelless_runner = PydanticAgentRunner(modelless_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
    with Trace(None) as trace_none:
        with pytest.raises(RuntimeError, match='requires an Agent configured with a model'):
            await modelless_runner.run(base_task, trace=trace_none)

    # (B) Fallback cost estimation via ModelResponse.cost() when explicit tariffs are None.
    monkeypatch.setattr(
        ModelResponse,
        'cost',
        lambda self: SimpleNamespace(total_price=0.012345),
    )

    def _cost_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart(content='priced answer')],
            usage=RequestUsage(input_tokens=40, output_tokens=20),
        )

    cost_agent: Agent[Any, str] = Agent(FunctionModel(_cost_handler, model_name='ext-priced'), output_type=str)
    cost_runner = PydanticAgentRunner(
        cost_agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=None,
    )
    with Trace(None) as cost_trace:
        cost_res = await cost_runner.run(base_task, trace=cost_trace)

    assert cost_res.reason is TerminationReason.DONE_UNVERIFIED
    assert cost_res.answer == 'priced answer'
    assert cost_res.cost == pytest.approx(0.012345)

    # (C) Concurrent runs on a single external Agent remain isolated in answers, tokens, and postconditions.
    async def _concurrent_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        prompt = ''
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):
                        prompt = str(part.content)
        tag = prompt.split(':', 1)[1]
        idx = int(tag)
        await asyncio.sleep(0.01 * (4 - idx))
        return ModelResponse(
            parts=[TextPart(content=f'EXT-ANS:{tag}')],
            usage=RequestUsage(input_tokens=10 * (idx + 1), output_tokens=5 * (idx + 1)),
        )

    shared_agent: Agent[Any, str] = Agent(FunctionModel(_concurrent_handler, model_name='ext-shared'), output_type=str)
    shared_runner = PydanticAgentRunner(
        shared_agent,
        policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        tariff=TariffRates(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
        ),
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'ext_concurrent') as writer:
            async def _run_one(idx: int):
                task = Task(
                    system_prompt=f'SYS-{idx}',
                    initial_messages=[{'role': 'user', 'content': f'id:{idx}'}],
                    postcondition=(lambda ans, expected=idx: (ans == f'EXT-ANS:{expected}', f'want {expected}')),
                    postcondition_name=f'ext_rule_{idx}',
                    budget_limits=default_budget,
                )
                with Trace(writer, agent_name=f'ext_{idx}') as tr:
                    return await shared_runner.run(task, trace=tr)

            results = await asyncio.gather(*(_run_one(i) for i in range(4)))
            assert writer.flush()

    for idx, res in enumerate(results):
        assert res.reason is TerminationReason.DONE
        assert res.answer == f'EXT-ANS:{idx}'
        assert res.steps == 1
        assert res.tokens == 15 * (idx + 1)
