"""Unit tests for structured PydanticRunDeps, LLMRunConfig, StepProgressState, and ToolRunState."""
from dataclasses import FrozenInstanceError

import pytest

from det_spine import AgentPolicy, Budget, BudgetLimits, TariffRates, Task, Trace
from det_spine.runtime.deps import LLMRunConfig, PydanticRunDeps, StepProgressState, ToolRunState
from det_spine.runtime.toolset import ToolConcurrencyGate


def _make_task_and_budget() -> tuple[Task, Budget]:
    limits = BudgetLimits(max_steps=4, max_seconds=30.0, max_tokens=5000, max_cost=0.5)
    task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=limits,
    )
    return task, Budget(limits=limits)


def test_run_deps_sub_dataclasses_use_slots_and_llm_config_is_frozen() -> None:
    """All four deps dataclasses define __slots__ without __dict__, and LLMRunConfig is immutable."""
    task, budget = _make_task_and_budget()
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=6)

    with Trace(None) as trace:
        deps = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
        )

    for obj in (deps, deps.llm, deps.progress, deps.tools):
        assert hasattr(type(obj), '__slots__')
        assert not hasattr(obj, '__dict__')

    with pytest.raises(FrozenInstanceError):
        deps.llm.provider = 'openai'  # type: ignore[misc]


def test_tool_run_state_from_policy_and_deps_create_wire_defaults_and_overrides() -> None:
    """ToolRunState.from_policy sizes the gate from policy and PydanticRunDeps.create wires default or custom state."""
    task, budget = _make_task_and_budget()
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, max_concurrent_tools=7)

    tools_state = ToolRunState.from_policy(
        policy,
        activatable_tools=frozenset({'dyn_tool'}),
        has_tool_results=True,
        last_tool_ok='PAYLOAD:ok',
    )
    assert isinstance(tools_state.gate, ToolConcurrencyGate)
    assert tools_state.gate._max_concurrent == 7
    assert tools_state.activatable_tools == frozenset({'dyn_tool'})
    assert tools_state.has_tool_results is True
    assert tools_state.last_tool_ok == 'PAYLOAD:ok'

    custom_llm = LLMRunConfig(
        tariff=TariffRates(
            input_cost_per_million=1.0,
            output_cost_per_million=2.0,
        ),
        strict_usage=True,
        provider='openai',
        request_timeout_seconds=15.0,
    )
    custom_progress = StepProgressState(consecutive_no_progress_steps=1)

    with Trace(None) as trace:
        deps_default = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
            activatable_tools=frozenset({'tool_a'}),
        )
        assert isinstance(deps_default.tools.gate, ToolConcurrencyGate)
        assert deps_default.tools.gate._max_concurrent == 7
        assert deps_default.tools.activatable_tools == frozenset({'tool_a'})
        assert deps_default.llm == LLMRunConfig()
        assert deps_default.llm.strict_usage is False
        assert deps_default.progress == StepProgressState()

        deps_custom = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
            llm=custom_llm,
            progress=custom_progress,
            tools=tools_state,
        )
        assert deps_custom.llm is custom_llm
        assert deps_custom.llm.strict_usage is True
        assert deps_custom.progress is custom_progress
        assert deps_custom.tools is tools_state
