"""Validation and canary contract tests for externally constructed pydantic_ai.Agent instances in PydanticAgentRunner."""
import gc
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    assert_no_resource_warnings,
    make_budget_limits,
    make_task,
    make_text_model,
    make_tool,
    read_jsonl,
)
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset, WrapperToolset
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentPolicy,
    TerminationReason,
    ToolRegistry,
    Toolset,
    Trace,
    TraceWriter,
)
from det_spine._utils import stable_hash
from det_spine.runtime.deps import PydanticRunDeps
from det_spine.runtime.instrumentation import InstrumentedModel
from det_spine.runtime.runner import PydanticAgentRunner
from det_spine.runtime.toolset import _SpineDynamicToolset, build_registry_toolset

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

    task = make_task(
        system_prompt='EXTERNAL-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        postcondition=lambda ans: (ans == 'external ok', 'must match'),
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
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
    task = make_task(
        system_prompt='FRESH-AGENT-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        postcondition=lambda ans: (ans == 'fresh ok', 'must match'),
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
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
    external_agent: Agent[Any, str] = Agent(
        make_text_model('', '   ', '<think>only</think>', '', 'recovered after 4 empty steps', model_name='ext-empty'),
        output_type=str,
    )
    runner = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=4, repeat_limit=2))
    task = make_task(
        system_prompt='EXTERNAL-SYS',
        initial_messages=[{'role': 'user', 'content': 'go'}],
        budget_limits=make_budget_limits(max_steps=6, max_tokens=5000, max_cost=0.0),
    )

    with Trace(None) as trace:
        res = await runner.run(task, trace=trace)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered after 4 empty steps'
    assert res.steps == 5


def test_direct_pydantic_runner_rejects_external_output_validators() -> None:
    """External Agent with pre-registered output_validators fails fast with guidance to use Task.postcondition."""
    external_agent: Agent[Any, str] = Agent(
        make_text_model('ok', model_name='ext-val', repeat_last=True),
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
            make_text_model('ok', model_name='ext-tool', repeat_last=True),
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
            make_text_model('ok', model_name='ext-ts', repeat_last=True),
            output_type=str,
            toolsets=[ext_toolset],
        )
        assert getattr(external_agent, '_user_toolsets', None)
    elif tool_registration == 'dynamic_toolset':
        external_agent = Agent(
            make_text_model('ok', model_name='ext-dyn', repeat_last=True),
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
            make_text_model('ok', model_name='ext-cap', repeat_last=True),
            output_type=str,
            capabilities=[_UnmanagedToolsetCapability()],
        )
        assert getattr(external_agent, '_cap_toolsets', None)

    with pytest.raises(ValueError, match='ToolRegistry'):
        PydanticAgentRunner(external_agent)


def test_private_agent_attrs_contract() -> None:
    """Canary: verify pydantic_ai.Agent still exposes all five private attributes inspected by _validate_external_agent."""
    agent: Agent[Any, str] = Agent(
        make_text_model('ok', model_name='canary', repeat_last=True),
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


def test_spine_dynamic_toolset_wrapper_contract_with_validate_external_agent() -> None:
    """Canary: _SpineDynamicToolset(WrapperToolset) passes _validate_external_agent while unmanaged WrapperToolset fails."""
    t_a = make_tool('alpha')
    t_b = make_tool('beta')
    dyn_ts = Toolset.dynamic('dyn', [t_b], deferred=True, always_visible=('beta',))
    registry = ToolRegistry([t_a, t_b], default_timeout_seconds=5.0, max_output_chars=1000)

    managed = build_registry_toolset([t_a], registry, max_retries=4, toolsets=[dyn_ts])
    assert isinstance(managed, _SpineDynamicToolset)
    assert isinstance(managed, WrapperToolset)

    model = make_text_model('ok', model_name='canary', repeat_last=True)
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


async def test_run_context_messages_latest_response_in_output_validator_canary(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canary: RunContext.messages[-1] holds the latest ModelResponse in output_validator and catches discarded_response_leak."""
    emitted_response = ModelResponse(
        parts=[TextPart(content='canary-ok')],
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )
    probe_agent: Agent[None, str] = Agent(
        FunctionModel(lambda _msgs, _info: emitted_response, model_name='canary-ctx-messages'),
        output_type=str,
    )
    observed_messages: list[list[ModelMessage]] = []

    @probe_agent.output_validator
    async def _inspect_ctx_messages(ctx: RunContext[None], output: str) -> str:
        observed_messages.append(list(ctx.messages))
        return output

    probe_result = await probe_agent.run('hello')
    assert probe_result.output == 'canary-ok'
    assert len(observed_messages) == 1
    assert observed_messages[0], (
        'pydantic_ai RunContext.messages is empty inside output_validator; '
        'discarded_response_leak guard in det_spine/runtime/output.py relies on ctx.messages[-1].'
    )
    latest = observed_messages[0][-1]
    assert isinstance(latest, ModelResponse)
    assert latest.parts == emitted_response.parts

    # Artificially clearing pending_retry_observation on a discarded response must trip discarded_response_leak
    real_handle_no_progress = InstrumentedModel._handle_no_progress

    def _drop_pending_observation(
            self: InstrumentedModel,
            cleaned_response: ModelResponse,
            reply: Any,
            tool_calls: Any,
    ) -> ModelResponse | None:
        discarded = real_handle_no_progress(self, cleaned_response, reply, tool_calls)
        if discarded is not None:
            self._deps.progress.pending_retry_observation = None
        return discarded

    monkeypatch.setattr(InstrumentedModel, '_handle_no_progress', _drop_pending_observation)

    leak_agent: Agent[Any, str] = Agent(
        make_text_model('   ', model_name='canary-leak'),
        output_type=str,
    )
    runner = PydanticAgentRunner(leak_agent, policy=AgentPolicy(empty_limit=2, repeat_limit=2))
    task = make_task(
        system_prompt='CANARY-SYS',
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_canary_leak') as writer:
            with Trace(writer, agent_name='canary_leak') as trace:
                res = await runner.run(task, trace=trace)
            assert writer.flush()

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert res.steps == 1
    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)
    assert any(
        r.get('t') == 'error' and r.get('kind') == 'llm_error' and r.get('message') == 'discarded_response_leak'
        for r in records
    )


async def test_direct_pydantic_runner_leaves_trace_open_on_unhandled_exception(tmp_path: Path) -> None:
    """PydanticAgentRunner.run() leaves Trace open on unhandled errors so caller's ``with trace:`` records unexpected_error."""
    expected_msg = 'PydanticAgentRunner requires an Agent configured with a model.'
    external_agent: Agent[Any, str] = Agent(model=None, output_type=str)
    runner = PydanticAgentRunner(external_agent, policy=AgentPolicy(empty_limit=1, repeat_limit=1))
    task = make_task(
        system_prompt='EXTERNAL-SYS-PROMPT',
        initial_messages=[{'role': 'user', 'content': 'hello'}],
        budget_limits=make_budget_limits(max_steps=2, max_seconds=10.0, max_tokens=1000, max_cost=0.0),
    )

    closed_before_context_exit: bool | None = None
    with TraceWriter(tmp_path / 'runs_ext_err') as writer:
        trace = Trace(writer, agent_name='ext_err')
        with assert_no_resource_warnings():
            with pytest.raises(RuntimeError, match=expected_msg):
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
    assert expected_msg not in raw

    records = read_jsonl(trace.path)
    unexpected = [r for r in records if r['t'] == 'unexpected_error']
    assert len(unexpected) == 1
    assert unexpected[0]['kind'] == 'RuntimeError'
    assert unexpected[0]['message_hash'] == stable_hash(expected_msg)
    assert unexpected[0]['message_chars'] == len(expected_msg)
