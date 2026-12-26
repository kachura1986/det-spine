"""Contract tests for ToolContext gate timing, zero-PII metadata, and activated_tools scoping."""
import asyncio
import logging
from pathlib import Path
from types import MappingProxyType

import pytest
from _testing import EchoArgs, assert_no_resource_warnings, make_agent_config, make_tool, read_jsonl, user_msg
from contract._driver import assert_zero_pii
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    ModelSettings,
    TerminationReason,
    Tool,
    ToolContext,
    ToolOutput,
    Toolset,
    TraceWriter,
    build_agent_services,
)
from det_spine._utils import stable_hash

# ---------------------------------------------------------------------------
# ToolContext gate timing, zero-PII metadata, and activated_tools scoping
# ---------------------------------------------------------------------------

async def test_tool_context_remaining_seconds_after_gate_wait_and_zero_pii_metadata(
        tmp_path: Path,
) -> None:
    """ToolContext reflects actual remaining_seconds after waiting in ToolConcurrencyGate and metadata never leaks to JSONL."""
    observed: list[ToolContext] = []

    async def _slow_first(value: str = 'ok') -> str:
        del value
        await asyncio.sleep(0.08)
        return 'first-done'

    async def _ctx_second(ctx: ToolContext, value: str = 'ok') -> str:
        observed.append(ctx)
        with pytest.raises(TypeError):
            ctx.metadata['tenant'] = 'tampered'  # type: ignore[index]
        return f'second:{ctx.metadata["tenant"]}:{value}'

    t_first = Tool(name='first', description='Slow', fn=_slow_first, args_model=EchoArgs, concurrency_safe=False)
    t_second = Tool(
        name='second',
        description='Context-aware',
        fn=_ctx_second,
        args_model=EchoArgs,
        concurrency_safe=False,
        takes_context=True,
    )

    calls = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='first', args={'value': 'a'}, tool_call_id='c1'),
                        ToolCallPart(tool_name='second', args={'value': 'b'}, tool_call_id='c2'),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 5.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['first', 'second'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_ctx') as writer:
            services = build_agent_services(
                {'ctx_agent': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[t_first, t_second],
                max_concurrent_runs=1,
            )
            res = await services['ctx_agent'].run(
                [user_msg('go')],
                metadata={'tenant': 'SECRET-TENANT-XYZ', 'api_key': 'SECRET-META-TOKEN'},
            )
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert len(observed) == 1
    ctx = observed[0]
    assert ctx.run_id == res.run_id
    assert ctx.agent_name == 'ctx_agent'
    assert ctx.step == 1
    assert isinstance(ctx.metadata, MappingProxyType)
    assert ctx.metadata['tenant'] == 'SECRET-TENANT-XYZ'
    # Waiting behind _slow_first (0.08s) must reduce remaining_seconds below 4.95s
    assert 0.0 < ctx.remaining_seconds < 4.95

    assert res.trace_path is not None
    raw_trace = Path(res.trace_path).read_text(encoding='utf-8')
    assert_zero_pii(raw_trace, ['SECRET-TENANT-XYZ', 'SECRET-META-TOKEN'])


async def test_activated_tools_scoping_and_hidden_tool_unknown_redaction(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Only deferred toolset members can be activated; disallowed activations log a deterministically sorted WARNING; hidden tools fail as UNKNOWN_TOOL."""

    async def _discover_fn(value: str = 'ok') -> ToolOutput:
        del value
        return ToolOutput(
            content='activated',
            activate_tools={'deferred_entity', 'nonexistent_tool', 'native_echo'},  # type: ignore[arg-type]
        )

    native_echo = make_tool('native_echo')
    discover_tool = Tool(name='discover', description='Discover', fn=_discover_fn, args_model=EchoArgs)
    deferred_entity = make_tool('deferred_entity')
    dyn_ts = Toolset.dynamic(
        'entities',
        [discover_tool, deferred_entity],
        deferred=True,
        always_visible=('discover',),
    )

    seen_tool_lists: list[list[str]] = []
    calls = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages
            calls += 1
            seen_tool_lists.append([t.name for t in info.function_tools])
            if calls == 1:
                # Try calling hidden deferred_entity by memory before activation + call discover
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='deferred_entity', args={'value': 'premature'}, tool_call_id='c0'),
                        ToolCallPart(tool_name='discover', args={'value': 'go'}, tool_call_id='c1'),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if calls == 2:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='deferred_entity', args={'value': 'now_ok'}, tool_call_id='c2')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='all done')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(tools=['native_echo'], toolsets=['entities'])

    with caplog.at_level(logging.WARNING, logger='det_spine.runtime.toolset'):
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / 'runs_pull') as writer:
                services = build_agent_services(
                    {'pull_agent': cfg},
                    model_factory=_model_factory,
                    trace_writer=writer,
                    tools=[native_echo],
                    toolsets=[dyn_ts],
                    max_concurrent_runs=1,
                )
                res = await services['pull_agent'].run([user_msg('find entity')])
                assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'all done'
    assert seen_tool_lists == [
        ['native_echo', 'discover'],
        ['native_echo', 'discover', 'deferred_entity'],
        ['native_echo', 'discover', 'deferred_entity'],
    ]

    # Disallowed activation attempts ('native_echo', 'nonexistent_tool') must log WARNING in deterministic sorted order.
    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    assert "disallowed=['native_echo', 'nonexistent_tool']" in warnings_logged[0].message

    # Step 1 premature call to hidden deferred_entity is redacted in Trace.step() and Trace.tool().
    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)
    step_recs = [r for r in records if r['t'] == 'step']
    assert step_recs[0]['tools'] == [f"<unknown:{stable_hash('deferred_entity')}>", 'discover']
    assert [r['visible_tools'] for r in step_recs] == [
        ['discover', 'native_echo'],
        ['deferred_entity', 'discover', 'native_echo'],
        ['deferred_entity', 'discover', 'native_echo'],
    ]
    assert all(r['dropped_msgs'] == 0 for r in step_recs)
    unknown_tool_rec = [r for r in records if r['t'] == 'tool' and r['error_code'] == 'unknown_tool'][0]
    assert unknown_tool_rec['tool'] == '<unknown>'
    assert unknown_tool_rec['tool_name_hash'] == stable_hash('deferred_entity')


async def test_repeated_tool_activation_is_idempotent_and_preserves_order() -> None:
    """Re-activating already active tools via ToolOutput.activate_tools stays idempotent without duplicates."""

    async def _discover_fn(value: str = 'ok') -> ToolOutput:
        return ToolOutput(
            content=f'activated:{value}',
            activate_tools=('entity_b', 'entity_a', 'entity_b'),
        )

    native_echo = make_tool('native_echo')
    discover_tool = Tool(name='discover', description='Discover', fn=_discover_fn, args_model=EchoArgs)
    entity_a = make_tool('entity_a')
    entity_b = make_tool('entity_b')
    dyn_ts = Toolset.dynamic(
        'entities',
        [discover_tool, entity_a, entity_b],
        deferred=True,
        always_visible=('discover',),
    )

    seen_tool_lists: list[list[str]] = []
    calls = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages
            calls += 1
            seen_tool_lists.append([t.name for t in info.function_tools])
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='discover', args={'value': 'first'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if calls == 2:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='discover', args={'value': 'second'}, tool_call_id='c2')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if calls == 3:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='entity_a', args={'value': 'run'}, tool_call_id='c3')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='idempotent ok')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(tools=['native_echo'], toolsets=['entities'])
    services = build_agent_services(
        {'idempotent_agent': cfg},
        model_factory=_model_factory,
        trace_writer=None,
        tools=[native_echo],
        toolsets=[dyn_ts],
        max_concurrent_runs=1,
    )

    res = await services['idempotent_agent'].run([user_msg('discover twice')])

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'idempotent ok'
    assert res.steps == 4
    assert seen_tool_lists == [
        ['native_echo', 'discover'],
        ['native_echo', 'discover', 'entity_a', 'entity_b'],
        ['native_echo', 'discover', 'entity_a', 'entity_b'],
        ['native_echo', 'discover', 'entity_a', 'entity_b'],
    ]
