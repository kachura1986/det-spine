"""Contract tests for OpenAI Responses and Chat Completions HTTP request payloads, token clamping, tool pairing, and Tool.strict."""
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from _testing import (
    assert_no_resource_warnings,
    echo_tool,
    failing_tool,
    make_agent_config,
    make_budget_limits,
    make_run_deps,
    make_task,
    mock_openai_client,
    model_dict,
    read_jsonl,
    user_msg,
)
from contract._wire import DIALECTS, WireDialect, _chat_tool_call, _chat_wire_payload
from pydantic import BaseModel, ConfigDict
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.profiles.openai import OpenAIModelProfile

from det_spine import (
    AgentPolicy,
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
)
from det_spine.runtime.deps import LLMRunConfig, ToolRunState
from det_spine.runtime.finalizer import finalize_after_max_steps

# ---------------------------------------------------------------------------
# Request wire payloads: settings, store policy, and Chat legacy max_tokens profile
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
@pytest.mark.parametrize(
    ('temperature', 'reasoning_effort'),
    [
        (0.0, 'none'),
        (None, 'medium'),
        (None, None),
    ],
    ids=['temp_0_effort_none', 'reasoning_only', 'both_none'],
)
async def test_wire_payload_settings_and_store_contract(
        dialect: WireDialect,
        temperature: float | None,
        reasoning_effort: Any,
) -> None:
    """Wire test via httpx2.MockTransport verifies endpoint, store policy, temperature, reasoning_effort, and max tokens."""
    captured_bodies: list[dict[str, Any]] = []
    wire_payload = dialect.text_payload('wire ok')

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_payload)

    settings = ModelSettings.model_validate(
        model_dict(
            model_name='gpt-6-luna',
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_tokens=256,
        )
    )

    async with mock_openai_client(_handler) as client:
        model = dialect.build_model(settings, client=client)
        response = await model.request(
            [ModelRequest(parts=[UserPromptPart(content='ping')], instructions='Be brief.')],
            model.settings,
            ModelRequestParameters(function_tools=[], allow_text_output=True),
        )

    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert body['model'] == 'gpt-6-luna'
    dialect.assert_store_contract(body)
    assert body[dialect.max_tokens_key] == 256
    if dialect.name == 'chat':
        assert 'max_tokens' not in body
    if temperature is None:
        assert 'temperature' not in body
    else:
        assert body['temperature'] == temperature
    dialect.assert_reasoning_effort(body, reasoning_effort)

    text_parts = [p.content for p in response.parts if isinstance(p, TextPart)]
    assert ''.join(text_parts) == 'wire ok'


async def test_chat_wire_legacy_max_tokens_profile() -> None:
    """OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False) emits legacy max_tokens in /v1/chat/completions."""
    captured_bodies: list[dict[str, Any]] = []
    wire_payload = _chat_wire_payload(content='chat legacy ok')

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == '/v1/chat/completions'
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_payload)

    settings = ModelSettings.model_validate(
        model_dict(
            model_name='gpt-6-luna',
            temperature=None,
            reasoning_effort=None,
            max_tokens=256,
        )
    )
    profile = OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False)

    async with mock_openai_client(_handler) as client:
        model = create_openai_chat_model(settings, client=client, profile=profile)
        response = await model.request(
            [ModelRequest(parts=[UserPromptPart(content='ping')], instructions='Be brief.')],
            model.settings,
            ModelRequestParameters(function_tools=[], allow_text_output=True),
        )

    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert body['model'] == 'gpt-6-luna'
    assert 'store' not in body
    assert body['max_tokens'] == 256
    assert 'max_completion_tokens' not in body
    assert 'temperature' not in body
    assert 'reasoning_effort' not in body
    assert ''.join(p.content for p in response.parts if isinstance(p, TextPart)) == 'chat legacy ok'


@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
@pytest.mark.parametrize('parallel_tool_calls', [False, True, None], ids=['ptc_false', 'ptc_true', 'ptc_none'])
async def test_wire_gateway_parallel_tool_calls_and_extra_body_for_both_dialects(
        tmp_path: Path,
        dialect: WireDialect,
        parallel_tool_calls: bool | None,
) -> None:
    """parallel_tool_calls and merged extra_body reach outgoing HTTP JSON bodies on both /v1/responses and /v1/chat/completions."""
    captured_bodies: list[dict[str, Any]] = []
    wire_payload = dialect.text_payload('gateway wire ok')

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_payload)

    extra_body = (
        {'provider': {'order': ['primary', 'fallback']}, 'top_k': 40}
        if parallel_tool_calls is not None
        else None
    )
    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': 'none',
            'max_tokens': 256,
            'parallel_tool_calls': parallel_tool_calls,
            'extra_body': extra_body,
        },
        tools=['echo'],
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_gw_{parallel_tool_calls}') as writer:
                services = build_agent_services(
                    {'gw_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['gw_agent'].run([user_msg('ping')])
                assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'gateway wire ok'
    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    dialect.assert_store_contract(body)
    assert 'seed' not in body

    if parallel_tool_calls is None:
        assert 'parallel_tool_calls' not in body
        assert 'provider' not in body
        assert 'top_k' not in body
    else:
        assert body['parallel_tool_calls'] is parallel_tool_calls
        assert body['provider'] == {'order': ['primary', 'fallback']}
        assert body['top_k'] == 40


@pytest.mark.parametrize('seed', [0, 12345], ids=['seed_zero', 'seed_positive'])
async def test_wire_chat_seed_and_extra_body_preserved_across_step_and_finalizer(
        tmp_path: Path,
        seed: int,
) -> None:
    """Chat Completions wire requests preserve seed (including 0) and extra_body across regular steps and finalize_after_max_steps."""
    captured_bodies: list[dict[str, Any]] = []
    wire_responses = [
        _chat_wire_payload(
            content=None,
            tool_calls=[_chat_tool_call('call_gw_1', 'echo', '{"value": "saved"}')],
            in_tokens=40,
            out_tokens=15,
        ),
        _chat_wire_payload(
            content='Finalized with seed',
            in_tokens=60,
            out_tokens=20,
        ),
    ]

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == '/v1/chat/completions'
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': 0.0,
            'reasoning_effort': 'none',
            'max_tokens': 256,
            'parallel_tool_calls': False,
            'seed': seed,
            'extra_body': {'provider': {'allow_fallbacks': False}, 'top_k': 20},
        },
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'chat_seed_{seed}') as writer:
                services = build_agent_services(
                    {'chat_agent': cfg},
                    model_factory=lambda s: create_openai_chat_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['chat_agent'].run([user_msg('run tool then finalize')])
                assert writer.flush()

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Finalized with seed'
    assert len(captured_bodies) == 2

    step_body, fin_body = captured_bodies
    assert step_body['parallel_tool_calls'] is False
    assert not fin_body.get('tools')
    for body in (step_body, fin_body):
        assert 'store' not in body
        assert body['seed'] == seed
        assert body['provider'] == {'allow_fallbacks': False}
        assert body['top_k'] == 20


# ---------------------------------------------------------------------------
# E2E wire runs: tool roundtrip, token clamping, tool_call pairing & Tool.strict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
async def test_wire_e2e_tool_roundtrip_think_stripping_and_tiered_billing(
        tmp_path: Path,
        dialect: WireDialect,
) -> None:
    """E2E wire run handles tool roundtrip, strips <think>, enforces store policy, and bills tiered tariffs."""
    captured_bodies: list[dict[str, Any]] = []
    wire_responses = [
        dialect.tool_calls_payload(
            [('call_wire_1', 'echo', '{"value": "wire-data"}')],
            in_tokens=120,
            out_tokens=40,
            cached_tokens=20,
            reasoning_tokens=15,
            include_reasoning_item=(dialect.name == 'responses'),
        ),
        dialect.text_payload(
            '<think>internal draft</think>Final wire answer',
            in_tokens=200,
            out_tokens=60,
            cached_tokens=50,
            reasoning_tokens=20,
        ),
    ]

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': 'none',
            'max_tokens': 256,
            'tariff': {
                'input_cost_per_million': 1.0,
                'output_cost_per_million': 2.0,
                'cached_input_cost_per_million': 0.25,
                'reasoning_output_cost_per_million': 4.0,
            },
        },
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_runs') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('run wire tool')])
                assert writer.flush()

    assert len(captured_bodies) == 2
    for body in captured_bodies:
        dialect.assert_store_contract(body)

    tool_outputs = dialect.extract_tool_outputs(captured_bodies[1])
    assert len(tool_outputs) == 1
    assert tool_outputs[0][0] == 'call_wire_1'
    assert 'PAYLOAD:wire-data' in tool_outputs[0][1]

    # Step 1: billable_in=100 (@1.0) + cached=20 (@0.25) + billable_out=25 (@2.0) + reasoning=15 (@4.0)
    # Step 2: billable_in=150 (@1.0) + cached=50 (@0.25) + billable_out=40 (@2.0) + reasoning=20 (@4.0)
    expected_cost = round(
        (250 * 1.0 + 70 * 0.25 + 65 * 2.0 + 35 * 4.0) / 1_000_000.0,
        6,
    )
    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Final wire answer'
    assert res.steps == 2
    assert res.tokens == 420
    assert res.in_tokens == 320
    assert res.out_tokens == 100
    assert res.cached_tokens == 70
    assert res.cache_write_tokens == 0
    assert res.reasoning_tokens == 35
    assert res.cost == expected_cost
    assert res.trace_path is not None

    records = read_jsonl(res.trace_path)
    step_records = [r for r in records if r['t'] == 'step']
    assert [(r['in_tokens'], r['out_tokens'], r['cached_tokens'], r['reasoning_tokens']) for r in step_records] == [
        (120, 40, 20, 15),
        (200, 60, 50, 20),
    ]
    finish_rec = [r for r in records if r['t'] == 'finish'][0]
    assert finish_rec['tokens'] == 420
    assert finish_rec['in_tokens'] == 320
    assert finish_rec['out_tokens'] == 100
    assert finish_rec['cached_tokens'] == 70
    assert finish_rec['cache_write_tokens'] == 0
    assert finish_rec['reasoning_tokens'] == 35


@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
async def test_wire_clamps_max_tokens_in_step_and_finalizer(
        tmp_path: Path,
        dialect: WireDialect,
) -> None:
    """Wire requests clamp max_output_tokens/max_completion_tokens on steps and finalizer while preserving base settings."""
    captured_bodies: list[dict[str, Any]] = []
    # Budget max_tokens = 1200, model.max_tokens = 1000:
    # Step 1: remaining = 1200 -> 1000; consumes 500
    # Step 2: remaining = 700  -> 700;  consumes 150
    # Finalizer: remaining = 550 -> 550; tools disabled, base settings preserved
    wire_responses = [
        dialect.tool_calls_payload(
            [('call_1', 'echo', '{"value": "one"}')],
            in_tokens=400,
            out_tokens=100,
        ),
        dialect.tool_calls_payload(
            [('call_2', 'echo', '{"value": "two"}')],
            in_tokens=100,
            out_tokens=50,
        ),
        dialect.text_payload(
            'Clamped finalized answer',
            in_tokens=80,
            out_tokens=20,
        ),
    ]

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': 0.2,
            'reasoning_effort': 'none',
            'max_tokens': 1000,
            'tariff': {
                'input_cost_per_million': 1.0,
                'output_cost_per_million': 2.0,
            },
        },
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 1200, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_clamp') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('clamp tokens')])
                assert writer.flush()

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Clamped finalized answer'
    assert res.steps == 2
    assert res.tokens == 750

    assert [body[dialect.max_tokens_key] for body in captured_bodies] == [1000, 700, 550]
    assert not captured_bodies[2].get('tools')
    for body in captured_bodies:
        dialect.assert_store_contract(body)
        assert body['temperature'] == 0.2
        dialect.assert_reasoning_effort(body, 'none')


@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
async def test_wire_finalization_preserves_tool_call_pairing_on_mixed_and_interrupted_batches(
        tmp_path: Path,
        dialect: WireDialect,
) -> None:
    """Wire finalization sends paired tool calls and outputs for mixed and interrupted batches."""
    captured_bodies: list[dict[str, Any]] = []
    wire_responses = [
        dialect.tool_calls_payload(
            [
                ('call_ok', 'echo', '{"value": "good"}'),
                ('call_fail', 'failing', '{}'),
                ('call_bad_args', 'echo', '{"value": 123}'),
            ],
            in_tokens=100,
            out_tokens=40,
        ),
        dialect.text_payload('Synthesized after mixed batch', in_tokens=120, out_tokens=30),
        dialect.text_payload('Synthesized after interrupted batch', in_tokens=90, out_tokens=25),
    ]

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': 'none',
            'max_tokens': 256,
            'tariff': {
                'input_cost_per_million': 1.0,
                'output_cost_per_million': 2.0,
            },
        },
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo', 'failing'],
    )

    def _assert_paired(body: dict[str, Any], expected_call_ids: list[str]) -> None:
        call_ids, output_ids = dialect.extract_paired_tool_ids(body)
        assert call_ids == expected_call_ids
        assert len(output_ids) == len(expected_call_ids)
        assert set(output_ids) == set(expected_call_ids)

    async with mock_openai_client(_handler) as client:
        # (A) E2E mixed tool batch (ok + ToolFailed + validation retry) finalizing at max_steps=1
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_mixed_batch') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool(), failing_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('run mixed batch')])
                assert writer.flush()

        assert res.reason is TerminationReason.BUDGET_STEPS
        assert res.finalization is Finalization.LLM
        assert res.answer == 'Synthesized after mixed batch'
        assert len(captured_bodies) == 2
        _assert_paired(captured_bodies[1], ['call_ok', 'call_fail', 'call_bad_args'])

        # (B) Interrupted batch with an orphaned ToolCallPart closed synthetically before wire serialization
        base_model = dialect.build_model(cfg.model, client=client)
        policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
        interrupted_captured: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='run interrupted batch')]),
            ModelResponse(parts=[
                ToolCallPart(tool_name='echo', args={'value': 'done'}, tool_call_id='call_done'),
                ToolCallPart(tool_name='echo', args={'value': 'aborted'}, tool_call_id='call_orphaned'),
            ]),
            ModelRequest(parts=[
                ToolReturnPart(tool_name='echo', content='PAYLOAD:done', tool_call_id='call_done'),
            ]),
        ]
        deps, trace = make_run_deps(
            task=make_task(
                system_prompt=cfg.system_prompt,
                initial_messages=[{'role': 'user', 'content': 'run interrupted batch'}],
                budget_limits=make_budget_limits(max_steps=1, max_seconds=30.0, max_tokens=10_000, max_cost=0.5),
            ),
            policy=policy,
            llm=LLMRunConfig(tariff=cfg.model.tariff),
            tools=ToolRunState.from_policy(
                policy,
                has_tool_results=True,
                last_tool_ok='PAYLOAD:done',
            ),
            steps=1,
        )
        with trace:
            fin_answer, fin_mode = await finalize_after_max_steps(
                base_model=base_model,
                deps=deps,
                captured=interrupted_captured,
            )

        assert fin_answer == 'Synthesized after interrupted batch'
        assert fin_mode is Finalization.LLM
        assert len(captured_bodies) == 3
        _assert_paired(captured_bodies[2], ['call_done', 'call_orphaned'])


@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
async def test_wire_strict_tool_sends_strict_true_and_empty_required(
        tmp_path: Path,
        dialect: WireDialect,
) -> None:
    """Tool(strict=True) emits strict=true (and required: [] on empty args) in wire tool definitions."""

    class _StrictQueryArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

        query: str
        limit: int | None

    class _EmptyStrictArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

    async def _query_fn(query: str, limit: int | None) -> str:
        return f'{query}:{limit}'

    async def _empty_fn() -> str:
        return 'ok'

    strict_query = Tool(
        name='strict_query',
        description='Strict query tool',
        fn=_query_fn,
        args_model=_StrictQueryArgs,
        strict=True,
    )
    strict_empty = Tool(
        name='strict_empty',
        description='Strict empty tool',
        fn=_empty_fn,
        args_model=_EmptyStrictArgs,
        strict=True,
    )
    plain_echo = echo_tool()

    captured_bodies: list[dict[str, Any]] = []
    wire_payload = dialect.text_payload('strict wire ok')

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        captured_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=wire_payload)

    cfg = make_agent_config(
        model={'model_name': 'gpt-6-luna', 'temperature': None, 'reasoning_effort': 'none'},
        tools=['strict_query', 'strict_empty', 'echo'],
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_strict_tools') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[strict_query, strict_empty, plain_echo],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('ping')])
                assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert len(captured_bodies) == 1
    tools_by_name = dialect.extract_tool_defs(captured_bodies[0])

    assert tools_by_name['strict_query']['strict'] is True
    assert tools_by_name['strict_empty']['strict'] is True
    assert tools_by_name['strict_empty']['parameters']['required'] == []
    assert tools_by_name['strict_empty']['parameters']['additionalProperties'] is False
    assert tools_by_name['echo'].get('strict') is not True
