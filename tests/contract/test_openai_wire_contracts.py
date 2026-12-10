"""Contract tests for OpenAI Responses and Chat Completions API HTTP wire payloads, token clamping, pairing, and transport errors."""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from _testing import (
    assert_no_resource_warnings,
    echo_tool,
    failing_tool,
    make_agent_config,
    mock_openai_client,
    model_dict,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from contract._driver import _chat_wire_payload, _wire_payload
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
    Budget,
    BudgetLimits,
    Finalization,
    ModelSettings,
    Task,
    TerminationReason,
    Tool,
    Trace,
    TraceWriter,
    build_agent_services,
    build_agent_services_from_yaml,
    create_openai_chat_model,
    create_openai_responses_model,
)
from det_spine.runtime.deps import LLMRunConfig, PydanticRunDeps, ToolRunState
from det_spine.runtime.finalizer import finalize_after_max_steps


@dataclass(frozen=True)
class _WireDialect:
    """Protocol adapter unifying OpenAI Responses API and Chat Completions API wire assertions."""

    name: Literal['responses', 'chat']
    path: str
    max_tokens_key: str
    build_model: Callable[..., Any]

    def text_payload(
            self,
            text: str,
            *,
            in_tokens: int = 20,
            out_tokens: int = 10,
            cached_tokens: int = 0,
            reasoning_tokens: int = 0,
    ) -> dict[str, Any]:
        if self.name == 'responses':
            payload = _wire_payload(
                output=[_text_output(text)],
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                reasoning_tokens=reasoning_tokens,
            )
            payload['usage']['input_tokens_details']['cached_tokens'] = cached_tokens
            return payload

        return _chat_wire_payload(
            content=text,
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def tool_calls_payload(
            self,
            calls: list[tuple[str, str, str]],
            *,
            in_tokens: int = 20,
            out_tokens: int = 10,
            cached_tokens: int = 0,
            reasoning_tokens: int = 0,
            include_reasoning_item: bool = False,
    ) -> dict[str, Any]:
        if self.name == 'responses':
            output: list[dict[str, Any]] = []
            if include_reasoning_item:
                output.append({'type': 'reasoning', 'id': 'rs_1', 'summary': []})
            output.extend(
                _function_call_output(call_id, name, arguments)
                for call_id, name, arguments in calls
            )
            payload = _wire_payload(
                output=output,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                reasoning_tokens=reasoning_tokens,
            )
            payload['usage']['input_tokens_details']['cached_tokens'] = cached_tokens
            return payload

        return _chat_wire_payload(
            content=None,
            tool_calls=[
                _chat_tool_call(call_id, name, arguments)
                for call_id, name, arguments in calls
            ],
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def assert_store_contract(self, body: dict[str, Any]) -> None:
        if self.name == 'responses':
            assert body['store'] is False
        else:
            assert 'store' not in body

    def assert_reasoning_effort(self, body: dict[str, Any], expected: str | None) -> None:
        if self.name == 'responses':
            if expected is None:
                assert 'effort' not in (body.get('reasoning') or {})
            else:
                assert body['reasoning']['effort'] == expected
        else:
            if expected is None:
                assert 'reasoning_effort' not in body
            else:
                assert body['reasoning_effort'] == expected

    def extract_tool_outputs(self, body: dict[str, Any]) -> list[tuple[str, str]]:
        if self.name == 'responses':
            return [
                (item['call_id'], item['output'])
                for item in body['input']
                if item.get('type') == 'function_call_output'
            ]
        return [
            (msg['tool_call_id'], msg['content'])
            for msg in body['messages']
            if msg.get('role') == 'tool'
        ]

    def extract_paired_tool_ids(self, body: dict[str, Any]) -> tuple[list[str], list[str]]:
        if self.name == 'responses':
            items = body['input']
            call_ids = [item['call_id'] for item in items if item.get('type') == 'function_call']
            output_ids = [item['call_id'] for item in items if item.get('type') == 'function_call_output']
            return call_ids, output_ids

        messages = body['messages']
        call_ids = [
            tc['id']
            for msg in messages
            if msg.get('role') == 'assistant'
            for tc in (msg.get('tool_calls') or [])
        ]
        output_ids = [msg['tool_call_id'] for msg in messages if msg.get('role') == 'tool']
        return call_ids, output_ids

    def extract_tool_defs(self, body: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if self.name == 'responses':
            return {t['name']: t for t in body['tools']}
        return {t['function']['name']: t['function'] for t in body['tools']}


_RESPONSES_DIALECT = _WireDialect(
    name='responses',
    path='/v1/responses',
    max_tokens_key='max_output_tokens',
    build_model=create_openai_responses_model,
)
_CHAT_DIALECT = _WireDialect(
    name='chat',
    path='/v1/chat/completions',
    max_tokens_key='max_completion_tokens',
    build_model=create_openai_chat_model,
)
_DIALECTS = (_RESPONSES_DIALECT, _CHAT_DIALECT)


def _text_output(text: str, *, status: str = 'completed') -> dict[str, Any]:
    return {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': status,
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    }


def _refusal_output(refusal: str = 'Content blocked', *, status: str = 'completed') -> dict[str, Any]:
    return {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': status,
        'content': [{'type': 'refusal', 'refusal': refusal}],
    }


def _function_call_output(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': name,
        'arguments': arguments,
    }


def _chat_tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        'id': call_id,
        'type': 'function',
        'function': {
            'name': name,
            'arguments': arguments,
        },
    }


# ---------------------------------------------------------------------------
# 1. Request wire payloads: settings, store policy, and Chat legacy max_tokens profile
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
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
        dialect: _WireDialect,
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


# ---------------------------------------------------------------------------
# 2. Full E2E wire runs: tool roundtrip, token clamping, tool_call pairing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
async def test_wire_e2e_tool_roundtrip_think_stripping_and_tiered_billing(
        tmp_path: Path,
        dialect: _WireDialect,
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
    assert res.cost == expected_cost
    assert res.trace_path is not None

    records = read_jsonl(res.trace_path)
    step_records = [r for r in records if r['t'] == 'step']
    assert [(r['in_tokens'], r['out_tokens'], r['cached_tokens'], r['reasoning_tokens']) for r in step_records] == [
        (120, 40, 20, 15),
        (200, 60, 50, 20),
    ]


@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
async def test_wire_clamps_max_tokens_in_step_and_finalizer(
        tmp_path: Path,
        dialect: _WireDialect,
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


@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
async def test_wire_finalization_preserves_tool_call_pairing_on_mixed_and_interrupted_batches(
        tmp_path: Path,
        dialect: _WireDialect,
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
        limits = BudgetLimits(max_steps=1, max_seconds=30.0, max_tokens=10_000, max_cost=0.5)
        policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
        task = Task(
            system_prompt=cfg.system_prompt,
            initial_messages=[{'role': 'user', 'content': 'run interrupted batch'}],
            budget_limits=limits,
        )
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
        with Trace(None) as trace:
            deps = PydanticRunDeps.create(
                task=task,
                trace=trace,
                budget=Budget(limits=limits, steps=1),
                policy=policy,
                llm=LLMRunConfig(tariff=cfg.model.tariff),
                tools=ToolRunState.from_policy(
                    policy,
                    has_tool_results=True,
                    last_tool_ok='PAYLOAD:done',
                ),
            )
            fin_answer, fin_mode = await finalize_after_max_steps(
                base_model=base_model,
                deps=deps,
                captured=interrupted_captured,
            )

        assert fin_answer == 'Synthesized after interrupted batch'
        assert fin_mode is Finalization.LLM
        assert len(captured_bodies) == 3
        _assert_paired(captured_bodies[2], ['call_done', 'call_orphaned'])


# ---------------------------------------------------------------------------
# 3. Protocol-specific incomplete / finish_reason / refusal guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('incomplete_details', 'expected_reason', 'expected_steps', 'expected_answer'),
    [
        ({'reason': 'max_output_tokens'}, TerminationReason.DONE_UNVERIFIED, 2, 'Recovered after incomplete'),
        ({'reason': 'content_filter'}, TerminationReason.CONTENT_FILTER, 1, None),
        (None, TerminationReason.DONE_UNVERIFIED, 2, 'Recovered after incomplete'),
    ],
    ids=['max_output_tokens', 'content_filter', 'unknown_incomplete'],
)
async def test_responses_wire_incomplete_status_classification(
        tmp_path: Path,
        incomplete_details: dict[str, Any] | None,
        expected_reason: TerminationReason,
        expected_steps: int,
        expected_answer: str | None,
) -> None:
    """OpenAIResponsesModel wire incomplete statuses propagate cleanly through normalize_model_response."""
    wire_responses = [
        _wire_payload(
            output=[_text_output('partial cut off', status='incomplete')],
            status='incomplete',
            incomplete_details=incomplete_details,
        ),
        _wire_payload(output=[_text_output('Recovered after incomplete')]),
    ]
    attempts = 0

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        assert request.method == 'POST'
        assert request.url.path == '/v1/responses'
        attempts += 1
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={'model_name': 'gpt-6-luna', 'temperature': None, 'reasoning_effort': None},
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=(),
    )

    async with mock_openai_client(_handler) as client:
        with TraceWriter(tmp_path / 'wire_incomplete') as writer:
            services = build_agent_services(
                {'wire_agent': cfg},
                model_factory=lambda s: create_openai_responses_model(s, client=client),
                trace_writer=writer,
                tools=[],
                max_concurrent_runs=1,
            )
            res = await services['wire_agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res.reason is expected_reason
    assert res.steps == expected_steps
    assert res.answer == expected_answer
    assert attempts == expected_steps


async def test_responses_wire_refusal_block_fails_fast_with_content_filter(tmp_path: Path) -> None:
    """Responses API refusal block terminates immediately on step 1 with CONTENT_FILTER and answer=None."""
    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': None,
            'max_tokens': 256,
            'tariff': {
                'input_cost_per_million': 1.0,
                'output_cost_per_million': 2.0,
            },
        },
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=(),
    )

    wire_responses = [
        _wire_payload(output=[_refusal_output('Content blocked')]),
        _wire_payload(output=[_text_output('Recovered after refusal')]),
    ]

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == 'POST'
        assert request.url.path == '/v1/responses'
        return httpx2.Response(200, json=wire_responses.pop(0))

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / 'wire_refusal') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: create_openai_responses_model(s, client=client),
                    trace_writer=writer,
                    tools=[],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('ping')])
                assert writer.flush()

    assert res.reason is TerminationReason.CONTENT_FILTER
    assert res.steps == 1
    assert res.answer is None


@pytest.mark.parametrize(
    ('finish_reason', 'expected_reason', 'expected_steps', 'expected_answer'),
    [
        ('length', TerminationReason.DONE_UNVERIFIED, 2, 'Recovered after length'),
        ('content_filter', TerminationReason.CONTENT_FILTER, 1, None),
    ],
    ids=['finish_reason_length', 'finish_reason_content_filter'],
)
async def test_chat_wire_finish_reason_length_and_content_filter(
        tmp_path: Path,
        finish_reason: Any,
        expected_reason: TerminationReason,
        expected_steps: int,
        expected_answer: str | None,
) -> None:
    """OpenAIChatModel wire finish_reason='length' retries once; 'content_filter' fails fast with CONTENT_FILTER."""
    wire_responses = [
        _chat_wire_payload(content='partial cut off', finish_reason=finish_reason),
        _chat_wire_payload(content='Recovered after length', finish_reason='stop'),
    ]
    attempts = 0

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        assert request.method == 'POST'
        assert request.url.path == '/v1/chat/completions'
        attempts += 1
        return httpx2.Response(200, json=wire_responses.pop(0))

    cfg = make_agent_config(
        model={'model_name': 'gpt-6-luna', 'temperature': None, 'reasoning_effort': None},
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 3, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=(),
    )

    async with mock_openai_client(_handler) as client:
        with TraceWriter(tmp_path / f'chat_wire_{finish_reason}') as writer:
            services = build_agent_services(
                {'chat_agent': cfg},
                model_factory=lambda s: create_openai_chat_model(s, client=client),
                trace_writer=writer,
                tools=[],
                max_concurrent_runs=1,
            )
            res = await services['chat_agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res.reason is expected_reason
    assert res.steps == expected_steps
    assert res.answer == expected_answer
    assert attempts == expected_steps


# ---------------------------------------------------------------------------
# 4. Wire transport and HTTP error classification (auto-inferred 'openai' provider)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
@pytest.mark.parametrize(
    ('first_outcome', 'expect_retry', 'expected_reason', 'expected_error_kind'),
    [
        (lambda: (_ for _ in ()).throw(httpx2.ConnectTimeout('connect timed out')), True, None, None),
        (lambda: (_ for _ in ()).throw(httpx2.ConnectError('connect failed')), True, None, None),
        (lambda: httpx2.Response(429, json={'error': {'message': 'rate limited'}}), True, None, None),
        (
                lambda: httpx2.Response(503, json={'error': {'message': 'unavailable'}}),
                False,
                TerminationReason.LLM_ERROR,
                'llm_error',
        ),
        (
                lambda: (_ for _ in ()).throw(httpx2.ReadTimeout('read timed out')),
                False,
                TerminationReason.LLM_TIMEOUT,
                'llm_timeout',
        ),
        (
                lambda: httpx2.Response(400, json={'error': {'message': 'bad request'}}),
                False,
                TerminationReason.LLM_ERROR,
                'llm_error',
        ),
    ],
    ids=[
        'connect_timeout_transient',
        'connect_error_transient',
        'http_429_transient',
        'http_503_permanent',
        'read_timeout_permanent',
        'http_400_permanent',
    ],
)
async def test_wire_transport_and_http_error_classification(
        tmp_path: Path,
        dialect: _WireDialect,
        first_outcome: Callable[[], httpx2.Response],
        expect_retry: bool,
        expected_reason: TerminationReason | None,
        expected_error_kind: str | None,
) -> None:
    """With provider=None, inferred 'openai' retries ConnectTimeout/ConnectError/429 and never retries ReadTimeout/503/400."""
    attempts = 0
    ok_payload = dialect.text_payload('Wire recovered')

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        attempts += 1
        if attempts == 1:
            return first_outcome()
        return httpx2.Response(200, json=ok_payload)

    cfg = make_agent_config(
        model={'model_name': 'gpt-6-luna', 'temperature': None, 'reasoning_effort': None},
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry={'backoff_seconds': 0.01, 'min_timeout_seconds': 0.01},
        tools=(),
    )

    async with mock_openai_client(_handler) as client:
        with TraceWriter(tmp_path / f'{dialect.name}_wire_errors') as writer:
            services = build_agent_services(
                {'wire_agent': cfg},
                model_factory=lambda s: dialect.build_model(s, client=client),
                trace_writer=writer,
                tools=[],
                max_concurrent_runs=1,
            )
            res = await services['wire_agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)

    if expect_retry:
        assert res.reason is TerminationReason.DONE_UNVERIFIED
        assert res.answer == 'Wire recovered'
        assert res.steps == 2
        assert attempts == 2
        assert any(r.get('kind') == 'llm_transient' for r in records)
        assert any(r.get('kind') == 'llm_retry' for r in records)
    else:
        assert res.reason is expected_reason
        assert res.answer is None
        assert res.steps == 1
        assert attempts == 1
        assert any(r.get('kind') == expected_error_kind for r in records)
        assert not any(r.get('kind') == 'llm_retry' for r in records)


# ---------------------------------------------------------------------------
# 5. Wire strict_usage fail-closed behavior on missing / zero usage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
@pytest.mark.parametrize(
    ('usage_mode', 'strict_usage'),
    [
        ('null_usage', True),
        ('zero_usage', False),
    ],
    ids=['null_usage_strict', 'zero_usage_permissive'],
)
async def test_wire_strict_usage_regular_step_fails_closed_on_missing_or_zero_usage(
        tmp_path: Path,
        dialect: _WireDialect,
        usage_mode: str,
        strict_usage: bool,
) -> None:
    """Missing/null usage in wire responses fails closed to LLM_ERROR when strict_usage=True; zero usage passes when False."""
    payload = dialect.text_payload('wire ok', in_tokens=0, out_tokens=0)
    if usage_mode == 'null_usage':
        payload['usage'] = None

    attempts = 0

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        attempts += 1
        return httpx2.Response(200, json=payload)

    cfg = make_agent_config(
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': None,
            'strict_usage': strict_usage,
        },
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=(),
    )

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_strict_{usage_mode}_{strict_usage}') as writer:
                services = build_agent_services(
                    {'wire_agent': cfg},
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[],
                    max_concurrent_runs=1,
                )
                res = await services['wire_agent'].run([user_msg('ping')])
                assert writer.flush()

    assert res.steps == 1
    assert attempts == 1
    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)

    if strict_usage:
        assert res.reason is TerminationReason.LLM_ERROR
        assert res.answer is None
        assert any(r.get('kind') == 'llm_error' and r.get('message') == 'ValueError' for r in records)
        assert not any(r.get('kind') == 'llm_retry' for r in records)
    else:
        assert res.reason is TerminationReason.DONE_UNVERIFIED
        assert res.answer == 'wire ok'
        assert res.tokens == 0


@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
async def test_wire_yaml_strict_usage_finalizer_falls_back_with_accounting_failed(
        tmp_path: Path,
        dialect: _WireDialect,
) -> None:
    """YAML model.strict_usage=true falls back with accounting_failed when finalizer response omits usage."""
    yaml_path = write_agents_yaml(
        tmp_path,
        filename=f'{dialect.name}_strict_usage_finalizer.yaml',
        model={
            'model_name': 'gpt-6-luna',
            'temperature': None,
            'reasoning_effort': 'none',
            'strict_usage': True,
        },
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    finalize_payload = dialect.text_payload('unbilled synthesized answer')
    finalize_payload['usage'] = None

    wire_responses = [
        dialect.tool_calls_payload(
            [('call_strict_1', 'echo', '{"value": "saved"}')],
            in_tokens=40,
            out_tokens=10,
        ),
        finalize_payload,
    ]
    attempts = 0

    async def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        assert request.method == 'POST'
        assert request.url.path == dialect.path
        attempts += 1
        return httpx2.Response(200, json=wire_responses.pop(0))

    async with mock_openai_client(_handler) as client:
        with assert_no_resource_warnings():
            with TraceWriter(tmp_path / f'{dialect.name}_wire_strict_fin') as writer:
                services = build_agent_services_from_yaml(
                    yaml_path,
                    model_factory=lambda s: dialect.build_model(s, client=client),
                    trace_writer=writer,
                    tools=[echo_tool()],
                    max_concurrent_runs=1,
                )
                res = await services['default_agent'].run([user_msg('ping')])
                assert writer.flush()

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.FALLBACK
    assert res.answer is not None and 'PAYLOAD:saved' in res.answer
    assert 'unbilled synthesized answer' not in res.answer
    assert res.steps == 1
    assert attempts == 2
    assert res.trace_path is not None

    records = read_jsonl(res.trace_path)
    fallbacks = [r for r in records if r.get('kind') == 'finalization_fallback']
    assert len(fallbacks) == 1
    assert fallbacks[0]['message'] == 'accounting_failed'
    assert not any(r['t'] == 'finalize' for r in records)


# ---------------------------------------------------------------------------
# 6. Wire Tool.strict forwarding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', _DIALECTS, ids=lambda d: d.name)
async def test_wire_strict_tool_sends_strict_true_and_empty_required(
        tmp_path: Path,
        dialect: _WireDialect,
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
