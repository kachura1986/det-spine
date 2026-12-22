"""Contract tests for OpenAI Responses and Chat Completions incomplete statuses, refusals, transport/HTTP errors, and strict_usage."""
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from _testing import (
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    mock_openai_client,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from contract._wire import (
    DIALECTS,
    WireDialect,
    _chat_wire_payload,
    _refusal_output,
    _text_output,
    _wire_payload,
)

from det_spine import (
    Finalization,
    TerminationReason,
    TraceWriter,
    build_agent_services,
    build_agent_services_from_yaml,
    create_openai_chat_model,
    create_openai_responses_model,
)

# ---------------------------------------------------------------------------
# Protocol-specific incomplete / finish_reason / refusal guards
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
# Wire transport and HTTP error classification (auto-inferred 'openai' provider)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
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
        dialect: WireDialect,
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
# Wire strict_usage fail-closed behavior on missing / zero usage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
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
        dialect: WireDialect,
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


@pytest.mark.parametrize('dialect', DIALECTS, ids=lambda d: d.name)
async def test_wire_yaml_strict_usage_finalizer_falls_back_with_accounting_failed(
        tmp_path: Path,
        dialect: WireDialect,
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
