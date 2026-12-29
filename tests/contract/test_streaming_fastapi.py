"""Integration tests for SSE streaming, disconnect cleanup, and error handling in examples/07_fastapi_integration.py."""
import asyncio
import contextlib
import importlib.util
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    FakeStreamingRunner,
    assert_free_slots,
    assert_no_resource_warnings,
    make_agent_config,
    make_budget_limits,
)
from contract._driver import extract_user_prompts, parse_sse_frames
from pydantic import BaseModel, ConfigDict
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    EVENT_SCHEMA_VERSION,
    AgentService,
    ModelSettings,
    TraceWriter,
    build_agent_services,
    get_current_run_id,
)

pytest.importorskip('fastapi')


def _load_fastapi_example_module() -> Any:
    """Import examples/07_fastapi_integration.py dynamically without logging side effects."""
    example_path = Path(__file__).resolve().parents[2] / 'examples' / '07_fastapi_integration.py'
    assert example_path.is_file(), f'Expected example file not found: {example_path}'

    spec = importlib.util.spec_from_file_location('_example_07_fastapi_integration', example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_fastapi_stream_scope(body_bytes: bytes, *, path: str = '/chat/stream') -> dict[str, Any]:
    """Build a minimal ASGI HTTP POST scope for FastAPI integration tests."""
    return {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': 'POST',
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode('ascii'),
        'query_string': b'',
        'root_path': '',
        'headers': [
            (b'host', b'testserver'),
            (b'content-type', b'application/json'),
            (b'content-length', str(len(body_bytes)).encode('ascii')),
            (b'x-tenant-id', b'acme-corp'),
        ],
        'client': ('127.0.0.1', 50000),
        'server': ('testserver', 80),
        'state': {},
    }


async def _run_post(app: Any, body_bytes: bytes, *, path: str = '/chat/stream') -> list[dict[str, Any]]:
    """Send a single ASGI POST request to ``app`` and return all sent ASGI messages."""
    reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await reqs.put({'type': 'http.request', 'body': body_bytes, 'more_body': False})
    sent: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        if not reqs.empty():
            return await reqs.get()
        await asyncio.Event().wait()
        return {'type': 'http.disconnect'}

    async def _send(message: dict[str, Any]) -> None:
        sent.append(message)

    await asyncio.wait_for(
        app(_build_fastapi_stream_scope(body_bytes, path=path), _receive, _send),
        timeout=3.0,
    )
    return sent


async def test_fastapi_example_chat_stream_sse_and_disconnect(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test for examples/07_fastapi_integration.py POST /chat/stream normal SSE flow, client disconnect (mid-model and inside send() between yields), and zero warnings."""
    root_logger = logging.getLogger()
    handlers_before = list(root_logger.handlers)
    level_before = root_logger.level
    mod = _load_fastapi_example_module()
    assert list(root_logger.handlers) == handlers_before
    assert root_logger.level == level_before

    generation_started = asyncio.Event()
    runner_cancelled = asyncio.Event()
    generator_closed = asyncio.Event()

    real_stream_chat_sse = mod.stream_chat_sse

    async def _tracked_stream_chat_sse(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        try:
            async with contextlib.aclosing(real_stream_chat_sse(*args, **kwargs)) as inner:
                async for frame in inner:
                    yield frame
        finally:
            generator_closed.set()

    monkeypatch.setattr(mod, 'stream_chat_sse', _tracked_stream_chat_sse)

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            prompts = extract_user_prompts(messages)
            prompt = prompts[-1] if prompts else ''

            if prompt == 'hang-sse':
                generation_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    runner_cancelled.set()
                    raise

            return ModelResponse(
                parts=[TextPart(content='FastAPI SSE answer')],
                usage=RequestUsage(input_tokens=12, output_tokens=6),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
        postcondition='non_empty',
    )

    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with TraceWriter(tmp_path / 'runs_fastapi_sse') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                postconditions={'non_empty': mod.check_non_empty},
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            mod.app.state.agent_service = services['assistant']

            # (A) Normal POST /chat/stream completion
            ok_body = json.dumps({'messages': [{'role': 'user', 'content': 'hello'}]}).encode('utf-8')
            ok_sent = await _run_post(mod.app, ok_body)
            assert ok_sent[0]['type'] == 'http.response.start'
            assert ok_sent[0]['status'] == 200
            ok_frames = parse_sse_frames([
                m['body'] for m in ok_sent if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert [name for name, _ in ok_frames] == [
                'run_started',
                'step_started',
                'postcondition_checked',
                'finished',
            ]
            assert all(payload['schema_version'] == EVENT_SCHEMA_VERSION for _, payload in ok_frames)
            assert ok_frames[-1][1]['status'] == 'completed'
            assert ok_frames[-1][1]['response']['content'] == 'FastAPI SSE answer'
            assert ok_frames[-1][1]['response']['verified'] is True
            assert ok_frames[-1][1]['response']['data'] is None
            ok_usage = ok_frames[-1][1]['response']['usage']
            assert ok_usage['tokens'] == 18
            assert ok_usage['in_tokens'] == 12
            assert ok_usage['out_tokens'] == 6
            assert ok_usage['cached_tokens'] == 0
            assert ok_usage['cache_write_tokens'] == 0
            assert ok_usage['reasoning_tokens'] == 0

            # (B) Client disconnects mid-generation on POST /chat/stream
            generator_closed.clear()
            hang_body = json.dumps({'messages': [{'role': 'user', 'content': 'hang-sse'}]}).encode('utf-8')
            disc_reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            disc_sent: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            await disc_reqs.put({'type': 'http.request', 'body': hang_body, 'more_body': False})

            app_task = asyncio.create_task(
                mod.app(_build_fastapi_stream_scope(hang_body), disc_reqs.get, disc_sent.put)
            )
            resp_start = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            assert resp_start['status'] == 200

            body_1 = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            body_2 = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            await asyncio.wait_for(generation_started.wait(), timeout=2.0)

            in_flight_frames = parse_sse_frames([body_1['body'], body_2['body']])
            assert [name for name, _ in in_flight_frames] == ['run_started', 'step_started']
            assert all(payload['schema_version'] == EVENT_SCHEMA_VERSION for _, payload in in_flight_frames)
            assert agent_sem.locked() is True
            assert global_sem.locked() is True
            assert len(writer._active_runs) == 1

            # Deliver ASGI client disconnect
            await disc_reqs.put({'type': 'http.disconnect'})
            await asyncio.wait_for(app_task, timeout=2.0)

            assert generator_closed.is_set() is True
            assert runner_cancelled.is_set() is True
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush()
            assert not writer._active_runs

            # (C) Synthetic disconnect strictly inside send() between two yields:
            # stream_response is cancelled while the SSE generator is suspended at its first yield,
            # so BackgroundTasks -> close_sse_iterator() is what closes the generator and cancels the runner.
            generation_started.clear()
            runner_cancelled.clear()
            generator_closed.clear()

            send_disc_reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            send_disc_sent: list[dict[str, Any]] = []
            send_abort_triggered = asyncio.Event()
            send_cancelled = asyncio.Event()
            closed_during_send_cancel: bool | None = None
            await send_disc_reqs.put({'type': 'http.request', 'body': hang_body, 'more_body': False})

            async def _send_abort_between_yields(message: dict[str, Any]) -> None:
                nonlocal closed_during_send_cancel
                send_disc_sent.append(message)
                if message['type'] == 'http.response.body' and not send_abort_triggered.is_set():
                    send_abort_triggered.set()
                    await asyncio.wait_for(generation_started.wait(), timeout=2.0)
                    assert agent_sem.locked() is True
                    assert global_sem.locked() is True
                    assert len(writer._active_runs) == 1
                    assert generator_closed.is_set() is False
                    await send_disc_reqs.put({'type': 'http.disconnect'})
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        send_cancelled.set()
                        closed_during_send_cancel = generator_closed.is_set()
                        raise

            await asyncio.wait_for(
                mod.app(
                    _build_fastapi_stream_scope(hang_body),
                    send_disc_reqs.get,
                    _send_abort_between_yields,
                ),
                timeout=3.0,
            )

            assert send_cancelled.is_set() is True
            assert closed_during_send_cancel is False
            assert generator_closed.is_set() is True
            assert runner_cancelled.is_set() is True
            between_yields_frames = parse_sse_frames([
                m['body'] for m in send_disc_sent if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert [name for name, _ in between_yields_frames] == ['run_started']
            assert all(payload['schema_version'] == EVENT_SCHEMA_VERSION for _, payload in between_yields_frames)
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush()
            assert not writer._active_runs


async def test_fastapi_example_chat_stream_handles_unhandled_exceptions_after_start(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /chat/stream catches unhandled errors after response start without ASGI RuntimeError or duplicate error frames."""
    mod = _load_fastapi_example_module()

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    budget_limits = make_budget_limits(max_steps=2, max_seconds=30.0, max_tokens=10_000, max_cost=0.5)

    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with TraceWriter(tmp_path / 'runs_fastapi_sse_errors') as writer:
            agent_service = AgentService(
                runner=FakeStreamingRunner(fail_with=RuntimeError('SECRET-SSE-CRASH')),
                system_prompt='You are a test agent.',
                trace_writer=writer,
                budget_limits=budget_limits,
                semaphore=global_sem,
                agent_semaphore=agent_sem,
                agent_name='assistant',
            )
            mod.app.state.agent_service = agent_service
            req_body = json.dumps({'messages': [{'role': 'user', 'content': 'trigger-error'}]}).encode('utf-8')

            # (A) Unhandled exception re-raised after FinishedEvent(status='failed') closes cleanly without extra error frame
            sent_after_finished = await _run_post(mod.app, req_body)

            assert sent_after_finished[0]['type'] == 'http.response.start'
            assert sent_after_finished[0]['status'] == 200
            assert sent_after_finished[-1]['type'] == 'http.response.body'
            assert sent_after_finished[-1].get('more_body', False) is False
            frames_after = parse_sse_frames([
                m['body'] for m in sent_after_finished if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert [name for name, _ in frames_after] == ['run_started', 'finished']
            assert all(payload['schema_version'] == EVENT_SCHEMA_VERSION for _, payload in frames_after)
            assert frames_after[-1][1]['status'] == 'failed'
            assert frames_after[-1][1]['error_code'] == 'RuntimeError'
            assert frames_after[-1][1]['response'] is None
            assert 'SECRET-SSE-CRASH' not in repr(frames_after)

            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush()
            assert not writer._active_runs

            # (B) Unhandled exception before FinishedEvent emits a single sanitized internal_error SSE frame
            with monkeypatch.context() as mp:
                mp.setattr(
                    agent_service,
                    'stream',
                    lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError('SECRET-PRE-FINISHED-CRASH')),
                )
                sent_before_finished = await _run_post(mod.app, req_body)

            assert sent_before_finished[0]['type'] == 'http.response.start'
            assert sent_before_finished[0]['status'] == 200
            assert sent_before_finished[-1]['type'] == 'http.response.body'
            assert sent_before_finished[-1].get('more_body', False) is False
            frames_before = parse_sse_frames([
                m['body'] for m in sent_before_finished if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert frames_before == [
                (
                    'error',
                    {
                        'kind': 'error',
                        'error_code': 'internal_error',
                        'detail': 'Internal server error.',
                    },
                ),
            ]
            assert 'SECRET-PRE-FINISHED-CRASH' not in repr(frames_before)


class _SseProbeSchema(BaseModel):
    model_config = ConfigDict(extra='forbid')

    intent: str
    priority: str


async def test_fastapi_example_chat_stream_finished_frame_carries_structured_data(
        tmp_path: Path,
) -> None:
    """POST /chat/stream and POST /chat expose canonical structured data and full token breakdown in ChatUsage."""
    mod = _load_fastapi_example_module()

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            return ModelResponse(
                parts=[TextPart(content='{"priority": "high", "intent": "support"}')],
                usage=RequestUsage(
                    input_tokens=12,
                    output_tokens=6,
                    cache_read_tokens=4,
                    cache_write_tokens=2,
                    details={'reasoning_tokens': 3},
                ),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
        output_schema='classification',
    )
    cfg_plain = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with TraceWriter(tmp_path / 'runs_fastapi_data') as writer:
            services = build_agent_services(
                {'assistant': cfg, 'plain': cfg_plain},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                output_schemas={'classification': _SseProbeSchema},
                max_concurrent_runs=1,
            )
            body = json.dumps({'messages': [{'role': 'user', 'content': 'classify this'}]}).encode('utf-8')

            mod.app.state.agent_service = services['assistant']
            sent = await _run_post(mod.app, body)
            chat_schema_sent = await _run_post(mod.app, body, path='/chat')

            mod.app.state.agent_service = services['plain']
            chat_plain_sent = await _run_post(mod.app, body, path='/chat')

            assert writer.flush()
            assert not writer._active_runs

    assert sent[0]['type'] == 'http.response.start'
    assert sent[0]['status'] == 200
    frames = parse_sse_frames([
        m['body'] for m in sent if m['type'] == 'http.response.body' and m.get('body')
    ])
    assert [name for name, _ in frames] == [
        'run_started',
        'step_started',
        'postcondition_checked',
        'finished',
    ]
    assert all(payload['schema_version'] == EVENT_SCHEMA_VERSION for _, payload in frames)
    pc_frame = frames[2][1]
    assert pc_frame['rule'] == 'output_schema:classification'
    assert pc_frame['status'] == 'passed'

    finished = frames[-1][1]
    assert finished['status'] == 'completed'
    response = finished['response']
    assert response['verified'] is True
    assert response['termination_reason'] == 'done'
    assert response['content'] == '{"intent": "support", "priority": "high"}'
    assert response['data'] == {'intent': 'support', 'priority': 'high'}

    assert chat_schema_sent[0]['type'] == 'http.response.start'
    assert chat_schema_sent[0]['status'] == 200
    chat_schema_payload = json.loads(
        b''.join(m['body'] for m in chat_schema_sent if m['type'] == 'http.response.body' and m.get('body'))
    )
    assert chat_schema_payload['verified'] is True
    assert chat_schema_payload['termination_reason'] == 'done'
    assert chat_schema_payload['content'] == '{"intent": "support", "priority": "high"}'
    assert chat_schema_payload['data'] == {'intent': 'support', 'priority': 'high'}

    assert chat_plain_sent[0]['type'] == 'http.response.start'
    assert chat_plain_sent[0]['status'] == 200
    chat_plain_payload = json.loads(
        b''.join(m['body'] for m in chat_plain_sent if m['type'] == 'http.response.body' and m.get('body'))
    )
    assert chat_plain_payload['verified'] is False
    assert chat_plain_payload['termination_reason'] == 'done_unverified'
    assert chat_plain_payload['data'] is None

    for payload in (response, chat_schema_payload, chat_plain_payload):
        usage = payload['usage']
        assert usage['tokens'] == 18
        assert usage['in_tokens'] == 12
        assert usage['out_tokens'] == 6
        assert usage['cached_tokens'] == 4
        assert usage['cache_write_tokens'] == 2
        assert usage['reasoning_tokens'] == 3
