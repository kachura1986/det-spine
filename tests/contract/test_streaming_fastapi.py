"""Integration tests for SSE streaming, disconnect cleanup, and error handling in examples/07_fastapi_integration.py."""
import asyncio
import contextlib
import gc
import importlib.util
import json
import logging
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _testing import assert_free_slots, make_agent_config
from contract._driver import extract_user_prompts, parse_sse_frames
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    EVENT_SCHEMA_VERSION,
    ModelSettings,
    PydanticAgentRunner,
    TraceWriter,
    build_agent_services,
    get_current_run_id,
)


def _load_fastapi_example_module() -> Any:
    """Import examples/07_fastapi_integration.py dynamically without logging side effects."""
    example_path = Path(__file__).resolve().parents[2] / 'examples' / '07_fastapi_integration.py'
    assert example_path.is_file(), f'Expected example file not found: {example_path}'

    spec = importlib.util.spec_from_file_location('_example_07_fastapi_integration', example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_fastapi_stream_scope(body_bytes: bytes) -> dict[str, Any]:
    """Build a minimal ASGI HTTP POST /chat/stream scope for FastAPI integration tests."""
    return {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': 'POST',
        'scheme': 'http',
        'path': '/chat/stream',
        'raw_path': b'/chat/stream',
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


async def test_fastapi_example_chat_stream_sse_and_disconnect(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test for examples/07_fastapi_integration.py POST /chat/stream normal SSE flow, client disconnect (mid-model and inside send() between yields), and zero warnings."""
    pytest.importorskip('fastapi')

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

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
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
            ok_reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            await ok_reqs.put({'type': 'http.request', 'body': ok_body, 'more_body': False})
            ok_sent: list[dict[str, Any]] = []

            async def _ok_receive() -> dict[str, Any]:
                if not ok_reqs.empty():
                    return await ok_reqs.get()
                await asyncio.Event().wait()
                return {'type': 'http.disconnect'}

            async def _ok_send(message: dict[str, Any]) -> None:
                ok_sent.append(message)

            await asyncio.wait_for(
                mod.app(_build_fastapi_stream_scope(ok_body), _ok_receive, _ok_send),
                timeout=3.0,
            )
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

        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, (ResourceWarning, RuntimeWarning))]
    assert not leaked, f'Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in leaked]}'


async def test_fastapi_example_chat_stream_handles_unhandled_exceptions_after_start(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /chat/stream catches unhandled errors after response start without ASGI RuntimeError or duplicate error frames."""
    pytest.importorskip('fastapi')
    mod = _load_fastapi_example_module()

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        return FunctionModel(
            lambda _msgs, _info: ModelResponse(
                parts=[TextPart(content='unused')],
                usage=RequestUsage(input_tokens=5, output_tokens=2),
            ),
            model_name=settings.model_name,
        )

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    async def _run_post(body_bytes: bytes) -> list[dict[str, Any]]:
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
            mod.app(_build_fastapi_stream_scope(body_bytes), _receive, _send),
            timeout=3.0,
        )
        return sent

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with TraceWriter(tmp_path / 'runs_fastapi_sse_errors') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            agent_service = services['assistant']
            mod.app.state.agent_service = agent_service
            req_body = json.dumps({'messages': [{'role': 'user', 'content': 'trigger-error'}]}).encode('utf-8')

            # (A) Unhandled exception re-raised after FinishedEvent(status='failed') closes cleanly without extra error frame
            with monkeypatch.context() as mp:
                mp.setattr(
                    PydanticAgentRunner,
                    '_resolve_base_model',
                    lambda _self: (_ for _ in ()).throw(RuntimeError('SECRET-SSE-CRASH')),
                )
                sent_after_finished = await _run_post(req_body)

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
                sent_before_finished = await _run_post(req_body)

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

        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, (ResourceWarning, RuntimeWarning))]
    assert not leaked, f'Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in leaked]}'
