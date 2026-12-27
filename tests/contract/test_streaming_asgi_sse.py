"""Contract tests for pure ASGI SSE client-disconnect cancellation and resource cleanup."""
import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from _testing import (
    assert_free_slots,
    assert_no_resource_warnings,
    make_agent_config,
    read_jsonl,
    user_msg,
)
from contract._driver import extract_user_prompts, parse_sse_frames
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    ModelSettings,
    TerminationReason,
    TraceWriter,
    build_agent_services,
    get_current_run_id,
)


async def test_sse_stream_client_disconnect_cancels_runner_and_releases_semaphores_and_trace(
        tmp_path: Path,
) -> None:
    """Aborting an SSE stream mid-generation closes the SSE generator, cancels the runner, and frees both semaphores and Trace."""
    generation_started = asyncio.Event()
    runner_cancelled = asyncio.Event()
    generator_closed = asyncio.Event()
    active_run_ids: list[str | None] = []

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            prompts = extract_user_prompts(messages)
            prompt = prompts[-1] if prompts else ''

            if prompt == 'hang':
                active_run_ids.append(get_current_run_id())
                generation_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    runner_cancelled.set()
                    raise

            return ModelResponse(
                parts=[TextPart(content='healthy-after-disconnect')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_sse_disconnect') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            agent_service = services['assistant']

            async def _sse_generator(prompt: str) -> AsyncIterator[str]:
                try:
                    async with agent_service.stream([user_msg(prompt)]) as events:
                        async for event in events:
                            payload = {'kind': event.kind, 'run_id': event.run_id}
                            yield f'event: {event.kind}\ndata: {json.dumps(payload)}\n\n'
                finally:
                    generator_closed.set()

            receive_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            send_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            async def _asgi_sse_endpoint() -> None:
                await send_q.put({'type': 'http.response.start', 'status': 200})

                async def _stream_body() -> None:
                    async with contextlib.aclosing(_sse_generator('hang')) as body_iter:
                        async for chunk in body_iter:
                            await send_q.put({
                                'type': 'http.response.body',
                                'body': chunk.encode('utf-8'),
                                'more_body': True,
                            })

                async def _watch_disconnect() -> None:
                    while True:
                        msg = await receive_q.get()
                        if msg['type'] == 'http.disconnect':
                            return

                stream_task = asyncio.create_task(_stream_body())
                disconnect_task = asyncio.create_task(_watch_disconnect())
                done, pending = await asyncio.wait(
                    {stream_task, disconnect_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise exc

            endpoint_task = asyncio.create_task(_asgi_sse_endpoint())
            start_msg = await asyncio.wait_for(send_q.get(), timeout=2.0)
            assert start_msg['status'] == 200

            first_chunk = await asyncio.wait_for(send_q.get(), timeout=2.0)
            second_chunk = await asyncio.wait_for(send_q.get(), timeout=2.0)
            await asyncio.wait_for(generation_started.wait(), timeout=2.0)

            frames = parse_sse_frames([first_chunk['body'], second_chunk['body']])
            assert [name for name, _ in frames] == ['run_started', 'step_started']
            assert agent_sem.locked() is True
            assert global_sem.locked() is True
            assert len(writer._active_runs) == 1

            # Client aborts the SSE connection mid-generation
            await receive_q.put({'type': 'http.disconnect'})
            await asyncio.wait_for(endpoint_task, timeout=2.0)

            assert generator_closed.is_set() is True
            assert runner_cancelled.is_set() is True
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)

            assert writer.flush()
            assert not writer._active_runs
            assert len(active_run_ids) == 1 and active_run_ids[0] is not None
            aborted_trace_path = writer.runs_dir / f'{active_run_ids[0]}.jsonl'
            aborted_records = read_jsonl(aborted_trace_path)
            assert any(
                r.get('t') == 'unexpected_error' and r.get('kind') == 'CancelledError'
                for r in aborted_records
            )

            # Service remains healthy for subsequent runs after disconnect
            follow_up = await agent_service.run([user_msg('follow-up')])
            assert follow_up.reason is TerminationReason.DONE_UNVERIFIED
            assert follow_up.answer == 'healthy-after-disconnect'
            assert writer.flush()
