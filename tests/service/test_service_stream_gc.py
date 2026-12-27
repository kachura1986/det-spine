"""Tests for AgentEventStream weakref.finalize cleanup on garbage collection and ResourceWarning contracts."""
import asyncio
import gc
import threading
import warnings
from typing import Any, Literal

import pytest
from _testing import (
    FakeRunner,
    FakeStreamingRunner,
    assert_free_slots,
    assert_no_resource_warnings,
    user_msg,
)

from det_spine.domain import RunStartedEvent
from det_spine.service import AgentEventStream, AgentService, _QueueEventSink


@pytest.mark.parametrize("gc_mode", ["on_loop", "off_loop"])
async def test_abandoned_stream_gc_cancels_producer_frees_resources_and_warns(
        service_kwargs,
        trace_writer,
        monkeypatch: pytest.MonkeyPatch,
        gc_mode: Literal["on_loop", "off_loop"],
):
    """GC'ing an abandoned AgentEventStream (on-loop or off-loop) cancels its producer, frees semaphores and Trace, and emits ResourceWarning."""
    producer_cancelled = asyncio.Event()
    producer_done = asyncio.Event()

    runner = FakeStreamingRunner(
        steps=19,
        emit_finished=False,
        on_cancel=producer_cancelled.set,
    )
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        agent_name=f"abandoned_{gc_mode}_agent",
    )

    loop = asyncio.get_running_loop()
    real_call_soon_threadsafe = loop.call_soon_threadsafe
    threadsafe_calls: list[tuple[int, Any]] = []

    def _spy_call_soon_threadsafe(callback: Any, *args: Any, **kwargs: Any) -> Any:
        threadsafe_calls.append((threading.get_ident(), callback))
        return real_call_soon_threadsafe(callback, *args, **kwargs)

    monkeypatch.setattr(loop, "call_soon_threadsafe", _spy_call_soon_threadsafe)

    holder: list[AgentEventStream] = []
    gc_thread: threading.Thread | None = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        async def _abandon_stream() -> None:
            stream = service.stream([user_msg(f"abandoned-{gc_mode}")], max_queue_size=2)
            async for ev in stream:
                assert isinstance(ev, RunStartedEvent)
                assert stream._task is not None
                stream._task.add_done_callback(lambda _t: producer_done.set())
                # Let producer fill max_queue_size=2 and block indefinitely on queue.put()
                await asyncio.sleep(0.02)
                assert agent_sem.locked() is True
                assert global_sem.locked() is True
                assert len(trace_writer._active_runs) == 1
                if gc_mode == "off_loop":
                    holder.append(stream)
                break

        await _abandon_stream()

        if gc_mode == "off_loop":
            def _drop_and_collect_off_loop() -> None:
                holder.clear()
                gc.collect()
                gc.collect()

            gc_thread = threading.Thread(target=_drop_and_collect_off_loop)
            gc_thread.start()
            gc_thread.join(timeout=5.0)
            assert not gc_thread.is_alive()
        else:
            gc.collect()
            gc.collect()

        await asyncio.wait_for(producer_done.wait(), timeout=2.0)
        gc.collect()
        gc.collect()

    assert producer_cancelled.is_set() is True
    if gc_mode == "off_loop":
        assert gc_thread is not None
        assert len(threadsafe_calls) == 1
        assert threadsafe_calls[0][0] == gc_thread.ident
    else:
        assert threadsafe_calls == []

    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert len(resource_warnings) == 1
    assert "AgentEventStream was not closed" in str(resource_warnings[0].message)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert trace_writer.flush()
    assert not trace_writer._active_runs

    # Service remains healthy and can immediately acquire both slots for subsequent runs
    follow_up = await service.run([user_msg("follow-up")])
    assert follow_up.answer == "ok"
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


def test_finalize_unclosed_handles_closed_event_loop() -> None:
    """When the task's event loop is already closed, _finalize_unclosed closes the sink and warns without calling cancel()."""
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    assert closed_loop.is_closed() is True

    sink = _QueueEventSink(asyncio.Queue(maxsize=1))

    class _PendingTaskOnClosedLoop:
        def done(self) -> bool:
            return False

        def get_loop(self) -> asyncio.AbstractEventLoop:
            return closed_loop

        def cancel(self) -> bool:
            raise AssertionError("task.cancel() must not be called when loop.is_closed() is True")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AgentEventStream._finalize_unclosed(sink, _PendingTaskOnClosedLoop())  # type: ignore[arg-type]

    assert sink.closed is True
    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert len(resource_warnings) == 1
    assert "AgentEventStream was not closed" in str(resource_warnings[0].message)


async def test_stream_no_resource_warning_when_uniterated_or_fully_consumed(service_kwargs, trace_writer):
    """Uniterated or naturally exhausted AgentEventStream instances emit no ResourceWarning upon GC."""
    service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="clean_stream_agent",
    )

    with assert_no_resource_warnings():
        def _drop_uniterated() -> None:
            _ = service.stream([user_msg("never-iterated")])

        _drop_uniterated()

        async def _consume_without_context_manager() -> None:
            received = [ev async for ev in service.stream([user_msg("fully-consumed")])]
            assert [ev.kind for ev in received] == ["run_started", "finished"]

        await _consume_without_context_manager()

    assert trace_writer.flush()
    assert not trace_writer._active_runs
