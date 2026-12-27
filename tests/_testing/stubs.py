import asyncio
from collections.abc import Callable, Container, Sequence
from typing import Any

from det_spine import (
    AgentEvent,
    AgentResult,
    EventSink,
    Finalization,
    FinishedEvent,
    RunStartedEvent,
    StepStartedEvent,
    Task,
    TerminationReason,
    ToolSearchBackend,
    Trace,
    emit_agent_event,
    get_current_run_id,
)


def fake_result() -> AgentResult:
    """Build a real AgentResult so isinstance checks downstream do not break."""
    return AgentResult(
        run_id="test",
        reason=TerminationReason.DONE,
        verified=True,
        answer="ok",
        steps=0,
        tokens=0,
        cost=0.0,
        seconds=0.0,
        history_len=0,
        trace_path="/tmp/test",
        finalization=Finalization.NONE,
    )


class FakeRunner:
    """In-memory AgentRunner stub that records calls and leaves Trace closure to AgentService."""

    def __init__(self, hook=None) -> None:
        self._hook = hook
        self.calls: list[dict[str, Any]] = []

    async def run(self, task: Task, *, trace: Trace) -> AgentResult:
        self.calls.append({"task": task, "trace": trace})
        if self._hook is not None:
            res = await self._hook(task=task, trace=trace)
            if res is not None:
                return res
        return fake_result()


class FakeStreamingRunner:
    """Configurable StreamingAgentRunner stub emitting deterministic lifecycle events."""

    def __init__(
            self,
            *,
            steps: int = 0,
            step_delay: float = 0.0,
            emit_finished: bool = True,
            on_cancel: Callable[[], None] | None = None,
            fail_with: BaseException | None = None,
            fail_after_step: int = 0,
            result: AgentResult | None = None,
    ) -> None:
        self._steps = steps
        self._step_delay = step_delay
        self._emit_finished = emit_finished
        self._on_cancel = on_cancel
        self._fail_with = fail_with
        self._fail_after_step = fail_after_step
        self._result = result
        self.emitted_steps: list[int] = []
        self.observed_run_ids: list[str | None] = []

    async def run(self, task: Task, *, trace: Trace) -> AgentResult:
        del task, trace
        return self._result if self._result is not None else fake_result()

    async def run_streaming(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink,
    ) -> AgentResult:
        del task
        self.observed_run_ids.append(get_current_run_id())
        await emit_agent_event(
            event_sink,
            RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name),
        )
        try:
            if self._fail_with is not None and self._fail_after_step <= 0:
                raise self._fail_with

            for step in range(1, self._steps + 1):
                await emit_agent_event(
                    event_sink,
                    StepStartedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        step=step,
                    ),
                )
                self.emitted_steps.append(step)
                if self._fail_with is not None and step >= self._fail_after_step:
                    raise self._fail_with
                if self._step_delay > 0:
                    await asyncio.sleep(self._step_delay)

            res = self._result if self._result is not None else fake_result()
            if self._emit_finished:
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status='completed',
                        result=res,
                    ),
                )
            return res
        except asyncio.CancelledError:
            if self._on_cancel is not None:
                self._on_cancel()
            raise
        except Exception as exc:
            if self._emit_finished:
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status='failed',
                        result=None,
                        error_code=type(exc).__name__,
                    ),
                )
            raise


class RecordingEventSink:
    """In-memory EventSink collecting emitted AgentEvent instances in order."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    async def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)


class FailingEventSink:
    """EventSink stub that counts calls and raises RuntimeError on every event."""

    def __init__(self, message: str = 'sink exploded') -> None:
        self.calls = 0
        self._message = message

    async def on_event(self, event: AgentEvent) -> None:
        del event
        self.calls += 1
        raise RuntimeError(self._message)


class HangingEventSink:
    """EventSink stub blocking indefinitely on all or selected event kinds."""

    def __init__(
            self,
            entered: asyncio.Event | None = None,
            only_kinds: Container[str] | None = None,
    ) -> None:
        self._entered = entered
        self._only_kinds = only_kinds
        self.calls: int = 0
        self.delivered_kinds: list[str] = []

    async def on_event(self, event: AgentEvent) -> None:
        self.calls += 1
        if self._only_kinds is None or event.kind in self._only_kinds:
            if self._entered is not None:
                self._entered.set()
            await asyncio.Event().wait()
        self.delivered_kinds.append(event.kind)


class SyncEventSink:
    """Invalid synchronous EventSink stub for fail-fast validation tests."""

    def on_event(self, event: AgentEvent) -> None:
        del event


class SyncReturningCoroEventSink:
    """Invalid synchronous EventSink returning a coroutine for fail-fast validation tests."""

    @staticmethod
    async def _noop() -> None:
        return None

    def on_event(self, event: AgentEvent):
        del event
        return self._noop()


class SpySearchBackend:
    """Delegating ToolSearchBackend wrapper recording queries and invocation counts."""

    def __init__(self, inner: ToolSearchBackend) -> None:
        self._inner = inner
        self.queries: list[str] = []
        self.calls: int = 0

    async def search(self, query: str, *, limit: int) -> Sequence[str]:
        self.calls += 1
        self.queries.append(query)
        return await self._inner.search(query, limit=limit)


class _FakeAPIStatusError(Exception):
    """Stand-in for HTTP status exceptions across OpenAI, httpx, requests, and aiohttp shapes."""

    def __init__(
            self,
            status_code: Any = None,
            *,
            status: Any = None,
            response: Any = None,
            headers: Any = None,
    ) -> None:
        if status_code is not None:
            self.status_code = status_code
        if status is not None:
            self.status = status
        if response is not None:
            self.response = response
        if headers is not None:
            self.headers = headers
        super().__init__(f'status_{status_code}' if status_code is not None else 'http error')
