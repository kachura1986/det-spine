from typing import Any

from det_spine import (
    AgentEvent,
    AgentResult,
    Finalization,
    Task,
    TerminationReason,
    Trace,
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


class _FakeAPIStatusError(Exception):
    """Stand-in for ``openai.APIStatusError`` subclasses."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f'status_{status_code}')
