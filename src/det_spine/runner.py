from typing import Protocol, runtime_checkable

from .domain import AgentResult, EventSink, Task
from .tracing import Trace


class AgentRunner(Protocol):
    """
    Contract for executing a single agent task and returning a stable AgentResult.

    CONTRACT: caller owns the ``trace`` lifecycle (entering/closing ``with trace:``).
    Implementations record diagnostic events to ``trace`` and must NOT call ``trace.close()``
    so the caller's context manager can record ``unexpected_error`` on unhandled exceptions.
    """

    async def run(self, task: Task, *, trace: Trace) -> AgentResult: ...


@runtime_checkable
class StreamingAgentRunner(AgentRunner, Protocol):
    """
    Optional extension of :class:`AgentRunner` supporting push-based lifecycle event streaming.

    CONTRACT: exposes a dedicated ``run_streaming`` method instead of adding an optional argument to ``run()``
    because Python's ``@runtime_checkable`` ``isinstance()`` checks method presence only, not signatures.
    Implementations push lifecycle :data:`~det_spine.domain.AgentEvent` notifications to ``event_sink`` while
    preserving caller-owned ``trace`` lifecycle semantics from :class:`AgentRunner`.
    """

    async def run_streaming(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink,
    ) -> AgentResult: ...
