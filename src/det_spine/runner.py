from typing import Protocol

from .domain import AgentResult, Task
from .tracing import Trace


class AgentRunner(Protocol):
    """
    Contract for executing a single agent task and returning a stable AgentResult.

    CONTRACT: caller owns the ``trace`` lifecycle (entering/closing ``with trace:``).
    Implementations record diagnostic events to ``trace`` and must NOT call ``trace.close()``
    so the caller's context manager can record ``unexpected_error`` on unhandled exceptions.
    """

    async def run(self, task: Task, *, trace: Trace) -> AgentResult: ...
