import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

_CURRENT_RUN_ID: ContextVar[str | None] = ContextVar('det_spine_run_id', default=None)


def get_current_run_id() -> str | None:
    """
    Return the active ``run_id`` bound by ``AgentService.run()`` or the ``AgentService.stream()`` producer task in
    the current async context, or ``None`` outside a run (including in the outer stream consumer context).
    """
    return _CURRENT_RUN_ID.get()


@contextmanager
def bind_run_id(run_id: str) -> Iterator[None]:
    """
    Bind ``run_id`` to the current execution context and restore the prior value on exit.

    CONTRACT: backed by stdlib ``contextvars.ContextVar`` so child ``asyncio`` tasks (including
    parallel tool calls inside a ``TaskGroup``) inherit the bound ``run_id`` without leaking
    across concurrent runs or leaving stale state after exceptions or cancellation.
    """
    token: Token[str | None] = _CURRENT_RUN_ID.set(run_id)
    try:
        yield
    finally:
        _CURRENT_RUN_ID.reset(token)


class RunIdLogFilter(logging.Filter):
    """
    Standard ``logging.Filter`` attaching the active ``det_spine`` ``run_id`` to log records.

    CONTRACT: preserves any explicit non-``None`` ``run_id`` already provided via ``extra`` (for example, records
    emitted from a background worker thread) and otherwise populates ``record.run_id`` from :func:`get_current_run_id`
    (including ``None`` outside a run so formatters referencing ``%(run_id)s`` never fail with ``KeyError``).

    Attach to a :class:`logging.Handler` (not a ``Logger``) so records propagated from child
    loggers (e.g. ``det_spine.runtime.instrumentation``) are also enriched before formatting::

        handler = logging.StreamHandler()
        handler.addFilter(RunIdLogFilter())
        handler.setFormatter(logging.Formatter('%(levelname)s [run_id=%(run_id)s] %(name)s: %(message)s'))
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, 'run_id', None) is None:
            setattr(record, 'run_id', _CURRENT_RUN_ID.get())

        return True
