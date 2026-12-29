"""Reader/writer concurrency gating primitive for ``det_spine.runtime``.

Public symbols in this module are limited to the explicitly documented :class:`ToolConcurrencyGate`
primitive. All other runtime internals outside ``det_spine.runtime.__all__`` are excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .._utils import validate_positive_int


class ToolConcurrencyGate:
    """
    Writer-preference reader/writer gate bounding concurrent tool execution within a batch.

    CONTRACT: tools marked ``concurrency_safe=True`` run concurrently up to ``max_concurrent`` while no
    exclusive tool is active or waiting (preventing writer starvation). Tools marked ``concurrency_safe=False``
    run exclusively with ``_active_safe == 0``. Cancelling a waiting exclusive caller decrements
    ``_exclusive_waiters`` and wakes blocked callers via ``notify_all()`` so no deadlock can occur.
    """

    def __init__(self, max_concurrent: int) -> None:
        validate_positive_int(max_concurrent, label='max_concurrent')
        self._max_concurrent = max_concurrent
        self._cond = asyncio.Condition()
        self._active_safe = 0
        self._exclusive_active = False
        self._exclusive_waiters = 0

    @asynccontextmanager
    async def slot(self, *, concurrency_safe: bool) -> AsyncIterator[None]:
        """Acquire a shared (``concurrency_safe=True``) or exclusive execution slot."""
        if concurrency_safe:
            async with self._cond:
                await self._cond.wait_for(
                    lambda: (
                            not self._exclusive_active
                            and self._exclusive_waiters == 0
                            and self._active_safe < self._max_concurrent
                    )
                )
                self._active_safe += 1

            try:
                yield
            finally:
                async with self._cond:
                    self._active_safe -= 1
                    self._cond.notify_all()
            return

        async with self._cond:
            self._exclusive_waiters += 1
            acquired = False
            try:
                await self._cond.wait_for(lambda: not self._exclusive_active and self._active_safe == 0)
                self._exclusive_active = True
                acquired = True
            finally:
                self._exclusive_waiters -= 1
                if not acquired:
                    self._cond.notify_all()

        try:
            yield
        finally:
            async with self._cond:
                self._exclusive_active = False
                self._cond.notify_all()
