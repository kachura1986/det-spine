import asyncio
import gc
import json
import warnings
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from det_spine import AgentEvent, ToolFinishedEvent, ToolStartedEvent

if TYPE_CHECKING:
    import httpx2
    import openai

EXPECTED_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset({
    'datetime',
    'timezone',
    'utc_offset',
    'date',
    'time',
    'day_of_week',
    'iso_weekday',
    'unix_timestamp',
})


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read non-empty JSONL lines from ``path`` into a list of dicts."""
    raw = Path(path).read_text(encoding='utf-8')
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


@asynccontextmanager
async def mock_openai_client(
        handler: Callable[['httpx2.Request'], Awaitable['httpx2.Response']],
) -> AsyncIterator['openai.AsyncOpenAI']:
    """Yield an ``AsyncOpenAI`` client backed by ``httpx2.MockTransport`` and close it on exit."""
    import httpx2
    import openai

    client = openai.AsyncOpenAI(
        api_key='test-key',
        base_url='https://api.example.test/v1',
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        timeout=httpx2.Timeout(None, connect=5.0),
        max_retries=0,
    )
    try:
        yield client
    finally:
        await client.close()


def with_cause(exc: Exception, cause: BaseException) -> Exception:
    """Attach ``cause`` as ``exc.__cause__`` and return ``exc``."""
    exc.__cause__ = cause
    return exc


def with_context(exc: Exception, context: BaseException) -> Exception:
    """Attach ``context`` as ``exc.__context__`` and return ``exc``."""
    exc.__context__ = context
    return exc


async def assert_free_slots(semaphore: asyncio.Semaphore, expected: int) -> None:
    """Consume ``expected`` slots to prove they are free, then release them."""
    acquired = 0
    try:
        for _ in range(expected):
            await asyncio.wait_for(semaphore.acquire(), timeout=0.05)
            acquired += 1
        assert semaphore.locked() is True, f'Semaphore has more than {expected} free slots'
    finally:
        for _ in range(acquired):
            semaphore.release()


def assert_tool_events_paired(events: Sequence[AgentEvent]) -> None:
    """Assert 1-to-1 causal pairing of ``ToolStartedEvent`` and ``ToolFinishedEvent`` by ``tool_call_id``."""
    started_ids: list[str] = []
    finished_ids: list[str] = []
    open_counts: Counter[str] = Counter()

    for ev in events:
        if isinstance(ev, ToolStartedEvent):
            started_ids.append(ev.tool_call_id)
            open_counts[ev.tool_call_id] += 1
        elif isinstance(ev, ToolFinishedEvent):
            assert open_counts[ev.tool_call_id] > 0, f'Unmatched ToolFinishedEvent: {ev}'
            open_counts[ev.tool_call_id] -= 1
            finished_ids.append(ev.tool_call_id)

    assert Counter(started_ids) == Counter(finished_ids)
    assert all(count == 0 for count in open_counts.values()), f'Unclosed tool events: {open_counts}'


@contextmanager
def assert_no_resource_warnings() -> Iterator[None]:
    """Assert that the wrapped block (and subsequent GC) emits no ``ResourceWarning``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        yield
        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaked, f'Unexpected ResourceWarning: {[str(w.message) for w in leaked]}'
