import asyncio
import gc
import json
import os
import warnings
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from det_spine import AgentEvent, ToolFinishedEvent, ToolStartedEvent

if TYPE_CHECKING:
    import httpx2
    import openai
    from pydantic_ai.messages import ModelMessage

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

SUBPROCESS_ENV_ALLOWLIST: Final[frozenset[str]] = frozenset({
    'PATH',
    'SYSTEMROOT',
    'WINDIR',
    'COMSPEC',
    'TEMP',
    'TMP',
    'TMPDIR',
    'LD_LIBRARY_PATH',
    'DYLD_LIBRARY_PATH',
})

BAD_POSITIVE_FLOATS: Final[tuple[Any, ...]] = (
    0,
    -1.0,
    True,
    False,
    float('nan'),
    float('inf'),
    float('-inf'),
    '1.0',
    10 ** 400,
)

BAD_POSITIVE_INTS: Final[tuple[Any, ...]] = (
    0,
    -1,
    True,
    False,
    1.5,
    float('nan'),
    float('inf'),
    float('-inf'),
    '1',
)

BAD_NON_NEGATIVE_FLOATS: Final[tuple[Any, ...]] = (
    -1,
    -0.01,
    True,
    False,
    float('nan'),
    float('inf'),
    float('-inf'),
    '0',
    10 ** 400,
)

BAD_NON_NEGATIVE_INTS: Final[tuple[Any, ...]] = (
    -1,
    -0.01,
    True,
    False,
    1.5,
    float('nan'),
    float('inf'),
    float('-inf'),
    '0',
)

BAD_BLANK_STRS: Final[tuple[str, ...]] = ('', '   ', '\n\t ')

BAD_TEMP_LOG_LEVELS: Final[tuple[Any, ...]] = ('error', 'WARNING', '', None, 10)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read non-empty JSONL lines from ``path`` into a list of dicts."""
    raw = Path(path).read_text(encoding='utf-8')
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute a deterministic nearest-rank percentile from a non-empty sorted sequence."""
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


def build_clean_subprocess_env(source_root: Path) -> dict[str, str]:
    """Build a minimal cross-platform subprocess environment with ``source_root`` prepended to ``PYTHONPATH``."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in SUBPROCESS_ENV_ALLOWLIST
    }
    clean_env['PYTHONIOENCODING'] = 'utf-8'
    existing_pythonpath = os.environ.get('PYTHONPATH')
    clean_env['PYTHONPATH'] = (
        f'{source_root}{os.pathsep}{existing_pythonpath}'
        if existing_pythonpath
        else str(source_root)
    )
    return clean_env


def collect_tool_ids(messages: Sequence['ModelMessage']) -> tuple[set[str], set[str]]:
    """Return ``(call_ids, response_ids)`` for non-empty ``tool_call_id`` entries across ``messages``."""
    from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

    call_ids: set[str] = set()
    response_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    call_ids.add(part.tool_call_id)
        elif isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart) and part.tool_call_id:
                    response_ids.add(part.tool_call_id)
    return call_ids, response_ids


@dataclass(slots=True)
class ToThreadSpy:
    """Call counter returned by :func:`spy_to_thread`."""

    calls: int = 0


def spy_to_thread(
        monkeypatch: Any,
        target_module: Any,
        *,
        on_call: Callable[[], None] | None = None,
) -> ToThreadSpy:
    """Patch ``asyncio.to_thread`` on ``target_module`` and return a :class:`ToThreadSpy` counter."""
    target_asyncio = getattr(target_module, 'asyncio', target_module)
    real_to_thread = target_asyncio.to_thread
    spy = ToThreadSpy()

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        spy.calls += 1
        if on_call is not None:
            on_call()
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(target_asyncio, 'to_thread', _spy_to_thread)
    return spy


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
def assert_no_resource_warnings(
        categories: tuple[type[Warning], ...] = (ResourceWarning,),
) -> Iterator[None]:
    """Assert that the wrapped block (and subsequent GC) emits no warnings matching ``categories``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        yield
        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, categories)]
    assert not leaked, (
        f'Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in leaked]}'
    )
