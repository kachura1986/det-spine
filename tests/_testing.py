import asyncio
import gc
import json
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict

from det_spine import (
    AgentConfig,
    AgentEvent,
    AgentPolicy,
    AgentResult,
    Budget,
    BudgetLimits,
    EventSink,
    Finalization,
    PostconditionInput,
    Task,
    TerminationReason,
    Tool,
    ToolSearchEntry,
    ToolSelectContext,
    Trace,
)

if TYPE_CHECKING:
    import httpx2
    import openai
    from pydantic_ai.messages import BinaryContent, ModelRequest, ModelResponse
    from pydantic_ai.models.function import FunctionModel

    from det_spine.runtime.deps import LLMRunConfig, PydanticRunDeps, StepProgressState, ToolRunState

OMIT: Any = object()
_UNSET: Any = object()


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = "ok"


async def echo_fn(value: str = "ok"):
    return value


async def failing_fn(**kwargs):
    raise RuntimeError("internal boom")


async def async_verifier(_answer: str) -> tuple[bool, str]:
    """Async postcondition callable returning ``(True, 'ok')``."""
    return True, "ok"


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


def make_text_model(
        *texts: str,
        model_name: str = 'fake',
        repeat_last: bool = False,
        settings: Any = None,
) -> 'FunctionModel':
    """Build a FunctionModel returning canned text responses in order."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    queue = list(texts)

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        content = queue[0] if (repeat_last and len(queue) == 1) else queue.pop(0)
        return ModelResponse(
            parts=[TextPart(content=content)],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name=model_name, settings=settings)


def user_req(text: str) -> 'ModelRequest':
    """Build a ``ModelRequest`` carrying a single text ``UserPromptPart``."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    return ModelRequest(parts=[UserPromptPart(content=text)])


def assistant_resp(text: str) -> 'ModelResponse':
    """Build a ``ModelResponse`` carrying a single ``TextPart``."""
    from pydantic_ai.messages import ModelResponse, TextPart

    return ModelResponse(parts=[TextPart(content=text)])


def make_mutable_binary_content(
        data: bytearray | memoryview,
        *,
        media_type: str = 'image/png',
        vendor_metadata: dict[str, Any] | None = None,
) -> 'BinaryContent':
    """Build a ``BinaryContent`` holding a live ``bytearray`` or ``memoryview`` buffer post-init."""
    from pydantic_ai.messages import BinaryContent

    item = BinaryContent(data=b'placeholder', media_type=media_type, vendor_metadata=vendor_metadata)
    object.__setattr__(item, 'data', data)
    return item


def make_budget_limits(
        *,
        max_steps: int = 5,
        max_seconds: float = 30.0,
        max_tokens: int = 10_000,
        max_cost: float = 0.5,
) -> BudgetLimits:
    """Build a ``BudgetLimits`` instance with sensible test defaults."""
    return BudgetLimits(
        max_steps=max_steps,
        max_seconds=max_seconds,
        max_tokens=max_tokens,
        max_cost=max_cost,
    )


def make_task(
        *,
        system_prompt: str = 'You are a test agent.',
        initial_messages: list[dict[str, Any]] | None = None,
        postcondition: PostconditionInput | None = None,
        postcondition_name: str | None = None,
        budget_limits: BudgetLimits | None = None,
        metadata: dict[str, Any] | None = None,
) -> Task:
    """Build a ``Task`` with sensible test defaults."""
    return Task(
        system_prompt=system_prompt,
        initial_messages=initial_messages if initial_messages is not None else [{'role': 'user', 'content': 'hi'}],
        postcondition=postcondition,
        postcondition_name=postcondition_name,
        budget_limits=budget_limits if budget_limits is not None else make_budget_limits(),
        metadata=metadata if metadata is not None else {},
    )


def make_run_deps(
        *,
        task: Task | None = None,
        trace: Trace | None = None,
        budget: Budget | None = None,
        policy: AgentPolicy | None = None,
        llm: 'LLMRunConfig | None' = None,
        progress: 'StepProgressState | None' = None,
        tools: 'ToolRunState | None' = None,
        activatable_tools: frozenset[str] = frozenset(),
        event_sink: EventSink | None = None,
        max_steps: int = 5,
        max_seconds: float = 30.0,
        max_tokens: int = 10_000,
        max_cost: float = 0.5,
        steps: int = 0,
        empty_limit: int = 2,
        repeat_limit: int = 3,
        max_concurrent_tools: int = 4,
) -> tuple['PydanticRunDeps', Trace]:
    """Build a ``(PydanticRunDeps, Trace)`` pair for isolated runtime unit tests."""
    from det_spine.runtime.deps import PydanticRunDeps

    limits = (
        task.budget_limits
        if task is not None
        else make_budget_limits(
            max_steps=max_steps,
            max_seconds=max_seconds,
            max_tokens=max_tokens,
            max_cost=max_cost,
        )
    )
    resolved_task = task if task is not None else make_task(budget_limits=limits)
    resolved_trace = trace if trace is not None else Trace(None)
    resolved_budget = budget if budget is not None else Budget(limits=limits, steps=steps)
    resolved_policy = (
        policy
        if policy is not None
        else AgentPolicy(
            empty_limit=empty_limit,
            repeat_limit=repeat_limit,
            max_concurrent_tools=max_concurrent_tools,
        )
    )
    deps = PydanticRunDeps.create(
        task=resolved_task,
        trace=resolved_trace,
        budget=resolved_budget,
        policy=resolved_policy,
        llm=llm,
        progress=progress,
        tools=tools,
        activatable_tools=activatable_tools,
        event_sink=event_sink,
    )
    return deps, resolved_trace


def with_cause(exc: Exception, cause: BaseException) -> Exception:
    """Attach ``cause`` as ``exc.__cause__`` and return ``exc``."""
    exc.__cause__ = cause
    return exc


def with_context(exc: Exception, context: BaseException) -> Exception:
    """Attach ``context`` as ``exc.__context__`` and return ``exc``."""
    exc.__context__ = context
    return exc


def make_select_ctx(
        last_user_message: str,
        *,
        run_id: str = 'run-1',
        agent_name: str | None = 'ag',
        step: int = 1,
        activated_tools: frozenset[str] = frozenset(),
        metadata: Mapping[str, Any] | None = None,
) -> ToolSelectContext:
    """Build a read-only ``ToolSelectContext`` for dynamic toolset and search tests."""
    return ToolSelectContext(
        run_id=run_id,
        agent_name=agent_name,
        step=step,
        last_user_message=last_user_message,
        activated_tools=activated_tools,
        metadata=MappingProxyType(dict(metadata) if metadata is not None else {}),
    )


def make_tool(name: str = 'echo', **kwargs: Any) -> Tool:
    """Build an async test Tool backed by ``echo_fn`` and ``EchoArgs``."""
    defaults: dict[str, Any] = {
        'description': f'Tool {name}',
        'fn': echo_fn,
        'args_model': EchoArgs,
    }
    defaults.update(kwargs)
    return Tool(name=name, **defaults)


def sample_search_entries() -> list[ToolSearchEntry]:
    """Build a 4-tool enterprise catalog for tool-search and dynamic-toolset tests."""
    return [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Fetch customer details.', concurrency_safe=True),
            tags=('crm', 'customer'),
            aliases=('client', 'customer'),
        ),
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='List customer invoices.', concurrency_safe=True),
            tags=('billing', 'invoices'),
            aliases=('bill', 'statement', 'invoice'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'logistics_get_shipment',
                description='Fetch warehouse shipment status.',
                concurrency_safe=True,
            ),
            tags=('logistics', 'shipping'),
            aliases=('consignment', 'delivery', 'shipment'),
        ),
        ToolSearchEntry(
            tool=make_tool('inventory_check_stock', description='Check warehouse stock.', concurrency_safe=True),
            tags=('inventory', 'warehouse'),
            aliases=('warehouse', 'availability', 'stock'),
        ),
    ]


def echo_tool(prefix: str = 'PAYLOAD') -> Tool:
    """Build an async Tool returning ``f'{prefix}:{value}'``."""

    async def _fn(value: str = 'ok') -> str:
        return f'{prefix}:{value}'

    return Tool(name='echo', description='Echo value', fn=_fn, args_model=EchoArgs)


def huge_tool(name: str = 'huge', size: int = 100_000, max_output_chars: int = 500) -> Tool:
    """Build an async Tool returning a large string payload for truncation tests."""

    async def _huge_fn(**kwargs):
        return 'x' * size

    return Tool(
        name=name,
        description='',
        fn=_huge_fn,
        args_model=EchoArgs,
        max_output_chars=max_output_chars,
    )


def failing_tool() -> Tool:
    return Tool(name='failing', description='', fn=failing_fn, args_model=EchoArgs)


def user_msg(content: str = 'hi', *, role: str = 'user') -> SimpleNamespace:
    """Build a Message-shaped object with attribute access (Protocol-compatible)."""
    return SimpleNamespace(role=role, content=content)


def _merge_section(defaults: dict[str, Any], overrides: Any) -> Any:
    """Merge ``overrides`` into ``defaults``, stripping keys set to ``OMIT``."""
    if not isinstance(overrides, Mapping):
        return overrides
    merged = {**defaults, **overrides}
    return {k: v for k, v in merged.items() if v is not OMIT}


def model_dict(**overrides: Any) -> dict[str, Any]:
    """Build a valid ``ModelSettings`` mapping with field overrides or ``OMIT`` removals."""
    default_tariff: dict[str, Any] = {
        'input_cost_per_million': 0.15,
        'output_cost_per_million': 0.60,
    }
    defaults: dict[str, Any] = {
        'model_name': 'gpt-4o-mini',
        'temperature': 0,
        'reasoning_effort': None,
        'max_tokens': 8192,
        'tariff': default_tariff,
    }
    if 'tariff' in overrides and isinstance(overrides['tariff'], Mapping):
        overrides = {**overrides, 'tariff': _merge_section(default_tariff, overrides['tariff'])}
    return _merge_section(defaults, overrides)


def agent_dict(
        *,
        model: Any = _UNSET,
        policy: Any = _UNSET,
        budget: Any = _UNSET,
        retry: Any = OMIT,
        tool_defaults: Any = _UNSET,
        system_prompt: Any = 'You are a test agent.',
        tools: Any = OMIT,
        toolsets: Any = OMIT,
        postcondition: Any = OMIT,
        **extra: Any,
) -> dict[str, Any]:
    """Build a raw agent configuration mapping for Pydantic or YAML serialization.

    Use ``OMIT`` to remove a top-level or nested key, and ``None`` to emit an explicit ``null``.
    When ``tool_defaults`` is not specified and both ``tools`` and ``toolsets`` are empty,
    ``tool_defaults`` is omitted automatically.
    """
    default_policy: dict[str, Any] = {'empty_limit': 2, 'repeat_limit': 3}
    default_budget: dict[str, Any] = {
        'max_steps': 5,
        'max_seconds': 30,
        'max_tokens': 10_000,
        'max_cost': 0.5,
    }
    default_tool_defaults: dict[str, Any] = {
        'timeout_seconds': 10,
        'max_output_chars': 5000,
    }

    tools_empty = isinstance(tools, (list, tuple)) and len(tools) == 0
    toolsets_empty = (
            toolsets is OMIT
            or toolsets is None
            or (isinstance(toolsets, (list, tuple)) and len(toolsets) == 0)
    )
    if tool_defaults is _UNSET:
        resolved_tool_defaults: Any = OMIT if (tools_empty and toolsets_empty) else default_tool_defaults
    else:
        resolved_tool_defaults = _merge_section(default_tool_defaults, tool_defaults)

    raw: dict[str, Any] = {
        'model': (
            model_dict()
            if model is _UNSET
            else (model_dict(**model) if isinstance(model, Mapping) else model)
        ),
        'policy': default_policy if policy is _UNSET else _merge_section(default_policy, policy),
        'budget': default_budget if budget is _UNSET else _merge_section(default_budget, budget),
        'retry': retry,
        'tool_defaults': resolved_tool_defaults,
        'system_prompt': system_prompt,
        'tools': list(tools) if isinstance(tools, tuple) else tools,
        'toolsets': list(toolsets) if isinstance(toolsets, tuple) else toolsets,
        'postcondition': postcondition,
        **extra,
    }
    return {k: v for k, v in raw.items() if v is not OMIT}


def make_agent_config(**overrides: Any) -> AgentConfig:
    """Build a validated ``AgentConfig`` using the same defaults as ``agent_dict()``."""
    return AgentConfig.model_validate(agent_dict(**overrides))


def agents_yaml(
        agents: Mapping[str, Any] | None = None,
        *,
        agent_name: str = 'default_agent',
        **single_agent_overrides: Any,
) -> str:
    """Serialize one or more agent configs to a YAML string."""
    if agents is not None and single_agent_overrides:
        raise ValueError("Pass either 'agents' or single-agent overrides, not both.")
    doc = dict(agents) if agents is not None else {agent_name: agent_dict(**single_agent_overrides)}
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def write_agents_yaml(
        tmp_path: Path,
        agents: Mapping[str, Any] | None = None,
        *,
        filename: str = 'agents.yaml',
        agent_name: str = 'default_agent',
        **single_agent_overrides: Any,
) -> Path:
    """Write an agents YAML config into ``tmp_path`` and return its path."""
    path = tmp_path / filename
    path.write_text(
        agents_yaml(agents, agent_name=agent_name, **single_agent_overrides),
        encoding='utf-8',
    )
    return path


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
