from collections.abc import Mapping
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from det_spine import (
    AgentPolicy,
    Budget,
    BudgetLimits,
    EventSink,
    PostconditionInput,
    Task,
    Tool,
    ToolRegistry,
    ToolSearchEntry,
    ToolSelectContext,
    Trace,
)

if TYPE_CHECKING:
    from pydantic_ai.messages import BinaryContent, ModelRequest, ModelResponse
    from pydantic_ai.models import Model
    from pydantic_ai.models.function import FunctionModel

    from det_spine.runtime import PydanticAgentRunner
    from det_spine.runtime.deps import LLMRunConfig, PydanticRunDeps, StepProgressState, ToolRunState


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
        output_schema: type[BaseModel] | None = None,
        output_schema_name: str | None = None,
        budget_limits: BudgetLimits | None = None,
        metadata: dict[str, Any] | None = None,
) -> Task:
    """Build a ``Task`` with sensible test defaults."""
    return Task(
        system_prompt=system_prompt,
        initial_messages=initial_messages if initial_messages is not None else [{'role': 'user', 'content': 'hi'}],
        postcondition=postcondition,
        postcondition_name=postcondition_name,
        output_schema=output_schema,
        output_schema_name=output_schema_name,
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


def make_pydantic_runner(
        model: 'Model | None' = None,
        **overrides: Any,
) -> 'PydanticAgentRunner':
    """Build a :class:`~det_spine.runtime.PydanticAgentRunner` with sensible test defaults."""
    from det_spine.runtime import build_pydantic_runner

    resolved_model = model if model is not None else make_text_model('ok', repeat_last=True)
    tools = overrides.pop('tools', [])
    toolsets = overrides.get('toolsets', ())
    if 'registry' in overrides:
        registry = overrides.pop('registry')
    else:
        all_tools = [*tools, *(t for ts in toolsets for t in ts.tools)]
        registry = (
            ToolRegistry(all_tools, default_timeout_seconds=5.0, max_output_chars=1000)
            if all_tools
            else ToolRegistry([])
        )
    policy = overrides.pop('policy', AgentPolicy(empty_limit=2, repeat_limit=2))
    max_steps = overrides.pop('max_steps', 2)

    return build_pydantic_runner(
        model=resolved_model,
        tools=tools,
        registry=registry,
        policy=policy,
        max_steps=max_steps,
        **overrides,
    )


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
