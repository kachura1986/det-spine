import logging
from typing import TYPE_CHECKING, Any

from .builder import (
    build_agent_services,
    build_agent_services_from_yaml,
    select_postcondition,
    select_tools,
    select_toolsets,
)
from .config import (
    AgentConfig,
    ModelSettings,
    ToolSettings,
    load_agent_configs,
)
from .context import (
    DEFAULT_CONTEXT_LIMITS,
    ContextLimits,
    ContextOverflow,
)
from .domain import (
    DEFAULT_MAX_TOOL_CALLS_PER_STEP,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    MIN_EXPECTED_TOKENS,
    AgentPolicy,
    AgentResult,
    Budget,
    BudgetLimits,
    Finalization,
    IncompleteReason,
    Postcondition,
    ReasoningEffort,
    Reply,
    RetrySettings,
    TariffRates,
    Task,
    TerminationReason,
    ToolCall,
)
from .domain.types import (
    UNSET,
    MessageContent,
    MultimodalContentItem,
    Unset,
)
from .runner import AgentRunner
from .service import AgentQueueTimeoutError, AgentService, Message
from .tools import (
    InMemoryBM25SearchBackend,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolOutput,
    ToolRegistry,
    ToolResolver,
    ToolResult,
    ToolSearchBackend,
    ToolSearchEntry,
    ToolSelectContext,
    Toolset,
    ToolsetMode,
    ToolStatus,
    create_base_tools,
    create_tool_search_toolset,
)
from .tracing import (
    RunIdLogFilter,
    Trace,
    TraceWriter,
    get_current_run_id,
    prune_old_runs,
)

if TYPE_CHECKING:
    from .runtime import (
        PydanticAgentRunner,
        build_pydantic_runner,
        create_openai_chat_model,
        create_openai_responses_model,
    )

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = '0.9.2'

__all__ = [
    '__version__',
    'AgentRunner',
    'AgentService',
    'AgentQueueTimeoutError',
    'Message',
    'MessageContent',
    'MultimodalContentItem',
    'PydanticAgentRunner',
    'build_pydantic_runner',
    'create_openai_chat_model',
    'create_openai_responses_model',
    'build_agent_services',
    'build_agent_services_from_yaml',
    'select_postcondition',
    'select_tools',
    'select_toolsets',
    'AgentConfig',
    'ModelSettings',
    'ToolSettings',
    'load_agent_configs',
    'DEFAULT_MAX_TOOL_CALLS_PER_STEP',
    'DEFAULT_REQUEST_TIMEOUT_SECONDS',
    'DEFAULT_RETRY_SETTINGS',
    'MIN_EXPECTED_TOKENS',
    'AgentPolicy',
    'AgentResult',
    'Budget',
    'BudgetLimits',
    'Finalization',
    'IncompleteReason',
    'Postcondition',
    'RetrySettings',
    'TariffRates',
    'Task',
    'TerminationReason',
    'UNSET',
    'Unset',
    'DEFAULT_CONTEXT_LIMITS',
    'ContextLimits',
    'ContextOverflow',
    'InMemoryBM25SearchBackend',
    'Tool',
    'ToolContext',
    'ToolDomainError',
    'ToolError',
    'ToolErrorCode',
    'ToolOutput',
    'ToolRegistry',
    'ToolResolver',
    'ToolResult',
    'ToolSearchBackend',
    'ToolSearchEntry',
    'ToolSelectContext',
    'ToolStatus',
    'Toolset',
    'ToolsetMode',
    'create_base_tools',
    'create_tool_search_toolset',
    'ReasoningEffort',
    'Reply',
    'ToolCall',
    'RunIdLogFilter',
    'Trace',
    'TraceWriter',
    'get_current_run_id',
    'prune_old_runs',
]


def __getattr__(name: str) -> Any:
    if name in (
            'PydanticAgentRunner',
            'build_pydantic_runner',
            'create_openai_chat_model',
            'create_openai_responses_model',
    ):
        from . import runtime

        return getattr(runtime, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
