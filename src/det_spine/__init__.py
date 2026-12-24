"""Public top-level facade for ``det_spine``.

Exposes the primary application-facing API: composition helpers, YAML/Pydantic configuration,
:class:`AgentService`, :class:`AgentEventStream`, :class:`Task`, :class:`AgentResult`, runner protocols,
tools/toolsets, tracing, and lazy re-exports from ``det_spine.runtime`` via ``__getattr__``
(``PydanticAgentRunner``, ``build_pydantic_runner``, ``create_openai_chat_model``,
``create_openai_responses_model``).

Facade boundary with :mod:`det_spine.domain`:
- Lower-level domain and integration helpers are exported only from :mod:`det_spine.domain` rather than the
  root facade; see :mod:`det_spine.domain` for the authoritative list.
- Conversely, ``UNSET``, ``Unset``, ``MessageContent``, and ``MultimodalContentItem`` are re-exported here
  directly from ``det_spine.domain.types`` and are not part of ``det_spine.domain.__all__``.
"""

import logging
from typing import TYPE_CHECKING, Any

from ._version import __version__
from .builder import (
    build_agent_services,
    build_agent_services_from_yaml,
    select_postcondition,
    select_tools,
    select_toolsets,
)
from .config import AgentConfig, ModelSettings, ToolSettings, load_agent_configs
from .context import DEFAULT_CONTEXT_LIMITS, DEFAULT_MAX_ATTACHMENT_BYTES, ContextLimits, ContextOverflow
from .domain import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOOL_CALLS_PER_STEP,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    EVENT_SCHEMA_VERSION,
    MIN_EXPECTED_TOKENS,
    AgentEvent,
    AgentPolicy,
    AgentResult,
    AsyncPostcondition,
    Budget,
    BudgetLimits,
    EventSink,
    Finalization,
    FinalizingEvent,
    FinishedEvent,
    IncompleteReason,
    Postcondition,
    PostconditionCheckedEvent,
    PostconditionFn,
    PostconditionInput,
    PostconditionSpec,
    ReasoningEffort,
    Reply,
    RetrySettings,
    RunStartedEvent,
    StepStartedEvent,
    TariffRates,
    Task,
    TerminationReason,
    ToolCall,
    ToolFinishedEvent,
    ToolStartedEvent,
    emit_agent_event,
    evaluate_postcondition_async,
    snapshot_initial_messages_async,
    validate_event_sink,
    validate_initial_messages,
    validate_postcondition_input,
)
from .domain.types import UNSET, MessageContent, MultimodalContentItem, Unset
from .runner import AgentRunner, StreamingAgentRunner
from .service import (
    DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS,
    DEFAULT_EVENT_QUEUE_SIZE,
    AgentEventStream,
    AgentQueueTimeoutError,
    AgentService,
    Message,
)
from .tools import (
    InMemoryBM25SearchBackend,
    TemporaryFailureLogLevel,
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
    TRACE_SCHEMA_VERSION,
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

__all__ = [
    '__version__',
    'AgentEventStream',
    'AgentQueueTimeoutError',
    'AgentRunner',
    'AgentService',
    'DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS',
    'DEFAULT_EVENT_QUEUE_SIZE',
    'Message',
    'MessageContent',
    'MultimodalContentItem',
    'StreamingAgentRunner',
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
    'DEFAULT_EVENT_SINK_TIMEOUT_SECONDS',
    'DEFAULT_MAX_TOOL_CALLS_PER_STEP',
    'DEFAULT_REQUEST_TIMEOUT_SECONDS',
    'DEFAULT_RETRY_SETTINGS',
    'EVENT_SCHEMA_VERSION',
    'MIN_EXPECTED_TOKENS',
    'AgentEvent',
    'AgentPolicy',
    'AgentResult',
    'AsyncPostcondition',
    'Budget',
    'BudgetLimits',
    'EventSink',
    'Finalization',
    'FinalizingEvent',
    'FinishedEvent',
    'IncompleteReason',
    'Postcondition',
    'PostconditionCheckedEvent',
    'PostconditionFn',
    'PostconditionInput',
    'PostconditionSpec',
    'RetrySettings',
    'RunStartedEvent',
    'StepStartedEvent',
    'TariffRates',
    'Task',
    'TerminationReason',
    'ToolFinishedEvent',
    'ToolStartedEvent',
    'UNSET',
    'Unset',
    'emit_agent_event',
    'evaluate_postcondition_async',
    'snapshot_initial_messages_async',
    'validate_event_sink',
    'validate_initial_messages',
    'validate_postcondition_input',
    'DEFAULT_CONTEXT_LIMITS',
    'DEFAULT_MAX_ATTACHMENT_BYTES',
    'ContextLimits',
    'ContextOverflow',
    'InMemoryBM25SearchBackend',
    'TemporaryFailureLogLevel',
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
    'TRACE_SCHEMA_VERSION',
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
