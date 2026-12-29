"""Domain models, contracts, and integration helpers for ``det_spine``.

Serves as the extended domain facade for custom :class:`~det_spine.runner.AgentRunner` implementations,
validators, adapters, and ``det_spine.runtime``. Standard application-facing domain types and policies are
also re-exported from the root :mod:`det_spine` package.

Facade boundary with :mod:`det_spine`:
- Exported only from ``det_spine.domain`` (intentionally omitted from the root ``det_spine`` facade):
  ``guard_event_sink``, ``resolve_postcondition_name``, ``unpack_postcondition``, ``stage_initial_messages``,
  ``StagedMessagesSnapshot``, ``parse_user_content_mapping``, ``project_initial_messages_for_sizing``,
  ``LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES``, the low-level synchronous postcondition evaluator
  ``evaluate_postcondition``, the sync-only postcondition validator ``validate_postcondition``, and the
  structured-output schema validator ``validate_output_schema``.
- Conversely, ``UNSET``, ``Unset``, ``MessageContent``, and ``MultimodalContentItem`` live in
  ``det_spine.domain.types`` and are re-exported from the root :mod:`det_spine` package rather than
  ``det_spine.domain``.
"""

from .budget import MIN_EXPECTED_TOKENS, Budget, BudgetLimits, TariffRates
from .events import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    EVENT_SCHEMA_VERSION,
    AgentEvent,
    EventSink,
    FinalizingEvent,
    FinishedEvent,
    PostconditionCheckedEvent,
    RunStartedEvent,
    StepStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    emit_agent_event,
    guard_event_sink,
    validate_event_sink,
)
from .policy import (
    DEFAULT_MAX_TOOL_CALLS_PER_STEP,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    AgentPolicy,
    RetrySettings,
)
from .postcondition import (
    AsyncPostcondition,
    Postcondition,
    PostconditionFn,
    PostconditionInput,
    PostconditionSpec,
    evaluate_postcondition,
    evaluate_postcondition_async,
    resolve_postcondition_name,
    unpack_postcondition,
    validate_output_schema,
    validate_postcondition,
    validate_postcondition_input,
)
from .reason import Finalization, TerminationReason
from .result import AgentResult
from .task import (
    LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
    StagedMessagesSnapshot,
    Task,
    parse_user_content_mapping,
    project_initial_messages_for_sizing,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_initial_messages,
)
from .types import IncompleteReason, ReasoningEffort, Reply, ToolCall

__all__ = [
    'DEFAULT_EVENT_SINK_TIMEOUT_SECONDS',
    'DEFAULT_MAX_TOOL_CALLS_PER_STEP',
    'DEFAULT_REQUEST_TIMEOUT_SECONDS',
    'DEFAULT_RETRY_SETTINGS',
    'EVENT_SCHEMA_VERSION',
    'LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES',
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
    'ReasoningEffort',
    'Reply',
    'RetrySettings',
    'RunStartedEvent',
    'StagedMessagesSnapshot',
    'StepStartedEvent',
    'TariffRates',
    'Task',
    'TerminationReason',
    'ToolCall',
    'ToolFinishedEvent',
    'ToolStartedEvent',
    'emit_agent_event',
    'evaluate_postcondition',
    'evaluate_postcondition_async',
    'guard_event_sink',
    'parse_user_content_mapping',
    'project_initial_messages_for_sizing',
    'resolve_postcondition_name',
    'snapshot_initial_messages_async',
    'stage_initial_messages',
    'unpack_postcondition',
    'validate_event_sink',
    'validate_initial_messages',
    'validate_output_schema',
    'validate_postcondition',
    'validate_postcondition_input',
]
