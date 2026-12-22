from collections.abc import Mapping
from typing import Any, Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from ._snapshot import (
    LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
    StagedMessagesSnapshot,
    parse_user_content_mapping,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_initial_messages,
)
from .budget import BudgetLimits
from .postcondition import PostconditionInput, validate_postcondition_input

__all__ = [
    'LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES',
    'StagedMessagesSnapshot',
    'Task',
    'parse_user_content_mapping',
    'snapshot_initial_messages_async',
    'stage_initial_messages',
    'validate_initial_messages',
]

_PREVALIDATED_TOKEN: Final = object()


class Task(BaseModel):
    """
    A single agent task.

    CONTRACT: ``initial_messages`` is the non-empty, immutable starting conversation snapshot — validated and
    deep-snapshotted per :func:`validate_initial_messages` at construction and never mutated by the runtime.
    Direct ``Task(...)`` construction (including ``Task.model_validate(...)``) invokes
    ``validate_initial_messages(value)`` synchronously with ``max_attachment_bytes=None`` and without
    ``asyncio.to_thread()`` offloading; do not pass large mutable binary attachments (``bytearray`` /
    ``memoryview``) directly to ``Task(...)`` bypassing :class:`~det_spine.service.AgentService` /
    :func:`snapshot_initial_messages_async` (or :meth:`~det_spine.service.AgentService.stream` /
    :func:`stage_initial_messages`), as a later runner-level ``max_attachment_bytes`` check runs only after
    direct construction has already materialized the buffers synchronously. ``postcondition``, when set, must be a
    synchronous or async callable or a :class:`~det_spine.domain.PostconditionSpec` returning ``(ok, note)``
    (validated fail-fast at construction while preserving object identity). ``postcondition_name`` may only be set
    alongside ``postcondition`` and must not conflict with ``PostconditionSpec.name``. ``metadata`` follows a
    shallow-immutability contract: the top-level mapping is copied at construction and exposed to tools/resolvers via
    ``MappingProxyType``; host applications must not mutate nested mutable objects during a run. ``metadata`` is never
    serialized to JSONL ``Trace`` files.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    system_prompt: str = Field(description="System prompt used to build the context window.")
    initial_messages: list[dict[str, Any]] = Field(
        ...,
        description="Non-empty starting conversation history snapshot the run starts from.",
    )

    postcondition: PostconditionInput | None = Field(
        default=None,
        description="Optional final-answer verifier (sync/async callable or PostconditionSpec); returns (ok, note).",
    )
    postcondition_name: str | None = Field(
        default=None,
        description=(
            "Optional identifier of the postcondition rule for trace diagnostics; "
            "must be None when postcondition is None and must not conflict with PostconditionSpec.name."
        ),
    )
    budget_limits: BudgetLimits = Field(..., description="Resource limits used to build the run budget.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional host-supplied run metadata passed read-only to context-aware tools and toolset resolvers; "
            "never exposed to the LLM schema or serialized to JSONL traces."
        ),
    )

    @classmethod
    def _from_validated(
            cls,
            *,
            system_prompt: str,
            initial_messages: list[dict[str, Any]],
            postcondition: PostconditionInput | None = None,
            postcondition_name: str | None = None,
            budget_limits: BudgetLimits,
            metadata: dict[str, Any] | None = None,
    ) -> 'Task':
        """
        Construct a ``Task`` from already-validated, deep-snapshotted ``initial_messages``.

        CONTRACT: internal fast path for :class:`~det_spine.service.AgentService` that passes the module-private
        ``_PREVALIDATED_TOKEN`` sentinel in validation context to skip re-validating and re-snapshotting
        ``initial_messages`` while preserving ``frozen=True``, ``extra='forbid'``, and all remaining field/model
        validators.
        """
        return cls.model_validate(
            {
                'system_prompt': system_prompt,
                'initial_messages': initial_messages,
                'postcondition': postcondition,
                'postcondition_name': postcondition_name,
                'budget_limits': budget_limits,
                'metadata': {} if metadata is None else metadata,
            },
            context={'_prevalidated_initial_messages': _PREVALIDATED_TOKEN},
        )

    @field_validator('initial_messages')
    @classmethod
    def _check_initial_messages(cls, value: list[dict[str, Any]], info: ValidationInfo) -> list[dict[str, Any]]:
        if (
                isinstance(info.context, Mapping)
                and info.context.get('_prevalidated_initial_messages') is _PREVALIDATED_TOKEN
        ):
            return value

        return validate_initial_messages(value)

    @field_validator('metadata')
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)

    @field_validator('postcondition', mode='wrap')
    @classmethod
    def _check_postcondition(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> PostconditionInput | None:
        # mode='wrap' delegates directly to validate_postcondition_input so direct Task() calls raise
        # TypeError on invalid inputs and preserve exact object identity for callables and PostconditionSpec
        del handler
        if value is None:
            return None

        return validate_postcondition_input(value)

    @field_validator('postcondition_name')
    @classmethod
    def _check_postcondition_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('postcondition_name must not be empty or whitespace-only; omit it to use callable name')

        return value

    @model_validator(mode='after')
    def _check_postcondition_name_requires_postcondition(self) -> 'Task':
        if self.postcondition is None and self.postcondition_name is not None:
            raise ValueError('postcondition_name cannot be set when postcondition is None.')

        if self.postcondition is not None and self.postcondition_name is not None:
            validate_postcondition_input(self.postcondition, name=self.postcondition_name)

        return self
