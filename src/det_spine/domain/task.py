from collections.abc import Mapping, Sequence
from typing import Any, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from .._utils import is_non_empty_str
from ._snapshot import (
    LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
    StagedMessagesSnapshot,
    parse_user_content_mapping,
    project_initial_messages_for_sizing,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_initial_messages,
)
from .budget import BudgetLimits
from .postcondition import (
    PostconditionInput,
    validate_output_schema,
    validate_postcondition_input,
)

__all__ = [
    'LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES',
    'StagedMessagesSnapshot',
    'Task',
    'parse_user_content_mapping',
    'project_initial_messages_for_sizing',
    'snapshot_initial_messages_async',
    'stage_initial_messages',
    'validate_initial_messages',
]

_PREVALIDATED_TOKEN: Final = object()


class Task(BaseModel):
    """
    A single agent task.

    CONTRACT: `initial_messages` is validated and deep-snapshotted per
    `validate_initial_messages` and never mutated by the runtime; direct `Task(...)` construction
    runs it synchronously with `max_attachment_bytes=None` — use `Task.create_async` or
    `AgentService` for large mutable binary attachments. `postcondition`/`output_schema` and
    their `*_name` identifiers are validated fail-fast per `validate_postcondition_input` /
    `validate_output_schema`. `metadata` is shallow-copied at construction, exposed read-only via
    `MappingProxyType`, never exposed to the LLM schema or serialized to JSONL traces (ADR 0004).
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
    output_schema: type[BaseModel] | None = Field(
        default=None,
        description=(
            "Optional Pydantic BaseModel subclass with an object JSON Schema root used to validate "
            "and canonicalize final JSON answers and populate AgentResult.data."
        ),
    )
    output_schema_name: str | None = Field(
        default=None,
        description=(
            "Optional identifier of the output_schema rule for trace diagnostics; "
            "must be None when output_schema is None."
        ),
    )
    budget_limits: BudgetLimits = Field(..., description="Resource limits used to build the run budget.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional host-supplied run metadata (shallow-copied at construction; exposed read-only via "
            "MappingProxyType to context-aware tools and toolset resolvers; never exposed to the LLM schema or "
            "serialized to JSONL traces; see ADR 0004)."
        ),
    )

    @classmethod
    async def create_async(
            cls,
            *,
            system_prompt: str,
            initial_messages: Sequence[Mapping[str, Any]],
            postcondition: PostconditionInput | None = None,
            postcondition_name: str | None = None,
            output_schema: type[BaseModel] | None = None,
            output_schema_name: str | None = None,
            budget_limits: BudgetLimits,
            metadata: Mapping[str, Any] | None = None,
            max_attachment_bytes: int | None = None,
            to_thread_threshold_bytes: int = LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
    ) -> Self:
        """
        Validate arguments and construct an immutable `Task` asynchronously without blocking the event loop on large
        mutable binary attachments.

        CONTRACT: runs synchronous pre-flight validation of all arguments (including shallow-copying
        `metadata` before awaiting) BEFORE `snapshot_initial_messages_async`, then builds the frozen
        instance via `_from_validated` without a redundant snapshot pass.
        """
        if not isinstance(system_prompt, str):
            raise TypeError(f'system_prompt must be a str; got {type(system_prompt).__name__}.')

        if not isinstance(budget_limits, BudgetLimits):
            raise TypeError(
                f'budget_limits must be a BudgetLimits instance; got {type(budget_limits).__name__}.'
            )

        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError(f'metadata must be a Mapping or None; got {type(metadata).__name__}.')

        if postcondition_name is not None:
            if not is_non_empty_str(postcondition_name):
                raise ValueError('postcondition_name must be a non-empty string.')
            if postcondition is None:
                raise ValueError('postcondition_name cannot be set when postcondition is None.')

        if postcondition is not None:
            validate_postcondition_input(postcondition, name=postcondition_name)

        if output_schema_name is not None:
            if not is_non_empty_str(output_schema_name):
                raise ValueError('output_schema_name must be a non-empty string.')
            if output_schema is None:
                raise ValueError('output_schema_name cannot be set when output_schema is None.')

        if output_schema is not None:
            validate_output_schema(output_schema, name=output_schema_name)

        metadata_snapshot = dict(metadata) if metadata is not None else {}

        history = await snapshot_initial_messages_async(
            initial_messages,
            max_attachment_bytes=max_attachment_bytes,
            to_thread_threshold_bytes=to_thread_threshold_bytes,
        )

        return cls._from_validated(
            system_prompt=system_prompt,
            initial_messages=history,
            postcondition=postcondition,
            postcondition_name=postcondition_name,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            budget_limits=budget_limits,
            metadata=metadata_snapshot,
        )

    @classmethod
    def _from_validated(
            cls,
            *,
            system_prompt: str,
            initial_messages: list[dict[str, Any]],
            postcondition: PostconditionInput | None = None,
            postcondition_name: str | None = None,
            output_schema: type[BaseModel] | None = None,
            output_schema_name: str | None = None,
            budget_limits: BudgetLimits,
            metadata: dict[str, Any] | None = None,
    ) -> Self:
        """Internal fast path building a `Task` from pre-validated inputs via the `_PREVALIDATED_TOKEN` sentinel."""
        return cls.model_validate(
            {
                'system_prompt': system_prompt,
                'initial_messages': initial_messages,
                'postcondition': postcondition,
                'postcondition_name': postcondition_name,
                'output_schema': output_schema,
                'output_schema_name': output_schema_name,
                'budget_limits': budget_limits,
                'metadata': {} if metadata is None else metadata,
            },
            context={
                '_prevalidated_initial_messages': _PREVALIDATED_TOKEN,
                '_prevalidated_output_schema': _PREVALIDATED_TOKEN,
            },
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

    @field_validator('output_schema', mode='wrap')
    @classmethod
    def _check_output_schema(
            cls,
            value: Any,
            handler: ValidatorFunctionWrapHandler,
            info: ValidationInfo,
    ) -> type[BaseModel] | None:
        # mode='wrap' delegates directly to validate_output_schema so direct Task() calls raise
        # TypeError on non-BaseModel inputs and ValueError on RootModel/scalar/set roots
        del handler
        if value is None:
            return None
        if (
                isinstance(info.context, Mapping)
                and info.context.get('_prevalidated_output_schema') is _PREVALIDATED_TOKEN
        ):
            return value

        return validate_output_schema(value)

    @field_validator('output_schema_name')
    @classmethod
    def _check_output_schema_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('output_schema_name must not be empty or whitespace-only; omit it to disable')

        return value

    @model_validator(mode='after')
    def _check_output_schema_name_requires_output_schema(self) -> Self:
        if self.output_schema is None and self.output_schema_name is not None:
            raise ValueError('output_schema_name cannot be set when output_schema is None.')

        return self

    @model_validator(mode='after')
    def _check_postcondition_name_requires_postcondition(self) -> Self:
        if self.postcondition is None and self.postcondition_name is not None:
            raise ValueError('postcondition_name cannot be set when postcondition is None.')

        if self.postcondition is not None and self.postcondition_name is not None:
            validate_postcondition_input(self.postcondition, name=self.postcondition_name)

        return self
