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

    CONTRACT:
    - ``initial_messages`` is the non-empty, immutable starting conversation snapshot validated and deep-snapshotted
      per :func:`validate_initial_messages` and never mutated by the runtime. Direct ``Task(...)`` /
      ``Task.model_validate(...)`` runs ``validate_initial_messages(value)`` synchronously with
      ``max_attachment_bytes=None`` and without ``asyncio.to_thread()`` offloading; for large mutable binary
      attachments (``bytearray`` / ``memoryview``) use :meth:`Task.create_async`,
      :class:`~det_spine.service.AgentService` / :func:`snapshot_initial_messages_async`, or
      :meth:`~det_spine.service.AgentService.stream` / :func:`stage_initial_messages`, as a later runner-level
      ``max_attachment_bytes`` check runs only after direct construction has already materialized buffers synchronously.
    - ``postcondition`` and ``postcondition_name`` are validated fail-fast per :func:`validate_postcondition_input`
      (preserving object identity); ``postcondition_name`` may only be set when ``postcondition`` is set.
    - ``output_schema`` is validated fail-fast per :func:`validate_output_schema` (must be a ``BaseModel``
      subclass with an object JSON Schema root and no ``set`` / ``frozenset`` fields);
      ``output_schema_name`` may only be set when ``output_schema`` is set.
    - ``metadata`` (single source of truth for run metadata): follows a shallow-immutability contract — the top-level
      mapping is copied at construction and exposed read-only to tools and resolvers via ``MappingProxyType``; host
      applications must not mutate nested mutable objects during a run. ``metadata`` is never exposed to the LLM
      tool schema or serialized to JSONL ``Trace`` files.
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
            "serialized to JSONL traces)."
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
        Validate arguments and construct an immutable ``Task`` asynchronously without blocking the event loop on large
        mutable binary attachments.

        CONTRACT:
        - Runs synchronous pre-flight validation of ``system_prompt``, ``budget_limits``, ``metadata`` (immediately
          shallow-copying ``dict(metadata)`` before awaiting so concurrent caller mutations cannot race with worker
          offloading), ``postcondition`` / ``postcondition_name`` (per :func:`validate_postcondition_input`), and
          ``output_schema`` / ``output_schema_name`` (per :func:`validate_output_schema`) BEFORE awaiting
          :func:`snapshot_initial_messages_async`, so invalid arguments fail fast without scheduling
          ``asyncio.to_thread()``.
        - Delegates message validation, ``max_attachment_bytes``, worker-thread offloading, GIL/cancellation, and
          buffer-ownership semantics to :func:`snapshot_initial_messages_async`, then builds the frozen instance via
          :meth:`_from_validated` without a redundant snapshot pass.

        Args:
            system_prompt: System prompt used to build the context window.
            initial_messages: Non-empty starting conversation history.
            postcondition: Optional final-answer verifier validated per :func:`validate_postcondition_input`.
            postcondition_name: Optional rule identifier; requires ``postcondition`` and must match
                :func:`validate_postcondition_input`.
            output_schema: Optional ``BaseModel`` subclass validated per :func:`validate_output_schema`.
            output_schema_name: Optional rule identifier; requires ``output_schema``.
            budget_limits: Resource limits used to build the run budget.
            metadata: Optional host-supplied run metadata mapping (shallow-copied before awaiting; see
                :attr:`Task.metadata`).
            max_attachment_bytes: Forwarded to :func:`snapshot_initial_messages_async` (``None`` disables the cap).
            to_thread_threshold_bytes: Forwarded to :func:`snapshot_initial_messages_async`. Defaults to
                :data:`LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES`.

        Returns:
            Validated, frozen :class:`Task` instance.

        Raises:
            TypeError: If ``system_prompt`` is not a ``str``, ``budget_limits`` is not a :class:`BudgetLimits`
                instance, ``metadata`` is provided and is not a ``Mapping``, ``postcondition`` fails
                :func:`validate_postcondition_input`, or ``output_schema`` is not a ``BaseModel`` subclass.
            ValueError: If ``postcondition_name`` is blank, set without ``postcondition``, or fails
                :func:`validate_postcondition_input`, ``output_schema_name`` is blank, set without
                ``output_schema``, or ``output_schema`` fails :func:`validate_output_schema`, or if
                ``max_attachment_bytes``, ``to_thread_threshold_bytes``,
                or ``initial_messages`` fails :func:`snapshot_initial_messages_async`.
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
        """
        Construct a ``Task`` from already-validated, deep-snapshotted ``initial_messages`` and pre-validated
        ``output_schema``.

        CONTRACT: internal fast path for :meth:`Task.create_async` and :class:`~det_spine.service.AgentService` that
        passes the module-private ``_PREVALIDATED_TOKEN`` sentinel in validation context to skip re-validating and
        re-snapshotting ``initial_messages`` as well as re-validating ``output_schema`` while preserving
        ``frozen=True``, ``extra='forbid'``, and all remaining field/model validators.
        """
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
