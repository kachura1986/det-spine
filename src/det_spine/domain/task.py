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
    ``asyncio.to_thread()`` offloading; do not pass large mutable binary attachments (``bytearray`` / ``memoryview``)
    directly to ``Task(...)`` bypassing :meth:`Task.create_async`, :class:`~det_spine.service.AgentService` /
    :func:`snapshot_initial_messages_async` (or :meth:`~det_spine.service.AgentService.stream` /
    :func:`stage_initial_messages`), as a later runner-level ``max_attachment_bytes`` check runs only after direct
    construction has already materialized the buffers synchronously. ``postcondition``, when set, must be a synchronous
    or async callable or a :class:`~det_spine.domain.PostconditionSpec` returning ``(ok, note)``
    (validated fail-fast at construction while preserving object identity). ``postcondition_name`` may only be set
    alongside ``postcondition`` and must not conflict with ``PostconditionSpec.name``. ``metadata`` follows a
    shallow-immutability contract: the top-level mapping is copied at construction and exposed to tools/resolvers via
    ``MappingProxyType``; host applications must not mutate nested mutable objects during a run. ``metadata`` is
    never serialized to JSONL ``Trace`` files.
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
    async def create_async(
            cls,
            *,
            system_prompt: str,
            initial_messages: Sequence[Mapping[str, Any]],
            postcondition: PostconditionInput | None = None,
            postcondition_name: str | None = None,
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
          offloading), and ``postcondition`` / ``postcondition_name`` BEFORE awaiting
          :func:`snapshot_initial_messages_async`, so invalid arguments fail fast without scheduling
          ``asyncio.to_thread()``.
        - Validates and deep-snapshots ``initial_messages`` via :func:`snapshot_initial_messages_async` (enforcing
          ``max_attachment_bytes`` and offloading mutable buffer copies at ``>= to_thread_threshold_bytes``; see its
          docstring for GIL, cancellation, and buffer-ownership invariants), then builds the frozen instance via
          :meth:`_from_validated` without a redundant snapshot pass.

        Args:
            system_prompt: System prompt used to build the context window.
            initial_messages: Non-empty starting conversation history.
            postcondition: Optional final-answer verifier (sync/async callable or
                :class:`~det_spine.domain.PostconditionSpec`).
            postcondition_name: Optional rule identifier for trace diagnostics; must be ``None`` when
                ``postcondition`` is ``None`` and must not conflict with ``PostconditionSpec.name``.
            budget_limits: Resource limits used to build the run budget.
            metadata: Optional host-supplied run metadata mapping (shallow-copied immediately; never serialized
                to JSONL traces).
            max_attachment_bytes: Optional cumulative byte ceiling across binary attachments and decoded inline
                ``data:`` URIs in ``initial_messages`` (``None`` disables the cap).
            to_thread_threshold_bytes: Cumulative mutable ``bytearray`` / ``memoryview`` byte threshold at which
                buffer freezing is offloaded to ``asyncio.to_thread()``. Defaults to
                :data:`LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES`.

        Returns:
            Validated, frozen :class:`Task` instance.

        Raises:
            TypeError: If ``system_prompt`` is not a ``str``, ``budget_limits`` is not a :class:`BudgetLimits`
                instance, ``metadata`` is provided and is not a ``Mapping``, or ``postcondition`` is provided
                and is neither callable nor a :class:`~det_spine.domain.PostconditionSpec`.
            ValueError: If ``postcondition_name`` is blank, provided without ``postcondition``, or conflicts with
                ``PostconditionSpec.name``, or if ``max_attachment_bytes``, ``to_thread_threshold_bytes``, or
                ``initial_messages`` fails validation per :func:`snapshot_initial_messages_async`.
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
            budget_limits: BudgetLimits,
            metadata: dict[str, Any] | None = None,
    ) -> Self:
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
    def _check_postcondition_name_requires_postcondition(self) -> Self:
        if self.postcondition is None and self.postcondition_name is not None:
            raise ValueError('postcondition_name cannot be set when postcondition is None.')

        if self.postcondition is not None and self.postcondition_name is not None:
            validate_postcondition_input(self.postcondition, name=self.postcondition_name)

        return self
