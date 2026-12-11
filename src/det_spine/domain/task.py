import copy
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .budget import BudgetLimits
from .postcondition import Postcondition, validate_postcondition

_PREVALIDATED_TOKEN: Final = object()


def _is_native_multimodal_item(item: Any) -> bool:
    """Return True if ``item`` is a native PydanticAI ``ImageUrl`` or ``BinaryContent`` instance."""
    cls = type(item)
    return cls.__name__ in ('ImageUrl', 'BinaryContent') and cls.__module__.startswith('pydantic_ai.')


def parse_user_content_mapping(item: Mapping[str, Any]) -> tuple[Literal['text', 'image_url'], str]:
    """
    Validate and extract a canonical ``(kind, value)`` pair from a multimodal user content mapping.

    CONTRACT: single source of truth shared between domain validation (:func:`validate_initial_messages`)
    and runtime adaptation (``adapt_initial_messages``). Accepts ``{'type': 'text', 'text': str | None}``
    and ``{'type': 'image_url', 'image_url': str | {'url': str}}`` with a non-empty URL string.

    Raises:
        ValueError: If ``type`` is unsupported, ``text`` is not a string/``None``, or ``image_url`` lacks
            a non-empty string URL.
    """
    item_type = item.get('type')
    if item_type == 'text':
        text = item.get('text')
        if text is None:
            return 'text', ''
        if isinstance(text, str):
            return 'text', text
        raise ValueError("Invalid 'text' user content item: 'text' must be a string or None.")

    if item_type == 'image_url':
        image_url = item.get('image_url')
        url = image_url.get('url') if isinstance(image_url, Mapping) else image_url
        if isinstance(url, str) and url.strip():
            return 'image_url', url
        raise ValueError("Invalid 'image_url' user content item: 'url' must be a non-empty string.")

    raise ValueError(f"Unsupported user content item type: {item_type!r}.")


def _deep_snapshot(value: Any, *, _memo: dict[int, Any] | None = None, _active: set[int] | None = None) -> Any:
    """Recursively snapshot nested containers, freezing ``bytearray``/``memoryview`` and rejecting cycles."""
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value

    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)

    if _memo is None:
        _memo = {}
    if _active is None:
        _active = set()

    obj_id = id(value)
    if obj_id in _active:
        raise ValueError('initial_messages contains unsupported cyclic structure.')
    if obj_id in _memo:
        return _memo[obj_id]

    if isinstance(value, Mapping):
        copied_dict: dict[Any, Any] = {}
        _memo[obj_id] = copied_dict
        _active.add(obj_id)
        try:
            for key, item in value.items():
                copied_dict[_deep_snapshot(key, _memo=_memo, _active=_active)] = _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                )
        finally:
            _active.remove(obj_id)
        return copied_dict

    if type(value) is list:
        copied_list: list[Any] = []
        _memo[obj_id] = copied_list
        _active.add(obj_id)
        try:
            copied_list.extend(_deep_snapshot(item, _memo=_memo, _active=_active) for item in value)
        finally:
            _active.remove(obj_id)
        return copied_list

    if type(value) is tuple:
        _active.add(obj_id)
        try:
            copied_tuple = tuple(_deep_snapshot(item, _memo=_memo, _active=_active) for item in value)
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_tuple
        return copied_tuple

    if type(value) is set:
        _active.add(obj_id)
        try:
            copied_set = {_deep_snapshot(item, _memo=_memo, _active=_active) for item in value}
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_set
        return copied_set

    if type(value) is frozenset:
        _active.add(obj_id)
        try:
            copied_frozenset = frozenset(_deep_snapshot(item, _memo=_memo, _active=_active) for item in value)
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_frozenset
        return copied_frozenset

    try:
        return copy.deepcopy(value, _memo)
    except RecursionError as exc:
        raise ValueError('initial_messages contains unsupported cyclic structure.') from exc


def _snapshot_native_multimodal_item(item: Any) -> Any:
    """Deep-copy a native PydanticAI multimodal object, freezing mutable binary buffers and ``vendor_metadata``."""
    replacements: dict[str, Any] = {}

    # Materialize bytearray/memoryview to immutable bytes before deepcopy:
    # memoryview is not copyable by copy.deepcopy and bytearray could be mutated while queued
    raw_data = getattr(item, 'data', None)
    if isinstance(raw_data, (bytearray, memoryview)):
        replacements['data'] = bytes(raw_data)

    vendor_metadata = getattr(item, 'vendor_metadata', None)
    if vendor_metadata is not None:
        replacements['vendor_metadata'] = _deep_snapshot(vendor_metadata)

    if replacements:
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            candidate = dataclasses.replace(item, **replacements)
        else:
            candidate = copy.copy(item)
            for field_name, field_val in replacements.items():
                setattr(candidate, field_name, field_val)
    else:
        candidate = item

    return copy.deepcopy(candidate)


def _validate_user_content_item(item: Any, *, snapshot: bool) -> Any:
    """Validate (and optionally deep-snapshot) a single item inside a multimodal user ``content`` sequence."""
    if isinstance(item, str):
        return item

    if _is_native_multimodal_item(item):
        return _snapshot_native_multimodal_item(item) if snapshot else item

    if isinstance(item, Mapping):
        parse_user_content_mapping(item)
        return _deep_snapshot(item) if snapshot else item

    raise ValueError(
        f"Unsupported user content item of type {type(item).__name__!r}; "
        "expected str, 'text'/'image_url' mapping, ImageUrl, or BinaryContent."
    )


@overload
def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: Literal[True] = True,
) -> list[dict[str, Any]]: ...


@overload
def validate_initial_messages(messages: Sequence[Mapping[str, Any]], *, snapshot: Literal[False]) -> None: ...


@overload
def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: bool,
) -> list[dict[str, Any]] | None: ...


def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: bool = True,
) -> list[dict[str, Any]] | None:
    """
    Validate (and optionally deep-snapshot) starting conversation history fail-fast.

    CONTRACT: requires a non-empty sequence of mappings with ``role`` in ``('user', 'assistant')``, ``content`` of
    type ``str | None`` for assistant messages, and ``str | None`` or a valid multimodal sequence (rejecting raw
    ``bytes``/``bytearray``/``memoryview``, scalars, and bare mappings) for user messages. When ``snapshot=True``
    (default), returns a deep-snapshotted copy of nested multimodal lists, mappings, ``vendor_metadata``, and mutable
    binary buffers (``bytearray`` / ``memoryview`` frozen to ``bytes``), rejecting cyclic structures fail-fast; note
    that snapshotting (including ``copy.deepcopy`` on native multimodal and non-container objects) runs synchronously
    before semaphore acquisition so caller mutations while queued cannot affect the run. When ``snapshot=False``,
    validates message structure in place without copying and returns ``None``.

    Raises:
        ValueError: If ``messages`` is empty, contains a non-mapping entry, an unsupported role, an invalid top-level
            ``content`` type, an invalid/unsupported multimodal content item, or (when ``snapshot=True``) a cyclic
            structure.
    """
    if not messages:
        raise ValueError('Task.initial_messages cannot be empty.')

    validated: list[dict[str, Any]] | None = [] if snapshot else None
    for msg in messages:
        if not isinstance(msg, Mapping):
            raise ValueError(f'Each message must be a mapping; got {type(msg).__name__}.')

        role = msg.get('role')
        if role not in ('user', 'assistant'):
            raise ValueError(f"Unsupported role {role!r}; only 'user' and 'assistant' are allowed.")

        content = msg.get('content')
        if role == 'assistant':
            if content is not None and not isinstance(content, str):
                raise ValueError(
                    f"Assistant message 'content' must be a str or None; got {type(content).__name__}."
                )
        else:
            is_valid_user_content = (
                    content is None
                    or isinstance(content, str)
                    or (
                            isinstance(content, Sequence)
                            and not isinstance(content, (bytes, bytearray, memoryview))
                    )
            )
            if not is_valid_user_content:
                raise ValueError(
                    f"User message 'content' must be a str, None, or sequence of multimodal items; "
                    f"got {type(content).__name__}."
                )

        if validated is None:
            if (
                    role == 'user'
                    and isinstance(content, Sequence)
                    and not isinstance(content, (str, bytes, bytearray, memoryview))
            ):
                for item in content:
                    _validate_user_content_item(item, snapshot=False)
            continue

        entry: dict[str, Any] = {}
        for key, val in msg.items():
            if (
                    key == 'content'
                    and role == 'user'
                    and isinstance(val, Sequence)
                    and not isinstance(val, (str, bytes, bytearray, memoryview))
            ):
                entry[key] = [_validate_user_content_item(item, snapshot=True) for item in val]
            else:
                entry[key] = _deep_snapshot(val)

        validated.append(entry)

    return validated


class Task(BaseModel):
    """
    A single agent task.

    CONTRACT: ``initial_messages`` is the non-empty, immutable starting conversation snapshot — validated and
    deep-snapshotted per the :func:`validate_initial_messages` contract at construction and never mutated by the
    runtime. ``postcondition``, when set, must be a synchronous callable returning ``(ok, note)``
    (validated fail-fast at construction). ``postcondition_name`` may only be set alongside ``postcondition``.
    ``metadata`` follows a shallow-immutability contract: the top-level mapping is copied at construction and
    exposed to tools/resolvers via ``MappingProxyType``; host applications must not mutate nested mutable objects
    during a run. ``metadata`` is never serialized to JSONL ``Trace`` files.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    system_prompt: str = Field(description="System prompt used to build the context window.")
    initial_messages: list[dict[str, Any]] = Field(
        ...,
        description="Non-empty starting conversation history snapshot the run starts from.",
    )

    postcondition: Postcondition | None = Field(
        default=None,
        description="Optional final-answer verifier; returns (ok, note).",
    )
    postcondition_name: str | None = Field(
        default=None,
        description=(
            "Optional identifier of the postcondition rule for trace diagnostics; "
            "must be None when postcondition is None."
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
            postcondition: Postcondition | None = None,
            postcondition_name: str | None = None,
            budget_limits: BudgetLimits,
            metadata: dict[str, Any] | None = None,
    ) -> 'Task':
        """
        Construct a ``Task`` from already-validated, deep-snapshotted ``initial_messages``.

        CONTRACT: internal fast path for :class:`~det_spine.service.AgentService` that skips re-validating
        and re-snapshotting ``initial_messages`` while preserving ``frozen=True``, ``extra='forbid'``, and all
        remaining field/model validators.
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
    def _check_initial_messages(
            cls,
            value: list[dict[str, Any]],
            info: ValidationInfo,
    ) -> list[dict[str, Any]]:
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

    @field_validator('postcondition', mode='before')
    @classmethod
    def _check_postcondition(cls, value: Any) -> Postcondition | None:
        # mode='before' delegates to validate_postcondition so direct Task() calls raise TypeError
        if value is None:
            return None

        return validate_postcondition(value)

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

        return self
