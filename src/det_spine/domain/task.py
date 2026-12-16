import asyncio
import copy
import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, overload

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from .._utils import validate_positive_int
from .budget import BudgetLimits
from .postcondition import PostconditionInput, validate_postcondition_input

_PREVALIDATED_TOKEN: Final = object()
_PERCENT_HEX_RE: Final = re.compile(r'%[0-9a-fA-F]{2}')

LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES: Final[int] = 1 * 1024 * 1024  # 1 MiB


def _is_native_multimodal_item(item: Any) -> bool:
    """Return True if ``item`` is a native PydanticAI ``ImageUrl`` or ``BinaryContent`` instance."""
    cls = type(item)
    return cls.__name__ in ('ImageUrl', 'BinaryContent') and cls.__module__.startswith('pydantic_ai.')


def _buffer_nbytes(data: Any) -> int:
    """Return the byte size of a binary buffer, using ``.nbytes`` for ``memoryview``."""
    if isinstance(data, memoryview):
        return data.nbytes
    if isinstance(data, (bytes, bytearray)):
        return len(data)
    return 0


def _estimate_data_uri_bytes(url: str) -> int:
    """
    Return the decoded byte length of an inline ``data:`` URI in O(n) time and O(1) extra memory.

    Raises:
        ValueError: If a ``data:`` URI is missing the required ``','`` payload separator.
    """
    stripped = url.strip()
    if len(stripped) < 5 or stripped[:5].lower() != 'data:':
        return 0

    comma_idx = stripped.find(',')
    if comma_idx == -1:
        raise ValueError("Invalid 'data:' URI in image_url: missing ',' separator.")

    meta = stripped[5:comma_idx]
    payload_start = comma_idx + 1
    payload_end = len(stripped)
    payload_len = payload_end - payload_start
    if payload_len <= 0:
        return 0

    is_base64 = any(param.strip().lower() == 'base64' for param in meta.split(';')[1:])
    if is_base64:
        ws_count = (
                stripped.count(' ', payload_start, payload_end)
                + stripped.count('\n', payload_start, payload_end)
                + stripped.count('\r', payload_start, payload_end)
                + stripped.count('\t', payload_start, payload_end)
                + stripped.count('\f', payload_start, payload_end)
                + stripped.count('\v', payload_start, payload_end)
        )
        pad_count = stripped.count('=', payload_start, payload_end)
        data_chars = payload_len - ws_count - pad_count
        if stripped.find('%', payload_start, payload_end) != -1:
            for match in _PERCENT_HEX_RE.finditer(stripped, payload_start, payload_end):
                decoded_byte = int(match.group(0)[1:], 16)
                if decoded_byte in (0x3D, 0x20, 0x09, 0x0A, 0x0D, 0x0C, 0x0B):
                    data_chars -= 3
                else:
                    data_chars -= 2
        return (max(0, data_chars) * 3) // 4

    hex_escapes = (
        sum(1 for _ in _PERCENT_HEX_RE.finditer(stripped, payload_start, payload_end))
        if stripped.find('%', payload_start, payload_end) != -1
        else 0
    )
    if stripped.isascii():
        utf8_len = payload_len
    else:
        utf8_len = len(stripped[payload_start:payload_end].encode('utf-8'))
    return max(0, utf8_len - 2 * hex_escapes)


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


def _deep_snapshot(
        value: Any,
        *,
        _memo: dict[int, Any] | None = None,
        _active: set[int] | None = None,
        _frozen_buffers: Mapping[int, bytes] | None = None,
        _defer_buffers: Mapping[int, bytearray | memoryview] | None = None,
) -> Any:
    """Recursively snapshot nested containers, freezing (or deferring) ``bytearray``/``memoryview`` and rejecting cycles."""
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value

    if isinstance(value, (bytearray, memoryview)):
        if _defer_buffers is not None and id(value) in _defer_buffers:
            return value
        if _frozen_buffers is not None and id(value) in _frozen_buffers:
            return _frozen_buffers[id(value)]
        return value.tobytes() if isinstance(value, memoryview) else bytes(value)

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
                copied_dict[
                    _deep_snapshot(
                        key,
                        _memo=_memo,
                        _active=_active,
                        _frozen_buffers=_frozen_buffers,
                        _defer_buffers=_defer_buffers,
                    )
                ] = _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                    _frozen_buffers=_frozen_buffers,
                    _defer_buffers=_defer_buffers,
                )
        finally:
            _active.remove(obj_id)
        return copied_dict

    if type(value) is list:
        copied_list: list[Any] = []
        _memo[obj_id] = copied_list
        _active.add(obj_id)
        try:
            copied_list.extend(
                _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                    _frozen_buffers=_frozen_buffers,
                    _defer_buffers=_defer_buffers,
                )
                for item in value
            )
        finally:
            _active.remove(obj_id)
        return copied_list

    if type(value) is tuple:
        _active.add(obj_id)
        try:
            copied_tuple = tuple(
                _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                    _frozen_buffers=_frozen_buffers,
                    _defer_buffers=_defer_buffers,
                )
                for item in value
            )
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_tuple
        return copied_tuple

    if type(value) is set:
        _active.add(obj_id)
        try:
            copied_set = {
                _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                    _frozen_buffers=_frozen_buffers,
                    _defer_buffers=_defer_buffers,
                )
                for item in value
            }
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_set
        return copied_set

    if type(value) is frozenset:
        _active.add(obj_id)
        try:
            copied_frozenset = frozenset(
                _deep_snapshot(
                    item,
                    _memo=_memo,
                    _active=_active,
                    _frozen_buffers=_frozen_buffers,
                    _defer_buffers=_defer_buffers,
                )
                for item in value
            )
        finally:
            _active.remove(obj_id)
        _memo[obj_id] = copied_frozenset
        return copied_frozenset

    deepcopy_memo = {**_memo, **_defer_buffers} if _defer_buffers else _memo
    try:
        return copy.deepcopy(value, deepcopy_memo)
    except RecursionError as exc:
        raise ValueError('initial_messages contains unsupported cyclic structure.') from exc


def _snapshot_native_multimodal_item(
        item: Any,
        *,
        frozen_buffers: Mapping[int, bytes] | None = None,
        defer_buffers: Mapping[int, bytearray | memoryview] | None = None,
) -> Any:
    """Snapshot a native PydanticAI multimodal object, freezing (or deferring) mutable binary buffers and ``vendor_metadata``."""
    raw_data = getattr(item, 'data', None)
    vendor_metadata = getattr(item, 'vendor_metadata', None)

    # Zero-copy fast path for immutable bytes BinaryContent without vendor_metadata
    if (
            type(item).__name__ == 'BinaryContent'
            and type(raw_data) is bytes
            and vendor_metadata is None
    ):
        return copy.copy(item)

    replacements: dict[str, Any] = {}
    has_deferred = False

    # Materialize bytearray/memoryview to immutable bytes before deepcopy:
    # memoryview is not copyable by copy.deepcopy and bytearray could be mutated while queued
    if isinstance(raw_data, (bytearray, memoryview)):
        if defer_buffers is not None and id(raw_data) in defer_buffers:
            has_deferred = True
        elif frozen_buffers is not None and id(raw_data) in frozen_buffers:
            replacements['data'] = frozen_buffers[id(raw_data)]
        else:
            replacements['data'] = raw_data.tobytes() if isinstance(raw_data, memoryview) else bytes(raw_data)

    if vendor_metadata is not None:
        replacements['vendor_metadata'] = _deep_snapshot(
            vendor_metadata,
            _frozen_buffers=frozen_buffers,
            _defer_buffers=defer_buffers,
        )
        if defer_buffers is not None:
            has_deferred = True

    if has_deferred:
        # Shallow copy + object.__setattr__ avoids Pydantic dataclass re-validation/coercion on deferred buffers
        candidate = copy.copy(item)
        for field_name, field_val in replacements.items():
            object.__setattr__(candidate, field_name, field_val)
        return candidate

    if replacements:
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            candidate = dataclasses.replace(item, **replacements)
        else:
            candidate = copy.copy(item)
            for field_name, field_val in replacements.items():
                setattr(candidate, field_name, field_val)
        if type(item).__name__ == 'BinaryContent' and type(getattr(candidate, 'data', None)) is bytes:
            return candidate
    else:
        candidate = item

    return copy.deepcopy(candidate)


def _validate_and_measure_user_content_item(item: Any) -> int:
    """Validate a single multimodal user ``content`` item and return its attachment byte size."""
    if isinstance(item, str):
        return 0

    if _is_native_multimodal_item(item):
        cls_name = type(item).__name__
        if cls_name == 'BinaryContent':
            return _buffer_nbytes(getattr(item, 'data', None))
        if cls_name == 'ImageUrl':
            url = getattr(item, 'url', None)
            return _estimate_data_uri_bytes(url) if isinstance(url, str) else 0
        return 0

    if isinstance(item, Mapping):
        kind, value = parse_user_content_mapping(item)
        if kind == 'image_url':
            return _estimate_data_uri_bytes(value)
        return 0

    raise ValueError(
        f"Unsupported user content item of type {type(item).__name__!r}; "
        "expected str, 'text'/'image_url' mapping, ImageUrl, or BinaryContent."
    )


def _collect_mutable_buffers(
        value: Any,
        *,
        out: dict[int, bytearray | memoryview],
        _active: set[int] | None = None,
        _seen: set[int] | None = None,
) -> None:
    """Collect mutable ``bytearray``/``memoryview`` instances while rejecting cyclic containers."""
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return

    if isinstance(value, (bytearray, memoryview)):
        out[id(value)] = value
        return

    if _active is None:
        _active = set()
    if _seen is None:
        _seen = set()

    obj_id = id(value)
    if obj_id in _active:
        raise ValueError('initial_messages contains unsupported cyclic structure.')
    if obj_id in _seen:
        return

    if _is_native_multimodal_item(value):
        _seen.add(obj_id)
        raw_data = getattr(value, 'data', None)
        if isinstance(raw_data, (bytearray, memoryview)):
            out[id(raw_data)] = raw_data
        vendor_metadata = getattr(value, 'vendor_metadata', None)
        if vendor_metadata is not None:
            _collect_mutable_buffers(vendor_metadata, out=out, _active=_active, _seen=_seen)
        return

    if isinstance(value, Mapping):
        _active.add(obj_id)
        try:
            for key, item in value.items():
                _collect_mutable_buffers(key, out=out, _active=_active, _seen=_seen)
                _collect_mutable_buffers(item, out=out, _active=_active, _seen=_seen)
        finally:
            _active.remove(obj_id)
        _seen.add(obj_id)
        return

    if type(value) in (list, tuple, set, frozenset):
        _active.add(obj_id)
        try:
            for item in value:
                _collect_mutable_buffers(item, out=out, _active=_active, _seen=_seen)
        finally:
            _active.remove(obj_id)
        _seen.add(obj_id)


def _inspect_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_attachment_bytes: int | None,
        collect_mutable: bool,
) -> dict[int, bytearray | memoryview]:
    """Validate message structure and cumulative attachment byte ceiling before copying."""
    if max_attachment_bytes is not None:
        validate_positive_int(max_attachment_bytes, label='max_attachment_bytes')

    if not messages:
        raise ValueError('Task.initial_messages cannot be empty.')

    total_attachment_bytes = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            raise ValueError(f'Each message must be a mapping; got {type(msg).__name__}.')

        role = msg.get('role')
        if role not in ('user', 'assistant'):
            raise ValueError(f"Unsupported role {role!r}; only 'user' and 'assistant' are allowed.")

        content = msg.get('content')
        if role == 'assistant':
            if content is not None and not isinstance(content, str):
                raise ValueError(f"Assistant message 'content' must be a str or None; got {type(content).__name__}.")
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

            if isinstance(content, Sequence) and not isinstance(content, str):
                for item in content:
                    total_attachment_bytes += _validate_and_measure_user_content_item(item)
                    if max_attachment_bytes is not None and total_attachment_bytes > max_attachment_bytes:
                        raise ValueError(
                            f'Cumulative attachment size ({total_attachment_bytes} bytes) exceeds '
                            f'max_attachment_bytes ({max_attachment_bytes} bytes).'
                        )

    mutable_buffers: dict[int, bytearray | memoryview] = {}
    if collect_mutable:
        seen_containers: set[int] = set()
        active_containers: set[int] = set()
        for msg in messages:
            _collect_mutable_buffers(
                msg,
                out=mutable_buffers,
                _active=active_containers,
                _seen=seen_containers,
            )

    return mutable_buffers


def _snapshot_user_content_item(
        item: Any,
        *,
        frozen_buffers: Mapping[int, bytes] | None = None,
        defer_buffers: Mapping[int, bytearray | memoryview] | None = None,
) -> Any:
    """Snapshot a single already-validated item inside a multimodal user ``content`` sequence."""
    if isinstance(item, str):
        return item

    if _is_native_multimodal_item(item):
        return _snapshot_native_multimodal_item(
            item,
            frozen_buffers=frozen_buffers,
            defer_buffers=defer_buffers,
        )

    return _deep_snapshot(
        item,
        _frozen_buffers=frozen_buffers,
        _defer_buffers=defer_buffers,
    )


def _snapshot_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        frozen_buffers: Mapping[int, bytes] | None = None,
        defer_buffers: Mapping[int, bytearray | memoryview] | None = None,
) -> list[dict[str, Any]]:
    """Deep-snapshot already-validated ``messages``, reusing pre-frozen or deferring large mutable buffers."""
    validated: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get('role')
        entry: dict[str, Any] = {}
        for key, val in msg.items():
            if (
                    key == 'content'
                    and role == 'user'
                    and isinstance(val, Sequence)
                    and not isinstance(val, (str, bytes, bytearray, memoryview))
            ):
                entry[key] = [
                    _snapshot_user_content_item(
                        item,
                        frozen_buffers=frozen_buffers,
                        defer_buffers=defer_buffers,
                    )
                    for item in val
                ]
            else:
                entry[key] = _deep_snapshot(
                    val,
                    _frozen_buffers=frozen_buffers,
                    _defer_buffers=defer_buffers,
                )
        validated.append(entry)

    return validated


def _freeze_mutable_buffers(buffers: list[tuple[int, bytearray | memoryview]]) -> dict[int, bytes]:
    """Materialize collected mutable buffers into immutable ``bytes`` objects."""
    return {
        buf_id: (buf.tobytes() if isinstance(buf, memoryview) else bytes(buf))
        for buf_id, buf in buffers
    }


async def _freeze_mutable_buffers_async(
        buffers: list[tuple[int, bytearray | memoryview]],
) -> dict[int, bytes]:
    """Offload mutable buffer materialization to a worker thread, draining cleanly on cancellation."""
    copy_task: asyncio.Task[dict[int, bytes]] = asyncio.create_task(
        asyncio.to_thread(_freeze_mutable_buffers, buffers)
    )
    try:
        return await asyncio.shield(copy_task)
    except asyncio.CancelledError:
        # Wait for the worker thread to finish reading caller buffers before exposing CancelledError
        while not copy_task.done():
            try:
                await asyncio.shield(copy_task)
            except asyncio.CancelledError:
                continue
            except Exception:  # noqa: BLE001
                break
        if not copy_task.cancelled():
            copy_task.exception()
        raise


def _replace_frozen_buffers(
        value: Any,
        frozen_buffers: Mapping[int, bytes],
        *,
        _memo: dict[int, Any] | None = None,
) -> Any:
    """Replace deferred mutable ``bytearray``/``memoryview`` references with pre-frozen immutable ``bytes``."""
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value

    if isinstance(value, (bytearray, memoryview)):
        return frozen_buffers.get(id(value), value)

    if _memo is None:
        _memo = {}

    obj_id = id(value)
    if obj_id in _memo:
        return _memo[obj_id]

    if _is_native_multimodal_item(value):
        raw_data = getattr(value, 'data', None)
        vendor_metadata = getattr(value, 'vendor_metadata', None)
        new_data = (
            frozen_buffers.get(id(raw_data), raw_data)
            if isinstance(raw_data, (bytearray, memoryview))
            else raw_data
        )
        new_meta = (
            _replace_frozen_buffers(vendor_metadata, frozen_buffers, _memo=_memo)
            if vendor_metadata is not None
            else None
        )
        if new_data is not raw_data or new_meta is not vendor_metadata:
            candidate = copy.copy(value)
            if new_data is not raw_data:
                object.__setattr__(candidate, 'data', new_data)
            if new_meta is not vendor_metadata:
                object.__setattr__(candidate, 'vendor_metadata', new_meta)
            _memo[obj_id] = candidate
            return candidate
        _memo[obj_id] = value
        return value

    if isinstance(value, dict):
        changed = False
        new_dict: dict[Any, Any] = {}
        for key, item in value.items():
            new_key = _replace_frozen_buffers(key, frozen_buffers, _memo=_memo)
            new_item = _replace_frozen_buffers(item, frozen_buffers, _memo=_memo)
            if new_key is not key or new_item is not item:
                changed = True
            new_dict[new_key] = new_item
        result: Any = new_dict if changed else value
        _memo[obj_id] = result
        return result

    if type(value) is list:
        new_list = [_replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value]
        result = new_list if any(n is not o for n, o in zip(new_list, value, strict=True)) else value
        _memo[obj_id] = result
        return result

    if type(value) is tuple:
        new_tuple = tuple(_replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value)
        result = new_tuple if any(n is not o for n, o in zip(new_tuple, value, strict=True)) else value
        _memo[obj_id] = result
        return result

    if type(value) is set:
        new_set = {_replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value}
        _memo[obj_id] = new_set
        return new_set

    if type(value) is frozenset:
        new_frozenset = frozenset(_replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value)
        _memo[obj_id] = new_frozenset
        return new_frozenset

    return value


@dataclasses.dataclass(frozen=True, slots=True)
class StagedMessagesSnapshot:
    """
    Two-phase initial-message snapshot produced by :func:`stage_initial_messages`.

    CONTRACT: all non-binary containers, ``vendor_metadata``, and small mutable buffers below
    ``to_thread_threshold_bytes`` are already deep-snapshotted synchronously; only large mutable
    ``bytearray`` / ``memoryview`` buffers remain in ``deferred_buffers`` for worker-thread
    freezing inside :meth:`finalize_async`.
    """

    messages: list[dict[str, Any]]
    deferred_buffers: tuple[tuple[int, bytearray | memoryview], ...] = ()

    async def finalize_async(self) -> list[dict[str, Any]]:
        """Freeze any deferred large mutable buffers via ``asyncio.to_thread()`` and return final history."""
        if not self.deferred_buffers:
            return self.messages

        frozen_buffers = await _freeze_mutable_buffers_async(list(self.deferred_buffers))
        memo: dict[int, Any] = {}
        finalized: list[dict[str, Any]] = [
            _replace_frozen_buffers(msg, frozen_buffers, _memo=memo)
            for msg in self.messages
        ]
        return finalized


def stage_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_attachment_bytes: int | None = None,
        to_thread_threshold_bytes: int = LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
) -> StagedMessagesSnapshot:
    """
    Synchronously validate and deep-snapshot non-binary message structures, deferring only large mutable buffers.

    CONTRACT: used by synchronous entrypoints such as :meth:`~det_spine.service.AgentService.stream` to fix all
    non-binary containers (message dicts, multimodal mappings/lists, ``vendor_metadata``) and small mutable
    buffers (cumulative size ``< to_thread_threshold_bytes``) immediately while deferring ``asyncio.to_thread()``
    copying of large ``bytearray`` / ``memoryview`` buffers to :meth:`StagedMessagesSnapshot.finalize_async`.
    Buffer ownership invariant: callers MUST NOT concurrently mutate source ``bytearray`` / ``memoryview`` buffers
    until :meth:`StagedMessagesSnapshot.finalize_async` completes.

    Raises:
        ValueError: If ``max_attachment_bytes`` or ``to_thread_threshold_bytes`` is not a positive ``int``, or if
            ``messages`` fails validation or exceeds ``max_attachment_bytes`` per :func:`validate_initial_messages`.
    """
    validate_positive_int(to_thread_threshold_bytes, label='to_thread_threshold_bytes')
    mutable_buffers = _inspect_initial_messages(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        collect_mutable=True,
    )

    total_mutable_bytes = sum(_buffer_nbytes(buf) for buf in mutable_buffers.values())
    if mutable_buffers and total_mutable_bytes >= to_thread_threshold_bytes:
        staged = _snapshot_messages(messages, defer_buffers=mutable_buffers)
        return StagedMessagesSnapshot(
            messages=staged,
            deferred_buffers=tuple(mutable_buffers.items()),
        )

    return StagedMessagesSnapshot(messages=_snapshot_messages(messages))


@overload
def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: Literal[True] = True,
        max_attachment_bytes: int | None = None,
) -> list[dict[str, Any]]: ...


@overload
def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: Literal[False],
        max_attachment_bytes: int | None = None,
) -> None: ...


@overload
def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: bool,
        max_attachment_bytes: int | None = None,
) -> list[dict[str, Any]] | None: ...


def validate_initial_messages(
        messages: Sequence[Mapping[str, Any]],
        *,
        snapshot: bool = True,
        max_attachment_bytes: int | None = None,
) -> list[dict[str, Any]] | None:
    """
    Validate (and optionally deep-snapshot) starting conversation history fail-fast.

    CONTRACT: requires a non-empty sequence of mappings with ``role`` in ``('user', 'assistant')``, ``content`` of
    type ``str | None`` for assistant messages, and ``str | None`` or a valid multimodal sequence (rejecting raw
    ``bytes``/``bytearray``/``memoryview``, scalars, and bare mappings) for user messages. Inline ``data:`` URIs in
    ``image_url`` / ``ImageUrl`` must include a ``','`` payload separator (malformed ``data:`` URIs raise
    ``ValueError``). When ``max_attachment_bytes`` is not ``None``, enforces a cumulative byte ceiling across all
    ``BinaryContent`` buffers (``data.nbytes`` for ``memoryview``; ``len(data)`` for ``bytes``/``bytearray``) and
    decoded inline ``data:`` URIs (computed in O(n) time and O(1) extra memory without allocating a decoded buffer
    for ``;base64,`` payloads; external ``http(s)://`` URLs are not counted) BEFORE any copying occurs. When
    ``snapshot=True`` (default), returns a deep-snapshotted copy of nested multimodal lists, mappings,
    ``vendor_metadata``, and mutable binary buffers (``bytearray`` / ``memoryview`` frozen to ``bytes``; immutable
    ``bytes`` on ``BinaryContent`` without ``vendor_metadata`` skips ``copy.deepcopy``), rejecting cyclic structures
    fail-fast. When ``snapshot=False``, validates message structure and attachment byte limits in place without
    copying and returns ``None``.

    Raises:
        ValueError: If ``max_attachment_bytes`` is invalid, ``messages`` is empty, contains a non-mapping entry, an
            unsupported role, an invalid top-level ``content`` type, an invalid/unsupported multimodal content item
            (including a malformed ``data:`` URI), exceeds ``max_attachment_bytes``, or (when ``snapshot=True``)
            contains a cyclic structure.
    """
    _inspect_initial_messages(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        collect_mutable=False,
    )
    if not snapshot:
        return None

    return _snapshot_messages(messages)


async def snapshot_initial_messages_async(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_attachment_bytes: int | None = None,
        to_thread_threshold_bytes: int = LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES,
) -> list[dict[str, Any]]:
    """
    Validate and deep-snapshot starting conversation history, offloading large mutable buffer copies to a thread.

    CONTRACT: validates ``max_attachment_bytes`` (when not ``None``), ``to_thread_threshold_bytes``, message structure,
    and cumulative attachment byte limits synchronously BEFORE copying or offloading. When the cumulative size of
    mutable ``bytearray`` / ``memoryview`` buffers reaches ``to_thread_threshold_bytes``, materializes them to
    immutable ``bytes`` via ``asyncio.to_thread(...)`` so the asyncio event loop is not blocked. If the calling
    coroutine is cancelled while the worker thread is copying buffers, cancellation shields and waits for the worker
    thread to finish reading source buffers before re-raising ``asyncio.CancelledError``.
    Buffer ownership invariant: callers MUST NOT concurrently mutate source ``bytearray`` / ``memoryview`` buffers
    until ``snapshot_initial_messages_async`` returns — neither from other OS threads nor from concurrent coroutines
    running on the same event loop.

    Raises:
        ValueError: If ``max_attachment_bytes`` or ``to_thread_threshold_bytes`` is not a positive ``int``, or if
            ``messages`` fails validation or exceeds ``max_attachment_bytes`` per :func:`validate_initial_messages`.
    """
    validate_positive_int(to_thread_threshold_bytes, label='to_thread_threshold_bytes')
    mutable_buffers = _inspect_initial_messages(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        collect_mutable=True,
    )

    total_mutable_bytes = sum(_buffer_nbytes(buf) for buf in mutable_buffers.values())
    frozen_buffers: dict[int, bytes] | None = None
    if mutable_buffers and total_mutable_bytes >= to_thread_threshold_bytes:
        frozen_buffers = await _freeze_mutable_buffers_async(list(mutable_buffers.items()))

    return _snapshot_messages(messages, frozen_buffers=frozen_buffers)


class Task(BaseModel):
    """
    A single agent task.

    CONTRACT: ``initial_messages`` is the non-empty, immutable starting conversation snapshot — validated and
    deep-snapshotted per the :func:`validate_initial_messages` contract at construction and never mutated by the
    runtime. ``postcondition``, when set, must be a synchronous or async callable or a
    :class:`~det_spine.domain.PostconditionSpec` returning ``(ok, note)`` (validated fail-fast at construction
    while preserving object identity). ``postcondition_name`` may only be set alongside ``postcondition`` and
    must not conflict with ``PostconditionSpec.name``. ``metadata`` follows a shallow-immutability contract: the
    top-level mapping is copied at construction and exposed to tools/resolvers via ``MappingProxyType``; host
    applications must not mutate nested mutable objects during a run. ``metadata`` is never serialized to JSONL
    ``Trace`` files.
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
