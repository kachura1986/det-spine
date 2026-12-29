import asyncio
import copy
import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, overload

from .._utils import validate_positive_int

_PERCENT_HEX_RE: Final = re.compile(r'%[0-9a-fA-F]{2}')
_HEX_DIGITS: Final = frozenset('0123456789abcdefABCDEF')
_ASCII_WHITESPACE_CHARS: Final = frozenset(' \t\n\r\f\v')
_ASCII_WHITESPACE_BYTES: Final = frozenset((0x20, 0x09, 0x0A, 0x0D, 0x0C, 0x0B))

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


def _count_trailing_base64_padding(text: str, start: int, end: int) -> int:
    """Count up to two trailing Base64 ``'='`` padding markers (literal or percent-encoded), skipping ASCII whitespace."""
    pad_count = 0
    idx = end - 1
    while idx >= start and pad_count < 2:
        ch = text[idx]
        if ch in _ASCII_WHITESPACE_CHARS:
            idx -= 1
            continue
        if ch == '=':
            pad_count += 1
            idx -= 1
            continue
        if (
                idx - 2 >= start
                and text[idx - 2] == '%'
                and text[idx - 1] in _HEX_DIGITS
                and ch in _HEX_DIGITS
        ):
            decoded_byte = int(text[idx - 1: idx + 1], 16)
            if decoded_byte in _ASCII_WHITESPACE_BYTES:
                idx -= 3
                continue
            if decoded_byte == 0x3D:
                pad_count += 1
                idx -= 3
                continue
        break
    return pad_count


def _estimate_data_uri_bytes(url: str) -> int:
    """
    Return the decoded byte length of an inline ``data:`` URI in O(n) time and O(1) extra memory.

    CONTRACT: for ``;base64,`` payloads, strips all 6 ASCII whitespace kinds (literal and percent-encoded) and
    subtracts at most two trailing ``'='`` / ``%3D`` padding characters from the right edge so non-final or
    excessive padding characters can never underestimate decoded size. For non-Base64 text payloads, preserves
    trailing payload whitespace and accounts for UTF-8 multibyte characters and ``%XX`` escapes.

    Raises:
        ValueError: If a ``data:`` URI is missing the required ``','`` payload separator.
    """
    stripped = url.lstrip()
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
        non_ws_chars = payload_len - ws_count
        if stripped.find('%', payload_start, payload_end) != -1:
            for match in _PERCENT_HEX_RE.finditer(stripped, payload_start, payload_end):
                decoded_byte = int(match.group(0)[1:], 16)
                if decoded_byte in _ASCII_WHITESPACE_BYTES:
                    non_ws_chars -= 3
                else:
                    non_ws_chars -= 2
        trailing_pad = _count_trailing_base64_padding(stripped, payload_start, payload_end)
        data_chars = max(0, non_ws_chars - trailing_pad)
        return (data_chars * 3) // 4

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


def _project_user_content_item_for_sizing(item: Any) -> dict[str, Any]:
    """Project a validated multimodal user content item into the dict shape expected by context sizing helpers."""
    if isinstance(item, str):
        return {'type': 'text', 'text': item}

    if _is_native_multimodal_item(item):
        return {'type': type(item).__name__}

    if isinstance(item, Mapping):
        kind, value = parse_user_content_mapping(item)
        if kind == 'text':
            return {'type': 'text', 'text': value}
        return {'type': 'image_url'}

    raise AssertionError(f'Unexpected user content item of type {type(item).__name__!r}.')


def project_initial_messages_for_sizing(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_attachment_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """
    Validate ``messages`` and project them into canonical sizing dicts without copying buffers or hashing payloads.

    CONTRACT: SDK-free single source of truth for pre-flight context sizing. Validates message structure and
    optional ``max_attachment_bytes`` via :func:`_inspect_initial_messages` (``collect_mutable=False``) without
    deep-copying binary buffers or computing SHA-256 digests. Projects strings, lists/tuples, OpenAI-style
    ``'text'`` / ``'image_url'`` mappings, and native PydanticAI ``ImageUrl`` / ``BinaryContent`` instances
    (detected via :func:`_is_native_multimodal_item` without importing ``pydantic_ai``) into the exact dict
    layout expected by ``estimate_message_size()`` and ``count_message_multimodal_parts()``.

    Raises:
        ValueError: If ``max_attachment_bytes`` is invalid or ``messages`` fails structural or byte-limit
            validation per :func:`validate_initial_messages`.
    """
    _inspect_initial_messages(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        collect_mutable=False,
    )

    projected: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get('role')
        content = msg.get('content')
        if role == 'assistant':
            projected.append({
                'role': 'assistant',
                'content': content or '',
            })
            continue

        if content is None:
            projected_content: str | list[dict[str, Any]] = ''
        elif isinstance(content, str):
            projected_content = content
        else:
            projected_content = [_project_user_content_item_for_sizing(item) for item in content]

        projected.append({
            'role': 'user',
            'content': projected_content,
        })

    return projected


def _deep_snapshot(
        value: Any,
        *,
        _frozen_buffers: Mapping[int, bytes] | None = None,
        _defer_buffers: Mapping[int, bytearray | memoryview] | None = None,
) -> Any:
    """Recursively snapshot nested containers, freezing (or deferring) ``bytearray``/``memoryview`` and rejecting cycles."""
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value

    memo: dict[int, Any] = {}
    active: set[int] = set()

    def _clone(current: Any) -> Any:
        if current is None or isinstance(current, (str, bytes, int, float, bool)):
            return current

        if isinstance(current, (bytearray, memoryview)):
            if _defer_buffers is not None and id(current) in _defer_buffers:
                return current
            if _frozen_buffers is not None and id(current) in _frozen_buffers:
                return _frozen_buffers[id(current)]
            return current.tobytes() if isinstance(current, memoryview) else bytes(current)

        obj_id = id(current)
        if obj_id in active:
            raise ValueError('initial_messages contains unsupported cyclic structure.')
        if obj_id in memo:
            return memo[obj_id]

        if isinstance(current, Mapping):
            copied_dict: dict[Any, Any] = {}
            memo[obj_id] = copied_dict
            active.add(obj_id)
            try:
                for key, item in current.items():
                    copied_dict[_clone(key)] = _clone(item)
            finally:
                active.remove(obj_id)
            return copied_dict

        current_type = type(current)
        if current_type is list:
            copied_list: list[Any] = []
            memo[obj_id] = copied_list
            active.add(obj_id)
            try:
                copied_list.extend(_clone(item) for item in current)
            finally:
                active.remove(obj_id)
            return copied_list

        if current_type in (tuple, set, frozenset):
            active.add(obj_id)
            try:
                copied_collection = current_type(_clone(item) for item in current)
            finally:
                active.remove(obj_id)
            memo[obj_id] = copied_collection
            return copied_collection

        deepcopy_memo = {**memo, **_defer_buffers} if _defer_buffers else memo
        try:
            return copy.deepcopy(current, deepcopy_memo)
        except RecursionError as exc:
            raise ValueError('initial_messages contains unsupported cyclic structure.') from exc

    return _clone(value)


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
        raise AssertionError(f'Unexpected native multimodal item: {cls_name!r}')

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


def _collect_offload_buffers(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_attachment_bytes: int | None,
        to_thread_threshold_bytes: int,
) -> dict[int, bytearray | memoryview] | None:
    """Validate ``messages`` and return mutable buffers iff their cumulative size reaches ``to_thread_threshold_bytes``."""
    validate_positive_int(to_thread_threshold_bytes, label='to_thread_threshold_bytes')
    mutable_buffers = _inspect_initial_messages(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        collect_mutable=True,
    )
    total_mutable_bytes = sum(_buffer_nbytes(buf) for buf in mutable_buffers.values())
    if mutable_buffers and total_mutable_bytes >= to_thread_threshold_bytes:
        return mutable_buffers

    return None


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


async def _freeze_mutable_buffers_async(buffers: list[tuple[int, bytearray | memoryview]]) -> dict[int, bytes]:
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
        dict_result: Any = new_dict if changed else value
        _memo[obj_id] = dict_result
        return dict_result

    value_type = type(value)
    if value_type in (list, tuple):
        new_items = [_replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value]
        seq_changed = any(new is not old for new, old in zip(new_items, value, strict=True))
        seq_result: Any = value_type(new_items) if seq_changed else value
        _memo[obj_id] = seq_result
        return seq_result

    if value_type in (set, frozenset):
        col_result = value_type(
            _replace_frozen_buffers(item, frozen_buffers, _memo=_memo) for item in value
        )
        _memo[obj_id] = col_result
        return col_result

    return value


@dataclasses.dataclass(frozen=True, slots=True)
class StagedMessagesSnapshot:
    """
    Two-phase initial-message snapshot produced by :func:`stage_initial_messages`.

    CONTRACT: ``messages`` has all non-binary containers and ``vendor_metadata`` deep-snapshotted synchronously.
    ``deferred_buffers`` is empty when mutable buffers were frozen synchronously, or holds all mutable
    ``bytearray`` / ``memoryview`` buffers awaiting worker-thread materialization in :meth:`finalize_async`
    (see :func:`snapshot_initial_messages_async` for offload-threshold, GIL, cancellation-drain, and
    buffer-ownership invariants).
    """

    messages: list[dict[str, Any]]
    deferred_buffers: tuple[tuple[int, bytearray | memoryview], ...] = ()

    async def finalize_async(self) -> list[dict[str, Any]]:
        """Freeze any deferred mutable buffers via ``asyncio.to_thread()`` and return final history."""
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
    Synchronously validate and deep-snapshot non-binary message structures for two-phase buffer freezing.

    CONTRACT: used by synchronous entrypoints such as :meth:`~det_spine.service.AgentService.stream` to validate
    inputs per :func:`validate_initial_messages` and fix all non-binary containers (message dicts, multimodal
    mappings/lists, ``vendor_metadata``) immediately. Follows the offload-threshold, worker-thread/GIL,
    cancellation-drain, and buffer-ownership invariants of :func:`snapshot_initial_messages_async`, except that
    offloaded mutable buffers (including smaller ones in the same payload) are deferred to
    :meth:`StagedMessagesSnapshot.finalize_async` — callers MUST NOT mutate those source buffers until
    :meth:`StagedMessagesSnapshot.finalize_async` completes.

    Raises:
        ValueError: If ``max_attachment_bytes`` or ``to_thread_threshold_bytes`` is not a positive ``int``, or if
            ``messages`` fails validation or exceeds ``max_attachment_bytes`` per :func:`validate_initial_messages`.
    """
    offload_buffers = _collect_offload_buffers(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        to_thread_threshold_bytes=to_thread_threshold_bytes,
    )
    if offload_buffers is not None:
        staged = _snapshot_messages(messages, defer_buffers=offload_buffers)
        return StagedMessagesSnapshot(
            messages=staged,
            deferred_buffers=tuple(offload_buffers.items()),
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

    CONTRACT: single source of truth for starting-message structure, multimodal item acceptance, pre-copy attachment
    byte accounting, and synchronous snapshotting. Requires a non-empty sequence of mappings with ``role`` in
    ``('user', 'assistant')``, ``content`` of type ``str | None`` for assistant messages, and ``str | None`` or a
    valid multimodal sequence (``str``, OpenAI-style ``'text'`` / ``'image_url'`` mappings per
    :func:`parse_user_content_mapping`, or native ``pydantic_ai.messages.ImageUrl`` / ``BinaryContent`` instances;
    rejecting raw ``bytes``/``bytearray``/``memoryview``, scalars, and bare mappings) for user messages. Inline
    ``data:`` URIs in ``image_url`` / ``ImageUrl`` must include a ``','`` payload separator (malformed ``data:`` URIs
    raise ``ValueError``). When ``max_attachment_bytes`` is not ``None``, enforces a cumulative byte ceiling across
    all ``BinaryContent`` buffers (``data.nbytes`` for ``memoryview``; ``len(data)`` for ``bytes``/``bytearray``) and
    decoded inline ``data:`` URIs (computed in O(n) time and O(1) extra memory without allocating a decoded buffer
    for ``;base64,`` payloads; external ``http(s)://`` URLs are not counted) BEFORE any copying occurs. When
    ``snapshot=True`` (default), returns a deep-snapshotted copy of nested multimodal lists, mappings,
    ``vendor_metadata``, and mutable binary buffers (``bytearray`` / ``memoryview`` frozen to ``bytes``; zero-copy
    fast path for immutable ``bytes`` on ``BinaryContent`` without ``vendor_metadata`` skips ``copy.deepcopy``),
    rejecting cyclic structures fail-fast. When ``snapshot=False``, validates message structure and attachment byte
    limits in place without copying and returns ``None``.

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
    Validate and deep-snapshot starting conversation history, offloading mutable buffer copies when cumulative size
    reaches ``to_thread_threshold_bytes``.

    CONTRACT: single source of truth for async mutable-buffer offloading and buffer-ownership invariants. Validates
    ``to_thread_threshold_bytes``, message structure, and ``max_attachment_bytes`` synchronously per
    :func:`validate_initial_messages` BEFORE copying or offloading. When the cumulative size of all mutable
    ``bytearray`` / ``memoryview`` buffers is below ``to_thread_threshold_bytes``, all mutable buffers are frozen
    synchronously; once the cumulative size reaches ``to_thread_threshold_bytes`` (default
    ``LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES``, 1 MiB), all of them are materialized to immutable ``bytes`` via
    ``asyncio.to_thread(...)`` so Python wrapper overhead runs off the current event-loop step (note: in standard
    CPython with the GIL, ``bytes(bytearray)`` / ``memoryview.tobytes()`` still holds the GIL during the C memory copy;
    under the default ``<= 20 MiB`` cap this takes only a few milliseconds, whereas with ``max_attachment_bytes=None``
    and multi-hundred-MiB payloads under high concurrency, pass immutable ``bytes`` to use the zero-copy fast path).
    If the calling coroutine is cancelled while the worker thread is copying buffers, ``asyncio.shield`` waits for the
    worker thread to finish reading source buffers before re-raising ``asyncio.CancelledError``. Buffer ownership
    invariant: callers MUST NOT concurrently mutate source ``bytearray`` / ``memoryview`` buffers until
    ``snapshot_initial_messages_async`` returns — neither from other OS threads nor from concurrent coroutines running
    on the same event loop.

    Raises:
        ValueError: If ``max_attachment_bytes`` or ``to_thread_threshold_bytes`` is not a positive ``int``, or if
            ``messages`` fails validation or exceeds ``max_attachment_bytes`` per :func:`validate_initial_messages`.
    """
    offload_buffers = _collect_offload_buffers(
        messages,
        max_attachment_bytes=max_attachment_bytes,
        to_thread_threshold_bytes=to_thread_threshold_bytes,
    )
    frozen_buffers = (
        await _freeze_mutable_buffers_async(list(offload_buffers.items()))
        if offload_buffers is not None
        else None
    )

    return _snapshot_messages(messages, frozen_buffers=frozen_buffers)
