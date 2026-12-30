import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)

from ..._utils import STABLE_HASH_CHARS, stable_hash
from ...domain import ToolCall, parse_user_content_mapping, validate_initial_messages
from .._internal import _DISCARDED_RESPONSE_FLAG


def is_discarded_model_response(message: ModelMessage) -> bool:
    """Return True if `message` is a placeholder response discarded before `output_validator`."""
    if not isinstance(message, ModelResponse):
        return False
    details = getattr(message, 'provider_details', None)

    return isinstance(details, Mapping) and details.get(_DISCARDED_RESPONSE_FLAG) is True


def _is_retry_part(part: Any) -> bool:
    """Return True if `part` represents a PydanticAI retry or retry feedback part."""
    return isinstance(part, (RetryPromptPart, RetryFeedbackPart))


def _retry_part_content(part: Any) -> str:
    """Extract text content from a retry or retry-feedback part."""
    model_response = getattr(part, 'model_response', None)
    if callable(model_response):
        rendered = model_response()
        return rendered if isinstance(rendered, str) else str(rendered)

    return str(getattr(part, 'content', '') or '')


def _has_output_validation_retry(message: ModelMessage) -> bool:
    """Return True if `message` carries an output-validation retry part (excludes tool-argument retries)."""
    if not isinstance(message, ModelRequest):
        return False

    return any(_is_retry_part(part) and not getattr(part, 'tool_name', None) for part in message.parts)


def _is_rejected_text_response(messages: Sequence[ModelMessage], index: int) -> bool:
    """Return True if `messages[index]` is a text-only response rejected by output validation."""
    msg = messages[index]
    if not isinstance(msg, ModelResponse):
        return False
    if any(isinstance(part, ToolCallPart) for part in msg.parts):
        return False
    if not any(isinstance(part, TextPart) for part in msg.parts):
        return False

    return index + 1 < len(messages) and _has_output_validation_retry(messages[index + 1])


def _adapt_user_content_item(item: Any) -> UserContent:
    """Convert a single user message content item into a PydanticAI `UserContent` value."""
    if isinstance(item, (str, ImageUrl, BinaryContent)):
        return item

    if isinstance(item, Mapping):
        kind, value = parse_user_content_mapping(item)
        if kind == 'text':
            return value

        return ImageUrl(url=value)

    raise ValueError(
        f"Unsupported user content item of type {type(item).__name__!r}; "
        "expected str, 'text'/'image_url' mapping, ImageUrl, or BinaryContent."
    )


def _adapt_user_content(raw_content: Any) -> str | Sequence[UserContent]:
    """Convert canonical user `content` (str or OpenAI-style multimodal list) to `UserPromptPart` content."""
    if raw_content is None:
        return ''

    if isinstance(raw_content, str):
        return raw_content

    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (bytes, bytearray, memoryview)):
        return [_adapt_user_content_item(item) for item in raw_content]

    raise ValueError(
        f"User message 'content' must be a str, None, or sequence of multimodal items; "
        f"got {type(raw_content).__name__}."
    )


def adapt_initial_messages(
        initial_messages: Sequence[Mapping[str, Any]],
        *,
        validate: bool = True,
) -> tuple[str | Sequence[UserContent] | None, list[ModelMessage]]:
    """
    Convert `Task.initial_messages` into `(user_prompt, message_history)` for PydanticAI.
    With `validate=True` (default) validates structure via `validate_initial_messages(snapshot=False)`;
    `validate=False` requires an already-validated non-empty history. A trailing `'user'` message is
    detached as `user_prompt`; an `'assistant'` tail yields `user_prompt=None`.
    """
    if validate:
        validate_initial_messages(initial_messages, snapshot=False)

    if initial_messages[-1].get('role') == 'user':
        raw_history = initial_messages[:-1]
        user_prompt: str | Sequence[UserContent] | None = _adapt_user_content(
            initial_messages[-1].get('content')
        )
    else:
        raw_history = initial_messages
        user_prompt = None

    converted: list[ModelMessage] = []
    for msg in raw_history:
        role = msg.get('role')
        if role == 'user':
            converted.append(ModelRequest(parts=[UserPromptPart(content=_adapt_user_content(msg.get('content')))]))
        else:
            content = str(msg.get('content') or '')
            converted.append(ModelResponse(parts=[TextPart(content=content)]))

    return user_prompt, converted


def _extract_tool_call_args(part: ToolCallPart) -> Any:
    """Extract tool call arguments as a dict when valid JSON object, or raw malformed payload otherwise."""
    raw_args = part.args
    if raw_args is None or raw_args == '':
        return {}

    if isinstance(raw_args, Mapping):
        return dict(raw_args)

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return raw_args
        return dict(parsed) if isinstance(parsed, Mapping) else parsed

    return raw_args


def tool_call_from_part(part: ToolCallPart) -> ToolCall:
    """
    Convert a PydanticAI `ToolCallPart` into a canonical `ToolCall` dict.
    Coerces non-string `tool_call_id`/`tool_name` to `''` so `Reply` construction cannot fail and
    `_audit_unmanaged_tool_calls()` terminates cleanly with `malformed_tool_call`.
    """
    return {
        'id': part.tool_call_id if isinstance(part.tool_call_id, str) else '',
        'name': part.tool_name if isinstance(part.tool_name, str) else '',
        'arguments': _extract_tool_call_args(part),
    }


def _normalize_user_content(
        content: Any,
        *,
        binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
) -> str | list[dict[str, Any]]:
    """Normalize `UserPromptPart.content` while preserving multimodal identity and size estimation."""
    if isinstance(content, str):
        return content

    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray, memoryview)):
        normalized: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                normalized.append({'type': 'text', 'text': item})
            elif isinstance(item, ImageUrl):
                normalized.append({
                    'type': 'ImageUrl',
                    'url_hash': stable_hash(item.url),
                    'media_type': getattr(item, 'media_type', None),
                })
            elif isinstance(item, BinaryContent):
                raw_bytes = (
                    item.data
                    if isinstance(item.data, (bytes, bytearray, memoryview))
                    else bytes(item.data)
                )
                byte_len = raw_bytes.nbytes if isinstance(raw_bytes, memoryview) else len(raw_bytes)
                if binary_hash_cache is not None and type(raw_bytes) is bytes:
                    buf_id = id(raw_bytes)
                    cached = binary_hash_cache.get(buf_id)
                    if cached is not None and cached[0] is raw_bytes:
                        data_hash = cached[1]
                    else:
                        data_hash = hashlib.sha256(raw_bytes).hexdigest()[:STABLE_HASH_CHARS]
                        binary_hash_cache[buf_id] = (raw_bytes, data_hash)
                else:
                    data_hash = hashlib.sha256(raw_bytes).hexdigest()[:STABLE_HASH_CHARS]
                normalized.append({
                    'type': 'BinaryContent',
                    'media_type': item.media_type,
                    'data_hash': data_hash,
                    'bytes': byte_len,
                })
            elif isinstance(item, Mapping):
                normalized.append(dict(item))
            else:
                entry: dict[str, Any] = {'type': type(item).__name__}
                url = getattr(item, 'url', None)
                if isinstance(url, str) and url:
                    entry['url_hash'] = stable_hash(url)
                normalized.append(entry)
        return normalized

    return str(content)


def messages_to_canonical_history(
        messages: Sequence[ModelMessage],
        *,
        binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
) -> list[dict[str, Any]]:
    """
    Convert PydanticAI `ModelMessage` records into canonical `det_spine` message dicts.
    Excludes system prompts, discarded placeholders, and output-validation-rejected text responses.
    With `binary_hash_cache`, SHA-256 digests of immutable `bytes` `BinaryContent` payloads are memoized
    by `id()` with a strong reference — keep the cache strictly per-run.
    """
    canonical: list[dict[str, Any]] = []

    for idx, message in enumerate(messages):
        if is_discarded_model_response(message) or _is_rejected_text_response(messages, idx):
            continue

        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart):
                    canonical.append({
                        'role': 'user',
                        'content': _normalize_user_content(
                            part.content,
                            binary_hash_cache=binary_hash_cache,
                        ),
                    })
                elif isinstance(part, ToolReturnPart):
                    canonical.append({
                        'role': 'tool',
                        'name': part.tool_name,
                        'tool_call_id': part.tool_call_id or part.tool_name,
                        'content': part.model_response_str(),
                    })
                elif _is_retry_part(part):
                    tool_name = getattr(part, 'tool_name', None)
                    content = _retry_part_content(part)
                    if tool_name:
                        tool_call_id = getattr(part, 'tool_call_id', None) or tool_name
                        canonical.append({
                            'role': 'tool',
                            'name': tool_name,
                            'tool_call_id': tool_call_id,
                            'content': content,
                        })
                    else:
                        canonical.append({
                            'role': 'user',
                            'content': content,
                        })

        elif isinstance(message, ModelResponse):
            text_chunks: list[str] = []
            tool_calls: list[ToolCall] = []

            for resp_part in message.parts:
                if isinstance(resp_part, TextPart):
                    text_chunks.append(resp_part.content)
                elif isinstance(resp_part, ToolCallPart):
                    tool_calls.append(tool_call_from_part(resp_part))

            combined_text = ''.join(text_chunks)
            if tool_calls:
                canonical.append({
                    'role': 'assistant',
                    'content': combined_text or None,
                    'tool_calls': tool_calls,
                })
            else:
                canonical.append({
                    'role': 'assistant',
                    'content': combined_text,
                })

    return canonical
