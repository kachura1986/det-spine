import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)

from ..._utils import truncate_text
from ...context.context_window import (
    DEFAULT_CONTEXT_LIMITS,
    AgentContextWindow,
    ContextLimits,
    count_message_multimodal_parts,
    estimate_message_size,
    prepare_context,
    select_context_groups,
)
from ...tools.truncation import truncate_for_model
from .adaptation import _is_retry_part, is_discarded_model_response, messages_to_canonical_history
from .instructions import _preserve_system_prompt_parts


def _has_turn_content(message: ModelMessage) -> bool:
    """Return True if `message` carries conversational content beyond standalone system prompts."""
    if isinstance(message, ModelResponse):
        return True

    if isinstance(message, ModelRequest):
        return any(not isinstance(part, SystemPromptPart) for part in message.parts)

    return True


def _is_user_turn_boundary(message: ModelMessage) -> bool:
    """Return True if `message` opens a new user turn (excluding tool-return or retry continuations)."""
    if not isinstance(message, ModelRequest):
        return False

    has_user_prompt = False
    for part in message.parts:
        if isinstance(part, ToolReturnPart) or _is_retry_part(part):
            return False
        if isinstance(part, UserPromptPart):
            has_user_prompt = True

    return has_user_prompt


def _group_model_messages(messages: Sequence[ModelMessage]) -> list[tuple[int, int]]:
    """
    Partition `messages` into indivisible contiguous index spans `(start, end)`.
    Each user-turn boundary starts a new group; all messages sharing a non-empty `tool_call_id`
    merge into one span so tool call/return pairs are never split.
    """
    n = len(messages)
    if n == 0:
        return []

    preliminary: list[tuple[int, int]] = []
    start = 0
    current_has_content = False

    for idx, msg in enumerate(messages):
        if _is_user_turn_boundary(msg) and current_has_content:
            preliminary.append((start, idx - 1))
            start = idx
            current_has_content = False

        if _has_turn_content(msg):
            current_has_content = True

    preliminary.append((start, n - 1))

    id_spans: dict[str, tuple[int, int]] = {}
    for idx, msg in enumerate(messages):
        for part in getattr(msg, 'parts', ()):
            call_id = getattr(part, 'tool_call_id', None)
            if isinstance(call_id, str) and call_id.strip():
                if call_id in id_spans:
                    lo, hi = id_spans[call_id]
                    id_spans[call_id] = (min(lo, idx), max(hi, idx))
                else:
                    id_spans[call_id] = (idx, idx)

    if not id_spans:
        return preliminary

    all_spans = sorted([*preliminary, *id_spans.values()])
    merged: list[tuple[int, int]] = []
    for lo, hi in all_spans:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))

    return merged


def _attach_tail_observation(
        groups: list[list[ModelMessage]],
        tail_observation: str | None,
) -> list[list[ModelMessage]]:
    """
    Attach a non-empty `tail_observation` as a trailing `UserPromptPart` on the active group.
    Does not mutate input messages; idempotent when the trailing part already matches.
    """
    if tail_observation is None or not tail_observation.strip():
        return groups

    obs = tail_observation.strip()
    if not groups:
        return [[ModelRequest(parts=[UserPromptPart(content=obs)])]]

    last_group = list(groups[-1])
    last_msg = last_group[-1]
    if isinstance(last_msg, ModelRequest):
        if (
                last_msg.parts
                and isinstance(last_msg.parts[-1], UserPromptPart)
                and last_msg.parts[-1].content == obs
        ):
            return groups
        last_group[-1] = replace(last_msg, parts=[*last_msg.parts, UserPromptPart(content=obs)])
    else:
        last_group.append(ModelRequest(parts=[UserPromptPart(content=obs)]))

    return [*groups[:-1], last_group]


def _truncate_tool_return_parts(
        message: ModelMessage,
        *,
        limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        tool_trim_cache: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> ModelMessage:
    """
    Trim oversized `ToolReturnPart` payloads to `limits.per_tool_msg_limit` without mutating input.
    `str` payloads trim via `truncate_for_model` for JSON or `truncate_text` otherwise (memoized in
    `tool_trim_cache` by `(id(raw_str), limit)` with a strong reference — keep it strictly per-run);
    `dict`/`list` payloads serialize-trim only when exceeding the limit.
    """
    if not isinstance(message, ModelRequest):
        return message

    limit = limits.per_tool_msg_limit
    changed = False
    new_parts: list[Any] = []

    for part in message.parts:
        if not isinstance(part, ToolReturnPart):
            new_parts.append(part)
            continue
        tool_part = cast(ToolReturnPart, part)
        if isinstance(tool_part.content, str) and len(tool_part.content) > limit:
            raw_str = tool_part.content
            trimmed_content: str | None = None
            if tool_trim_cache is not None and type(raw_str) is str:
                cached = tool_trim_cache.get((id(raw_str), limit))
                if cached is not None and cached[0] is raw_str:
                    trimmed_content = cached[1]
            if trimmed_content is None:
                stripped = raw_str.lstrip()
                if stripped.startswith(('{', '[')):
                    try:
                        parsed = json.loads(stripped)
                    except (ValueError, RecursionError):
                        parsed = None
                    if isinstance(parsed, (dict, list)):
                        trimmed_content, _ = truncate_for_model(parsed, limit)
                if trimmed_content is None:
                    trimmed_content = truncate_text(raw_str, limit)
                if tool_trim_cache is not None and type(raw_str) is str:
                    tool_trim_cache[(id(raw_str), limit)] = (raw_str, trimmed_content)
            new_parts.append(replace(tool_part, content=trimmed_content))
            changed = True
        elif isinstance(tool_part.content, (dict, list)):
            serialized, was_truncated = truncate_for_model(tool_part.content, limit)
            if was_truncated:
                new_parts.append(replace(tool_part, content=serialized))
                changed = True
            else:
                new_parts.append(tool_part)
        else:
            new_parts.append(tool_part)

    if not changed:
        return message

    return replace(message, parts=new_parts)


def _trim_model_messages_with_budget(
        messages: Sequence[ModelMessage],
        *,
        history_budget_chars: int,
        tail_observation: str | None = None,
        limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
        tool_trim_cache: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> tuple[list[ModelMessage], list[dict[str, Any]], int, int, int]:
    """
    Trim `ModelMessage` groups under `history_budget_chars` and `limits.max_messages`.
    Drops or keeps only whole indivisible groups of original messages; hard-pins the active turn,
    soft-pins group 0 while budget permits, extends with a continuous recent tail. Idempotent.
    Returns `(trimmed_messages, canonical_messages, dropped_msgs, window_chars, multimodal_parts)`.
    """
    if not messages and (tail_observation is None or not tail_observation.strip()):
        return [], [], 0, 0, 0

    max_messages = limits.max_messages
    hash_cache = binary_hash_cache if binary_hash_cache is not None else {}
    normalized = [
        _truncate_tool_return_parts(msg, limits=limits, tool_trim_cache=tool_trim_cache)
        for msg in messages
    ]
    spans = _group_model_messages(normalized)
    groups: list[list[ModelMessage]] = [list(normalized[lo:hi + 1]) for lo, hi in spans]
    groups = _attach_tail_observation(groups, tail_observation)

    # Measure each group using its canonical representation and context_window.py sizing rules
    group_canonicals: list[list[dict[str, Any]]] = []
    group_stats: list[tuple[int, int]] = []
    group_multimodal: list[int] = []
    for group in groups:
        group_canonical = messages_to_canonical_history(group, binary_hash_cache=hash_cache)
        char_size = sum(estimate_message_size(m, limits=limits) for m in group_canonical)
        mm_parts = sum(count_message_multimodal_parts(m) for m in group_canonical)
        group_canonicals.append(group_canonical)
        group_stats.append((len(group_canonical), char_size))
        group_multimodal.append(mm_parts)

    keep = select_context_groups(
        group_stats,
        max_messages=max_messages,
        history_budget_chars=history_budget_chars,
    )

    trimmed: list[ModelMessage] = []
    canonical: list[dict[str, Any]] = []
    for idx in sorted(keep):
        trimmed.extend(groups[idx])
        canonical.extend(group_canonicals[idx])

    dropped_msgs = sum(group_stats[i][0] for i in range(len(groups)) if i not in keep)
    kept_chars = sum(group_stats[idx][1] for idx in keep)
    kept_multimodal = sum(group_multimodal[idx] for idx in keep)
    preserved = _preserve_system_prompt_parts(normalized, trimmed)
    if len(preserved) != len(trimmed):
        canonical = messages_to_canonical_history(preserved, binary_hash_cache=hash_cache)
        kept_chars = sum(estimate_message_size(m, limits=limits) for m in canonical)
        kept_multimodal = sum(count_message_multimodal_parts(m) for m in canonical)
    return preserved, canonical, dropped_msgs, kept_chars, kept_multimodal


def trim_model_messages(
        messages: Sequence[ModelMessage],
        *,
        system_prompt: str,
        warning: str | None = None,
        tail_observation: str | None = None,
        limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        tool_schema_chars: int = 0,
) -> list[ModelMessage]:
    """
    Safely trim PydanticAI `ModelMessage` history to fit `det_spine` context limits.
    Pure and idempotent wrapper over `_trim_model_messages_with_budget` that first filters out
    discarded placeholder responses; raises `ContextOverflow` when mandatory context cannot fit.
    """
    _, history_budget = prepare_context(
        system_prompt,
        warning,
        limits=limits,
        tool_schema_chars=tool_schema_chars,
    )
    filtered = [m for m in messages if not is_discarded_model_response(m)]

    trimmed, _, _, _, _ = _trim_model_messages_with_budget(
        filtered,
        history_budget_chars=history_budget,
        tail_observation=tail_observation,
        limits=limits,
    )
    return trimmed


def prepare_model_history(
        messages: Sequence[ModelMessage],
        *,
        system_prompt: str,
        warning: str | None = None,
        tail_observation: str | None = None,
        limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        tool_schema_chars: int = 0,
        binary_hash_cache: dict[int, tuple[bytes, str]] | None = None,
        tool_trim_cache: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> tuple[list[ModelMessage], AgentContextWindow]:
    """
    Trim `ModelMessage` history and build the matching `AgentContextWindow` in one pass.
    `context_window.messages` reuses the canonical per-group projections built during trimming;
    output-validation-rejected answers stay in `trimmed_messages` but are excluded from the
    canonical projection, so `len(context_window.messages)` may differ from `len(trimmed_messages)`.
    """
    effective_system, history_budget = prepare_context(
        system_prompt,
        warning,
        limits=limits,
        tool_schema_chars=tool_schema_chars,
    )
    filtered = [m for m in messages if not is_discarded_model_response(m)]
    trimmed, canonical, dropped_msgs, window_chars, multimodal_parts = _trim_model_messages_with_budget(
        filtered,
        history_budget_chars=history_budget,
        tail_observation=tail_observation,
        limits=limits,
        binary_hash_cache=binary_hash_cache,
        tool_trim_cache=tool_trim_cache,
    )

    return trimmed, AgentContextWindow(
        system=effective_system,
        messages=canonical,
        dropped_msgs=dropped_msgs,
        window_chars=window_chars,
        tool_schema_chars=tool_schema_chars,
        multimodal_parts=multimodal_parts,
    )
