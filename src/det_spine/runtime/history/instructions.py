from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart


def ensure_system_instructions(
        messages: list[ModelMessage],
        system_prompt: str,
        *,
        force: bool = False,
) -> list[ModelMessage]:
    """Guarantee ``system_prompt`` is attached to the latest ``ModelRequest``; overwrite when ``force`` is True."""
    if not system_prompt:
        return messages

    last_req_idx: int | None = None
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], ModelRequest):
            last_req_idx = idx
            break

    if last_req_idx is None:
        return [ModelRequest(parts=[], instructions=system_prompt), *messages]

    last_req = cast(ModelRequest, messages[last_req_idx])
    if not force:
        if getattr(last_req, 'instructions', None):
            return messages
        if any(isinstance(part, SystemPromptPart) and part.content.strip() for part in last_req.parts):
            return messages
    elif getattr(last_req, 'instructions', None) == system_prompt:
        return messages

    updated = list(messages)
    updated[last_req_idx] = replace(last_req, instructions=system_prompt)
    return updated


def _system_part_key(part: SystemPromptPart) -> tuple[str, Any]:
    """Return a deduplication key for ``SystemPromptPart`` based on content and dynamic ref."""
    return part.content, getattr(part, 'dynamic_ref', None)


def _preserve_system_prompt_parts(original: Sequence[ModelMessage], kept: list[ModelMessage]) -> list[ModelMessage]:
    """
    Keep the latest ``SystemPromptPart`` per distinct key without multiplying stale copies.

    CONTRACT: operates solely on part types and metadata (no string heuristics). If ``original`` contained no
    ``SystemPromptPart``, returns ``kept`` unchanged. If all ``SystemPromptPart``s lived in dropped middle turns,
    attaches the latest one to the first kept ``ModelRequest`` so system prompt metadata is preserved idempotently.
    """
    latest_sys_part: SystemPromptPart | None = None
    for msg in original:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, SystemPromptPart):
                    latest_sys_part = part

    if latest_sys_part is None:
        return kept

    # Deduplicate SystemPromptPart across kept requests, preserving the latest occurrence
    seen_keys: set[tuple[str, Any]] = set()
    deduped_reversed: list[ModelMessage] = []

    for msg in reversed(kept):
        if not isinstance(msg, ModelRequest):
            deduped_reversed.append(msg)
            continue

        if not any(isinstance(part, SystemPromptPart) for part in msg.parts):
            deduped_reversed.append(msg)
            continue

        new_parts_reversed: list[Any] = []
        changed = False
        for part in reversed(msg.parts):
            if isinstance(part, SystemPromptPart):
                key = _system_part_key(part)
                if key in seen_keys:
                    changed = True
                    continue
                seen_keys.add(key)
            new_parts_reversed.append(part)

        if not changed:
            deduped_reversed.append(msg)
            continue

        new_parts = list(reversed(new_parts_reversed))
        if new_parts or getattr(msg, 'instructions', None):
            deduped_reversed.append(replace(msg, parts=new_parts))

    result = list(reversed(deduped_reversed))

    if not seen_keys:
        for idx, msg in enumerate(result):
            if isinstance(msg, ModelRequest):
                result[idx] = replace(msg, parts=[latest_sys_part, *msg.parts])
                return result
        result.insert(0, ModelRequest(parts=[latest_sys_part]))

    return result
