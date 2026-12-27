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
    ContextOverflow,
    estimate_message_size,
    prepare_context,
)
from ...tools.truncation import truncate_for_model
from .adaptation import _is_retry_part, is_discarded_model_response, messages_to_canonical_history
from .instructions import _preserve_system_prompt_parts


def _has_turn_content(message: ModelMessage) -> bool:
    """Return True if ``message`` carries conversational content beyond standalone system prompts."""
    if isinstance(message, ModelResponse):
        return True

    if isinstance(message, ModelRequest):
        return any(not isinstance(part, SystemPromptPart) for part in message.parts)

    return True


def _is_user_turn_boundary(message: ModelMessage) -> bool:
    """Return True if ``message`` opens a new user turn (excluding tool-return or retry continuations)."""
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
    Partition ``messages`` into indivisible contiguous index spans ``(start, end)``.

    CONTRACT:
    - Every ``ModelRequest`` containing a ``UserPromptPart`` (without tool returns or retry parts)
      starts a new turn once the current group holds non-system content.
    - All messages sharing a non-empty ``tool_call_id`` (``ToolCallPart``, ``ToolReturnPart``,
      ``RetryPromptPart``, or ``RetryFeedbackPart``) are merged into a single contiguous span so
      tool call/return pairs are never broken, even when non-adjacent.
    - Output-validation ``RetryPromptPart`` / ``RetryFeedbackPart`` without ``tool_call_id`` and
      active incomplete tool cycles stay attached to the trailing turn.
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
    Attach a non-empty ``tail_observation`` as a trailing ``UserPromptPart`` on the active group.

    CONTRACT: does not mutate input ``ModelMessage`` objects; idempotent when the active trailing
    ``ModelRequest`` already ends with an identical ``UserPromptPart``.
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
    Trim oversized ``ToolReturnPart`` payloads to ``limits.per_tool_msg_limit`` without mutating input.

    CONTRACT: trims ``str`` payloads exceeding ``limits.per_tool_msg_limit`` structurally via
    ``truncate_for_model`` when the stripped string parses as a JSON object or array (preserving valid JSON and
    staying idempotent in O(1) on already-trimmed ``ModelMessage`` lists; when ``tool_trim_cache`` is supplied,
    results for exact ``str`` payloads are memoized by ``(id(raw_str), limit)`` with a strong reference to
    ``raw_str`` verified via ``is``, so subsequent steps inside ``Agent.run()`` reuse the trimmed string in O(1)
    without re-running ``json.loads`` — keep ``tool_trim_cache`` strictly per-run so oversized tool outputs are not
    pinned in memory after the run completes), falling back to ``truncate_text`` (2/3 head + 1/3 tail within
    ``limits.per_tool_msg_limit``) for non-JSON or excessively nested strings, and serializes oversized ``dict`` /
    ``list`` payloads via ``truncate_for_model`` (leaving small structured payloads untouched); all other message
    and part types are returned unchanged.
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
) -> tuple[list[ModelMessage], list[dict[str, Any]], int, int]:
    """
    Trim ``ModelMessage`` groups under ``history_budget_chars`` and ``limits.max_messages``.

    CONTRACT: drops or keeps only whole indivisible groups of original ``ModelMessage`` objects; never reconstructs
    ``ModelMessage`` from canonical dicts and never splits a turn or tool pair. Oversized ``str``, ``dict``, and
    ``list`` ``ToolReturnPart`` payloads are trimmed on copies to ``limits.per_tool_msg_limit`` before sizing, and an
    optional ``tail_observation`` is attached to the trailing active group before sizing so its weight is budgeted
    honestly. Hard-pins only the active (latest) turn. Soft-pins group 0: retains the initial turn ahead of middle
    turns while budget permits, but drops it cleanly before raising ``ContextOverflow`` when the mandatory active turn
    leaves insufficient room. Extends with a continuous recent tail (``break`` on first non-fitting group). Idempotent:
    repeating on the returned list yields an equal list with ``dropped_msgs == 0``.

    Returns:
        Tuple ``(trimmed_messages, canonical_messages, dropped_msgs, window_chars)`` where ``canonical_messages`` is
        the canonical projection of ``trimmed_messages`` assembled without a redundant pass, ``dropped_msgs`` is the
        total number of canonical messages across omitted groups, and ``window_chars`` is the cumulative estimated
        character size of ``canonical_messages``.

    Raises:
        ContextOverflow: If the hard-pinned active turn alone exceeds ``limits.max_messages`` or
            ``history_budget_chars``.
    """
    if not messages and (tail_observation is None or not tail_observation.strip()):
        return [], [], 0, 0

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
    for group in groups:
        group_canonical = messages_to_canonical_history(group, binary_hash_cache=hash_cache)
        char_size = sum(estimate_message_size(m, limits=limits) for m in group_canonical)
        group_canonicals.append(group_canonical)
        group_stats.append((len(group_canonical), char_size))

    pinned_idx: set[int] = {len(groups) - 1}

    pinned_msgs = sum(group_stats[i][0] for i in pinned_idx)
    pinned_chars = sum(group_stats[i][1] for i in pinned_idx)

    if pinned_msgs > max_messages:
        raise ContextOverflow('pinned_turns_too_many', 'Pinned turns exceed message limit')

    if pinned_chars > history_budget_chars:
        raise ContextOverflow('pinned_turns_too_large', 'Mandatory turns exceed budget')

    keep: set[int] = set(pinned_idx)
    kept_msgs = pinned_msgs
    kept_chars = pinned_chars

    # Soft-pin group 0: retain the initial turn while budget allows, but drop it before ContextOverflow
    if 0 not in keep:
        g0_msgs, g0_chars = group_stats[0]
        if kept_msgs + g0_msgs <= max_messages and kept_chars + g0_chars <= history_budget_chars:
            keep.add(0)
            kept_msgs += g0_msgs
            kept_chars += g0_chars

    # Extend with a continuous recent tail; ``break`` avoids gaps in recent reasoning
    for idx in range(len(groups) - 2, 0, -1):
        if idx in keep:
            continue
        group_msgs, group_chars = group_stats[idx]
        if kept_msgs + group_msgs > max_messages:
            break
        if kept_chars + group_chars > history_budget_chars:
            break
        keep.add(idx)
        kept_chars += group_chars
        kept_msgs += group_msgs

    trimmed: list[ModelMessage] = []
    canonical: list[dict[str, Any]] = []
    for idx in sorted(keep):
        trimmed.extend(groups[idx])
        canonical.extend(group_canonicals[idx])

    dropped_msgs = sum(group_stats[i][0] for i in range(len(groups)) if i not in keep)
    preserved = _preserve_system_prompt_parts(normalized, trimmed)
    if len(preserved) != len(trimmed):
        canonical = messages_to_canonical_history(preserved, binary_hash_cache=hash_cache)
        kept_chars = sum(estimate_message_size(m, limits=limits) for m in canonical)
    return preserved, canonical, dropped_msgs, kept_chars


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
    Safely trim PydanticAI ``ModelMessage`` history to fit ``det_spine`` context limits.

    CONTRACT: pure and idempotent (``trim(trim(history)) == trim(history)``). Thin wrapper over
    :func:`_trim_model_messages_with_budget` that filters out discarded placeholder responses first (see
    :func:`_trim_model_messages_with_budget` for the trimming algorithm, :func:`prepare_model_history` for
    parameters, and :meth:`~det_spine.runtime.instrumentation.InstrumentedModel._prepare_step_context` for the
    ``system_hash`` invariance contract governing ``warning`` vs. ``tail_observation``).

    Returns:
        Trimmed list of original ``ModelMessage`` objects.

    Raises:
        ValueError: If ``tool_schema_chars`` is negative or not a strict ``int``.
        ContextOverflow: If the system prompt, visible tool schemas, or hard-pinned turns exceed the context budget.
    """
    _, history_budget = prepare_context(
        system_prompt,
        warning,
        limits=limits,
        tool_schema_chars=tool_schema_chars,
    )
    filtered = [m for m in messages if not is_discarded_model_response(m)]

    trimmed, _, _, _ = _trim_model_messages_with_budget(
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
    Trim ``ModelMessage`` history and build the matching ``AgentContextWindow`` in one pass.

    CONTRACT: single source of truth for ``runtime``. ``AgentContextWindow.messages`` matches
    ``messages_to_canonical_history(trimmed_messages)`` while reusing the canonical per-group projections built
    during trimming; text answers rejected by ``output_validator`` remain in ``trimmed_messages`` (kept for the
    PydanticAI retry context) but are excluded from the canonical projection, so ``len(context_window.messages)``
    (``window_msgs``) can differ from ``len(trimmed_messages)`` in either direction — smaller when rejected answers
    are excluded on a postcondition retry, or larger when a single ``ModelRequest`` carrying multiple
    ``ToolReturnPart`` items expands into separate canonical ``role='tool'`` entries.

    Args:
        messages: Original PydanticAI message history.
        system_prompt: Task-level system prompt.
        warning: Optional suffix appended to system instructions (see
            :meth:`~det_spine.runtime.instrumentation.InstrumentedModel._prepare_step_context` for why regular-step
            budget warnings use ``tail_observation`` instead to keep ``system_hash`` invariant).
        tail_observation: Optional trailing ``[observation]`` attached to the active turn as a ``UserPromptPart``
            without mutating ``system_prompt`` or ``system_hash`` (see
            :meth:`~det_spine.runtime.instrumentation.InstrumentedModel._prepare_step_context`).
        limits: Context window and trimming limits.
        tool_schema_chars: Non-negative character weight of visible tool JSON schemas sent on this call.
        binary_hash_cache: Optional per-run memoization dict for immutable ``BinaryContent`` SHA-256 digests
            (see :func:`messages_to_canonical_history` for strong-reference and per-run lifetime semantics).
        tool_trim_cache: Optional per-run memoization dict for oversized ``str`` ``ToolReturnPart`` trim results
            keyed by ``(id(raw_str), limit)`` (see :func:`_truncate_tool_return_parts` for strong-reference and
            per-run lifetime semantics).

    Returns:
        Tuple ``(trimmed_messages, context_window)``.

    Raises:
        ValueError: If ``tool_schema_chars`` is negative or not a strict ``int``.
        ContextOverflow: If the system prompt, visible tool schemas, or hard-pinned turns exceed the context budget.
    """
    effective_system, history_budget = prepare_context(
        system_prompt,
        warning,
        limits=limits,
        tool_schema_chars=tool_schema_chars,
    )
    filtered = [m for m in messages if not is_discarded_model_response(m)]
    trimmed, canonical, dropped_msgs, window_chars = _trim_model_messages_with_budget(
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
    )
