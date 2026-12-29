import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .._utils import validate_non_negative_int, validate_positive_int

# Sizes are in *characters*, not tokens: a heuristic character-based estimate, not a hard guarantee that the
# request fits the model's context. estimate_message_size counts 'content' and 'tool_calls' names/arguments,
# while prepare_context subtracts visible tool JSON schemas via tool_schema_chars.
MAX_MESSAGES = 40
MAX_ESTIMATED_CHARS = 60_000
RESERVED_OUTPUT_CHARS = 8_000
PER_TOOL_MSG_LIMIT = 4_000
MULTIMODAL_PART_WEIGHT = 1_000
CHARS_PER_TOKEN = 4.0
DEFAULT_MAX_ATTACHMENT_BYTES: Final[int] = 20 * 1024 * 1024  # 20 MiB

# Machine-readable codes of ContextOverflow are snake_case, lowercase, ASCII
_CODE_RE = re.compile(r'[a-z0-9_]+')


class ContextLimits(BaseModel):
    """Per-agent context window and history trimming limits."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    max_messages: int = Field(
        default=MAX_MESSAGES,
        gt=0,
        description="Maximum canonical messages allowed in the trimmed context window.",
    )
    max_estimated_chars: int = Field(
        default=MAX_ESTIMATED_CHARS,
        gt=0,
        description="Approximate total character budget for system prompt, tool schemas, history, and reserved output.",
    )
    reserved_output_chars: int = Field(
        default=RESERVED_OUTPUT_CHARS,
        gt=0,
        description="Character budget reserved for model output and estimation headroom.",
    )
    per_tool_msg_limit: int = Field(
        default=PER_TOOL_MSG_LIMIT,
        gt=0,
        description="Maximum characters kept per tool return message during history trimming.",
    )
    multimodal_part_weight: int = Field(
        default=MULTIMODAL_PART_WEIGHT,
        gt=0,
        description="Approximate character cost assigned to each non-text multimodal content part.",
    )
    chars_per_token: float = Field(
        default=CHARS_PER_TOKEN,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Approximate characters per token used by the pre-flight minimum input cost heuristic (defaults to 4.0 for "
            "ASCII/English; set lower, e.g. 2.5 for mixed prompts or 2 for Cyrillic/CJK workloads)."
        ),
    )
    max_attachment_bytes: int | None = Field(
        default=DEFAULT_MAX_ATTACHMENT_BYTES,
        gt=0,
        description=(
            "Cumulative byte ceiling across all binary attachments (BinaryContent buffers and decoded inline data: "
            "URIs in image_url / ImageUrl) in initial_messages for a single run; None disables the byte cap."
        ),
    )

    @field_validator('chars_per_token', mode='before')
    @classmethod
    def _reject_bool_chars_per_token(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError('chars_per_token must be a positive finite number, not bool.')

        return value

    @field_validator('max_attachment_bytes', mode='before')
    @classmethod
    def _check_max_attachment_bytes(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('max_attachment_bytes must be a positive int.')

        return value

    @model_validator(mode='after')
    def _check_budget_headroom(self) -> Self:
        if self.max_estimated_chars <= self.reserved_output_chars:
            raise ValueError(
                f'max_estimated_chars ({self.max_estimated_chars}) must be greater than '
                f'reserved_output_chars ({self.reserved_output_chars}).'
            )

        return self


DEFAULT_CONTEXT_LIMITS: Final = ContextLimits()


@dataclass(frozen=True)
class AgentContextWindow:
    """
    Canonical projection of the context prepared for a single LLM call.

    CONTRACT: ``system`` holds the effective system instructions, ``messages`` holds the canonical dict
    representation of the kept conversation window (used for character-based sizing, cost heuristics, and
    trace window hashing), ``dropped_msgs`` counts how many canonical messages were omitted by trimming,
    ``window_chars`` stores the cumulative estimated character weight of ``messages``,
    ``tool_schema_chars`` stores the serialized character weight of visible tool definitions on this call,
    and ``multimodal_parts`` counts non-text multimodal content parts present in ``messages``.
    """

    system: str
    messages: list[dict[str, Any]]
    dropped_msgs: int = 0
    window_chars: int = 0
    tool_schema_chars: int = 0
    multimodal_parts: int = 0


class ContextOverflow(Exception):
    """
    System prompt, visible tool schemas, pinned turn, or the current request alone exceed the budget.

    CONTRACT: raised by context-window builders (such as :func:`prepare_context` and runtime history trimmers)
    when mandatory context cannot fit within the configured :class:`ContextLimits`. Callers MUST catch it to
    degrade or terminate the run cleanly. Use ``exc.code`` for traces (machine-readable, PII-free); ``str(exc)``
    carries the human-readable detail for logs only.

    Attributes:
        code: Machine-readable, PII-free identifier of the overflow subtype.
    """

    def __init__(self, code: str, message: str) -> None:
        if not _CODE_RE.fullmatch(code):
            raise ValueError(
                f"ContextOverflow code must match [a-z0-9_]+, got {code!r}. "
                f"Human-readable text belongs in the second positional argument."
            )

        super().__init__(message)
        self.code = code


def _estimate_tool_calls_size(tool_calls: Any) -> int:
    """Approximate character weight of tool call names and JSON arguments."""
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes, bytearray)):
        return 0

    total = 0
    for call in tool_calls:
        if not isinstance(call, Mapping):
            continue

        target: Mapping[str, Any] = call
        if 'name' not in call and 'arguments' not in call:
            fn_block = call.get('function')
            if isinstance(fn_block, Mapping):
                target = fn_block

        name = target.get('name')
        if isinstance(name, str):
            total += len(name)

        if 'arguments' not in target:
            continue

        args = target.get('arguments')
        if args is None:
            continue

        if isinstance(args, str):
            total += len(args)
        else:
            try:
                total += len(json.dumps(args, ensure_ascii=False, separators=(',', ':'), default=str))
            except (TypeError, ValueError):
                total += len(repr(args))

    return total


def count_message_multimodal_parts(message: dict[str, Any]) -> int:
    """Count non-text multimodal content parts in a canonical message mapping."""
    content = message.get('content')
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for part in content
        if isinstance(part, dict) and part.get('type') != 'text'
    )


def estimate_message_size(message: dict[str, Any], *, limits: ContextLimits = DEFAULT_CONTEXT_LIMITS) -> int:
    """
    Approximate size of a message in characters.

    CONTRACT: multimodal (list) content sums text parts and assigns ``limits.multimodal_part_weight`` to every
    non-text part — otherwise images could bypass the budget by hiding inside ``content``. Tool call names and
    serialized JSON arguments in ``message.get('tool_calls')`` are added to the content size so assistant tool-call
    turns with ``content=None`` are accounted for without mutating canonical history.

    Args:
        message: The message to measure.
        limits: Context window limits controlling ``multimodal_part_weight``.

    Returns:
        The size of the message in characters.
    """
    total = 0
    content = message.get('content')
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue

            if part.get('type') == 'text':
                total += len(part.get('text') or '')
            else:
                total += limits.multimodal_part_weight

    total += _estimate_tool_calls_size(message.get('tool_calls'))
    return total


def select_context_groups(
        group_stats: Sequence[tuple[int, int]],
        *,
        max_messages: int,
        history_budget_chars: int,
) -> set[int]:
    """
    Select kept turn-group indices under ``max_messages`` and ``history_budget_chars``.

    INTERNAL: pure numeric selection core shared between pre-flight context estimation and runtime history
    trimming (``det_spine.runtime.history.trimming``); intentionally omitted from ``det_spine.context.__all__``
    and ``det_spine.__all__``. Hard-pins only the active (latest) group, soft-pins group 0 ahead of middle
    groups while budget permits (dropping it cleanly before raising ``ContextOverflow``), and extends with a
    contiguous recent tail (``break`` on the first non-fitting group).

    Args:
        group_stats: Per-group ``(canonical_message_count, estimated_chars)`` pairs in chronological order.
        max_messages: Positive integer ceiling on total kept canonical messages.
        history_budget_chars: Non-negative integer ceiling on total kept characters.

    Returns:
        Set of selected group indices.

    Raises:
        ValueError: If ``max_messages`` is not a positive ``int`` or ``history_budget_chars`` is not a
            non-negative ``int``.
        ContextOverflow: If the hard-pinned active group alone exceeds ``max_messages``
            (``pinned_turns_too_many``) or ``history_budget_chars`` (``pinned_turns_too_large``).
    """
    validate_positive_int(max_messages, label='max_messages')
    validate_non_negative_int(history_budget_chars, label='history_budget_chars')

    if not group_stats:
        return set()

    active_idx = len(group_stats) - 1
    pinned_msgs, pinned_chars = group_stats[active_idx]

    if pinned_msgs > max_messages:
        raise ContextOverflow('pinned_turns_too_many', 'Pinned turns exceed message limit')

    if pinned_chars > history_budget_chars:
        raise ContextOverflow('pinned_turns_too_large', 'Mandatory turns exceed budget')

    keep: set[int] = {active_idx}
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
    for idx in range(len(group_stats) - 2, 0, -1):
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

    return keep


def prepare_context(
        system_prompt: str,
        warning: str | None,
        *,
        limits: ContextLimits = DEFAULT_CONTEXT_LIMITS,
        tool_schema_chars: int = 0,
) -> tuple[str, int]:
    """
    Combine the task system prompt with an optional system suffix and compute the character budget available
    for history messages.

    The returned ``history_budget_chars`` is already net of ``limits.reserved_output_chars``, the system part,
    and ``tool_schema_chars``.

    Args:
        system_prompt: Task-level system prompt.
        warning: Optional system suffix appended to ``system_prompt`` after a blank line when non-empty.
        limits: Context window limits controlling ``max_estimated_chars`` and ``reserved_output_chars``.
        tool_schema_chars: Non-negative character weight of visible tool JSON schemas sent on this call.

    Returns:
        ``(effective_system, history_budget_chars)``.

    Raises:
        ValueError: If ``tool_schema_chars`` is negative or not a strict ``int``.
        ContextOverflow: If the system part alone (``system_prompt_too_large``) or visible tool schemas
            (``tool_schemas_too_large``) exhaust the context budget.
    """
    validate_non_negative_int(tool_schema_chars, label='tool_schema_chars')

    effective_system = system_prompt.strip()
    stripped_warning = warning.strip() if warning else ''
    if stripped_warning:
        effective_system = f'{effective_system}\n\n{stripped_warning}'

    after_system = limits.max_estimated_chars - limits.reserved_output_chars - len(effective_system)
    if after_system <= 0:
        raise ContextOverflow('system_prompt_too_large', "System prompt alone exceeds budget")

    history_budget = after_system - tool_schema_chars
    if history_budget <= 0:
        raise ContextOverflow('tool_schemas_too_large', "Visible tool schemas exceed remaining budget")

    return effective_system, history_budget
