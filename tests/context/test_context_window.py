import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from det_spine.context.context_window import (
    DEFAULT_CONTEXT_LIMITS,
    DEFAULT_MAX_ATTACHMENT_BYTES,
    MAX_ESTIMATED_CHARS,
    MULTIMODAL_PART_WEIGHT,
    RESERVED_OUTPUT_CHARS,
    AgentContextWindow,
    ContextLimits,
    ContextOverflow,
    estimate_message_size,
    prepare_context,
)

SYSTEM = "You are a helpful agent."


# ---------------------------------------------------------------------------
# ContextLimits validation and defaults
# ---------------------------------------------------------------------------

def test_default_context_limits_matches_default_constructor():
    """DEFAULT_CONTEXT_LIMITS equals a default-constructed ContextLimits instance."""
    assert DEFAULT_CONTEXT_LIMITS == ContextLimits()


def test_agent_context_window_defaults_telemetry_chars_to_zero():
    """AgentContextWindow defaults dropped_msgs, window_chars, and tool_schema_chars to 0."""
    window = AgentContextWindow(system=SYSTEM, messages=[])
    assert window.dropped_msgs == 0
    assert window.window_chars == 0
    assert window.tool_schema_chars == 0


@pytest.mark.parametrize("field_name", [
    "max_messages",
    "max_estimated_chars",
    "reserved_output_chars",
    "per_tool_msg_limit",
    "multimodal_part_weight",
    "chars_per_token",
])
@pytest.mark.parametrize("bad_value", [0, -1], ids=["zero", "negative"])
def test_context_limits_rejects_non_positive_fields(field_name: str, bad_value: int):
    """All ContextLimits fields enforce strict positivity (gt=0)."""
    with pytest.raises(ValidationError, match=field_name):
        ContextLimits(**{field_name: bad_value})


def test_context_limits_chars_per_token_accepts_floats_and_rejects_bool_or_non_finite():
    """chars_per_token defaults to 4.0, accepts positive int/float values, and rejects bool, negative, or non-finite values."""
    assert DEFAULT_CONTEXT_LIMITS.chars_per_token == 4.0
    assert isinstance(DEFAULT_CONTEXT_LIMITS.chars_per_token, float)

    for valid_value in (2, 4, 2.5, 3.2):
        limits = ContextLimits(chars_per_token=valid_value)
        assert limits.chars_per_token == float(valid_value)
        assert isinstance(limits.chars_per_token, float)

    for bad_value in (-0.5, math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValidationError, match="chars_per_token"):
            ContextLimits(chars_per_token=bad_value)  # type: ignore[arg-type]


def test_context_limits_max_attachment_bytes_default_none_and_validation():
    """max_attachment_bytes defaults to 20 MiB, allows None or positive int, and rejects 0, negatives, bools, floats, and strings."""
    assert DEFAULT_MAX_ATTACHMENT_BYTES == 20 * 1024 * 1024
    assert DEFAULT_CONTEXT_LIMITS.max_attachment_bytes == DEFAULT_MAX_ATTACHMENT_BYTES
    assert ContextLimits(max_attachment_bytes=None).max_attachment_bytes is None
    assert ContextLimits(max_attachment_bytes=1024).max_attachment_bytes == 1024

    for bad_value in (0, -1, True, False, 1.0, 1.5, "1024"):
        with pytest.raises(ValidationError, match="max_attachment_bytes"):
            ContextLimits(max_attachment_bytes=bad_value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "max_estimated_chars,reserved_output_chars",
    [
        (1000, 1000),
        (999, 1000),
    ],
    ids=["equal", "less_than_reserved"],
)
def test_context_limits_requires_max_estimated_chars_gt_reserved_output_chars(
        max_estimated_chars: int,
        reserved_output_chars: int,
):
    """ContextLimits rejects configurations with no headroom above reserved_output_chars."""
    with pytest.raises(ValidationError, match="max_estimated_chars"):
        ContextLimits(
            max_estimated_chars=max_estimated_chars,
            reserved_output_chars=reserved_output_chars,
        )


# ---------------------------------------------------------------------------
# prepare_context
# ---------------------------------------------------------------------------

def test_prepare_context_without_warning():
    """Without a warning, the effective system equals the input prompt and budget excludes output reserve."""
    effective, budget = prepare_context(SYSTEM, None)

    assert effective == SYSTEM
    assert budget == MAX_ESTIMATED_CHARS - RESERVED_OUTPUT_CHARS - len(SYSTEM)


def test_prepare_context_appends_warning_and_strips_whitespace():
    """A warning is appended after a blank line, surrounding whitespace is stripped, and budget reflects both."""
    effective, budget = prepare_context("  sys  ", "  WARNING: budget  ")

    assert effective == "sys\n\nWARNING: budget"
    assert budget == MAX_ESTIMATED_CHARS - RESERVED_OUTPUT_CHARS - len(effective)


def test_prepare_context_uses_custom_limits():
    """prepare_context computes history_budget_chars from custom ContextLimits."""
    limits = ContextLimits(max_estimated_chars=1_000, reserved_output_chars=250)
    effective, budget = prepare_context(SYSTEM, None, limits=limits)

    assert effective == SYSTEM
    assert budget == 1_000 - 250 - len(SYSTEM)


@pytest.mark.parametrize("system_prompt,warning,max_estimated_chars,passes_without_warning", [
    ("sys", None, RESERVED_OUTPUT_CHARS + len("sys"), False),
    ("sys", None, RESERVED_OUTPUT_CHARS + len("sys") - 1, False),
    ("sys", "warning exceeds remaining budget", RESERVED_OUTPUT_CHARS + len("sys") + 5, True),
], ids=["exact_zero_budget", "system_alone", "warning_pushes_over"])
def test_prepare_context_raises_on_system_overflow(
        system_prompt, warning, max_estimated_chars, passes_without_warning,
):
    """Trigger overflow in ``prepare_context`` via ``ContextLimits(max_estimated_chars=...)`` for system or warning."""
    limits = ContextLimits(max_estimated_chars=max_estimated_chars)

    if passes_without_warning:
        effective, budget = prepare_context(system_prompt, None, limits=limits)
        assert effective == system_prompt
        assert budget > 0

    with pytest.raises(ContextOverflow) as exc_info:
        prepare_context(system_prompt, warning, limits=limits)

    assert exc_info.value.code == "system_prompt_too_large"


def test_prepare_context_accounts_for_tool_schema_chars_and_preserves_overflow_priority():
    """prepare_context subtracts tool_schema_chars, raises tool_schemas_too_large when exhausted, and prioritizes system_prompt_too_large."""
    limits = ContextLimits(max_estimated_chars=1_000, reserved_output_chars=200)
    after_system = 1_000 - 200 - len(SYSTEM)

    effective, budget = prepare_context(SYSTEM, None, limits=limits, tool_schema_chars=300)
    assert effective == SYSTEM
    assert budget == after_system - 300

    # Exact 1-char headroom passes; exact 0 or negative raises tool_schemas_too_large
    _, budget_one = prepare_context(SYSTEM, None, limits=limits, tool_schema_chars=after_system - 1)
    assert budget_one == 1

    for overflowing_schema_chars in (after_system, after_system + 50):
        with pytest.raises(ContextOverflow) as exc_tools:
            prepare_context(SYSTEM, None, limits=limits, tool_schema_chars=overflowing_schema_chars)
        assert exc_tools.value.code == "tool_schemas_too_large"

    # When system prompt alone already exhausts budget, system_prompt_too_large takes precedence over tool_schemas_too_large
    tight_limits = ContextLimits(max_estimated_chars=200 + len("sys"), reserved_output_chars=200)
    with pytest.raises(ContextOverflow) as exc_sys:
        prepare_context("sys", None, limits=tight_limits, tool_schema_chars=5_000)
    assert exc_sys.value.code == "system_prompt_too_large"


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, False, 1.5, "10", None],
    ids=["neg", "bool_true", "bool_false", "float", "str", "none"],
)
def test_prepare_context_rejects_invalid_tool_schema_chars(bad_value: Any):
    """prepare_context rejects negative, bool, or non-int tool_schema_chars fail-fast with ValueError."""
    with pytest.raises(ValueError, match="tool_schema_chars"):
        prepare_context(SYSTEM, None, tool_schema_chars=bad_value)


# ---------------------------------------------------------------------------
# estimate_message_size: characters, multimodal weighting, and tool_calls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content,expected", [
    ("hello", 5),
    ("résumé", 6),
    ("", 0),
    (None, 0),
    ([], 0),
    ([{"type": "text", "text": "hi"}], 2),
    ([{"type": "image_url", "image_url": {"url": "..."}}], MULTIMODAL_PART_WEIGHT),
    ([{"type": "text", "text": "hi"},
      {"type": "image_url", "image_url": {"url": "..."}}],
     2 + MULTIMODAL_PART_WEIGHT),
    ([{"type": "text", "text": "hi"}, "raw-string-part"], 2),
])
def test_estimate_message_size(content: Any, expected: int):
    """Estimate character length for plain text and multimodal list content."""
    assert estimate_message_size({"role": "user", "content": content}) == expected


def test_estimate_message_size_uses_custom_multimodal_part_weight():
    """estimate_message_size applies limits.multimodal_part_weight to non-text parts."""
    limits = ContextLimits(multimodal_part_weight=250)
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://example.test/1.png"}},
            {"type": "image_url", "image_url": {"url": "https://example.test/2.png"}},
        ],
    }

    assert estimate_message_size(message, limits=limits) == 2 + 250 * 2


def test_estimate_message_size_counts_tool_calls_names_and_arguments():
    """estimate_message_size includes tool_calls names and JSON/raw arguments additively alongside content."""
    # (A) content=None + canonical tool_calls with Unicode dict arguments (compact JSON, no \uXXXX inflation)
    cyrillic_args = {"query": "привет мир", "limit": 5}
    expected_cyrillic_json = json.dumps(cyrillic_args, ensure_ascii=False, separators=(",", ":"))
    msg_none_content = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "name": "search_docs", "arguments": cyrillic_args},
        ],
    }
    assert estimate_message_size(msg_none_content) == len("search_docs") + len(expected_cyrillic_json)

    # (B) Text content + multiple tool calls (dict + raw malformed string + None args) are summed additively
    msg_mixed = {
        "role": "assistant",
        "content": "Checking now.",
        "tool_calls": [
            {"id": "c1", "name": "echo", "arguments": {"value": "ok"}},
            {"id": "c2", "name": "broken", "arguments": "{malformed-json"},
            {"id": "c3", "name": "empty_args", "arguments": None},
            {"id": "c4", "name": "missing_args"},
        ],
    }
    expected_mixed = (
            len("Checking now.")
            + len("echo") + len('{"value":"ok"}')
            + len("broken") + len("{malformed-json")
            + len("empty_args")
            + len("missing_args")
    )
    assert estimate_message_size(msg_mixed) == expected_mixed

    # (C) Multimodal list content + nested OpenAI function-style tool_calls
    msg_openai_style = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "ok"},
            {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
        ],
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"id":"ORD-1"}'}},
        ],
    }
    assert estimate_message_size(msg_openai_style) == (
            2 + MULTIMODAL_PART_WEIGHT + len("get_order") + len('{"id":"ORD-1"}')
    )

    # (D) Malformed tool_calls payloads are ignored safely without raising
    assert estimate_message_size({"role": "assistant", "content": None, "tool_calls": "not-a-list"}) == 0
    assert estimate_message_size({"role": "assistant", "content": "hi", "tool_calls": [123, None]}) == 2


# ---------------------------------------------------------------------------
# ContextOverflow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("code",
                         ["system_prompt_too_large", "tool_schemas_too_large", "pinned_turns_too_many", "code_123"])
def test_context_overflow_stores_code_and_message(code: str):
    """Valid snake_case codes are stored on ``code`` while human-readable text stays in ``str(exc)``."""
    exc = ContextOverflow(code, "human-readable detail")

    assert exc.code == code
    assert str(exc) == "human-readable detail"


@pytest.mark.parametrize("bad_code", ["", "System_Prompt", "pinned-turns", "has space"])
def test_context_overflow_rejects_invalid_code(bad_code: str):
    """Codes outside ``[a-z0-9_]+`` are rejected fail-fast with ValueError."""
    with pytest.raises(ValueError, match=r"\[a-z0-9_\]\+"):
        ContextOverflow(bad_code, "detail")
