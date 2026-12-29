import json
from typing import Any

import pytest
from _testing import (
    BAD_BLANK_STRS,
    BAD_NON_NEGATIVE_INTS,
    BAD_POSITIVE_FLOATS,
    BAD_POSITIVE_INTS,
)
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
    count_message_multimodal_parts,
    estimate_message_size,
    prepare_context,
)

SYSTEM = "You are a helpful agent."


# ---------------------------------------------------------------------------
# ContextLimits validation and defaults
# ---------------------------------------------------------------------------

def test_default_context_limits_matches_default_constructor():
    assert DEFAULT_CONTEXT_LIMITS == ContextLimits()


def test_agent_context_window_defaults_telemetry_chars_to_zero():
    window = AgentContextWindow(system=SYSTEM, messages=[])
    assert window.dropped_msgs == 0
    assert window.window_chars == 0
    assert window.tool_schema_chars == 0
    assert window.multimodal_parts == 0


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
    with pytest.raises(ValidationError, match=field_name):
        ContextLimits(**{field_name: bad_value})


def test_context_limits_chars_per_token_accepts_floats_and_rejects_bool_or_non_finite():
    assert DEFAULT_CONTEXT_LIMITS.chars_per_token == 4.0
    assert isinstance(DEFAULT_CONTEXT_LIMITS.chars_per_token, float)

    for valid_value in (2, 4, 2.5, 3.2):
        limits = ContextLimits(chars_per_token=valid_value)
        assert limits.chars_per_token == float(valid_value)
        assert isinstance(limits.chars_per_token, float)

    # Non-strict Pydantic float field coerces numeric strings like '1.0'
    for bad_value in (v for v in BAD_POSITIVE_FLOATS if not isinstance(v, str)):
        with pytest.raises(ValidationError, match="chars_per_token"):
            ContextLimits(chars_per_token=bad_value)  # type: ignore[arg-type]


def test_context_limits_max_attachment_bytes_default_none_and_validation():
    assert DEFAULT_MAX_ATTACHMENT_BYTES == 20 * 1024 * 1024
    assert DEFAULT_CONTEXT_LIMITS.max_attachment_bytes == DEFAULT_MAX_ATTACHMENT_BYTES
    assert ContextLimits(max_attachment_bytes=None).max_attachment_bytes is None
    assert ContextLimits(max_attachment_bytes=1024).max_attachment_bytes == 1024

    for bad_value in (*BAD_POSITIVE_INTS, 1.0):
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
    effective, budget = prepare_context("  sys  ", "  WARNING: budget  ")

    assert effective == "sys\n\nWARNING: budget"
    assert budget == MAX_ESTIMATED_CHARS - RESERVED_OUTPUT_CHARS - len(effective)


@pytest.mark.parametrize("blank_warning", BAD_BLANK_STRS)
def test_prepare_context_ignores_blank_warning(blank_warning: str):
    """A blank or whitespace-only warning leaves effective_system unchanged without appending a separator."""
    effective, budget = prepare_context(f"  {SYSTEM}  ", blank_warning)

    assert effective == SYSTEM
    assert budget == MAX_ESTIMATED_CHARS - RESERVED_OUTPUT_CHARS - len(SYSTEM)


def test_prepare_context_uses_custom_limits():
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


@pytest.mark.parametrize("bad_value", (*BAD_NON_NEGATIVE_INTS, None))
def test_prepare_context_rejects_invalid_tool_schema_chars(bad_value: Any):
    with pytest.raises(ValueError, match="tool_schema_chars"):
        prepare_context(SYSTEM, None, tool_schema_chars=bad_value)


# ---------------------------------------------------------------------------
# count_message_multimodal_parts & estimate_message_size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "content,expected",
    [
        ("hello", 0),
        ("", 0),
        (None, 0),
        ([], 0),
        ([{"type": "text", "text": "hi"}], 0),
        ([{"type": "image_url", "image_url": {"url": "https://example.test/1.png"}}], 1),
        ([{"type": "ImageUrl", "url_hash": "abcdef123456", "media_type": "image/png"}], 1),
        ([{"type": "BinaryContent", "media_type": "image/png", "data_hash": "abcdef123456", "bytes": 42}], 1),
        (
                [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/1.png"}},
                    {"type": "ImageUrl", "url_hash": "abcdef123456", "media_type": "image/png"},
                    {"type": "BinaryContent", "media_type": "image/jpeg", "data_hash": "fedcba654321", "bytes": 128},
                    "raw-string-part",
                ],
                3,
        ),
    ],
    ids=[
        "str",
        "empty_str",
        "none",
        "empty_list",
        "text_part_only",
        "image_url",
        "native_ImageUrl",
        "native_BinaryContent",
        "mixed_multimodal_and_text",
    ],
)
def test_count_message_multimodal_parts(content: Any, expected: int):
    """count_message_multimodal_parts counts non-text dict items in list content and returns 0 for str/None."""
    assert count_message_multimodal_parts({"role": "user", "content": content}) == expected


def test_count_message_multimodal_parts_missing_content_key():
    assert count_message_multimodal_parts({"role": "user"}) == 0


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
    assert estimate_message_size({"role": "user", "content": content}) == expected


def test_estimate_message_size_uses_custom_multimodal_part_weight():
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
    exc = ContextOverflow(code, "human-readable detail")

    assert exc.code == code
    assert str(exc) == "human-readable detail"


@pytest.mark.parametrize("bad_code", ["", "System_Prompt", "pinned-turns", "has space"])
def test_context_overflow_rejects_invalid_code(bad_code: str):
    with pytest.raises(ValueError, match=r"\[a-z0-9_\]\+"):
        ContextOverflow(bad_code, "detail")
