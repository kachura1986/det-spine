"""
Example 13: Multimodal VLM product photo inspection (zero-copy BinaryContent) and single-pass infostyle QC.

Demonstrates:
  1. Zero-copy multimodal attachment handling via `pydantic_ai.messages.BinaryContent(data=bytes, ...)`
     (immutable `bytes` with `vendor_metadata=None` skips `copy.deepcopy` and memoizes per-run SHA-256).
  2. Fail-fast `ContextLimits.max_attachment_bytes` validation: an oversized binary payload raises
     `ValueError` BEFORE concurrency slot acquisition and BEFORE opening a `Trace` file.
  3. Single-pass generation of a multi-block product copy payload (`headline`, `summary`, `highlights`,
     `usage_notes`) gated by a synchronous infostyle `postcondition` checking:
     - character length bounds both WITH spaces and WITHOUT spaces,
     - strict ban on newline characters (`\\n`, `\\r`) and non-breaking spaces (`\\u00a0`),
     - strict `"; "` delimiter formatting in the `highlights` block,
     - cross-block non-duplication (no repeated clauses or excessive lexical overlap across blocks).
  4. Zero-PII JSONL trace audit: raw image bytes, base64 payloads, and generated copy text never
     enter trace files.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required vision-capable model name (e.g. 'gpt-4o-mini')
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)

Run:
  uv run python examples/13_multimodal_media_and_infostyle_qc.py
"""

import asyncio
import base64
import json
import logging
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models import Model

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ContextLimits,
    ModelSettings,
    TariffRates,
    TerminationReason,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

# Valid 64x64 JPEG (880 bytes): blue industrial enclosure with an orange top cap on light background.
# Embedded directly so the example has zero extra image-library dependencies and works out of the box.
SAMPLE_PRODUCT_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCABAAEADASIAAhEBAxEB/8QA"
    "GwABAQACAwEAAAAAAAAAAAAAAAcGCAIDBAX/xAA4EAAABAMEBAsIAwAAAAAAAAAAAQIDBAURBgcSFBMV"
    "VtEWITE0N0F1hJSxsxdRU2GRkqXSMmKC/8QAGgEAAwADAQAAAAAAAAAAAAAAAAMEAQUGAv/EACURAAIC"
    "AQIFBQEAAAAAAAAAAAABAgMEERIGFCEzURUxQUJScf/aAAwDAQACEQMRAD8AuoAAAACbMXox0Uyl5mzO"
    "JtVaHn0l1060Dt9pUy2X/IJ/USvOx10c0VLCyH9SiAJ37Splsv8AkE/qODl50waaW4uzFEII1KPPp4iL"
    "/Axz2P8AtByOR+GUcB5JXG6ylMFH6PR5lhD2DFXDiSR0r18o9YrT16krWnQDD7c25XY1yXIRK88qN0tC"
    "zGiw4MP9TrXF8uQZgJHfVz+zXevJsPxoKy2MZezF3ScYOSMRlk7h4KXtQ7jT5rRWppSVOMzP3/MevhLC"
    "fBiftLeMbAEuFMdvVzY5cSXpaKKMk4SwnwYn7S3jpirQQr8I80lmIJS21JIzSVKmVPePggBcJ4yeu9g+"
    "JL302ort3VuVzqJZs4uV5fJS9KiiMxj0hINCP44SpWteU6CjCH3SdIEV2Wv1WxcAZNUabNkfZCKbHZHe"
    "/kCR31c/s13rybFcEjvq5/ZrvXk2PWH34/0xkdqROAAB1BpAAAADM7pOkCK7LX6rYuAh90nSBFdlr9Vs"
    "XAc1n99m5xe0gJZfDLZjHRMgdgJbGRqWcxpMqwpw01JulaFxVof0MVMBPVY65qa+B04KcXFms2p59s1O"
    "/Aubg1PPtmp34FzcNmQF3qlvhEvJQ8ms2p59s1O/Aubg1PPtmp34FzcNmQB6pb4QclDyRm6qVTWFtrExU"
    "bKZhBsHLlNkuJhlNkatIg6EZlStK/QxZgARXWu2e9lNcFCO1H//2Q=="
)

WORD_RE = re.compile(r"[0-9A-Za-z]{4,}")


@dataclass(frozen=True, slots=True)
class BlockBounds:
    """Character length bounds enforced both with spaces and without spaces."""

    min_with_spaces: int
    max_with_spaces: int
    min_no_spaces: int
    max_no_spaces: int


BLOCK_BOUNDS: dict[str, BlockBounds] = {
    "headline": BlockBounds(min_with_spaces=18, max_with_spaces=65, min_no_spaces=15, max_no_spaces=55),
    "summary": BlockBounds(min_with_spaces=45, max_with_spaces=160, min_no_spaces=38, max_no_spaces=135),
    "highlights": BlockBounds(min_with_spaces=50, max_with_spaces=220, min_no_spaces=42, max_no_spaces=185),
    "usage_notes": BlockBounds(min_with_spaces=35, max_with_spaces=150, min_no_spaces=30, max_no_spaces=125),
}


class ProductCopyBlocks(BaseModel):
    """Single-pass structured output combining visual inspection and infostyle catalog blocks."""

    model_config = ConfigDict(extra="forbid")

    visual_inspection: str = Field(min_length=5, max_length=160)
    headline: str
    summary: str
    highlights: str
    usage_notes: str


def _normalize_phrase(text: str) -> str:
    return " ".join(text.casefold().split())


def _content_tokens(text: str) -> set[str]:
    return {tok.casefold() for tok in WORD_RE.findall(text)}


def check_infostyle_blocks(answer: str) -> tuple[bool, str]:
    """
    Synchronous postcondition enforcing infostyle catalog copy rules across all blocks in one pass.

    Checks:
      1. Valid strict JSON schema (`ProductCopyBlocks`).
      2. No newlines (`\\n`, `\\r`) or non-breaking spaces (`\\u00a0`) anywhere in any block.
      3. Character lengths both WITH spaces and WITHOUT spaces within `BLOCK_BOUNDS`.
      4. `highlights` formatted as at least 3 distinct concise facts joined strictly by `"; "` (no trailing `;`).
      5. Cross-block non-duplication: no duplicate normalized clauses/sentences and bounded lexical
         overlap across `headline`, `summary`, `highlights`, and `usage_notes`.
    """
    try:
        parsed = ProductCopyBlocks.model_validate_json(answer)
    except ValidationError as exc:
        return False, (
            "Return strictly a single raw JSON object without markdown fences matching keys "
            "visual_inspection, headline, summary, highlights, usage_notes. "
            f"Validation error: {exc.errors(include_url=False)}"
        )

    violations: list[str] = []
    copy_blocks: dict[str, str] = {
        "headline": parsed.headline,
        "summary": parsed.summary,
        "highlights": parsed.highlights,
        "usage_notes": parsed.usage_notes,
    }

    for name, raw_val in (("visual_inspection", parsed.visual_inspection), *copy_blocks.items()):
        if "\n" in raw_val or "\r" in raw_val:
            violations.append(f"Field '{name}' must not contain newline characters (\\n or \\r).")
        if "\u00a0" in raw_val:
            violations.append(f"Field '{name}' must not contain non-breaking spaces (\\u00a0); use ASCII space.")
        if raw_val != raw_val.strip():
            violations.append(f"Field '{name}' must not have leading or trailing spaces.")
        if "  " in raw_val:
            violations.append(f"Field '{name}' must not contain consecutive spaces.")

    for name, text in copy_blocks.items():
        bounds = BLOCK_BOUNDS[name]
        len_with = len(text)
        len_no_spaces = len(text.replace(" ", ""))
        if not (bounds.min_with_spaces <= len_with <= bounds.max_with_spaces):
            violations.append(
                f"Field '{name}' length with spaces is {len_with}, "
                f"expected {bounds.min_with_spaces}..{bounds.max_with_spaces}."
            )
        if not (bounds.min_no_spaces <= len_no_spaces <= bounds.max_no_spaces):
            violations.append(
                f"Field '{name}' length without spaces is {len_no_spaces}, "
                f"expected {bounds.min_no_spaces}..{bounds.max_no_spaces}."
            )

    # Strict `; ` delimiter check for `highlights`.
    highlights = parsed.highlights
    if highlights.endswith(";"):
        violations.append("Field 'highlights' must not end with a trailing semicolon.")
    if re.search(r"(?:\s;|;(?!\s))", highlights):
        violations.append("Field 'highlights' must separate items strictly with '; ' (semicolon + single space).")
    highlight_items = [item.strip() for item in highlights.split("; ")]
    if len(highlight_items) < 3 or any(len(item) < 6 for item in highlight_items):
        violations.append(
            "Field 'highlights' must contain at least 3 distinct concise items separated strictly by '; '."
        )
    normalized_items = [_normalize_phrase(item) for item in highlight_items]
    if len(set(normalized_items)) != len(normalized_items):
        violations.append("Field 'highlights' contains duplicate items.")

    # Cross-block non-duplication check (exact clause repeats + excessive lexical overlap).
    seen_clauses: dict[str, str] = {}
    for name, text in copy_blocks.items():
        clauses = [
            _normalize_phrase(part)
            for part in re.split(r"[.;!?]+", text)
            if len(_normalize_phrase(part)) >= 12
        ]
        for clause in clauses:
            prev_owner = seen_clauses.get(clause)
            if prev_owner is not None and prev_owner != name:
                violations.append(
                    f"Duplicate clause repeated across '{prev_owner}' and '{name}': {clause!r}."
                )
            else:
                seen_clauses[clause] = name

    block_names = list(copy_blocks)
    tokens_by_block = {name: _content_tokens(copy_blocks[name]) for name in block_names}
    for i, left_name in enumerate(block_names):
        left_tokens = tokens_by_block[left_name]
        if not left_tokens:
            continue
        for right_name in block_names[i + 1:]:
            right_tokens = tokens_by_block[right_name]
            if not right_tokens:
                continue
            overlap = left_tokens & right_tokens
            smaller = min(len(left_tokens), len(right_tokens))
            if smaller > 0 and (len(overlap) / smaller) > 0.35:
                violations.append(
                    f"Blocks '{left_name}' and '{right_name}' overlap too heavily on words {sorted(overlap)}; "
                    "keep each block focused on distinct facts without repeating phrases."
                )

    if violations:
        return False, "Infostyle QC failed: " + " | ".join(violations)

    return True, "infostyle_qc_ok"


VLM_INFOSTYLE_PROMPT = (
    "You are a senior e-commerce visual inspector and infostyle copywriter. "
    "Inspect the attached product photo and the structured attributes, then generate all text blocks "
    "in a single JSON object in English without markdown fences. "
    "Keys: visual_inspection (brief visual check of colors and form from the photo), "
    "headline (18..65 chars with spaces, 15..55 without spaces; concise product title), "
    "summary (45..160 chars with spaces, 38..135 without spaces; core purpose and construction), "
    "highlights (50..220 chars with spaces, 42..185 without spaces; 3..4 technical specs separated strictly by '; ' "
    "with no trailing semicolon), "
    "usage_notes (35..150 chars with spaces, 30..125 without spaces; installation and operating guidance). "
    "STRICT RULES: no newline characters (\\n), no non-breaking spaces (\\u00a0), no repeated phrases or "
    "overlapping wording across headline, summary, highlights, and usage_notes."
)


def print_result(result: AgentResult) -> None:
    print("-" * 76)
    print(
        f"Status: reason={result.reason.value} | verified={result.verified} | "
        f"steps={result.steps} | tokens={result.tokens} | cost=${result.cost:.5f}"
    )
    if result.answer:
        parsed = ProductCopyBlocks.model_validate_json(result.answer)
        for field_name in ("visual_inspection", "headline", "summary", "highlights", "usage_notes"):
            val = getattr(parsed, field_name)
            print(
                f"  {field_name:<18} (chars={len(val)}, no_spaces={len(val.replace(' ', ''))}): {val}"
            )


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        raise SystemExit(1)

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        raise SystemExit(1)

    api_mode = os.getenv("AGENT_API_MODE", "responses").strip().lower()
    if api_mode not in ("responses", "chat"):
        print("Error: AGENT_API_MODE must be 'responses' or 'chat'.", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None

    # Immutable bytes payload -> zero-copy fast path in domain._snapshot and per-run SHA-256 memoization.
    jpeg_bytes: bytes = base64.b64decode(SAMPLE_PRODUCT_JPEG_B64)
    assert type(jpeg_bytes) is bytes and jpeg_bytes.startswith(b"\xff\xd8")

    attachment_cap = 4_096  # Tight 4 KiB cap to demonstrate pre-flight rejection cleanly.

    with tempfile.TemporaryDirectory(prefix="det_spine_vlm_qc_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                def build_model(settings: ModelSettings) -> Model:
                    if api_mode == "chat":
                        return create_openai_chat_model(settings, client=client)
                    return create_openai_responses_model(settings, client=client)

                services = build_agent_services(
                    {
                        "vlm_copywriter": AgentConfig(
                            model=ModelSettings(
                                model_name=model_name,
                                temperature=0.0,
                                reasoning_effort=None,
                                max_tokens=1024,
                                tariff=TariffRates(
                                    input_cost_per_million=0.15,
                                    output_cost_per_million=0.60,
                                ),
                            ),
                            policy=AgentPolicy(
                                empty_limit=2,
                                repeat_limit=1,
                                postcondition_limit=3,
                                finalize_on_max_steps=False,
                            ),
                            budget=BudgetLimits(
                                max_steps=4,
                                max_seconds=45.0,
                                max_tokens=12_000,
                                max_cost=0.05,
                            ),
                            context=ContextLimits(
                                max_attachment_bytes=attachment_cap,
                            ),
                            system_prompt=VLM_INFOSTYLE_PROMPT,
                            tools=(),
                            postcondition="infostyle_qc",
                        ),
                    },
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    postconditions={"infostyle_qc": check_infostyle_blocks},
                    max_concurrent_runs=2,
                    queue_timeout_seconds=15.0,
                )
                service = services["vlm_copywriter"]

                # Scenario 1: Pre-flight max_attachment_bytes rejection BEFORE slot acquisition and Trace creation.
                oversized_blob = b"\xff\xd8\xff" + b"\x00" * (attachment_cap + 1_024)
                rejected_pre_slot = False
                try:
                    await service.run(
                        [
                            SimpleNamespace(
                                role="user",
                                content=[
                                    "Inspect this oversized photo.",
                                    BinaryContent(data=oversized_blob, media_type="image/jpeg"),
                                ],
                            )
                        ]
                    )
                except ValueError as exc:
                    rejected_pre_slot = "max_attachment_bytes" in str(exc)
                    print(f"Scenario 1 (max_attachment_bytes pre-flight): rejected fail-fast -> {exc}")

                assert rejected_pre_slot, "Expected ValueError from max_attachment_bytes pre-flight check"
                assert trace_writer.flush()
                assert not list(runs_dir.glob("*.jsonl")), (
                    "No trace file should be created when max_attachment_bytes fails pre-flight."
                )

                # Scenario 2: Live VLM inspection + single-pass infostyle copy generation with zero-copy BinaryContent.
                photo_attachment = BinaryContent(data=jpeg_bytes, media_type="image/jpeg")
                result = await service.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content=[
                                (
                                    "Product: industrial junction box KR-65M.\n"
                                    "Specifications: 220 V rated voltage, IP65 protection, impact-resistant "
                                    "polycarbonate housing, dimensions 120x80x55 mm, operating temperature "
                                    "-25 to +60 C, surface wall mounting, lid sealing gasket.\n"
                                    "Inspect the photo (body and lid colors) and assemble the infostyle JSON blocks."
                                ),
                                photo_attachment,
                            ],
                        )
                    ]
                )

            assert trace_writer.flush()

        print_result(result)
        assert result.verified and result.reason is TerminationReason.DONE

        # Zero-PII & binary-free JSONL audit.
        assert result.trace_path is not None
        raw_jsonl = Path(result.trace_path).read_text(encoding="utf-8")
        assert SAMPLE_PRODUCT_JPEG_B64[:24] not in raw_jsonl
        assert "junction box" not in raw_jsonl
        assert "KR-65M" not in raw_jsonl
        records = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
        assert any(
            rec.get("t") == "postcondition"
            and rec.get("rule") == "infostyle_qc"
            and rec.get("status") == "passed"
            for rec in records
        )
        print("-" * 76)
        print("Zero-PII & zero-copy multimodal audit passed.")


if __name__ == "__main__":
    asyncio.run(main())
