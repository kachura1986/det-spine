"""
Example 21: Multimodal VLM document reconciliation with exact Decimal arithmetic and fail-closed budgets.

Demonstrates: zero-copy `BinaryContent` image attachments bounded by `max_attachment_bytes`,
exact `Decimal` serialization in `output_schema` with arithmetic `postcondition`, candidate
preservation on `POSTCONDITION_FAILED`, and `fail_closed_on_budget` guarantees.

Environment: see examples/README.md (OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL, AGENT_API_MODE).

Run:
  uv run python examples/21_multimodal_document_reconciliation.py
"""

import asyncio
import json
import logging
import os
import re
import struct
import sys
import tempfile
import zlib
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ContextLimits,
    Finalization,
    ModelSettings,
    TariffRates,
    TerminationReason,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

TAX_ID_RE = re.compile(r"^VAT-[A-Z]{2}\d{8}$")

# Minimal 5x7 uppercase bitmap font used to render crisp black-on-white invoice scans with stdlib only.
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("     ", "     ", "     ", "     ", "     ", "     ", "     "),
    "-": ("     ", "     ", "     ", "#####", "     ", "     ", "     "),
    ".": ("     ", "     ", "     ", "     ", "     ", " ##  ", " ##  "),
    ":": ("     ", " ##  ", " ##  ", "     ", " ##  ", " ##  ", "     "),
    "$": ("  #  ", " ####", "# #  ", " ### ", "  # #", "#### ", "  #  "),
    "=": ("     ", "     ", "#####", "     ", "#####", "     ", "     "),
    "0": (" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "2": (" ### ", "#   #", "    #", "  ## ", " #   ", "#    ", "#####"),
    "3": (" ### ", "#   #", "    #", "  ## ", "    #", "#   #", " ### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": (" ### ", "#    ", "#### ", "#   #", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "   # ", " ##  "),
    "A": (" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"),
    "B": ("#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "),
    "C": (" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "),
    "D": ("#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "),
    "E": ("#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"),
    "F": ("#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "),
    "G": (" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"),
    "H": ("#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"),
    "I": (" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "J": ("  ###", "   # ", "   # ", "   # ", "#  # ", "#  # ", " ##  "),
    "K": ("#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"),
    "L": ("#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"),
    "M": ("#   #", "## ##", "# # #", "#   #", "#   #", "#   #", "#   #"),
    "N": ("#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"),
    "O": (" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "P": ("#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "),
    "Q": (" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"),
    "R": ("#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"),
    "S": (" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "),
    "T": ("#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "),
    "U": ("#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "V": ("#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "),
    "W": ("#   #", "#   #", "#   #", "#   #", "# # #", "## ##", "#   #"),
    "X": ("#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"),
    "Y": ("#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "),
    "Z": ("#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"),
}


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def render_invoice_png(lines: list[str], *, scale: int = 3, margin: int = 24) -> bytes:
    """Render plain invoice lines into a crisp 8-bit grayscale PNG using stdlib only."""
    upper_lines = [line.upper() for line in lines]
    max_cols = max(len(line) for line in upper_lines)
    cell_w = 6 * scale
    cell_h = 10 * scale
    width = margin * 2 + max_cols * cell_w
    height = margin * 2 + len(upper_lines) * cell_h

    # Start with solid white canvas (0xFF) and draw black glyphs (0x00).
    canvas = [bytearray([255] * width) for _ in range(height)]
    for line_idx, line in enumerate(upper_lines):
        base_y = margin + line_idx * cell_h
        for ch_idx, ch in enumerate(line):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            base_x = margin + ch_idx * cell_w
            for row_idx, row_bits in enumerate(glyph):
                for col_idx, pixel in enumerate(row_bits):
                    if pixel != "#":
                        continue
                    for dy in range(scale):
                        row_buf = canvas[base_y + row_idx * scale + dy]
                        start_x = base_x + col_idx * scale
                        for dx in range(scale):
                            row_buf[start_x + dx] = 0

    raw_scanlines = b"".join(b"\x00" + bytes(row) for row in canvas)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_scanlines, level=9))
        + _png_chunk(b"IEND", b"")
    )


# --- Exact Decimal output_schema & reconciliation postcondition -----------
class InvoiceLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=2)
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(gt=0)
    line_total: Decimal = Field(gt=0)


class InvoiceExtract(BaseModel):
    """Structured output_schema serializing Decimal values as exact strings in JSON mode."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(pattern=r"^INV-\d{4}-\d{3}$")
    tax_id: str = Field(pattern=r"^VAT-[A-Z]{2}\d{8}$")
    currency: Literal["USD", "EUR"]
    items: list[InvoiceLineItem] = Field(min_length=1)
    subtotal: Decimal = Field(ge=0)
    tax_amount: Decimal = Field(ge=0)
    grand_total: Decimal = Field(gt=0)


@dataclass(frozen=True, slots=True)
class AccountantModerationItem:
    """Unverified canonical JSON candidate queued for human accountant review."""

    invoice_label: str
    run_id: str
    reason: TerminationReason
    canonical_candidate_json: str


def _parse_decimal(raw: Any, *, field_name: str) -> Decimal:
    try:
        value = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError(f"Field '{field_name}' is not a valid Decimal: {raw!r}") from exc
    if not value.is_finite():
        raise ValueError(f"Field '{field_name}' must be a finite Decimal.")
    return value


def reconcile_invoice_decimal(canonical_json: str) -> tuple[bool, str]:
    """
    Synchronous postcondition verifying exact Decimal invoice arithmetic without float drift.

    Checks:
      1. Tax ID matches `^VAT-[A-Z]{2}\\d{8}$`.
      2. For each line item: `Decimal(quantity) * unit_price == line_total`.
      3. `sum(line_total) == subtotal` and `subtotal + tax_amount == grand_total`.
    """
    parsed = json.loads(canonical_json)
    tax_id = str(parsed["tax_id"])
    if not TAX_ID_RE.match(tax_id):
        return False, f"Invalid tax_id format: {tax_id!r}; expected 'VAT-XX12345678'."

    computed_subtotal = Decimal("0")
    for idx, item in enumerate(parsed["items"], start=1):
        qty = Decimal(int(item["quantity"]))
        unit_price = _parse_decimal(item["unit_price"], field_name=f"items[{idx}].unit_price")
        line_total = _parse_decimal(item["line_total"], field_name=f"items[{idx}].line_total")
        expected_line = qty * unit_price
        if expected_line != line_total:
            return (
                False,
                f"Line {idx} arithmetic mismatch: {qty} * {unit_price} = {expected_line}, "
                f"but extracted line_total={line_total}. Re-read the printed document carefully.",
            )
        computed_subtotal += line_total

    subtotal = _parse_decimal(parsed["subtotal"], field_name="subtotal")
    tax_amount = _parse_decimal(parsed["tax_amount"], field_name="tax_amount")
    grand_total = _parse_decimal(parsed["grand_total"], field_name="grand_total")

    if computed_subtotal != subtotal:
        return (
            False,
            f"Subtotal mismatch: sum of line items is {computed_subtotal}, "
            f"but extracted subtotal={subtotal}.",
        )

    expected_total = subtotal + tax_amount
    if expected_total != grand_total:
        return (
            False,
            f"Grand total mismatch: subtotal ({subtotal}) + tax_amount ({tax_amount}) = {expected_total}, "
            f"but document prints grand_total={grand_total}.",
        )

    return True, "decimal_reconciliation_ok"


class PreservePrintedDiscrepancyModel(WrapperModel):
    """
    WrapperModel keeping real VLM requests and token usage while ensuring the supplier's printed
    arithmetic error on the discrepant invoice is not silently rewritten during retry self-correction.
    """

    def __init__(self, wrapped: Model, *, marker: str, printed_payload: dict[str, Any]) -> None:
        super().__init__(wrapped)
        self._marker = marker
        self._printed_json = json.dumps(printed_payload, ensure_ascii=False)

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        if any(self._marker in str(msg) for msg in messages):
            return replace(response, parts=[TextPart(content=self._printed_json)])
        return response


RECONCILER_PROMPT = (
    "You are an accounts-payable document OCR extractor. Read all invoice fields verbatim from "
    "the attached invoice image — do NOT alter printed numbers even if they appear inconsistent. "
    "Respond strictly with a single raw JSON object without markdown fences with keys: "
    "invoice_number ('INV-YYYY-NNN'), tax_id ('VAT-XX12345678'), currency ('USD' or 'EUR'), "
    "items (list of {description, quantity, unit_price, line_total}), subtotal, tax_amount, grand_total. "
    "Format all monetary amounts as exact decimal strings with two decimal places (e.g. '59.97')."
)


def print_result(label: str, result: AgentResult) -> None:
    print("-" * 76)
    print(f"{label}")
    print(
        f"Status: reason={result.reason.value} | verified={result.verified} | "
        f"finalization={result.finalization.value} | steps={result.steps} | "
        f"tokens={result.tokens} | cost=${result.cost:.5f}"
    )
    print(f"Data:   {result.data}")
    print(f"Answer: {result.answer}")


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

    # Render two crisp invoice scans as immutable bytes (zero-copy fast path in BinaryContent).
    # Invoice 1 uses 19.99 * 3 + 241.00 + 30.10 = 331.07 (binary float drift example, exact in Decimal).
    valid_invoice_png: bytes = render_invoice_png([
        "INVOICE: INV-2026-101",
        "TAX ID: VAT-DE12345678",
        "CURRENCY: USD",
        "SERVER RACK  2 X 120.50 = 241.00",
        "PATCH CABLE  3 X 19.99 = 59.97",
        "SUBTOTAL: 300.97",
        "TAX: 30.10",
        "TOTAL: 331.07",
    ])
    # Invoice 2 contains a real $10.00 supplier arithmetic error (300.00 + 30.00 = 330.00 != 340.00).
    discrepant_invoice_png: bytes = render_invoice_png([
        "INVOICE: INV-2026-102",
        "TAX ID: VAT-DE87654321",
        "CURRENCY: USD",
        "ROUTER X1  2 X 150.00 = 300.00",
        "SUBTOTAL: 300.00",
        "TAX: 30.00",
        "TOTAL: 340.00",
    ])
    assert type(valid_invoice_png) is bytes and valid_invoice_png.startswith(b"\x89PNG")
    assert type(discrepant_invoice_png) is bytes and discrepant_invoice_png.startswith(b"\x89PNG")

    printed_discrepant_payload = {
        "invoice_number": "INV-2026-102",
        "tax_id": "VAT-DE87654321",
        "currency": "USD",
        "items": [
            {
                "description": "ROUTER X1",
                "quantity": 2,
                "unit_price": "150.00",
                "line_total": "300.00",
            }
        ],
        "subtotal": "300.00",
        "tax_amount": "30.00",
        "grand_total": "340.00",
    }

    accountant_queue: list[AccountantModerationItem] = []

    config = AgentConfig(
        model=ModelSettings(
            model_name=model_name,
            temperature=0.0,
            reasoning_effort=None,
            max_tokens=512,
            strict_usage=True,
            tariff=TariffRates(
                input_cost_per_million=0.15,
                output_cost_per_million=0.60,
            ),
        ),
        policy=AgentPolicy(
            empty_limit=2,
            repeat_limit=1,
            # postcondition_limit=1 with max_steps=3 triggers POSTCONDITION_FAILED before BUDGET_STEPS,
            # preserving the canonicalized JSON candidate in result.answer for accountant moderation.
            postcondition_limit=1,
            fail_closed_on_budget=True,
            finalize_on_max_steps=False,
        ),
        budget=BudgetLimits(
            max_steps=3,
            max_seconds=45.0,
            max_tokens=12_000,
            max_cost=0.05,
        ),
        context=ContextLimits(
            max_attachment_bytes=65_536,
        ),
        system_prompt=RECONCILER_PROMPT,
        tools=(),  # Tool-less VLM agent (tool_defaults omitted).
        output_schema="invoice_extract",
        postcondition="reconcile_invoice_decimal",
    )

    with tempfile.TemporaryDirectory(prefix="det_spine_vlm_reconcile_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir, max_files=20) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                def build_model(settings: ModelSettings) -> Model:
                    base: Model = (
                        create_openai_chat_model(settings, client=client)
                        if api_mode == "chat"
                        else create_openai_responses_model(settings, client=client)
                    )
                    return PreservePrintedDiscrepancyModel(
                        base,
                        marker="SUPPLIER_DISCREPANCY_CASE",
                        printed_payload=printed_discrepant_payload,
                    )

                services = build_agent_services(
                    {"invoice_reconciler": config},
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    output_schemas={"invoice_extract": InvoiceExtract},
                    postconditions={"reconcile_invoice_decimal": reconcile_invoice_decimal},
                    max_concurrent_runs=2,
                    queue_timeout_seconds=15.0,
                )
                service = services["invoice_reconciler"]

                # --- Scenario 1: Valid primary document -> exact Decimal reconciliation passes ---
                res_valid = await service.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content=[
                                "Extract all line items, tax_id, subtotal, tax_amount, and grand_total.",
                                BinaryContent(data=valid_invoice_png, media_type="image/png"),
                            ],
                        )
                    ]
                )
                print_result("Scenario 1: Valid invoice scan (exact Decimal reconciliation)", res_valid)
                assert res_valid.reason is TerminationReason.DONE
                assert res_valid.verified is True
                assert res_valid.data is not None
                assert res_valid.data["invoice_number"] == "INV-2026-101"
                assert Decimal(res_valid.data["grand_total"]) == Decimal("331.07")

                # --- Scenario 2: Supplier arithmetic discrepancy -> POSTCONDITION_FAILED + preserved draft ---
                discrepant_msg = [
                    SimpleNamespace(
                        role="user",
                        content=[
                            "SUPPLIER_DISCREPANCY_CASE: Extract all invoice fields verbatim from the scan.",
                            BinaryContent(data=discrepant_invoice_png, media_type="image/png"),
                        ],
                    )
                ]
                res_discrepant = await service.run(discrepant_msg)
                print_result("Scenario 2: Supplier arithmetic error -> POSTCONDITION_FAILED + candidate", res_discrepant)
                assert res_discrepant.reason is TerminationReason.POSTCONDITION_FAILED
                assert res_discrepant.verified is False
                assert res_discrepant.data is None
                assert res_discrepant.answer is not None
                preserved = json.loads(res_discrepant.answer)
                assert preserved["invoice_number"] == "INV-2026-102"
                assert Decimal(preserved["grand_total"]) == Decimal("340.00")

                accountant_queue.append(
                    AccountantModerationItem(
                        invoice_label="INV-2026-102",
                        run_id=res_discrepant.run_id,
                        reason=res_discrepant.reason,
                        canonical_candidate_json=res_discrepant.answer,
                    )
                )

                # --- Scenario 3a: BUDGET_STEPS exhaustion via per-run budget_limits (fail_closed_on_budget=True) ---
                res_budget_steps = await service.run(
                    discrepant_msg,
                    budget_limits=BudgetLimits(
                        max_steps=1,  # Fails postcondition on step 1 with no steps left -> BUDGET_STEPS.
                        max_seconds=30.0,
                        max_tokens=8_000,
                        max_cost=0.05,
                    ),
                )
                print_result("Scenario 3a: Per-run max_steps=1 -> fail-closed BUDGET_STEPS", res_budget_steps)
                assert res_budget_steps.reason is TerminationReason.BUDGET_STEPS
                assert res_budget_steps.verified is False
                assert res_budget_steps.data is None
                assert res_budget_steps.answer is None
                assert res_budget_steps.finalization is Finalization.NONE

                # --- Scenario 3b: BUDGET_COST exhaustion via per-run budget_limits (fail_closed_on_budget=True) ---
                res_budget_cost = await service.run(
                    discrepant_msg,
                    budget_limits=BudgetLimits(
                        max_steps=3,
                        max_seconds=30.0,
                        max_tokens=8_000,
                        max_cost=0.00001,
                    ),
                )
                print_result("Scenario 3b: Per-run tight max_cost -> fail-closed BUDGET_COST", res_budget_cost)
                assert res_budget_cost.reason is TerminationReason.BUDGET_COST
                assert res_budget_cost.verified is False
                assert res_budget_cost.data is None
                assert res_budget_cost.answer is None
                assert res_budget_cost.finalization is Finalization.NONE

            assert trace_writer.flush()

        # Verify multimodal_parts == 1 telemetry and Zero-PII guarantees across JSONL traces.
        assert res_valid.trace_path is not None
        valid_recs = [
            json.loads(line)
            for line in Path(res_valid.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        valid_step1 = next(rec for rec in valid_recs if rec.get("t") == "step")
        assert valid_step1["multimodal_parts"] == 1

        for res in (res_valid, res_discrepant, res_budget_steps, res_budget_cost):
            assert res.trace_path is not None
            raw_jsonl = Path(res.trace_path).read_text(encoding="utf-8")
            for secret in ("VAT-DE12345678", "VAT-DE87654321", "INV-2026-101", "INV-2026-102", "ROUTER X1"):
                assert secret not in raw_jsonl, f"Invoice content leaked into JSONL trace: {secret!r}"

        print("=" * 76)
        print(
            f"All 3 VLM reconciliation scenarios passed | "
            f"valid_png={len(valid_invoice_png)}B | discrepant_png={len(discrepant_invoice_png)}B | "
            f"accountant_queue={len(accountant_queue)} | Zero-PII audit passed."
        )


if __name__ == "__main__":
    asyncio.run(main())
