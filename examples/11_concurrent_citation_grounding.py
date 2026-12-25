"""
Example 11: Concurrent series-passport extraction with per-run citation grounding and moderation queue routing.

Demonstrates:
  1. Concurrent extraction across sibling SKUs in the same series passport (`max_concurrent_runs=3`
     via `asyncio.gather`), where neighboring table rows could otherwise cause SKU cross-contamination.
  2. Thread-safe per-run evidence buffer keyed strictly by `get_current_run_id()` (populated by a
     `takes_context=True` read tool and read by the postcondition), paired with a lightweight
     `EventSink` capturing `RunStartedEvent.run_id` so cleanup in `finally` is guaranteed even on
     exceptions or `asyncio.CancelledError`.
  3. Triple verification `(sku, value, verbatim_quote)` in `postcondition`: verifies SKU identity,
     exact quote presence in this run's retrieved passport text, and co-occurrence of SKU + value
     inside that verbatim quote.
  4. `postcondition_limit=2` escalation: when a candidate fails self-correction past the limit,
     `TerminationReason.POSTCONDITION_FAILED` preserves the cleaned candidate (`verified=False`)
     for enqueueing into the human moderation queue.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)

Run:
  uv run python examples/11_concurrent_citation_grounding.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from det_spine import (
    AgentConfig,
    AgentEvent,
    AgentPolicy,
    AgentResult,
    AgentService,
    BudgetLimits,
    ModelSettings,
    Postcondition,
    RunStartedEvent,
    TariffRates,
    TerminationReason,
    Tool,
    ToolContext,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
    get_current_run_id,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

# Series passport shared across multiple sibling SKUs listed on adjacent rows.
SERIES_PASSPORTS: dict[str, dict[str, str]] = {
    "PASS-PUMP-X": {
        "specs_table": (
            "SERIES PUMP-X TECHNICAL PASSPORT (Rev. 2026-04)\n"
            "Row 1 | SKU: PUMP-X100 | Max Pressure: 6.5 bar | Flow Rate: 45 L/min | Power: 750 W\n"
            "Row 2 | SKU: PUMP-X150 | Max Pressure: 8.0 bar | Flow Rate: 62 L/min | Power: 1100 W\n"
            "Row 3 | SKU: PUMP-X200 | Max Pressure: 10.5 bar | Flow Rate: 85 L/min | Power: 1500 W\n"
        ),
        "operating_limits": (
            "OPERATING LIMITS\n"
            "PUMP-X100: fluid temp 5..60 C, inlet DN25.\n"
            "PUMP-X150: fluid temp 5..75 C, inlet DN32.\n"
            "PUMP-X200: fluid temp 5..90 C, inlet DN40.\n"
        ),
    },
}


class EvidenceBuffer:
    """Thread-safe per-run store isolating retrieved passport text by `run_id` across concurrent runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks_by_run: dict[str, list[str]] = {}

    def record(self, run_id: str, chunk: str) -> None:
        with self._lock:
            self._chunks_by_run.setdefault(run_id, []).append(chunk)

    def get_chunks(self, run_id: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._chunks_by_run.get(run_id, ()))

    def clear(self, run_id: str) -> None:
        with self._lock:
            self._chunks_by_run.pop(run_id, None)

    def active_run_count(self) -> int:
        with self._lock:
            return len(self._chunks_by_run)


class RunIdCaptureSink:
    """Non-blocking EventSink capturing run_id on RunStartedEvent so `finally` can always clear evidence."""

    def __init__(self) -> None:
        self.run_id: str | None = None

    async def on_event(self, event: AgentEvent) -> None:
        if isinstance(event, RunStartedEvent):
            self.run_id = event.run_id


class ReadPassportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passport_id: str = Field(min_length=1, description="Series passport ID, e.g. 'PASS-PUMP-X'.")
    section: str = Field(
        min_length=1,
        description="Section name inside the passport ('specs_table' or 'operating_limits').",
    )


class GroundedAttribute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str = Field(min_length=1)
    value: str = Field(min_length=1)
    verbatim_quote: str = Field(min_length=5)


@dataclass(frozen=True, slots=True)
class ModerationItem:
    sku: str
    attribute: str
    run_id: str
    reason: TerminationReason
    verified: bool
    candidate_answer: str | None


class SiblingConfusionModel(WrapperModel):
    """
    WrapperModel simulating a model that persistently cites a neighboring SKU's row.

    Allows tool calls to execute normally so the evidence buffer is populated, then replaces
    text answers with a wrong-SKU triple so `postcondition_limit=2` fires deterministically.
    """

    def __init__(self, wrapped: Model, *, wrong_payload: dict[str, Any]) -> None:
        super().__init__(wrapped)
        self._wrong_json = json.dumps(wrong_payload, ensure_ascii=False)

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        has_tool_calls = any(isinstance(part, ToolCallPart) for part in response.parts)
        if has_tool_calls:
            return response
        return replace(response, parts=[TextPart(content=self._wrong_json)])


def build_passport_tool(evidence_buffer: EvidenceBuffer) -> Tool:
    """Create a concurrency-safe, context-aware tool recording retrieved sections per run_id."""

    async def read_passport_section(
            ctx: ToolContext,
            passport_id: str,
            section: str,
    ) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        active_run_id = get_current_run_id()
        assert active_run_id == ctx.run_id, (
            f"ContextVar run_id mismatch: {active_run_id!r} != {ctx.run_id!r}"
        )

        passport = SERIES_PASSPORTS.get(passport_id)
        if passport is None:
            return {"error": f"Passport '{passport_id}' not found."}
        text = passport.get(section)
        if text is None:
            return {
                "error": f"Section '{section}' not found. Available: {sorted(passport)}",
            }

        evidence_buffer.record(active_run_id, text)
        return {"passport_id": passport_id, "section": section, "text": text}

    return Tool(
        name="read_passport_section",
        description="Read a named section from a series technical passport.",
        fn=read_passport_section,
        args_model=ReadPassportArgs,
        concurrency_safe=True,
        takes_context=True,
        strict=True,
    )


def make_citation_postcondition(
        *,
        expected_sku: str,
        evidence_buffer: EvidenceBuffer,
) -> Postcondition:
    """Build a synchronous postcondition verifying (sku, value, verbatim_quote) against this run's buffer."""

    def _verify(answer: str) -> tuple[bool, str]:
        run_id = get_current_run_id()
        if run_id is None:
            return False, "Internal error: active run_id is unavailable."

        chunks = evidence_buffer.get_chunks(run_id)
        if not chunks:
            return False, "Read the passport via read_passport_section before producing an answer."

        try:
            parsed = GroundedAttribute.model_validate_json(answer)
        except ValidationError as exc:
            return False, (
                "Return strictly raw JSON with keys sku, value, verbatim_quote. "
                f"Validation error: {exc.errors(include_url=False)}"
            )

        if parsed.sku.strip() != expected_sku:
            return False, (
                f"SKU mismatch: expected '{expected_sku}', got '{parsed.sku}'. "
                "Do not substitute a neighboring SKU from the series table."
            )

        quote = parsed.verbatim_quote.strip()
        if not any(quote in chunk for chunk in chunks):
            return False, (
                "verbatim_quote was not found verbatim in the passport sections retrieved in this run. "
                "Copy the exact line from read_passport_section without paraphrasing."
            )

        if expected_sku not in quote:
            return False, (
                f"verbatim_quote does not contain target SKU '{expected_sku}'. "
                "Quote the exact table row belonging to the requested SKU."
            )

        if parsed.value.strip() not in quote:
            return False, (
                f"Value '{parsed.value}' does not appear verbatim inside verbatim_quote. "
                "Use the exact value from the quoted row."
            )

        return True, "citation_grounded_ok"

    return _verify


EXTRACTOR_PROMPT = (
    "You are a technical catalog extraction specialist. "
    "First call read_passport_section(passport_id='PASS-PUMP-X', section='specs_table') to inspect the passport. "
    "Find ONLY the exact row for the requested SKU — never confuse it with neighboring rows in the series table. "
    "Respond strictly with raw JSON without markdown fences: "
    '{"sku": "<requested SKU>", "value": "<exact attribute value>", "verbatim_quote": "<exact row substring>"}.'
)


async def run_grounded_extraction(
        *,
        service: AgentService,
        evidence_buffer: EvidenceBuffer,
        moderation_queue: list[ModerationItem],
        sku: str,
        attribute: str,
) -> AgentResult:
    """Execute one extraction run with guaranteed per-run evidence buffer cleanup in `finally`."""
    sink = RunIdCaptureSink()
    prompt = [
        SimpleNamespace(
            role="user",
            content=(
                f"Extract '{attribute}' for SKU '{sku}' from passport 'PASS-PUMP-X'. "
                "Include the exact row substring in verbatim_quote."
            ),
        )
    ]

    try:
        result = await service.run(
            prompt,
            postcondition=make_citation_postcondition(
                expected_sku=sku,
                evidence_buffer=evidence_buffer,
            ),
            postcondition_name="citation_grounding",
            event_sink=sink,
        )
    finally:
        # Guaranteed cleanup even on TimeoutError, CancelledError, or unhandled exceptions.
        if sink.run_id is not None:
            evidence_buffer.clear(sink.run_id)

    if result.reason is TerminationReason.POSTCONDITION_FAILED:
        moderation_queue.append(
            ModerationItem(
                sku=sku,
                attribute=attribute,
                run_id=result.run_id,
                reason=result.reason,
                verified=result.verified,
                candidate_answer=result.answer,
            )
        )

    return result


def print_result(label: str, sku: str, result: AgentResult) -> None:
    print("-" * 76)
    print(
        f"{label} | SKU={sku} | reason={result.reason.value} | verified={result.verified} | "
        f"steps={result.steps} | cost=${result.cost:.5f}"
    )
    print(f"Answer: {(result.answer or '<None>').strip()}")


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

    evidence_buffer = EvidenceBuffer()
    moderation_queue: list[ModerationItem] = []
    passport_tool = build_passport_tool(evidence_buffer)

    base_model_settings = ModelSettings(
        model_name=model_name,
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=512,
        tariff=TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
        ),
    )
    base_policy = AgentPolicy(
        empty_limit=2,
        repeat_limit=2,
        postcondition_limit=2,  # 1 initial check + up to 2 retries -> POSTCONDITION_FAILED on 3rd failure
        finalize_on_max_steps=False,
    )
    base_budget = BudgetLimits(
        max_steps=6,  # Leaves room for 1 tool call + 3 verification attempts before BUDGET_STEPS
        max_seconds=45.0,
        max_tokens=16_000,
        max_cost=0.05,
    )
    tool_defaults = ToolSettings(timeout_seconds=5.0, max_output_chars=4_000)

    with tempfile.TemporaryDirectory(prefix="det_spine_grounding_") as tmp_dir:
        with TraceWriter(Path(tmp_dir)) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                def build_base_model(settings: ModelSettings) -> Model:
                    if api_mode == "chat":
                        return create_openai_chat_model(settings, client=client)
                    return create_openai_responses_model(settings, client=client)

                shared_semaphore = asyncio.Semaphore(4)

                live_services = build_agent_services(
                    {
                        "passport_extractor": AgentConfig(
                            model=base_model_settings,
                            policy=base_policy,
                            budget=base_budget,
                            tool_defaults=tool_defaults,
                            system_prompt=EXTRACTOR_PROMPT,
                            tools=("read_passport_section",),
                            max_concurrent_runs=3,
                        ),
                    },
                    model_factory=build_base_model,
                    trace_writer=trace_writer,
                    tools=[passport_tool],
                    semaphore=shared_semaphore,
                    queue_timeout_seconds=15.0,
                )

                # Separate service wrapping the live model to deterministically simulate sibling-SKU substitution.
                confused_services = build_agent_services(
                    {
                        "confused_extractor": AgentConfig(
                            model=base_model_settings,
                            policy=base_policy,
                            budget=base_budget,
                            tool_defaults=tool_defaults,
                            system_prompt=EXTRACTOR_PROMPT,
                            tools=("read_passport_section",),
                        ),
                    },
                    model_factory=lambda m: SiblingConfusionModel(
                        build_base_model(m),
                        wrong_payload={
                            "sku": "PUMP-X150",
                            "value": "6.5 bar",  # Taken from neighboring PUMP-X100 row
                            "verbatim_quote": (
                                "Row 1 | SKU: PUMP-X100 | Max Pressure: 6.5 bar | "
                                "Flow Rate: 45 L/min | Power: 750 W"
                            ),
                        },
                    ),
                    trace_writer=trace_writer,
                    tools=[passport_tool],
                    semaphore=shared_semaphore,
                    queue_timeout_seconds=15.0,
                )

                # Scenario 1: 3 sibling SKUs extracted concurrently with isolated per-run evidence buffers.
                target_jobs = [
                    ("PUMP-X100", "Max Pressure", "6.5 bar"),
                    ("PUMP-X150", "Max Pressure", "8.0 bar"),
                    ("PUMP-X200", "Max Pressure", "10.5 bar"),
                ]
                concurrent_results = await asyncio.gather(
                    *(
                        run_grounded_extraction(
                            service=live_services["passport_extractor"],
                            evidence_buffer=evidence_buffer,
                            moderation_queue=moderation_queue,
                            sku=sku,
                            attribute=attr,
                        )
                        for sku, attr, _ in target_jobs
                    )
                )

                # Scenario 2: Persistent sibling substitution hits postcondition_limit=2 -> moderation queue.
                failed_result = await run_grounded_extraction(
                    service=confused_services["confused_extractor"],
                    evidence_buffer=evidence_buffer,
                    moderation_queue=moderation_queue,
                    sku="PUMP-X150",
                    attribute="Max Pressure",
                )

            assert trace_writer.flush()

        for (sku, _, expected_val), res in zip(target_jobs, concurrent_results, strict=True):
            print_result("1. Concurrent live extraction", sku, res)
            assert res.verified and res.reason is TerminationReason.DONE
            assert res.answer is not None
            parsed = GroundedAttribute.model_validate_json(res.answer)
            assert parsed.sku == sku
            assert parsed.value == expected_val

        print_result("2. Sibling substitution -> moderation queue", "PUMP-X150", failed_result)
        assert failed_result.reason is TerminationReason.POSTCONDITION_FAILED
        assert failed_result.verified is False
        assert failed_result.answer is not None
        assert len(moderation_queue) == 1
        assert moderation_queue[0].verified is False
        assert moderation_queue[0].candidate_answer == failed_result.answer

        # Verify zero evidence buffer leaks after all runs completed.
        assert evidence_buffer.active_run_count() == 0

        # Zero-PII audit: passport rows and verbatim quotes must never appear in JSONL traces.
        for res in (*concurrent_results, failed_result):
            assert res.trace_path is not None
            raw_jsonl = Path(res.trace_path).read_text(encoding="utf-8")
            for raw_text in ("SERIES PUMP-X TECHNICAL PASSPORT", "6.5 bar", "8.0 bar", "10.5 bar"):
                assert raw_text not in raw_jsonl, f"Passport text leaked to JSONL trace: {raw_text!r}"

        print("=" * 76)
        print(
            f"All checks passed | active_evidence_buffers={evidence_buffer.active_run_count()} | "
            f"moderation_queue_items={len(moderation_queue)}"
        )


if __name__ == "__main__":
    asyncio.run(main())
