"""
Example 03: Research agent with strict budget limits and finalize_on_max_steps.

Demonstrates:
  1. Soft budget warning at 80% utilization (Budget.soft_warning() with max_steps=5),
     injected as a trailing [observation] while keeping system_hash invariant across all regular steps.
  2. Graceful degradation via finalize_after_max_steps (Finalization.LLM on BUDGET_STEPS).
  3. Deterministic fallback (Finalization.FALLBACK -> last_tool_ok) when finalization fails.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/03_budget_finalization.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    Finalization,
    ModelSettings,
    TariffRates,
    Tool,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

# Linked chain of reports: each source points to the next report ID,
# forcing the agent to traverse them sequentially step by step.
REPORTS_DB: dict[str, dict[str, Any]] = {
    "start": {
        "product": "Qdrant",
        "language": "Rust",
        "deployment": "Self-hosted / Cloud",
        "pricing_hint": "Free tier 1GB; managed from ~$25/mo",
        "strength": "Fast payload filtering and low RAM footprint",
        "next_report_id": "rep_02_pgvector",
    },
    "rep_02_pgvector": {
        "product": "pgvector",
        "language": "C (PostgreSQL extension)",
        "deployment": "Any PostgreSQL",
        "pricing_hint": "Free within existing DB",
        "strength": "ACID transactions and JOINs with business tables without a separate service",
        "next_report_id": "rep_03_milvus",
    },
    "rep_03_milvus": {
        "product": "Milvus",
        "language": "Go / C++",
        "deployment": "Kubernetes / Zilliz Cloud",
        "pricing_hint": "OSS; serverless pay-as-you-go from $0",
        "strength": "Horizontal scaling to hundreds of millions of vectors",
        "next_report_id": "rep_04_weaviate",
    },
    "rep_04_weaviate": {
        "product": "Weaviate",
        "language": "Go",
        "deployment": "Self-hosted / Weaviate Cloud",
        "pricing_hint": "OSS; managed from ~$25/mo",
        "strength": "Built-in hybrid search (BM25 + vectors) out of the box",
        "next_report_id": "rep_05_pinecone",
    },
    "rep_05_pinecone": {
        "product": "Pinecone",
        "language": "Proprietary managed",
        "deployment": "Cloud only",
        "pricing_hint": "Serverless pay-as-you-go",
        "strength": "Zero operations overhead and predictable SLAs",
        "next_report_id": "rep_06_chroma",
    },
    "rep_06_chroma": {
        "product": "Chroma",
        "language": "Python / Rust",
        "deployment": "Embedded / Client-Server",
        "pricing_hint": "OSS free",
        "strength": "Lowest barrier to entry for prototypes and local scripts",
        "next_report_id": None,
    },
}


class FetchReportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(
        min_length=1,
        description="Report identifier. Start with 'start', then follow next_report_id from each response.",
    )


async def fetch_report(report_id: str) -> str:
    """Mock async tool simulating sequential report retrieval."""
    await asyncio.sleep(0.05)
    report = REPORTS_DB.get(report_id)
    if report is None:
        return json.dumps(
            {"error": f"Report '{report_id}' not found. Start with 'start'."},
            ensure_ascii=False,
        )
    return json.dumps(report, ensure_ascii=False)


FETCH_REPORT_TOOL = Tool(
    name="fetch_report",
    description=(
        "Fetches a report for one vector database and returns JSON with characteristics "
        "and a next_report_id field pointing to the next report."
    ),
    fn=fetch_report,
    args_model=FetchReportArgs,
)


class FailOnFinalizeModel(WrapperModel):
    """Wrapper over a real model: behaves normally during tool steps, fails on finalization."""

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # finalize_after_max_steps always calls request(..., ModelRequestParameters(function_tools=[], ...)).
        # Simulate a fatal provider failure specifically during finalization.
        if not model_request_parameters.function_tools:
            raise RuntimeError("Simulated provider outage during finalization")
        return await self.wrapped.request(messages, model_settings, model_request_parameters)


RESEARCHER_PROMPT = (
    "You are a technical analyst. Gather a summary of vector databases from the internal "
    "report repository. Start with fetch_report(report_id='start') and follow the "
    "next_report_id chain until all reports are collected (next_report_id=null). "
    "Only then write a brief comparison in English. "
    "CRITICAL: if an [observation] WARNING about 80% budget usage appears in the conversation, "
    "do NOT call fetch_report again — immediately produce the final answer from the data "
    "collected so far and state which report you stopped at."
)

USER_QUERY = (
    "Collect all available vector database reports and write a concise summary: "
    "product name, key strength, and pricing hint."
)


def make_config(*, model_name: str, max_steps: int) -> AgentConfig:
    return AgentConfig(
        model=ModelSettings(
            model_name=model_name,
            temperature=0.0,
            reasoning_effort=None,
            max_tokens=512,
            tariff=TariffRates(
                input_cost_per_million=0.15,
                output_cost_per_million=0.60,
            ),
        ),
        policy=AgentPolicy(
            empty_limit=2,
            repeat_limit=2,
            finalize_on_max_steps=True,
        ),
        budget=BudgetLimits(
            max_steps=max_steps,
            max_seconds=30.0,
            max_tokens=16_000,
            max_cost=0.05,
        ),
        tool_defaults=ToolSettings(
            timeout_seconds=5.0,
            max_output_chars=4_000,
        ),
        system_prompt=RESEARCHER_PROMPT,
        tools=("fetch_report",),
    )


def print_result(title: str, result: AgentResult) -> None:
    print("-" * 72)
    print(f"Scenario: {title}")
    print(
        f"Status:   reason={result.reason.value} | finalization={result.finalization.value} | "
        f"steps={result.steps} | tokens={result.tokens} | "
        f"time={result.seconds:.2f}s | cost=${result.cost:.5f}"
    )
    answer_preview = (result.answer or "<None>").strip()
    if len(answer_preview) > 600:
        answer_preview = answer_preview[:600] + "\n...[truncated for display]..."
    print(f"Answer:\n{answer_preview}")


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        print("Example: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
        raise SystemExit(1)

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        print("Example: export MODEL_NAME='gpt-4o-mini'", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None

    with tempfile.TemporaryDirectory(prefix="det_spine_budget_") as tmp_dir:
        with TraceWriter(Path(tmp_dir)) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                def build_model(m: ModelSettings) -> Model:
                    return create_openai_responses_model(m, client=client)

                shared_semaphore = asyncio.Semaphore(2)

                # Primary agents backed by the real model.
                services = build_agent_services(
                    {
                        # On step 5 (4/5 = 0.80), Budget.soft_warning() is injected as a trailing [observation].
                        "researcher_soft_warning": make_config(model_name=model_name, max_steps=5),
                        # With 3 steps (2/3 = 0.67 < 0.80), the agent hits BUDGET_STEPS -> Finalization.LLM.
                        "researcher_hard_finalize": make_config(model_name=model_name, max_steps=3),
                    },
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=[FETCH_REPORT_TOOL],
                    semaphore=shared_semaphore,
                    queue_timeout_seconds=15.0,
                )

                # Dedicated service with a model that fails during finalization -> Finalization.FALLBACK.
                fallback_services = build_agent_services(
                    {
                        "researcher_fallback": make_config(model_name=model_name, max_steps=3),
                    },
                    model_factory=lambda m: FailOnFinalizeModel(build_model(m)),
                    trace_writer=trace_writer,
                    tools=[FETCH_REPORT_TOOL],
                    semaphore=shared_semaphore,
                    queue_timeout_seconds=15.0,
                )

                prompt = [SimpleNamespace(role="user", content=USER_QUERY)]

                res_soft = await services["researcher_soft_warning"].run(prompt)
                res_llm_fin = await services["researcher_hard_finalize"].run(prompt)
                print(
                    "[Scenario 3] Expected provider error during finalization below "
                    "(simulated outage to demonstrate Finalization.FALLBACK):"
                )
                res_fallback = await fallback_services["researcher_fallback"].run(prompt)

            assert trace_writer.flush()

        # Verify system_hash stays invariant across all regular steps (including step 5 with 80% soft_warning
        # injected as a trailing [observation] UserPromptPart to preserve provider prefix caching).
        assert res_soft.trace_path is not None
        step_records = [
            (rec["step"], rec["system_hash"], rec["window_msgs"])
            for line in Path(res_soft.trace_path).read_text(encoding="utf-8").splitlines()
            if (rec := json.loads(line)).get("t") == "step"
        ]
        if step_records:
            base_hash = step_records[0][1]
            assert all(h == base_hash for _, h, _ in step_records), (
                f"Expected invariant system_hash across all regular steps, got: {step_records}"
            )

        print_result("1. Soft budget warning at 80% utilization (max_steps=5)", res_soft)
        if len(step_records) >= 5:
            print(
                f"Trace check:  system_hash invariant across steps 1-5 ({step_records[0][1]}); "
                f"80% soft_warning() injected as trailing [observation] on step 5 "
                f"(window_msgs={step_records[4][2]})"
            )
        print_result("2. Step exhaustion -> Finalization.LLM synthesis (max_steps=3)", res_llm_fin)
        print_result(
            "3. Provider failure on finalization -> Finalization.FALLBACK (last_tool_ok)",
            res_fallback,
        )

        assert res_fallback.finalization is Finalization.FALLBACK, (
            f"Expected Finalization.FALLBACK, got: {res_fallback.finalization}"
        )

        total_cost = res_soft.cost + res_llm_fin.cost + res_fallback.cost
        print("=" * 72)
        print(f"Model: {model_name} | Total cost across 3 runs: ${total_cost:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
