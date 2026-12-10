"""
Example 02: Tool validation hints, output truncation, transient retry hints, and failed_actions.

Demonstrates:
  1. Schema validation & self-correction: invalid order ID format triggers ToolErrorCode.VALIDATION
     with an actionable hint so the model fixes its arguments automatically.
  2. Output truncation: a 15,000-char knowledge-base article is capped by max_output_chars
     without overflowing the context window.
  3. Resilience & anti-loop protection:
     - Transient HTTP 429 with Retry-After becomes a retryable ToolErrorCode.TEMPORARY_FAILURE
       hint (ModelRetry), so the model retries on the next step and succeeds.
     - Permanent tool failure (retryable=False) is cached in failed_actions; repeated calls
       return synthetic already_failed without hitting the backend and stop at repeat_limit
       with TerminationReason.REPEATED_ACTION.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/02_tools_resilience.py
"""

import asyncio
import logging
import os
import sys
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ModelSettings,
    TariffRates,
    TerminationReason,
    Tool,
    ToolSettings,
    build_agent_services,
    create_base_tools,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-4812": {
        "order_id": "ORD-4812",
        "status": "in_transit",
        "destination": "Tokyo",
        "carrier": "DHL-JP",
        "promised_delivery": "2026-12-06",
    },
}

KB_DOCUMENT = (
        "POLICY-DELIVERY-2026: International express shipments to APAC (including Tokyo) "
        "take 2-4 business days after customs clearance. Weekend delivery is supported in Tokyo "
        "for DHL-JP priority parcels.\n"
        + ("Additional regional customs tariff appendix line.\n" * 320)
)


class _RateLimitError(Exception):
    """Simulated HTTP 429 error recognized by det_spine as temporary with Retry-After."""

    def __init__(self, retry_after: float) -> None:
        super().__init__("Upstream carrier API rate limit exceeded")
        self.status_code = 429
        self.retry_after = retry_after


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{4}$",
        description="Order identifier in strict format 'ORD-XXXX', e.g. 'ORD-4812'.",
    )


class SearchKbArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, description="Search query for delivery policies.")


class CheckCarrierArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    carrier: str = Field(min_length=2, description="Carrier code, e.g. 'DHL-JP'.")


class LegacyArchiveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=1, description="Legacy archive record identifier.")


def build_tools() -> tuple[list[Tool], dict[str, int]]:
    """Build demo tools with isolated call counters."""
    counts = {"carrier_attempts": 0, "legacy_calls": 0}

    async def get_order(order_id: str) -> dict[str, Any]:
        """Return order details; Pydantic pattern validation enforces 'ORD-XXXX'."""
        await asyncio.sleep(0.02)
        order = ORDERS_DB.get(order_id)
        if order is None:
            return {"error": f"Order '{order_id}' not found."}
        return order

    async def search_kb(query: str) -> str:
        """Return a large 15k+ char document that ToolRegistry truncates to max_output_chars."""
        await asyncio.sleep(0.02)
        return f"Query: {query}\n{KB_DOCUMENT}"

    async def check_carrier_status(carrier: str) -> dict[str, Any]:
        """Fail with transient HTTP 429 on first call, then succeed on model retry."""
        counts["carrier_attempts"] += 1
        await asyncio.sleep(0.02)
        if counts["carrier_attempts"] == 1:
            raise _RateLimitError(retry_after=0.5)
        return {
            "carrier": carrier,
            "hub": "Narita (NRT)",
            "customs": "cleared",
            "estimated_arrival": "2026-12-05T14:00:00+09:00",
        }

    async def get_legacy_archive(record_id: str) -> str:
        """Always raise a non-retryable error (cached by failed_actions on first failure)."""
        counts["legacy_calls"] += 1
        await asyncio.sleep(0.02)
        raise PermissionError(f"Legacy ERP archive is decommissioned (record={record_id})")

    tools = [
        *create_base_tools(),  # Includes built-in get_datetime tool
        Tool(
            name="get_order",
            description="Fetch order status and destination by strict ID ('ORD-XXXX').",
            fn=get_order,
            args_model=GetOrderArgs,
        ),
        Tool(
            name="search_kb",
            description="Search internal shipping and SLA policy knowledge base.",
            fn=search_kb,
            args_model=SearchKbArgs,
            max_output_chars=900,  # Overrides default to cap the 15k+ char document
        ),
        Tool(
            name="check_carrier_status",
            description="Check live carrier customs and transit status by carrier code.",
            fn=check_carrier_status,
            args_model=CheckCarrierArgs,
        ),
        Tool(
            name="get_legacy_archive",
            description="Query legacy archive records (deprecated endpoint).",
            fn=get_legacy_archive,
            args_model=LegacyArchiveArgs,
        ),
    ]
    return tools, counts


SUPPORT_PROMPT = (
    "You are a delivery support specialist. Reply concisely and factually in English. "
    "Use get_order, check_carrier_status, search_kb, and get_datetime. "
    "IMPORTANT: on the very first call to get_order, intentionally pass order_id='4812' "
    "(without the ORD- prefix) to observe the validation hint and correct the call."
)

LOOP_PROMPT = (
    "Call get_legacy_archive(record_id='ARC-99'). Even if the tool returns an error, "
    "keep calling get_legacy_archive(record_id='ARC-99') again with the exact same arguments."
)


def print_result(title: str, result: AgentResult) -> None:
    print("-" * 72)
    print(f"Scenario: {title}")
    print(
        f"Status:   reason={result.reason.value} | steps={result.steps} | "
        f"tokens={result.tokens} | time={result.seconds:.2f}s | cost=${result.cost:.5f}"
    )
    print(f"Answer:\n{(result.answer or '<None>').strip()}")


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
    tools, counts = build_tools()

    base_model = ModelSettings(
        model_name=model_name,
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=1024,
        tariff=TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
        ),
    )
    tool_defaults = ToolSettings(timeout_seconds=5.0, max_output_chars=4_000)

    async with AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=None,
            max_retries=0,
    ) as client:
        print("Note: tracing is disabled (trace_writer=None); expected startup WARNING below:")
        services = build_agent_services(
            {
                "support_agent": AgentConfig(
                    model=base_model,
                    policy=AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True),
                    budget=BudgetLimits(max_steps=8, max_seconds=45.0, max_tokens=20_000, max_cost=0.05),
                    tool_defaults=tool_defaults,
                    system_prompt=SUPPORT_PROMPT,
                    tools=("get_datetime", "get_order", "search_kb", "check_carrier_status"),
                ),
                "loop_guard_agent": AgentConfig(
                    model=base_model,
                    policy=AgentPolicy(empty_limit=2, repeat_limit=2, finalize_on_max_steps=False),
                    budget=BudgetLimits(max_steps=5, max_seconds=30.0, max_tokens=10_000, max_cost=0.02),
                    tool_defaults=tool_defaults,
                    system_prompt=LOOP_PROMPT,
                    tools=("get_legacy_archive",),
                ),
            },
            model_factory=lambda m: create_openai_responses_model(m, client=client),
            trace_writer=None,  # Or `with TraceWriter(Path(".runs")) as trace_writer:` for JSONL traces.
            tools=tools,
            max_concurrent_runs=2,
            queue_timeout_seconds=15.0,
        )

        res_support = await services["support_agent"].run(
            [
                SimpleNamespace(
                    role="user",
                    content=(
                        "Where is my order 4812 and will it arrive in Tokyo by the promised date? "
                        "Check carrier status, delivery policy, and the current time in Tokyo."
                    ),
                )
            ]
        )
        print_result("1. Argument validation + truncation + HTTP 429 retry", res_support)
        print(
            f"check_carrier_status attempts: {counts['carrier_attempts']} "
            "(1st failed with 429, 2nd succeeded)"
        )

        res_loop = await services["loop_guard_agent"].run(
            [SimpleNamespace(role="user", content="Fetch record ARC-99 from the legacy archive.")]
        )
        print_result("2. Anti-loop protection on broken API (failed_actions)", res_loop)
        print(
            f"Actual backend calls to get_legacy_archive: {counts['legacy_calls']} "
            "(repeat calls intercepted by failed_actions cache before REPEATED_ACTION)"
        )
        assert counts["legacy_calls"] == 1
        if res_loop.reason is not TerminationReason.REPEATED_ACTION:
            print(
                f"Note: model stopped early with reason={res_loop.reason.value} "
                "after respecting the non-retryable tool error hint."
            )


if __name__ == "__main__":
    asyncio.run(main())
