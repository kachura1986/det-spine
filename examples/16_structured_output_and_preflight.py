"""
Example 16: Structured output, per-run budget overrides, zero-I/O pre-flight estimation, and trace calibration.

Demonstrates:
  1. In-memory configuration parsing via ``parse_agent_configs()`` with gateway settings
     (``parallel_tool_calls=False``, plus ``seed=42`` in Chat Completions mode).
  2. Declarative structured output (``output_schema`` + ``output_schemas`` catalog -> ``AgentResult.data``
     and canonical ``sort_keys=True`` JSON ``answer``) composed with a domain ``postcondition`` in one attempt.
  3. Synchronous zero-I/O pre-flight checks via ``AgentService.estimate()`` (``PreflightEstimate``):
     - Scenario 1 (static tools): character-for-character parity between ``service.estimate()`` and the first
       real ``t='step'`` JSONL record, per-run ``budget_limits`` override, and flat 5-field token breakdown
       (``in_tokens``, ``out_tokens``, ``cached_tokens``, ``cache_write_tokens``, ``reasoning_tokens``).
     - Scenario 2 (dynamic tool search): 60-tool ``create_tool_search_toolset()`` fits under the
       ``always_visible`` baseline (``has_dynamic_toolsets=True``) even when ``dynamic_pool_schema_chars``
       exceeds ``C = max_estimated_chars - reserved_output_chars``, while ``B_1 <= C`` holds in runtime.
     - Scenario 3 (overflow gate & what-if budgets): synchronous rejection of an oversized prompt
       (``fits_context=False``, ``overflow_code='pinned_turns_too_large'``) and upper-bound cost comparison
       across per-run ``BudgetLimits`` overrides with zero network I/O and zero trace files created.
  4. Offline density calibration via ``det_spine.tracing.calibrate_chars_per_token()`` and Zero-PII audit.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model with seed=42)

Run:
  uv run python examples/16_structured_output_and_preflight.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.models import Model

from det_spine import (
    AgentResult,
    BudgetLimits,
    ModelSettings,
    Postcondition,
    TerminationReason,
    Tool,
    ToolSearchEntry,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
    create_tool_search_toolset,
    parse_agent_configs,
)
from det_spine.context import PreflightEstimate
from det_spine.tracing import calibrate_chars_per_token

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-4812": {
        "order_id": "ORD-4812",
        "customer_email": "alice.secret@example.com",
        "status": "delayed_at_customs",
        "amount_usd": 1480.50,
        "sla_breached": True,
        "internal_note": "SECRET-CUSTOMS-HOLD-7741",
    },
}


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class OrderTriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    status: str = Field(min_length=1)
    risk_level: RiskLevel
    summary: str = Field(min_length=5)


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(description="Order identifier, e.g. 'ORD-4812'.")


class PolicyLookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(default="", description="Optional policy topic filter.")


def build_order_tool(observed_orders: dict[str, dict[str, Any]]) -> Tool:
    """Create a strict, concurrency-safe read tool that records fetched orders for grounding verification."""

    async def get_order_snapshot(order_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        record = ORDERS_DB.get(order_id)
        if record is None:
            return {"error": f"Order '{order_id}' not found."}
        observed_orders[order_id] = record
        return record

    return Tool(
        name="get_order_snapshot",
        description="Fetch order status, SLA breach flag, and amount by exact order_id.",
        fn=get_order_snapshot,
        args_model=GetOrderArgs,
        concurrency_safe=True,
        strict=True,
    )


def make_grounded_order_postcondition(observed_orders: dict[str, dict[str, Any]]) -> Postcondition:
    """Domain postcondition run after output_schema: receives canonical JSON and verifies tool grounding."""

    def _verify(canonical_json: str) -> tuple[bool, str]:
        if not observed_orders:
            return False, "Call get_order_snapshot before producing the final JSON answer."

        parsed = json.loads(canonical_json)
        order_id = parsed.get("order_id")
        record = observed_orders.get(order_id)
        if record is None:
            return False, f"order_id '{order_id}' was not fetched via get_order_snapshot."
        if parsed.get("status") != record["status"]:
            return (
                False,
                f"status must match the database value '{record['status']}' exactly.",
            )
        return True, "grounded_order_ok"

    return _verify


def build_dynamic_ops_entries(count: int = 60) -> list[ToolSearchEntry]:
    """Build a 60-tool operational policy catalog whose full schema footprint exceeds C = 10,000 chars."""

    async def _shipping_sla_policy(topic: str = "") -> dict[str, Any]:
        await asyncio.sleep(0.01)
        return {
            "policy_code": "POL-CUSTOMS-SLA",
            "topic": topic,
            "rule": "Orders delayed at customs with breached SLA are escalated as HIGH risk within 4 hours.",
        }

    entries: list[ToolSearchEntry] = [
        ToolSearchEntry(
            tool=Tool(
                name="policy_customs_sla",
                description="Retrieve international customs delay escalation and SLA breach policy.",
                fn=_shipping_sla_policy,
                args_model=PolicyLookupArgs,
                concurrency_safe=True,
            ),
            tags=("customs", "sla", "escalation", "shipping"),
            aliases=("customs delay", "sla breach", "escalation policy"),
        ),
    ]

    for idx in range(1, count):
        name = f"policy_region_rule_{idx:03d}"

        async def _stub_policy(topic: str = "", code: str = name) -> dict[str, Any]:
            return {"policy_code": code, "topic": topic, "rule": "Standard regional handling."}

        entries.append(
            ToolSearchEntry(
                tool=Tool(
                    name=name,
                    description=(
                        f"Regional operational handbook rule #{idx:03d} covering warehouse handling, "
                        "packaging labels, and routine compliance checks."
                    ),
                    fn=_stub_policy,
                    args_model=PolicyLookupArgs,
                    concurrency_safe=True,
                ),
                tags=("handbook", "operations"),
                aliases=(f"rule_{idx:03d}",),
            )
        )

    assert len(entries) == count
    return entries


def print_estimate(label: str, est: PreflightEstimate) -> None:
    print("-" * 76)
    print(f"Preflight [{label}]:")
    print(
        f"  fits_context={est.fits_context} | overflow_code={est.overflow_code} | "
        f"has_dynamic_toolsets={est.has_dynamic_toolsets}"
    )
    print(
        f"  chars: system={est.system_chars} | window={est.window_chars} | "
        f"base_schemas={est.base_tool_schema_chars} | dynamic_pool={est.dynamic_pool_schema_chars} | "
        f"B_1={est.max_step1_input_chars} / C={est.max_step_input_chars}"
    )
    print(
        f"  tokens/cost (cpt={est.chars_per_token_used}): est_in_tokens={est.estimated_in_tokens} | "
        f"min_in=${est.estimated_min_input_cost:.6f} | "
        f"max_step1=${est.estimated_max_first_step_cost:.6f} | "
        f"upper_bound=${est.estimated_upper_bound_cost:.6f}"
    )
    print(f"  assumptions={list(est.assumptions)}")


def print_result(label: str, result: AgentResult) -> None:
    print(f"Run [{label}]:")
    print(
        f"  reason={result.reason.value} | verified={result.verified} | steps={result.steps} | "
        f"tokens={result.tokens} (in={result.in_tokens}, out={result.out_tokens}, "
        f"cached={result.cached_tokens}, cache_write={result.cache_write_tokens}, "
        f"reasoning={result.reasoning_tokens}) | cost=${result.cost:.6f}"
    )
    if result.data is not None:
        print(f"  data={result.data}")
    else:
        print(f"  answer={(result.answer or '<None>').strip()}")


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

    observed_orders: dict[str, dict[str, Any]] = {}
    order_tool = build_order_tool(observed_orders)
    ops_toolset = create_tool_search_toolset(
        "ops_policy_catalog",
        build_dynamic_ops_entries(60),
        preselect_top_k=3,
        max_results=5,
        resolve_timeout_seconds=1.0,
    )

    base_model_raw: dict[str, Any] = {
        "model_name": model_name,
        "temperature": 0.0,
        "reasoning_effort": None,
        "max_tokens": 512,
        "parallel_tool_calls": False,
        "tariff": {
            "input_cost_per_million": 0.15,
            "output_cost_per_million": 0.60,
            "cached_input_cost_per_million": 0.075,
        },
    }
    if api_mode == "chat":
        # OpenAI Responses API (/v1/responses) rejects seed; Chat Completions forwards it.
        base_model_raw["seed"] = 42

    raw_configs: dict[str, Any] = {
        "order_triage": {
            "model": base_model_raw,
            "policy": {
                "empty_limit": 2,
                "repeat_limit": 2,
                "postcondition_limit": 2,
                "fail_closed_on_budget": True,
                "finalize_on_max_steps": False,
            },
            "budget": {
                "max_steps": 5,
                "max_seconds": 30.0,
                "max_tokens": 8_000,
                "max_cost": 0.05,
            },
            "context": {
                "max_messages": 20,
                "max_estimated_chars": 12_000,
                "reserved_output_chars": 2_000,
                "chars_per_token": 3.5,
            },
            "tool_defaults": {
                "timeout_seconds": 5.0,
                "max_output_chars": 4_000,
            },
            "system_prompt": (
                "You are an order risk triage specialist. First call get_order_snapshot(order_id) to inspect "
                "the order, then respond strictly with a raw JSON object without markdown fences containing keys: "
                "order_id, status (exact database status), risk_level ('low', 'medium', or 'high'), and summary."
            ),
            "tools": ["get_order_snapshot"],
            "output_schema": "order_triage",
            "postcondition": "grounded_order",
        },
        "policy_advisor": {
            "model": base_model_raw,
            "policy": {
                "empty_limit": 2,
                "repeat_limit": 3,
                "finalize_on_max_steps": True,
            },
            "budget": {
                "max_steps": 4,
                "max_seconds": 30.0,
                "max_tokens": 10_000,
                "max_cost": 0.05,
            },
            "context": {
                "max_messages": 20,
                "max_estimated_chars": 12_000,
                "reserved_output_chars": 2_000,
                "chars_per_token": 3.5,
            },
            "tool_defaults": {
                "timeout_seconds": 5.0,
                "max_output_chars": 4_000,
            },
            "system_prompt": (
                "You are an operations policy advisor. Use the available policy tools (or search_tools) "
                "to answer concisely in one sentence in English."
            ),
            "tools": [],
            "toolsets": ["ops_policy_catalog"],
        },
    }

    configs = parse_agent_configs(raw_configs, source="inline_0_12_demo")

    with tempfile.TemporaryDirectory(prefix="det_spine_012_") as tmp_dir:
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
                    configs,
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=[order_tool],
                    toolsets=[ops_toolset],
                    postconditions={"grounded_order": make_grounded_order_postcondition(observed_orders)},
                    output_schemas={"order_triage": OrderTriageResult},
                    max_concurrent_runs=2,
                    queue_timeout_seconds=15.0,
                )

                triage_service = services["order_triage"]
                advisor_service = services["policy_advisor"]

                # --- Scenario 1: Static tools + output_schema + exact parity with first t='step' ---
                triage_dialog = [
                    SimpleNamespace(
                        role="user",
                        content="Triage order ORD-4812 for customer alice.secret@example.com and assess risk.",
                    ),
                ]
                per_run_budget = BudgetLimits(
                    max_steps=4,
                    max_seconds=25.0,
                    max_tokens=6_000,
                    max_cost=0.04,
                )

                triage_est = triage_service.estimate(triage_dialog, budget_limits=per_run_budget)
                print_estimate("1. Static tools (order_triage)", triage_est)
                assert triage_est.fits_context is True
                assert triage_est.has_dynamic_toolsets is False

                triage_res = await triage_service.run(triage_dialog, budget_limits=per_run_budget)
                print_result("1. Static tools (order_triage)", triage_res)
                assert triage_res.reason is TerminationReason.DONE
                assert triage_res.verified is True
                assert triage_res.data is not None
                assert triage_res.answer == json.dumps(triage_res.data, sort_keys=True, ensure_ascii=False)

                # --- Scenario 2: Dynamic 60-tool search baseline vs full pool & B_1 <= C ---
                advisor_dialog = [
                    SimpleNamespace(
                        role="user",
                        content="What is the customs delay escalation policy when SLA is breached?",
                    ),
                ]
                advisor_est = advisor_service.estimate(advisor_dialog)
                print_estimate("2. Dynamic 60-tool search (policy_advisor)", advisor_est)
                assert advisor_est.fits_context is True
                assert advisor_est.has_dynamic_toolsets is True
                assert advisor_est.dynamic_pool_schema_chars > advisor_est.max_step_input_chars
                assert advisor_est.max_step1_input_chars <= advisor_est.max_step_input_chars
                assert "fits_context_uses_always_visible_baseline" in advisor_est.assumptions

                advisor_res = await advisor_service.run(advisor_dialog)
                print_result("2. Dynamic 60-tool search (policy_advisor)", advisor_res)
                assert advisor_res.reason is TerminationReason.DONE_UNVERIFIED

                assert trace_writer.flush()
                trace_count_before_gate = len(list(runs_dir.glob("*.jsonl")))

                # --- Scenario 3: Zero-I/O overflow rejection & per-run what-if budget comparison ---
                overflow_est = triage_service.estimate(
                    [SimpleNamespace(role="user", content="X" * 15_000)]
                )
                print_estimate("3a. Oversized prompt gate (no network/trace)", overflow_est)
                assert overflow_est.fits_context is False
                assert overflow_est.overflow_code == "pinned_turns_too_large"

                tight_est = triage_service.estimate(
                    triage_dialog,
                    budget_limits=BudgetLimits(max_steps=1, max_seconds=15.0, max_tokens=2_000, max_cost=0.01),
                )
                wide_est = triage_service.estimate(
                    triage_dialog,
                    budget_limits=BudgetLimits(max_steps=8, max_seconds=60.0, max_tokens=16_000, max_cost=0.10),
                )
                print(
                    f"What-if upper bound: max_steps=1 -> ${tight_est.estimated_upper_bound_cost:.6f} | "
                    f"max_steps=8 -> ${wide_est.estimated_upper_bound_cost:.6f}"
                )
                assert wide_est.estimated_upper_bound_cost > tight_est.estimated_upper_bound_cost
                assert len(list(runs_dir.glob("*.jsonl"))) == trace_count_before_gate

        # Verify character-for-character parity between Scenario 1 estimate() and first t='step'
        assert triage_res.trace_path is not None
        triage_records = [
            json.loads(line)
            for line in Path(triage_res.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        step1 = next(rec for rec in triage_records if rec["t"] == "step")
        finish_rec = next(rec for rec in triage_records if rec["t"] == "finish")
        assert triage_est.system_chars == step1["system_chars"]
        assert triage_est.window_chars == step1["window_chars"]
        assert triage_est.base_tool_schema_chars == step1["tool_schema_chars"]
        assert triage_est.dropped_msgs == step1["dropped_msgs"]
        assert triage_est.multimodal_parts == step1["multimodal_parts"]
        assert finish_rec["in_tokens"] == triage_res.in_tokens
        assert finish_rec["out_tokens"] == triage_res.out_tokens
        assert finish_rec["cached_tokens"] == triage_res.cached_tokens
        assert finish_rec["cache_write_tokens"] == triage_res.cache_write_tokens
        assert finish_rec["reasoning_tokens"] == triage_res.reasoning_tokens

        # Verify runtime C invariant on every step of Scenario 2
        assert advisor_res.trace_path is not None
        advisor_records = [
            json.loads(line)
            for line in Path(advisor_res.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for rec in advisor_records:
            if rec["t"] == "step":
                step_chars = rec["system_chars"] + rec["window_chars"] + rec["tool_schema_chars"]
                assert step_chars <= advisor_est.max_step_input_chars

        # Offline token-density calibration across recorded traces + Zero-PII audit
        calibrations = calibrate_chars_per_token(
            runs_dir,
            exclude_legacy_without_multimodal_field=True,
        )
        print("=" * 76)
        print("Offline token-density calibration (det_spine.tracing.calibrate_chars_per_token):")
        for agent_key, cal in sorted(calibrations.items(), key=lambda kv: str(kv[0])):
            print(
                f"  agent={agent_key} | steps={cal.sample_steps} | "
                f"weighted={cal.weighted_chars_per_token:.2f} | p20={cal.p20_chars_per_token:.2f} | "
                f"recommended_cpt={cal.recommended_chars_per_token} | "
                f"p50_tool_schemas={cal.p50_tool_schema_chars}"
            )

        for trace_file in runs_dir.glob("*.jsonl"):
            raw = trace_file.read_text(encoding="utf-8")
            for secret in ("alice.secret@example.com", "SECRET-CUSTOMS-HOLD-7741"):
                assert secret not in raw, f"PII leaked into JSONL trace: {secret!r}"

        print("Parity, dynamic C invariant, calibration, and Zero-PII checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
