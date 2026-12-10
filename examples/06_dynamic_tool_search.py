"""
Example 06: Hybrid dynamic tool search (Push + Pull) across 25 enterprise entity tools.

Demonstrates:
  1. Scaling to 25 read-only domain tools (crm_*, billing_*, inventory_*, logistics_*, hr_*)
     with concurrency_safe=True, lexical aliases, and read-only ToolContext (takes_context=True)
     for reading tenant_id from run metadata without exposing it in the LLM schema.
  2. Hybrid Push + Pull search (create_tool_search_toolset with preselect_top_k=3):
     - Scenario 1: Push preselects crm_get_customer and billing_list_invoices on step 1
       (0 extra search steps, parallel batch execution); when the invoice references a
       shipment_id, the model calls search_tools("shipment warehouse") (Pull) to activate
       logistics_get_shipment and inventory_check_stock and finishes the task.
  3. Resilience and PII-minimized trace auditing:
     - Scenario 2: a slow/flaky ToolSearchBackend exceeds resolve_timeout_seconds on Push
       (graceful fallback + toolset_resolve_error trace event) and exceeds timeout_seconds
       inside search_tools (ToolErrorCode.TEMPORARY_FAILURE with retry hint); verifies that
       raw search queries, customer PII, and metadata never appear in the JSONL trace.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/06_dynamic_tool_search.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    InMemoryBM25SearchBackend,
    ModelSettings,
    TariffRates,
    Tool,
    ToolContext,
    ToolSearchEntry,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_base_tools,
    create_openai_responses_model,
    create_tool_search_toolset,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


class EntityIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(min_length=1, description="Target entity identifier.")


class QueryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filter_text: str = Field(default="", description="Optional filter substring.")


def _make_stub_entry(
        *,
        name: str,
        description: str,
        tags: tuple[str, ...],
        aliases: tuple[str, ...],
        payload: dict[str, Any],
) -> ToolSearchEntry:
    """Create a read-only concurrency-safe stub tool wrapped in ToolSearchEntry."""

    async def _fn(filter_text: str = "") -> dict[str, Any]:
        await asyncio.sleep(0.01)
        return {"tool": name, "filter": filter_text, **payload}

    return ToolSearchEntry(
        tool=Tool(
            name=name,
            description=description,
            fn=_fn,
            args_model=QueryArgs,
            concurrency_safe=True,
        ),
        tags=tags,
        aliases=aliases,
    )


def build_enterprise_entries() -> list[ToolSearchEntry]:
    """Build 25 read-only enterprise entity tools across 5 domains (5 per domain)."""

    # --- CRM domain (5 tools; crm_get_customer reads tenant_id from ToolContext.metadata) ---
    async def crm_get_customer(ctx: ToolContext, entity_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        tenant_id = ctx.metadata.get("tenant_id", "unknown")
        return {
            "tenant_id": tenant_id,
            "customer_id": entity_id,
            "full_name": "Ivan Petrov",
            "email": "ivan.petrov@acme.example",
            "tier": "enterprise",
        }

    crm_entries = [
        ToolSearchEntry(
            tool=Tool(
                name="crm_get_customer",
                description="Fetch CRM customer profile by customer ID (scoped by tenant_id context).",
                fn=crm_get_customer,
                args_model=EntityIdArgs,
                concurrency_safe=True,
                takes_context=True,
            ),
            tags=("crm", "customer", "client"),
            aliases=("customer", "client", "buyer", "customer profile"),
        ),
        _make_stub_entry(
            name="crm_list_contacts",
            description="List contact persons linked to a CRM account.",
            tags=("crm", "contacts"),
            aliases=("contacts", "point of contact", "stakeholders"),
            payload={"contacts": ["sales@acme.example"]},
        ),
        _make_stub_entry(
            name="crm_get_deal",
            description="Fetch active sales deal stage and value in CRM.",
            tags=("crm", "deals", "sales"),
            aliases=("deal", "opportunity", "pipeline"),
            payload={"deal_id": "DL-10", "stage": "negotiation"},
        ),
        _make_stub_entry(
            name="crm_list_tickets",
            description="List open support tickets for a customer.",
            tags=("crm", "support", "tickets"),
            aliases=("ticket", "incident", "support case"),
            payload={"open_tickets": 1},
        ),
        _make_stub_entry(
            name="crm_get_account_notes",
            description="Read account manager notes for a CRM customer.",
            tags=("crm", "notes"),
            aliases=("notes", "account comments", "memo"),
            payload={"notes": ["Priority enterprise SLA"]},
        ),
    ]

    # --- Billing domain (5 tools) ---
    async def billing_list_invoices(entity_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {
            "customer_id": entity_id,
            "invoices": [
                {
                    "invoice_id": "INV-2026-881",
                    "status": "paid",
                    "amount_usd": 4250.00,
                    "shipment_id": "SHP-7741",
                    "sku": "SKU-404",
                }
            ],
        }

    billing_entries = [
        ToolSearchEntry(
            tool=Tool(
                name="billing_list_invoices",
                description="List customer invoices, amounts, payment statuses, and linked shipment IDs.",
                fn=billing_list_invoices,
                args_model=EntityIdArgs,
                concurrency_safe=True,
            ),
            tags=("billing", "finance", "invoices"),
            aliases=("invoice", "bill", "statement", "waybill"),
        ),
        _make_stub_entry(
            name="billing_get_payment",
            description="Fetch wire or card payment confirmation details.",
            tags=("billing", "payments"),
            aliases=("payment", "remittance", "settlement"),
            payload={"payment_status": "settled"},
        ),
        _make_stub_entry(
            name="billing_get_balance",
            description="Return current receivable balance and overdue amount.",
            tags=("billing", "balance"),
            aliases=("balance", "receivables", "arrears"),
            payload={"overdue_usd": 0.0},
        ),
        _make_stub_entry(
            name="billing_list_credit_notes",
            description="List issued credit notes and refunds.",
            tags=("billing", "refunds"),
            aliases=("refund", "credit note", "chargeback"),
            payload={"credit_notes": []},
        ),
        _make_stub_entry(
            name="billing_get_contract",
            description="Fetch active billing contract terms and renewal date.",
            tags=("billing", "contracts"),
            aliases=("contract", "agreement", "subscription terms"),
            payload={"renewal": "2027-01-01"},
        ),
    ]

    # --- Inventory domain (5 tools) ---
    async def inventory_check_stock(entity_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {
            "sku": entity_id,
            "warehouse": "WH-MSK-02",
            "available_units": 14,
            "reserved_units": 3,
        }

    inventory_entries = [
        ToolSearchEntry(
            tool=Tool(
                name="inventory_check_stock",
                description="Check available and reserved warehouse stock quantity for a SKU.",
                fn=inventory_check_stock,
                args_model=EntityIdArgs,
                concurrency_safe=True,
            ),
            tags=("inventory", "warehouse", "stock"),
            aliases=("warehouse", "stock", "availability", "on hand"),
        ),
        _make_stub_entry(
            name="inventory_list_warehouses",
            description="List active fulfillment warehouses and regions.",
            tags=("inventory", "warehouse"),
            aliases=("warehouses", "depots", "fulfillment centers"),
            payload={"warehouses": ["WH-MSK-02", "WH-SPB-01"]},
        ),
        _make_stub_entry(
            name="inventory_get_sku",
            description="Fetch SKU catalog specifications and dimensions.",
            tags=("inventory", "catalog"),
            aliases=("sku", "item", "product spec"),
            payload={"weight_kg": 2.4},
        ),
        _make_stub_entry(
            name="inventory_list_reservations",
            description="List active stock reservations by warehouse.",
            tags=("inventory", "reservations"),
            aliases=("reservation", "allocation", "stock hold"),
            payload={"reservations": 3},
        ),
        _make_stub_entry(
            name="inventory_get_reorder_level",
            description="Get minimum reorder threshold for a SKU.",
            tags=("inventory", "procurement"),
            aliases=("reorder", "restock threshold", "replenishment"),
            payload={"reorder_level": 5},
        ),
    ]

    # --- Logistics domain (5 tools) ---
    async def logistics_get_shipment(entity_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {
            "shipment_id": entity_id,
            "status": "packed_at_warehouse",
            "warehouse": "WH-MSK-02",
            "sku": "SKU-404",
            "carrier": "CDEK-Express",
            "eta": "2026-12-06",
        }

    logistics_entries = [
        ToolSearchEntry(
            tool=Tool(
                name="logistics_get_shipment",
                description="Fetch warehouse shipment status, carrier, SKU, and delivery ETA by shipment ID.",
                fn=logistics_get_shipment,
                args_model=EntityIdArgs,
                concurrency_safe=True,
            ),
            tags=("logistics", "shipping", "delivery"),
            aliases=("shipment", "dispatch", "consignment", "delivery"),
        ),
        _make_stub_entry(
            name="logistics_track_parcel",
            description="Fetch latest carrier checkpoint for a parcel tracking number.",
            tags=("logistics", "tracking"),
            aliases=("tracking", "parcel", "package"),
            payload={"checkpoint": "Sorting hub"},
        ),
        _make_stub_entry(
            name="logistics_list_carriers",
            description="List approved logistics carriers and service levels.",
            tags=("logistics", "carriers"),
            aliases=("carrier", "courier", "freight provider"),
            payload={"carriers": ["CDEK-Express", "DHL"]},
        ),
        _make_stub_entry(
            name="logistics_get_delivery_eta",
            description="Estimate transit time between origin warehouse and destination city.",
            tags=("logistics", "eta"),
            aliases=("delivery time", "transit estimate", "eta"),
            payload={"days": 2},
        ),
        _make_stub_entry(
            name="logistics_list_routes",
            description="List scheduled line-haul routes between hubs.",
            tags=("logistics", "routes"),
            aliases=("route", "linehaul", "lane"),
            payload={"routes": ["MSK-SPB", "MSK-KZN"]},
        ),
    ]

    # --- HR domain (5 tools) ---
    hr_entries = [
        _make_stub_entry(
            name="hr_get_employee",
            description="Fetch employee profile, title, and office location.",
            tags=("hr", "people"),
            aliases=("employee", "staff member", "worker"),
            payload={"department": "Operations"},
        ),
        _make_stub_entry(
            name="hr_list_departments",
            description="List company departments and cost centers.",
            tags=("hr", "org"),
            aliases=("department", "division", "org unit"),
            payload={"departments": ["Sales", "Logistics", "Finance"]},
        ),
        _make_stub_entry(
            name="hr_get_vacation_balance",
            description="Check remaining paid time off days for an employee.",
            tags=("hr", "leave"),
            aliases=("vacation", "pto", "time off"),
            payload={"days_left": 12},
        ),
        _make_stub_entry(
            name="hr_list_open_roles",
            description="List currently open hiring requisitions.",
            tags=("hr", "hiring"),
            aliases=("vacancy", "open role", "hiring"),
            payload={"open_roles": 4},
        ),
        _make_stub_entry(
            name="hr_get_manager",
            description="Look up reporting manager for an employee.",
            tags=("hr", "reporting"),
            aliases=("manager", "supervisor", "team lead"),
            payload={"manager": "Head of Operations"},
        ),
    ]

    entries = [*crm_entries, *billing_entries, *inventory_entries, *logistics_entries, *hr_entries]
    assert len(entries) == 25
    return entries


class FlakySearchBackend:
    """Backend wrapper that simulates Push timeout and a first-call search_tools timeout, then recovers."""

    def __init__(self, inner: InMemoryBM25SearchBackend) -> None:
        self._inner = inner
        self.calls = 0

    async def search(self, query: str, *, limit: int) -> Sequence[str]:
        self.calls += 1
        # Call 1 (Push resolver) and Call 2 (first Pull search_tools) exceed their timeouts
        if self.calls <= 2:
            await asyncio.sleep(0.5)
        return await self._inner.search(query, limit=limit)


ASSISTANT_PROMPT = (
    "You are an enterprise operations assistant. Answer concisely in English using tool data. "
    "Use already available entity tools directly. Whenever a tool response mentions a new entity "
    "(such as a shipment_id or SKU) for which you do not yet have a tool, call search_tools with "
    "relevant keywords (e.g. 'shipment warehouse') to activate the needed tools, then invoke them."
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
    entries = build_enterprise_entries()

    hybrid_toolset = create_tool_search_toolset(
        "enterprise_entities",
        entries,
        preselect_top_k=3,
        max_results=5,
        resolve_timeout_seconds=1.0,
        on_resolve_error="fallback",
    )

    flaky_backend = FlakySearchBackend(InMemoryBM25SearchBackend(entries))
    flaky_toolset = create_tool_search_toolset(
        "enterprise_entities_flaky",
        entries,
        backend=flaky_backend,
        preselect_top_k=3,
        max_results=5,
        timeout_seconds=0.1,
        resolve_timeout_seconds=0.1,
        on_resolve_error="fallback",
    )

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
    policy = AgentPolicy(
        empty_limit=2,
        repeat_limit=3,
        finalize_on_max_steps=True,
        max_tool_calls_per_step=4,
        max_concurrent_tools=4,
    )
    budget = BudgetLimits(
        max_steps=8,
        max_seconds=45.0,
        max_tokens=20_000,
        max_cost=0.05,
    )
    tool_defaults = ToolSettings(timeout_seconds=5.0, max_output_chars=4_000)

    with tempfile.TemporaryDirectory(prefix="det_spine_search_") as tmp_dir:
        with TraceWriter(Path(tmp_dir)) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                services = build_agent_services(
                    {
                        "ops_hybrid": AgentConfig(
                            model=base_model,
                            policy=policy,
                            budget=budget,
                            tool_defaults=tool_defaults,
                            system_prompt=ASSISTANT_PROMPT,
                            tools=("get_datetime",),
                            toolsets=("enterprise_entities",),
                        ),
                        "ops_resilient": AgentConfig(
                            model=base_model,
                            policy=policy,
                            budget=budget,
                            tool_defaults=tool_defaults,
                            system_prompt=ASSISTANT_PROMPT,
                            tools=("get_datetime",),
                            toolsets=("enterprise_entities_flaky",),
                        ),
                    },
                    model_factory=lambda m: create_openai_responses_model(m, client=client),
                    trace_writer=trace_writer,
                    tools=create_base_tools(),
                    toolsets=[hybrid_toolset, flaky_toolset],
                    max_concurrent_runs=2,
                )

                # Scenario 1: Hybrid Push + Pull across 25 entities
                res_hybrid = await services["ops_hybrid"].run(
                    [
                        SimpleNamespace(
                            role="user",
                            content=(
                                "Check customer ACME-001 and their invoices. If an invoice lists a "
                                "shipment, check the shipment status and warehouse stock for that SKU."
                            ),
                        )
                    ],
                    metadata={"tenant_id": "TENANT-SECRET-42", "request_token": "TOK-999"},
                )

                # Scenario 2: Push resolver timeout -> fallback, search_tools timeout -> TEMPORARY_FAILURE
                print(
                    "[Scenario 2] Expected search timeout errors below "
                    "(simulated timeouts to demonstrate Push fallback and search_tools TEMPORARY_FAILURE):"
                )
                res_flaky = await services["ops_resilient"].run(
                    [
                        SimpleNamespace(
                            role="user",
                            content="Find customer ACME-001 and list their invoices.",
                        )
                    ],
                    metadata={"tenant_id": "TENANT-SECRET-42", "request_token": "TOK-999"},
                )

            assert trace_writer.flush()

        print_result("1. Hybrid Push + Pull over 25 entities", res_hybrid)
        print_result("2. Search timeout resilience (Push fallback + search_tools retry)", res_flaky)

        # Verify toolset_resolve_error and PII-minimized guarantees in Scenario 2 JSONL trace
        assert res_flaky.trace_path is not None
        raw_flaky_trace = Path(res_flaky.trace_path).read_text(encoding="utf-8")
        flaky_records = [json.loads(line) for line in raw_flaky_trace.splitlines() if line.strip()]

        assert any(
            rec.get("t") == "error"
            and rec.get("kind") == "toolset_resolve_error"
            and rec.get("message") == "enterprise_entities_flaky"
            for rec in flaky_records
        ), "Expected toolset_resolve_error in Scenario 2 trace"

        for trace_path in (res_hybrid.trace_path, res_flaky.trace_path):
            assert trace_path is not None
            raw = Path(trace_path).read_text(encoding="utf-8")
            for pii_secret in (
                    "Ivan Petrov",
                    "ivan.petrov@acme.example",
                    "TENANT-SECRET-42",
                    "TOK-999",
                    "shipment warehouse",
            ):
                assert pii_secret not in raw, f"PII leaked into JSONL trace: {pii_secret!r}"

        print("-" * 72)
        print("PII-minimized trace audit passed: no raw queries, customer PII, or metadata in JSONL.")


if __name__ == "__main__":
    asyncio.run(main())
