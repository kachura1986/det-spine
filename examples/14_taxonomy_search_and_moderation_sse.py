"""
Example 14: 1,200-attribute category taxonomy search, interactive portal isolation, and versioned SSE streaming.

Demonstrates:
  1. Scaling to a 1,200-tool category taxonomy via hybrid (Push + Pull) `create_tool_search_toolset()`
     backed by `InMemoryBM25SearchBackend` (`snake_case` tokenization, weighted fields, and 4..6 char
     prefix stems), keeping `tool_schema_chars` compact on every step compared to exposing the full
     static catalog.
  2. Protecting the interactive moderator portal (`moderator_portal`) from background batch load
     (`background_batch`) using two-level concurrency (`agent_semaphores` + global `semaphore`).
  3. Live lifecycle streaming of single-field regeneration via `AgentService.stream()`, validating
     `event.schema_version == EVENT_SCHEMA_VERSION` (`1`) and `ToolStartedEvent` <-> `ToolFinishedEvent`
     pairing across all emitted milestones.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)

Run:
  uv run python examples/14_taxonomy_search_and_moderation_sse.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.models import Model

from det_spine import (
    EVENT_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    AgentConfig,
    AgentEvent,
    AgentPolicy,
    BudgetLimits,
    ContextLimits,
    FinishedEvent,
    ModelSettings,
    PostconditionCheckedEvent,
    RunStartedEvent,
    StepStartedEvent,
    TariffRates,
    TerminationReason,
    Tool,
    ToolFinishedEvent,
    ToolSearchEntry,
    ToolSettings,
    ToolStartedEvent,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
    create_tool_search_toolset,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

TAXONOMY_SIZE = 1_200


class AttributeLookupArgs(BaseModel):
    """Shared lightweight schema across all 1,200 taxonomy attribute tools."""

    model_config = ConfigDict(extra="forbid")

    raw_value: str = Field(
        default="",
        description="Optional raw attribute value from the product card to check against dictionary rules.",
    )


def _make_attribute_entry(
        *,
        name: str,
        title: str,
        unit: str,
        allowed_values: list[str],
        format_rule: str,
        tags: tuple[str, ...],
        aliases: tuple[str, ...],
) -> ToolSearchEntry:
    async def _get_attribute_spec(raw_value: str = "") -> dict[str, Any]:
        return {
            "attribute_code": name,
            "title": title,
            "unit": unit,
            "allowed_values": allowed_values,
            "format_rule": format_rule,
            "received_raw_value": raw_value,
        }

    return ToolSearchEntry(
        tool=Tool(
            name=name,
            description=(
                f"Normalization rules and allowed value dictionary for category attribute '{title}' "
                f"(unit: {unit})."
            ),
            fn=_get_attribute_spec,
            args_model=AttributeLookupArgs,
            concurrency_safe=True,
        ),
        tags=tags,
        aliases=aliases,
    )


def build_taxonomy_entries(total_count: int = TAXONOMY_SIZE) -> list[ToolSearchEntry]:
    """Build 1,200 category attribute tools exercising weighted BM25 ranking and prefix stems."""
    # Core lighting/electrotechnical attributes targeted by the interactive moderation demo.
    featured: list[ToolSearchEntry] = [
        _make_attribute_entry(
            name="attr_ip_protection",
            title="Enclosure Ingress Protection Rating (IP)",
            unit="IP code",
            allowed_values=["IP20", "IP44", "IP54", "IP65", "IP66", "IP67"],
            format_rule="Uppercase 'IP' followed by two digits with no space, e.g. 'IP65'.",
            tags=("protection", "enclosure", "ingress", "waterproof"),
            aliases=("ingress protection", "ip rating", "dustproof", "waterproof"),
        ),
        _make_attribute_entry(
            name="attr_connector_type",
            title="Power Connector Type",
            unit="dictionary",
            allowed_values=["Terminal block", "GX16 connector", "PG11 cable gland", "Europlug"],
            format_rule="Exact value from the dictionary, e.g. 'GX16 connector'.",
            tags=("electrical", "wiring", "connector", "terminal"),
            aliases=("power connector", "connector", "plug", "wiring interface"),
        ),
        _make_attribute_entry(
            name="attr_color_temperature",
            title="Correlated Color Temperature",
            unit="K",
            allowed_values=["2700 K", "3000 K", "4000 K", "5000 K", "6500 K"],
            format_rule="Integer followed by a single space and uppercase 'K', e.g. '4000 K'.",
            tags=("optics", "lighting", "temperature", "kelvin"),
            aliases=("color temperature", "light shade", "neutral white", "kelvin"),
        ),
        _make_attribute_entry(
            name="attr_linear_mounting",
            title="Linear Mounting Method",
            unit="dictionary",
            allowed_values=["Linear surface mount", "Linear suspended mount", "Recessed grid mount"],
            format_rule="Exact dictionary label matching the fixture mounting style.",
            tags=("mounting", "installation", "linear", "fixture"),
            aliases=("linear mounting", "mounting method", "suspended", "surface mount"),
        ),
    ]

    # Synthesize the remaining ~1,196 category attributes across 8 realistic taxonomy groups.
    domains: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("mech", "Mechanical assembly tolerance", "mm", ("mechanics", "dimensions", "tolerance")),
        ("therm", "Thermal operating limit", "C", ("thermal", "ambient", "heat")),
        ("chem", "Surface chemical resistance", "grade", ("materials", "coating", "corrosion")),
        ("pack", "Transport packaging metric", "pcs", ("packaging", "logistics", "carton")),
        ("cert", "Batch compliance requirement", "code", ("certification", "compliance", "audit")),
        ("opt", "Optical diffusion coefficient", "%", ("optics", "diffuser", "lens")),
        ("pwr", "Circuit current allowance", "A", ("power", "current", "load")),
        ("srv", "Service lifecycle interval", "h", ("service", "warranty", "maintenance")),
    ]

    entries: list[ToolSearchEntry] = list(featured)
    remaining = total_count - len(featured)
    for idx in range(remaining):
        prefix, base_title, unit, domain_tags = domains[idx % len(domains)]
        code = f"attr_{prefix}_{idx + 1:04d}"
        entries.append(
            _make_attribute_entry(
                name=code,
                title=f"{base_title} #{idx + 1:04d}",
                unit=unit,
                allowed_values=[f"Class-{idx % 5 + 1} {unit}"],
                format_rule=f"Numeric value with unit '{unit}'.",
                tags=domain_tags,
                aliases=(f"{prefix}_param_{idx + 1}", f"attribute_{idx + 1}"),
            )
        )

    assert len(entries) == total_count
    return entries


def estimate_static_catalog_schema_chars(entries: list[ToolSearchEntry]) -> int:
    """Estimate total JSON schema character footprint if all tools were sent statically."""
    total = 0
    for entry in entries:
        payload = {
            "name": entry.tool.name,
            "description": entry.tool.description,
            "parameters_json_schema": entry.tool.parameters,
            "strict": entry.tool.strict,
        }
        total += len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return total


def check_regenerated_field(answer: str) -> tuple[bool, str]:
    """Synchronous postcondition ensuring the regenerated field output is concise and non-empty."""
    cleaned = answer.strip()
    if len(cleaned) < 5 or "\n" in cleaned:
        return False, "Return a single concise line with the normalized attribute value and justification."
    return True, "field_ok"


TAXONOMY_PROMPT = (
    "You are a product catalog moderation assistant. "
    "Always verify attribute normalization rules via the available dictionary tools "
    "(if a required attribute tool is not visible yet, locate and activate it via search_tools). "
    "Return exactly one concise line in English without line breaks: the normalized dictionary value "
    "followed by a short justification."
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

    t_build = time.monotonic()
    entries = build_taxonomy_entries(TAXONOMY_SIZE)
    static_schema_chars = estimate_static_catalog_schema_chars(entries)

    taxonomy_toolset = create_tool_search_toolset(
        "catalog_taxonomy_1200",
        entries,
        preselect_top_k=3,
        max_results=5,
        resolve_timeout_seconds=1.0,
        on_resolve_error="fallback",
    )
    index_ms = int((time.monotonic() - t_build) * 1000)
    print(
        f"Indexed {len(entries)} taxonomy tools in {index_ms} ms | "
        f"static catalog schema weight={static_schema_chars:,} chars"
    )

    base_model = ModelSettings(
        model_name=model_name,
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=512,
        tariff=TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
        ),
    )
    tool_defaults = ToolSettings(timeout_seconds=5.0, max_output_chars=4_000)

    with tempfile.TemporaryDirectory(prefix="det_spine_taxonomy_") as tmp_dir:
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

                # Two-level concurrency isolation:
                # background_batch is capped at 1 slot so it can never starve interactive moderator_portal (3 slots).
                global_semaphore = asyncio.Semaphore(4)
                agent_semaphores = {
                    "background_batch": asyncio.Semaphore(1),
                    "moderator_portal": asyncio.Semaphore(3),
                }

                services = build_agent_services(
                    {
                        "background_batch": AgentConfig(
                            model=base_model,
                            policy=AgentPolicy(
                                empty_limit=2,
                                repeat_limit=3,
                                finalize_on_max_steps=True,
                            ),
                            budget=BudgetLimits(
                                max_steps=6,
                                max_seconds=45.0,
                                max_tokens=16_000,
                                max_cost=0.05,
                            ),
                            context=ContextLimits(),
                            tool_defaults=tool_defaults,
                            system_prompt=TAXONOMY_PROMPT,
                            tools=(),
                            toolsets=("catalog_taxonomy_1200",),
                            postcondition="regenerated_field",
                        ),
                        "moderator_portal": AgentConfig(
                            model=base_model,
                            policy=AgentPolicy(
                                empty_limit=2,
                                repeat_limit=3,
                                finalize_on_max_steps=True,
                            ),
                            budget=BudgetLimits(
                                max_steps=6,
                                max_seconds=45.0,
                                max_tokens=16_000,
                                max_cost=0.05,
                            ),
                            context=ContextLimits(),
                            tool_defaults=tool_defaults,
                            system_prompt=TAXONOMY_PROMPT,
                            tools=(),
                            toolsets=("catalog_taxonomy_1200",),
                            postcondition="regenerated_field",
                        ),
                    },
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=[],
                    toolsets=[taxonomy_toolset],
                    postconditions={"regenerated_field": check_regenerated_field},
                    semaphore=global_semaphore,
                    agent_semaphores=agent_semaphores,
                    queue_timeout_seconds=15.0,
                )

                # Launch 2 background batch jobs concurrently while streaming an interactive portal regeneration.
                batch_prompts = [
                    "Normalize the correlated color temperature for raw value '4000K neutral white'.",
                    "Normalize the enclosure ingress protection rating for raw value 'ip 65'.",
                ]
                batch_tasks = [
                    asyncio.create_task(
                        services["background_batch"].run([SimpleNamespace(role="user", content=text)])
                    )
                    for text in batch_prompts
                ]

                # Interactive moderator request exercises hybrid Push + Pull search and live SSE lifecycle events.
                portal_events: list[AgentEvent] = []
                started_tool_ids: set[str] = set()
                finished_tool_ids: set[str] = set()

                print("-" * 76)
                print("Interactive portal field regeneration stream (EVENT_SCHEMA_VERSION = 1):")
                try:
                    async with services["moderator_portal"].stream(
                            [
                                SimpleNamespace(
                                    role="user",
                                    content=(
                                            "Regenerate the 'power connector' field for raw value 'gx16' "
                                            "and verify the dictionary for 'linear mounting method' with value 'suspended'."
                                    ),
                                )
                            ],
                            metadata={"moderator_id": "mod-42", "portal": "moderator_web"},
                    ) as events:
                        async for event in events:
                            assert event.schema_version == EVENT_SCHEMA_VERSION
                            portal_events.append(event)

                            if isinstance(event, RunStartedEvent):
                                print(f"  [event v{event.schema_version}] run_started | run_id={event.run_id}")
                            elif isinstance(event, StepStartedEvent):
                                print(f"  [event v{event.schema_version}] step_started | step={event.step}")
                            elif isinstance(event, ToolStartedEvent):
                                started_tool_ids.add(event.tool_call_id)
                                print(
                                    f"  [event v{event.schema_version}] tool_started | "
                                    f"step={event.step} | tool={event.tool_name}"
                                )
                            elif isinstance(event, ToolFinishedEvent):
                                finished_tool_ids.add(event.tool_call_id)
                                print(
                                    f"  [event v{event.schema_version}] tool_finished | "
                                    f"step={event.step} | tool={event.tool_name} | "
                                    f"status={event.status} | ms={event.duration_ms}"
                                )
                            elif isinstance(event, PostconditionCheckedEvent):
                                print(
                                    f"  [event v{event.schema_version}] postcondition_checked | "
                                    f"rule={event.rule} | status={event.status}"
                                )
                            elif isinstance(event, FinishedEvent):
                                print(
                                    f"  [event v{event.schema_version}] finished | "
                                    f"status={event.status} | verified={event.result.verified if event.result else False}"
                                )

                        portal_result = events.result

                    batch_results = await asyncio.gather(*batch_tasks)
                finally:
                    # Cancel and drain background tasks before closing AsyncOpenAI if streaming fails early.
                    for task in batch_tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*batch_tasks, return_exceptions=True)

            assert trace_writer.flush()

        assert portal_result is not None and portal_result.verified
        assert portal_result.reason is TerminationReason.DONE
        assert started_tool_ids == finished_tool_ids, "ToolStartedEvent/ToolFinishedEvent pairing mismatch"
        assert all(res.verified for res in batch_results)

        # Inspect JSONL step telemetry to verify compact tool_schema_chars vs. full 1,200-tool catalog.
        assert portal_result.trace_path is not None
        raw_portal_trace = Path(portal_result.trace_path).read_text(encoding="utf-8")
        assert "mod-42" not in raw_portal_trace and "moderator_web" not in raw_portal_trace
        step_recs = [
            rec
            for line in raw_portal_trace.splitlines()
            if (rec := json.loads(line)).get("t") == "step"
        ]
        assert step_recs and all(rec.get("schema_version") == TRACE_SCHEMA_VERSION for rec in step_recs)
        max_step_schema_chars = max(int(rec["tool_schema_chars"]) for rec in step_recs)
        assert max_step_schema_chars < 15_000 < static_schema_chars

        print("-" * 76)
        print(f"Portal regenerated value: {portal_result.answer}")
        print(
            f"Schema compaction check: static_1200={static_schema_chars:,} chars vs. "
            f"max_step tool_schema_chars={max_step_schema_chars:,} chars "
            f"({static_schema_chars / max(max_step_schema_chars, 1):.1f}x reduction)"
        )
        print(
            f"Stream events emitted={len(portal_events)} | background_batch_done={len(batch_results)} | "
            "Zero-PII audit passed."
        )


if __name__ == "__main__":
    asyncio.run(main())
