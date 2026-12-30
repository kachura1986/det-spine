"""
Example 18: Multi-turn stateful plan chat with optimistic locking, infeasible rejection, and context trimming.

Demonstrates: external versioned `SessionStore` (ADR 0004) via `takes_context=True` tools,
`ToolDomainError` retryable vs non-retryable split, `output_schema` + `postcondition`
anti-hallucination verification, and context trimming parity between `estimate()` and `t='step'`.

Environment: see examples/README.md (OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL, AGENT_API_MODE).

Run:
  uv run python examples/18_stateful_plan_chat.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.models import Model

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ContextLimits,
    ModelSettings,
    Postcondition,
    TariffRates,
    TerminationReason,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)
from det_spine.context import PreflightEstimate

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# --- Domain & strict tool schemas -----------------------------------------
class PlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    title: str
    cost_usd: int
    mandatory: bool


class EmptyArgs(BaseModel):
    """Strict zero-argument tool schema."""

    model_config = ConfigDict(extra="forbid")


class UpdatePlanArgs(BaseModel):
    """Strict-mode tool schema: extra='forbid', all fields required, no defaults."""

    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(description="Current plan version read from get_plan.")
    remove_optional_codes: list[str] = Field(
        description="Optional workstream codes to remove (pass [] if none)."
    )
    target_budget_usd: int | None = Field(
        description="Requested total budget cap in USD, or null when not capping the budget."
    )


class PlanAssistantReply(BaseModel):
    """Structured output_schema populated into AgentResult.data on verified runs."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["updated", "rejected_infeasible", "clarification_needed", "answered"]
    plan_version: int
    total_cost_usd: int
    change_summary: str
    message: str


# --- External versioned SessionStore (ADR 0004) ---------------------------
@dataclass
class _PlanRecord:
    version: int
    items: list[PlanItem]
    revision_log: list[dict[str, Any]]
    commits: int = 0
    concurrent_bump_armed: bool = False


class SessionStore:
    """Thread-safe external state store with optimistic locking and long revision history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plans: dict[tuple[str, str], _PlanRecord] = {}
        self.version_conflicts: int = 0
        self.infeasible_rejections: int = 0

    def seed_session(self, tenant_id: str, session_id: str) -> None:
        items = [
            PlanItem(
                code="CORE-INFRA",
                title="Cloud infrastructure & database",
                cost_usd=18_000,
                mandatory=True,
            ),
            PlanItem(
                code="CORE-SEC",
                title="Security & compliance audit",
                cost_usd=12_000,
                mandatory=True,
            ),
            PlanItem(
                code="OPT-ANALYTICS",
                title="Custom BI analytics dashboard",
                cost_usd=9_000,
                mandatory=False,
            ),
            PlanItem(
                code="OPT-MOBILE",
                title="Companion mobile application",
                cost_usd=11_000,
                mandatory=False,
            ),
        ]
        # Build a >6,000-char revision log to exercise per_tool_msg_limit structural JSON trimming.
        revision_log = [
            {
                "entry": idx,
                "timestamp": f"2026-11-{(idx % 28) + 1:02d}T10:00:00Z",
                "actor": "planner-bot",
                "note": (
                    f"Historical baseline review #{idx:02d}: validated vendor quote alignment, "
                    "resource allocation milestones, and quarterly delivery checkpoints."
                ),
            }
            for idx in range(1, 46)
        ]
        with self._lock:
            self._plans[(tenant_id, session_id)] = _PlanRecord(
                version=1,
                items=items,
                revision_log=revision_log,
            )

    def arm_concurrent_bump_once(self, tenant_id: str, session_id: str) -> None:
        """Simulate an external writer bumping the plan version right before the next update_plan call."""
        with self._lock:
            self._plans[(tenant_id, session_id)].concurrent_bump_armed = True

    def summary(self, tenant_id: str, session_id: str) -> tuple[int, int, int]:
        """Return `(version, total_cost_usd, commits)` for postcondition verification."""
        with self._lock:
            rec = self._plans[(tenant_id, session_id)]
            return rec.version, sum(item.cost_usd for item in rec.items), rec.commits

    def get_plan(self, tenant_id: str, session_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._plans[(tenant_id, session_id)]
            total_cost = sum(item.cost_usd for item in rec.items)
            mandatory_floor = sum(item.cost_usd for item in rec.items if item.mandatory)
            return {
                "version": rec.version,
                "total_cost_usd": total_cost,
                "mandatory_floor_usd": mandatory_floor,
                "items": [item.model_dump() for item in rec.items],
                "revision_log": list(rec.revision_log),
            }

    def update_plan(
            self,
            *,
            tenant_id: str,
            session_id: str,
            expected_version: int,
            remove_optional_codes: list[str],
            target_budget_usd: int | None,
    ) -> dict[str, Any]:
        with self._lock:
            rec = self._plans[(tenant_id, session_id)]

            # Simulate a concurrent background update landing right before this commit attempt.
            if rec.concurrent_bump_armed:
                rec.concurrent_bump_armed = False
                rec.version += 1
                rec.revision_log.append({
                    "entry": len(rec.revision_log) + 1,
                    "timestamp": "2026-12-01T12:00:00Z",
                    "actor": "external-pm",
                    "note": "Concurrent external metadata refresh bumped plan version.",
                })

            if expected_version != rec.version:
                self.version_conflicts += 1
                raise ToolDomainError(
                    f"Optimistic lock conflict: expected_version={expected_version}, "
                    f"but current plan version is {rec.version}.",
                    hint="Call get_plan to read the latest version, then retry update_plan.",
                    retryable=True,
                )

            by_code = {item.code: item for item in rec.items}
            remove_set = {code.strip() for code in remove_optional_codes if code.strip()}

            unknown = sorted(remove_set - set(by_code))
            if unknown:
                raise ToolDomainError(
                    f"Unknown plan item codes: {unknown}.",
                    hint=f"Use only existing optional codes from get_plan: {sorted(by_code)}.",
                    retryable=False,
                )

            mandatory_targeted = sorted(code for code in remove_set if by_code[code].mandatory)
            if mandatory_targeted:
                self.infeasible_rejections += 1
                raise ToolDomainError(
                    f"Cannot remove mandatory items: {mandatory_targeted}.",
                    hint="Do not retry removing mandatory items; explain that mandatory scope is protected.",
                    retryable=False,
                )

            remaining_items = [item for item in rec.items if item.code not in remove_set]
            mandatory_floor = sum(item.cost_usd for item in rec.items if item.mandatory)
            new_total = sum(item.cost_usd for item in remaining_items)

            if target_budget_usd is not None and target_budget_usd < mandatory_floor:
                self.infeasible_rejections += 1
                raise ToolDomainError(
                    f"Infeasible budget target ${target_budget_usd}: mandatory work alone costs "
                    f"${mandatory_floor} and cannot be removed.",
                    hint="Do not retry; return status='rejected_infeasible' with current version and cost.",
                    retryable=False,
                )

            if target_budget_usd is not None and new_total > target_budget_usd:
                raise ToolDomainError(
                    f"Remaining cost ${new_total} still exceeds target_budget_usd=${target_budget_usd}.",
                    hint="Remove additional optional items or inform the user of the remaining cost.",
                    retryable=False,
                )

            rec.items = remaining_items
            rec.version += 1
            rec.commits += 1
            rec.revision_log.append({
                "entry": len(rec.revision_log) + 1,
                "timestamp": "2026-12-01T12:05:00Z",
                "actor": "plan-assistant",
                "note": f"Removed optional codes={sorted(remove_set)}; total_cost_usd={new_total}.",
            })

            return {
                "updated": True,
                "version": rec.version,
                "total_cost_usd": new_total,
                "mandatory_floor_usd": mandatory_floor,
                "removed_codes": sorted(remove_set),
                "remaining_items": [item.model_dump() for item in rec.items],
            }


def _extract_session_keys(ctx: ToolContext) -> tuple[str, str]:
    tenant_id = str(ctx.metadata.get("tenant_id", "")).strip()
    session_id = str(ctx.metadata.get("session_id", "")).strip()
    if not tenant_id or not session_id:
        raise ToolDomainError(
            "Missing tenant_id or session_id in ToolContext.metadata.",
            hint="Report this session wiring error to the host application.",
            retryable=False,
        )
    return tenant_id, session_id


def build_plan_tools(store: SessionStore) -> list[Tool]:
    """Build strict, context-aware tools backed by `store`."""

    async def get_plan(ctx: ToolContext) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        tenant_id, session_id = _extract_session_keys(ctx)
        return store.get_plan(tenant_id, session_id)

    async def update_plan(
            ctx: ToolContext,
            expected_version: int,
            remove_optional_codes: list[str],
            target_budget_usd: int | None,
    ) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        tenant_id, session_id = _extract_session_keys(ctx)
        return store.update_plan(
            tenant_id=tenant_id,
            session_id=session_id,
            expected_version=expected_version,
            remove_optional_codes=remove_optional_codes,
            target_budget_usd=target_budget_usd,
        )

    return [
        Tool(
            name="get_plan",
            description="Read the current project plan version, items, costs, and revision log.",
            fn=get_plan,
            args_model=EmptyArgs,
            concurrency_safe=True,
            takes_context=True,
            strict=True,
        ),
        Tool(
            name="update_plan",
            description=(
                "Atomically remove optional workstreams and validate a target budget cap using "
                "optimistic locking (expected_version). Always call this tool for any requested change."
            ),
            fn=update_plan,
            args_model=UpdatePlanArgs,
            concurrency_safe=False,
            takes_context=True,
            strict=True,
        ),
    ]


def make_plan_postcondition(
        *,
        store: SessionStore,
        tenant_id: str,
        session_id: str,
        commits_before: int,
) -> Postcondition:
    """Verify reply version/cost against SessionStore and block hallucinated status='updated'."""

    def _verify(canonical_json: str) -> tuple[bool, str]:
        parsed = json.loads(canonical_json)
        actual_version, actual_cost, actual_commits = store.summary(tenant_id, session_id)
        committed_on_this_turn = actual_commits > commits_before

        if parsed["plan_version"] != actual_version:
            return (
                False,
                f"plan_version mismatch: replied {parsed['plan_version']}, "
                f"but authoritative store version is {actual_version}. Call get_plan if unsure.",
            )
        if parsed["total_cost_usd"] != actual_cost:
            return (
                False,
                f"total_cost_usd mismatch: replied {parsed['total_cost_usd']}, "
                f"but authoritative store total is {actual_cost}.",
            )
        if parsed["status"] == "updated":
            if not committed_on_this_turn:
                return (
                    False,
                    "Cannot return status='updated' because update_plan did not commit a new version "
                    "on this turn. Use 'answered' or 'rejected_infeasible' instead.",
                )
            if not parsed["change_summary"].strip():
                return False, "Provide a non-empty change_summary when status='updated'."
        elif committed_on_this_turn:
            return (
                False,
                "Plan was committed on this turn; set status='updated' with a non-empty change_summary.",
            )

        return True, "plan_state_verified_ok"

    return _verify


PLANNER_PROMPT = (
    "You are a project budget planning assistant. "
    "Always consult get_plan when reading current items, version, or costs. "
    "Whenever the user asks to change the plan or cut the budget, ALWAYS call update_plan so the "
    "authoritative server validator enforces optimistic locking and feasibility rules — never skip "
    "update_plan based on memory alone. If update_plan returns a retryable version conflict, call "
    "get_plan immediately and retry update_plan with the refreshed expected_version. If update_plan "
    "returns a non-retryable feasibility error, do not retry and respond with status='rejected_infeasible'. "
    "Respond strictly with a single raw JSON object without markdown fences containing keys: "
    "status ('updated' | 'rejected_infeasible' | 'clarification_needed' | 'answered'), "
    "plan_version (int), total_cost_usd (int), change_summary (string), message (concise English reply)."
)


def print_turn(label: str, est: PreflightEstimate, result: AgentResult) -> None:
    print("-" * 76)
    print(f"{label}")
    print(
        f"Preflight: fits={est.fits_context} | window_chars={est.window_chars} | "
        f"dropped_msgs={est.dropped_msgs} | upper_bound=${est.estimated_upper_bound_cost:.5f}"
    )
    print(
        f"Run:       reason={result.reason.value} | verified={result.verified} | "
        f"steps={result.steps} | tokens={result.tokens} | cost=${result.cost:.5f}"
    )
    print(f"Data:      {result.data}")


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

    tenant_id = "tenant-acme-plan-42"
    session_id = "sess-q4-roadmap-99"
    session_metadata = {"tenant_id": tenant_id, "session_id": session_id}

    store = SessionStore()
    store.seed_session(tenant_id, session_id)

    # Confirm the raw get_plan payload exceeds 6,000 chars before per_tool_msg_limit=1,500 trimming.
    raw_plan_len = len(json.dumps(store.get_plan(tenant_id, session_id), ensure_ascii=False))
    assert raw_plan_len > 6_000, f"Expected >6,000-char plan payload, got {raw_plan_len}"

    tools = build_plan_tools(store)

    config = AgentConfig(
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
            repeat_limit=3,  # Allows re-reading get_plan after a retryable optimistic-lock conflict.
            postcondition_limit=2,
            fail_closed_on_budget=True,
            finalize_on_max_steps=False,
        ),
        budget=BudgetLimits(
            max_steps=8,
            max_seconds=60.0,
            max_tokens=20_000,
            max_cost=0.08,
        ),
        context=ContextLimits(
            max_messages=6,
            max_estimated_chars=14_000,
            reserved_output_chars=2_500,
            per_tool_msg_limit=1_500,
        ),
        tool_defaults=ToolSettings(
            timeout_seconds=5.0,
            max_output_chars=8_000,  # Preserves full >6k payload from ToolRegistry; trimmed per step to 1,500.
        ),
        system_prompt=PLANNER_PROMPT,
        tools=("get_plan", "update_plan"),
        output_schema="plan_assistant_reply",
    )

    with tempfile.TemporaryDirectory(prefix="det_spine_plan_chat_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir, max_files=20) as trace_writer:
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
                    {"plan_assistant": config},
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=tools,
                    output_schemas={"plan_assistant_reply": PlanAssistantReply},
                    max_concurrent_runs=2,
                    queue_timeout_seconds=15.0,
                )
                service = services["plan_assistant"]

                history: list[SimpleNamespace] = []

                # --- Turn 1: Read current plan & total cost ---
                history.append(
                    SimpleNamespace(
                        role="user",
                        content="Show the current plan version, total cost, and which items are mandatory vs optional.",
                    )
                )
                est_1 = service.estimate(history)
                _, _, commits_1 = store.summary(tenant_id, session_id)
                res_1 = await service.run(
                    history,
                    metadata=session_metadata,
                    postcondition=make_plan_postcondition(
                        store=store,
                        tenant_id=tenant_id,
                        session_id=session_id,
                        commits_before=commits_1,
                    ),
                    postcondition_name="verify_plan_state",
                )
                print_turn("Turn 1: Read & consult (v1, >6k dict trimmed to per_tool_msg_limit=1,500)", est_1, res_1)
                assert res_1.reason is TerminationReason.DONE and res_1.verified is True
                assert res_1.data is not None
                assert res_1.data["status"] == "answered"
                assert res_1.data["plan_version"] == 1
                assert res_1.data["total_cost_usd"] == 50_000
                history.append(SimpleNamespace(role="assistant", content=res_1.answer or ""))

                # --- Turn 2: Valid update with simulated concurrent version bump (v1 -> v2 -> v3) ---
                store.arm_concurrent_bump_once(tenant_id, session_id)
                history.append(
                    SimpleNamespace(
                        role="user",
                        content="Remove optional item OPT-MOBILE to bring total cost within a $40,000 budget.",
                    )
                )
                est_2 = service.estimate(history)
                _, _, commits_2 = store.summary(tenant_id, session_id)
                res_2 = await service.run(
                    history,
                    metadata=session_metadata,
                    postcondition=make_plan_postcondition(
                        store=store,
                        tenant_id=tenant_id,
                        session_id=session_id,
                        commits_before=commits_2,
                    ),
                    postcondition_name="verify_plan_state",
                )
                print_turn("Turn 2: Valid update + optimistic lock retry (v1 -> v2 conflict -> v3)", est_2, res_2)
                assert res_2.reason is TerminationReason.DONE and res_2.verified is True
                assert res_2.data is not None
                assert res_2.data["status"] == "updated"
                assert res_2.data["plan_version"] == 3
                assert res_2.data["total_cost_usd"] == 39_000
                assert res_2.data["change_summary"].strip()
                assert store.version_conflicts == 1
                history.append(SimpleNamespace(role="assistant", content=res_2.answer or ""))

                # --- Turn 3: Infeasible budget below mandatory floor ($30,000) ---
                history.append(
                    SimpleNamespace(
                        role="user",
                        content="Cut the total budget down to $15,000 without removing mandatory work.",
                    )
                )
                est_3 = service.estimate(history)
                _, _, commits_3 = store.summary(tenant_id, session_id)
                res_3 = await service.run(
                    history,
                    metadata=session_metadata,
                    postcondition=make_plan_postcondition(
                        store=store,
                        tenant_id=tenant_id,
                        session_id=session_id,
                        commits_before=commits_3,
                    ),
                    postcondition_name="verify_plan_state",
                )
                print_turn("Turn 3: Infeasible budget request -> ToolDomainError(retryable=False)", est_3, res_3)
                assert res_3.reason is TerminationReason.DONE and res_3.verified is True
                assert res_3.data is not None
                assert res_3.data["status"] == "rejected_infeasible"
                assert res_3.data["plan_version"] == 3
                assert res_3.data["total_cost_usd"] == 39_000
                assert store.infeasible_rejections >= 1
                assert store.summary(tenant_id, session_id) == (3, 39_000, 1)
                history.append(SimpleNamespace(role="assistant", content=res_3.answer or ""))

                # --- Turn 4: Accumulated history triggers ContextLimits(max_messages=6) trimming ---
                history.append(
                    SimpleNamespace(
                        role="user",
                        content="Confirm the final active plan version and remaining total cost.",
                    )
                )
                est_4 = service.estimate(history)
                _, _, commits_4 = store.summary(tenant_id, session_id)
                res_4 = await service.run(
                    history,
                    metadata=session_metadata,
                    postcondition=make_plan_postcondition(
                        store=store,
                        tenant_id=tenant_id,
                        session_id=session_id,
                        commits_before=commits_4,
                    ),
                    postcondition_name="verify_plan_state",
                )
                print_turn("Turn 4: Long history trimming (service.estimate() vs trace dropped_msgs)", est_4, res_4)
                assert res_4.reason is TerminationReason.DONE and res_4.verified is True
                assert res_4.data is not None
                assert res_4.data["plan_version"] == 3
                assert res_4.data["total_cost_usd"] == 39_000
                assert est_4.fits_context is True
                assert est_4.dropped_msgs > 0

            assert trace_writer.flush()

        # Verify Turn 1 structural JSON trimming (bytes_out > 6,000 trimmed to per_tool_msg_limit=1,500).
        assert res_1.trace_path is not None
        turn1_recs = [
            json.loads(line)
            for line in Path(res_1.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        get_plan_rec = next(rec for rec in turn1_recs if rec.get("t") == "tool" and rec.get("tool") == "get_plan")
        assert get_plan_rec["bytes_out"] > 6_000
        turn1_steps = [rec for rec in turn1_recs if rec.get("t") == "step"]
        assert len(turn1_steps) >= 2
        assert turn1_steps[1]["window_chars"] < turn1_steps[0]["window_chars"] + 2_500

        # Verify exact parity between Turn 4 service.estimate(history) and the first t='step' in JSONL.
        assert res_4.trace_path is not None
        turn4_recs = [
            json.loads(line)
            for line in Path(res_4.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        turn4_step1 = next(rec for rec in turn4_recs if rec.get("t") == "step")
        assert est_4.dropped_msgs == turn4_step1["dropped_msgs"]
        assert est_4.system_chars == turn4_step1["system_chars"]
        assert est_4.window_chars == turn4_step1["window_chars"]
        assert est_4.base_tool_schema_chars == turn4_step1["tool_schema_chars"]

        # Zero-PII audit: tenant_id, session_id, and plan item descriptions must never appear in JSONL.
        for res in (res_1, res_2, res_3, res_4):
            assert res.trace_path is not None
            raw_jsonl = Path(res.trace_path).read_text(encoding="utf-8")
            for secret in (
                    tenant_id,
                    session_id,
                    "Cloud infrastructure & database",
                    "Companion mobile application",
                    "Historical baseline review",
            ):
                assert secret not in raw_jsonl, f"Sensitive plan/session text leaked to trace: {secret!r}"

        print("=" * 76)
        print(
            f"All 4 stateful turns passed | raw_plan_chars={raw_plan_len} | "
            f"turn4_dropped_msgs={est_4.dropped_msgs} | "
            f"conflicts_recovered={store.version_conflicts} | Zero-PII audit passed."
        )


if __name__ == "__main__":
    asyncio.run(main())
