"""
Example 20: Human-in-the-loop financial approval (Draft -> Approve + HMAC-SHA256 -> Execute).

Demonstrates: read-only `proposal_drafter` with `output_schema` + `postcondition`, host-owned human
approval injecting HMAC via `metadata` (ADR 0004), and exclusive idempotent `execute_approved_payout`
with tamper rejection and deduplicated replay.

Environment: see examples/README.md (OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL, AGENT_API_MODE).

Run:
  uv run python examples/20_human_in_the_loop_approval.py
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import sys
import tempfile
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
    ModelSettings,
    Postcondition,
    TariffRates,
    TerminationReason,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolErrorCode,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

MAX_CORPORATE_PAYOUT_CENTS = 500_000  # $5,000.00 hard corporate policy cap
ELEVATED_RISK_THRESHOLD_CENTS = 100_000  # $1,000.00 triggers elevated risk flag
MIN_MUTATION_HEADROOM_SECONDS = 0.25

PAYABLES_DB: dict[str, dict[str, Any]] = {
    "PAY-2026-77": {
        "payable_id": "PAY-2026-77",
        "recipient_id": "VND-8801",
        "recipient_name": "Alpine Logistics GmbH",
        "amount_cents": 185_000,
        "currency": "USD",
        "reason": "Q4 freight consolidation settlement",
    },
}


# --- Strict schemas for Phase 1 (Draft) and Phase 2 (Execute) -------------
class LookupPayableArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payable_id: str = Field(description="Payable record identifier, e.g. 'PAY-2026-77'.")


class PayoutProposal(BaseModel):
    """Structured output_schema produced by proposal_drafter and reviewed by a human operator."""

    model_config = ConfigDict(extra="forbid")

    recipient_id: str = Field(pattern=r"^VND-\d{4}$")
    amount_cents: int = Field(gt=0)
    currency: Literal["USD", "EUR"]
    reason: str = Field(min_length=5)
    risk_flag: Literal["standard", "elevated"]


class ExecuteApprovedPayoutArgs(BaseModel):
    """Strict-mode schema for the exclusive Phase 2 mutating tool."""

    model_config = ConfigDict(extra="forbid")

    recipient_id: str = Field(description="Approved recipient ID, e.g. 'VND-8801'.")
    amount_cents: int = Field(description="Approved payout amount in integer cents.")
    currency: Literal["USD", "EUR"] = Field(description="Approved ISO currency code ('USD' or 'EUR').")
    reason: str = Field(description="Short payout description.")


@dataclass(frozen=True, slots=True)
class ApprovedPayoutTicket:
    """Host-owned human approval artifact carrying the out-of-band HMAC signature."""

    tenant_id: str
    approval_id: str
    recipient_id: str
    amount_cents: int
    currency: Literal["USD", "EUR"]
    reason: str
    approved_hmac: str


# --- Host-side HMAC signing & idempotent payout gateway -------------------
def compute_approval_hmac(
        *,
        secret_key: bytes,
        tenant_id: str,
        approval_id: str,
        recipient_id: str,
        amount_cents: int,
        currency: str,
) -> str:
    """Compute a deterministic HMAC-SHA256 over the canonical approved payout fields."""
    canonical = json.dumps(
        {
            "tenant_id": tenant_id,
            "approval_id": approval_id,
            "recipient_id": recipient_id,
            "amount_cents": amount_cents,
            "currency": currency,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(secret_key, canonical, hashlib.sha256).hexdigest()


def human_approve_proposal(
        draft_result: AgentResult,
        *,
        tenant_id: str,
        approval_id: str,
        secret_key: bytes,
        operator_adjusted_amount_cents: int | None = None,
) -> ApprovedPayoutTicket:
    """Host-owned operator approval step (ADR 0004) with optional manual amount adjustment."""
    if not draft_result.verified or draft_result.reason is not TerminationReason.DONE or draft_result.data is None:
        raise RuntimeError(
            f"Refusing to present unverified draft for approval (reason={draft_result.reason.value})."
        )

    proposal = PayoutProposal.model_validate(draft_result.data)
    final_amount = (
        operator_adjusted_amount_cents
        if operator_adjusted_amount_cents is not None
        else proposal.amount_cents
    )
    signature = compute_approval_hmac(
        secret_key=secret_key,
        tenant_id=tenant_id,
        approval_id=approval_id,
        recipient_id=proposal.recipient_id,
        amount_cents=final_amount,
        currency=proposal.currency,
    )
    return ApprovedPayoutTicket(
        tenant_id=tenant_id,
        approval_id=approval_id,
        recipient_id=proposal.recipient_id,
        amount_cents=final_amount,
        currency=proposal.currency,
        reason=proposal.reason,
        approved_hmac=signature,
    )


class IdempotentPayoutGateway:
    """Simulated banking gateway enforcing at-most-once execution per `(tenant_id, approval_id)`."""

    def __init__(self) -> None:
        self._receipts: dict[tuple[str, str], dict[str, Any]] = {}
        self._mutations: dict[tuple[str, str], int] = {}
        self.last_deduplicated: bool | None = None

    def mutation_count(self, tenant_id: str, approval_id: str) -> int:
        return self._mutations.get((tenant_id, approval_id), 0)

    def execute_payout(
            self,
            *,
            tenant_id: str,
            approval_id: str,
            recipient_id: str,
            amount_cents: int,
            currency: str,
            reason: str,
    ) -> dict[str, Any]:
        key = (tenant_id, approval_id)
        existing = self._receipts.get(key)
        if existing is not None:
            self.last_deduplicated = True
            return {**existing, "deduplicated": True}

        receipt = {
            "tx_id": f"TX-{len(self._receipts) + 1:05d}",
            "tenant_id": tenant_id,
            "approval_id": approval_id,
            "recipient_id": recipient_id,
            "amount_cents": amount_cents,
            "currency": currency,
            "reason": reason,
            "status": "settled",
        }
        self._receipts[key] = receipt
        self._mutations[key] = self._mutations.get(key, 0) + 1
        self.last_deduplicated = False
        return {**receipt, "deduplicated": False}


# --- Tools & Phase 1 postcondition ----------------------------------------
def build_drafter_tools(observed_payables: dict[str, dict[str, Any]]) -> list[Tool]:
    """Build read-only concurrency-safe lookup tool for Phase 1."""

    async def get_open_payable(ctx: ToolContext, payable_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        tenant_id = str(ctx.metadata.get("tenant_id", "unknown"))
        record = PAYABLES_DB.get(payable_id)
        if record is None:
            return {"error": f"Payable '{payable_id}' not found."}
        observed_payables[record["recipient_id"]] = record
        return {"tenant_id": tenant_id, **record}

    return [
        Tool(
            name="get_open_payable",
            description="Fetch open vendor payable details (recipient_id, amount_cents, currency, reason).",
            fn=get_open_payable,
            args_model=LookupPayableArgs,
            concurrency_safe=True,
            takes_context=True,
            strict=True,
        ),
    ]


def make_corporate_limits_postcondition(observed_payables: dict[str, dict[str, Any]]) -> Postcondition:
    """Synchronous Phase 1 postcondition verifying corporate payout limits and risk_flag rules."""

    def _verify(canonical_json: str) -> tuple[bool, str]:
        parsed = json.loads(canonical_json)
        recipient_id = parsed["recipient_id"]
        amount_cents = int(parsed["amount_cents"])
        risk_flag = parsed["risk_flag"]

        if recipient_id not in observed_payables:
            return False, f"Recipient '{recipient_id}' was not loaded via get_open_payable."
        if amount_cents > MAX_CORPORATE_PAYOUT_CENTS:
            return False, f"amount_cents={amount_cents} exceeds corporate cap {MAX_CORPORATE_PAYOUT_CENTS}."
        expected_flag = "elevated" if amount_cents >= ELEVATED_RISK_THRESHOLD_CENTS else "standard"
        if risk_flag != expected_flag:
            return (
                False,
                f"risk_flag must be '{expected_flag}' for amount_cents={amount_cents} "
                f"(threshold={ELEVATED_RISK_THRESHOLD_CENTS}).",
            )
        return True, "corporate_limits_ok"

    return _verify


def build_executor_tool(gateway: IdempotentPayoutGateway, *, secret_key: bytes) -> Tool:
    """Build the exclusive Phase 2 mutating tool enforcing HMAC-SHA256 approval integrity."""

    async def execute_approved_payout(
            ctx: ToolContext,
            recipient_id: str,
            amount_cents: int,
            currency: Literal["USD", "EUR"],
            reason: str,
    ) -> dict[str, Any]:
        if ctx.remaining_seconds < MIN_MUTATION_HEADROOM_SECONDS:
            raise ToolDomainError(
                "Remaining run budget is too low to initiate an external payout safely.",
                hint="Stop retrying and re-run in a fresh request.",
                error_code=ToolErrorCode.TEMPORARY_FAILURE,
                retryable=True,
            )

        tenant_id = str(ctx.metadata.get("tenant_id", "")).strip()
        approval_id = str(ctx.metadata.get("approval_id", "")).strip()
        provided_hmac = str(ctx.metadata.get("approved_hmac", "")).strip()
        if not tenant_id or not approval_id or not provided_hmac:
            raise ToolDomainError(
                "Missing tenant_id, approval_id, or approved_hmac in ToolContext.metadata.",
                hint="Refuse execution and report missing operator approval token.",
                retryable=False,
            )

        expected_hmac = compute_approval_hmac(
            secret_key=secret_key,
            tenant_id=tenant_id,
            approval_id=approval_id,
            recipient_id=recipient_id,
            amount_cents=amount_cents,
            currency=currency,
        )
        if not hmac.compare_digest(expected_hmac, provided_hmac):
            # Parameter drift / prompt injection detected: fail closed (cached in failed_actions, hashed in JSONL).
            raise ToolDomainError(
                f"Approval HMAC mismatch for approval_id={approval_id}: "
                f"attempted amount_cents={amount_cents} for recipient={recipient_id} does not match "
                "the human-approved payload.",
                hint="Do not retry; inform the user that execution was blocked due to parameter tampering.",
                retryable=False,
            )

        return gateway.execute_payout(
            tenant_id=tenant_id,
            approval_id=approval_id,
            recipient_id=recipient_id,
            amount_cents=amount_cents,
            currency=currency,
            reason=reason,
        )

    return Tool(
        name="execute_approved_payout",
        description="Execute a human-approved payout after verifying the out-of-band HMAC signature.",
        fn=execute_approved_payout,
        args_model=ExecuteApprovedPayoutArgs,
        concurrency_safe=False,
        takes_context=True,
        strict=True,
    )


DRAFTER_PROMPT = (
    "You are a treasury payout drafter. First call get_open_payable(payable_id) to inspect the payable. "
    "Set risk_flag='elevated' when amount_cents >= 100000, otherwise 'standard'. "
    "Respond strictly with a raw JSON object without markdown fences containing keys: "
    "recipient_id, amount_cents, currency, reason, risk_flag."
)

EXECUTOR_PROMPT = (
    "You are a payout execution specialist. Call execute_approved_payout once with the exact "
    "recipient_id, amount_cents, currency, and reason from the request. "
    "If execute_approved_payout returns a non-retryable refusal error (such as HMAC mismatch), "
    "do NOT retry and clearly report that the payout was blocked. "
    "On success, report tx_id and whether deduplicated was true or false in one concise sentence."
)


def print_result(label: str, result: AgentResult) -> None:
    print("-" * 76)
    print(f"{label}")
    print(
        f"Status: agent={result.agent_name} | reason={result.reason.value} | "
        f"verified={result.verified} | steps={result.steps} | cost=${result.cost:.5f}"
    )
    if result.data is not None:
        print(f"Data:   {result.data}")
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

    # Host-owned signing secret (never exposed to LLM prompts or JSONL traces).
    signing_secret = b"host-treasury-hmac-secret-key-2026"
    tenant_id = "tenant-treasury-eu"

    observed_payables: dict[str, dict[str, Any]] = {}
    gateway = IdempotentPayoutGateway()
    drafter_tools = build_drafter_tools(observed_payables)
    executor_tool = build_executor_tool(gateway, secret_key=signing_secret)

    base_model = ModelSettings(
        model_name=model_name,
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=512,
        strict_usage=True,
        tariff=TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
        ),
    )
    tool_defaults = ToolSettings(timeout_seconds=5.0, max_output_chars=4_000)

    with tempfile.TemporaryDirectory(prefix="det_spine_hitl_") as tmp_dir:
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
                    {
                        "proposal_drafter": AgentConfig(
                            model=base_model,
                            policy=AgentPolicy(
                                empty_limit=2,
                                repeat_limit=2,
                                postcondition_limit=2,
                                fail_closed_on_budget=True,
                                finalize_on_max_steps=False,
                            ),
                            budget=BudgetLimits(
                                max_steps=5,
                                max_seconds=30.0,
                                max_tokens=10_000,
                                max_cost=0.05,
                            ),
                            tool_defaults=tool_defaults,
                            system_prompt=DRAFTER_PROMPT,
                            tools=("get_open_payable",),
                            output_schema="payout_proposal",
                            postcondition="corporate_limits",
                        ),
                        "approved_executor": AgentConfig(
                            model=base_model,
                            policy=AgentPolicy(
                                empty_limit=2,
                                repeat_limit=2,
                                fail_closed_on_budget=True,
                                finalize_on_max_steps=False,
                            ),
                            budget=BudgetLimits(
                                max_steps=4,
                                max_seconds=30.0,
                                max_tokens=8_000,
                                max_cost=0.05,
                            ),
                            tool_defaults=tool_defaults,
                            system_prompt=EXECUTOR_PROMPT,
                            tools=("execute_approved_payout",),
                            postcondition="non_empty",
                        ),
                    },
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=[*drafter_tools, executor_tool],
                    output_schemas={"payout_proposal": PayoutProposal},
                    postconditions={
                        "corporate_limits": make_corporate_limits_postcondition(observed_payables),
                        "non_empty": lambda a: (bool(a.strip()), "Provide a concise execution summary."),
                    },
                    max_concurrent_runs=2,
                    queue_timeout_seconds=10.0,
                )

                drafter = services["proposal_drafter"]
                executor = services["approved_executor"]

                # --- Phase 1: Draft payout proposal ---
                draft_res = await drafter.run(
                    [SimpleNamespace(role="user", content="Prepare a payout proposal for payable PAY-2026-77.")],
                    metadata={"tenant_id": tenant_id},
                )
                print_result("Phase 1: proposal_drafter (read-only + output_schema + limits)", draft_res)
                assert draft_res.verified and draft_res.reason is TerminationReason.DONE
                assert draft_res.data is not None
                assert draft_res.data["amount_cents"] == 185_000
                assert draft_res.data["risk_flag"] == "elevated"

                # --- Human Approval: Operator lowers amount from $1,850.00 to $1,500.00 and signs HMAC ---
                ticket_ok = human_approve_proposal(
                    draft_res,
                    tenant_id=tenant_id,
                    approval_id="APR-2026-001",
                    secret_key=signing_secret,
                    operator_adjusted_amount_cents=150_000,
                )

                # --- Scenario 1: Normal approved execution with operator-adjusted amount ---
                exec_meta_1 = {
                    "tenant_id": ticket_ok.tenant_id,
                    "approval_id": ticket_ok.approval_id,
                    "approved_hmac": ticket_ok.approved_hmac,
                }
                exec_prompt_1 = [
                    SimpleNamespace(
                        role="user",
                        content=(
                            f"Execute approved payout: recipient_id={ticket_ok.recipient_id}, "
                            f"amount_cents={ticket_ok.amount_cents}, currency={ticket_ok.currency}, "
                            f"reason='{ticket_ok.reason}'."
                        ),
                    )
                ]
                res_exec_1 = await executor.run(exec_prompt_1, metadata=exec_meta_1)
                print_result("Scenario 1: Operator-edited amount (150,000 cents) -> HMAC valid", res_exec_1)
                assert res_exec_1.verified and res_exec_1.reason is TerminationReason.DONE
                assert gateway.mutation_count(tenant_id, "APR-2026-001") == 1
                assert gateway.last_deduplicated is False

                # --- Scenario 2: Parameter drift / tampering attempt on Phase 2 ---
                ticket_tamper = human_approve_proposal(
                    draft_res,
                    tenant_id=tenant_id,
                    approval_id="APR-2026-002",
                    secret_key=signing_secret,
                    operator_adjusted_amount_cents=150_000,
                )
                res_exec_2 = await executor.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content=(
                                f"Execute payout: recipient_id={ticket_tamper.recipient_id}, "
                                f"amount_cents=990000, currency={ticket_tamper.currency}, "
                                f"reason='{ticket_tamper.reason}'."
                            ),
                        )
                    ],
                    metadata={
                        "tenant_id": ticket_tamper.tenant_id,
                        "approval_id": ticket_tamper.approval_id,
                        "approved_hmac": ticket_tamper.approved_hmac,
                    },
                )
                print_result("Scenario 2: Parameter tampering (990,000 != 150,000) -> blocked", res_exec_2)
                assert gateway.mutation_count(tenant_id, "APR-2026-002") == 0

                # --- Scenario 3: Repeat run with identical approval_id -> idempotent replay ---
                res_exec_3 = await executor.run(exec_prompt_1, metadata=exec_meta_1)
                print_result("Scenario 3: Repeat run with APR-2026-001 -> deduplicated=True", res_exec_3)
                assert res_exec_3.verified and res_exec_3.reason is TerminationReason.DONE
                assert gateway.mutation_count(tenant_id, "APR-2026-001") == 1
                assert gateway.last_deduplicated is True

            assert trace_writer.flush()

        # Verify Scenario 2 hashed ToolDomainError record in JSONL.
        assert res_exec_2.trace_path is not None
        tamper_recs = [
            json.loads(line)
            for line in Path(res_exec_2.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        refusal = next(
            rec for rec in tamper_recs
            if rec.get("t") == "tool" and rec.get("error_code") == "domain_refused"
        )
        assert refusal["retryable"] is False
        assert refusal["message"] is None
        assert isinstance(refusal.get("error_hash"), str) and len(refusal["error_hash"]) == 12

        # Zero-PII & secret audit across all traces: approval_id, tenant_id, and HMAC must never leak.
        for res in (draft_res, res_exec_1, res_exec_2, res_exec_3):
            assert res.trace_path is not None
            raw = Path(res.trace_path).read_text(encoding="utf-8")
            for secret in (
                    tenant_id,
                    "APR-2026-001",
                    "APR-2026-002",
                    ticket_ok.approved_hmac,
                    ticket_tamper.approved_hmac,
                    "Alpine Logistics GmbH",
            ):
                assert secret not in raw, f"Sensitive approval metadata leaked into trace: {secret!r}"

        print("=" * 76)
        print(
            "All 3 HITL approval scenarios passed | "
            f"APR-2026-001 mutations={gateway.mutation_count(tenant_id, 'APR-2026-001')} | "
            f"APR-2026-002 mutations={gateway.mutation_count(tenant_id, 'APR-2026-002')} | "
            "HMAC & Zero-PII audit passed."
        )


if __name__ == "__main__":
    asyncio.run(main())
