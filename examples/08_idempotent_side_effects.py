"""
Example 08: Cancellation-safe, idempotent tools with external side effects.

Demonstrates:
  1. Safe contract for mutating tools:
     - concurrency_safe=False (exclusive execution in ToolConcurrencyGate; prevents sibling-batch aborts),
     - takes_context=True (derives deterministic idempotency_key from host-owned ctx.metadata["tenant_id"]
       and ctx.metadata["workflow_id"] plus business identity rather than raw LLM arguments or per-run
       ctx.run_id alone),
     - strict=True (OpenAI Structured Outputs schema enforcement),
     - pre-mutation remaining_seconds headroom check and never swallowing asyncio.CancelledError.
  2. Timeout after upstream commit + model retry (zero double-charging):
     - Attempt 1 commits the refund on the simulated payment gateway, then stalls on the response until
       Tool.timeout_seconds fires (ToolErrorCode.TEMPORARY_FAILURE -> ModelRetry).
     - Attempt 2 replays the exact same idempotency_key and receives the original receipt (deduplicated=True)
       without executing a second refund.
  3. Business conflict via ToolDomainError (retryable=False):
     - Reusing the same tenant_id, workflow_id, and order_id with a conflicting amount triggers ToolDomainError,
       which caches in failed_actions, avoids ERROR tracebacks in logs, and hashes the message in JSONL.
  4. Mid-flight client disconnect over AgentService.stream() + safe host retry:
     - Closing the stream immediately after the gateway commits cancels the in-flight tool via
       asyncio.CancelledError (releasing semaphores and recording CancelledError in Trace).
     - A subsequent host retry with the same tenant_id and workflow_id replays the idempotency_key and
       completes cleanly with exactly one applied mutation.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/08_idempotent_side_effects.py
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ModelSettings,
    TariffRates,
    TerminationReason,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolErrorCode,
    ToolSettings,
    ToolStartedEvent,
    TraceWriter,
    build_agent_services,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

ORDER_ID_RE = re.compile(r"^ORD-\d{4}$")
MIN_MUTATION_HEADROOM_SECONDS = 0.25


class IdempotencyConflictError(Exception):
    """Raised by the simulated gateway when an idempotency key is reused with different parameters."""


class IdempotentPaymentGateway:
    """Simulated external payment gateway supporting Stripe-style idempotency keys and fault injection."""

    def __init__(
            self,
            *,
            stall_once_keys: set[str] | None = None,
            disconnect_wait_keys: dict[str, asyncio.Event] | None = None,
    ) -> None:
        self._receipts: dict[str, tuple[str, dict[str, Any]]] = {}
        self._mutation_counts: dict[tuple[str, str], int] = {}
        self._stall_once_keys: set[str] = set(stall_once_keys or ())
        self._disconnect_wait_keys: dict[str, asyncio.Event] = dict(disconnect_wait_keys or {})
        self._receipt_seq = 0

    def mutation_count(self, tenant_id: str, order_id: str) -> int:
        """Return how many times a refund mutation was actually applied for ``(tenant_id, order_id)``."""
        return self._mutation_counts.get((tenant_id, order_id), 0)

    @staticmethod
    def _payload_digest(*, tenant_id: str, order_id: str, amount_cents: int) -> str:
        blob = json.dumps(
            {"tenant_id": tenant_id, "order_id": order_id, "amount_cents": amount_cents},
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    async def create_refund(
            self,
            *,
            idempotency_key: str,
            tenant_id: str,
            order_id: str,
            amount_cents: int,
            reason: str,
    ) -> dict[str, Any]:
        """Apply a refund at most once per ``idempotency_key`` and validate payload consistency."""
        await asyncio.sleep(0.02)
        digest = self._payload_digest(
            tenant_id=tenant_id,
            order_id=order_id,
            amount_cents=amount_cents,
        )

        existing = self._receipts.get(idempotency_key)
        if existing is not None:
            existing_digest, existing_receipt = existing
            if existing_digest != digest:
                raise IdempotencyConflictError(
                    f"Idempotency key already committed for order {order_id} "
                    f"with amount_cents={existing_receipt['amount_cents']} (got {amount_cents})."
                )
            return {**existing_receipt, "deduplicated": True}

        # Commit the side effect on the upstream gateway BEFORE sending the response back.
        self._receipt_seq += 1
        receipt: dict[str, Any] = {
            "receipt_id": f"RFND-{self._receipt_seq:04d}",
            "tenant_id": tenant_id,
            "order_id": order_id,
            "amount_cents": amount_cents,
            "reason": reason,
            "status": "refunded",
        }
        self._receipts[idempotency_key] = (digest, receipt)
        mutation_key = (tenant_id, order_id)
        self._mutation_counts[mutation_key] = self._mutation_counts.get(mutation_key, 0) + 1

        # Fault 1: commit succeeded upstream, but the HTTP response stalls past Tool.timeout_seconds.
        if idempotency_key in self._stall_once_keys:
            self._stall_once_keys.remove(idempotency_key)
            await asyncio.sleep(1.5)

        # Fault 2: commit succeeded upstream, then wait while the SSE stream consumer disconnects.
        committed_event = self._disconnect_wait_keys.pop(idempotency_key, None)
        if committed_event is not None:
            committed_event.set()
            await asyncio.Event().wait()

        return {**receipt, "deduplicated": False}


class IssueRefundArgs(BaseModel):
    """Strict-mode tool schema (extra='forbid', all fields required, validation in field validators)."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(description="Order identifier in format 'ORD-XXXX', e.g. 'ORD-1001'.")
    amount_cents: int = Field(description="Positive refund amount in cents, e.g. 4500 for $45.00.")
    reason: str = Field(description="Short business reason for the refund.")

    @field_validator("order_id")
    @classmethod
    def _check_order_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not ORDER_ID_RE.match(cleaned):
            raise ValueError("order_id must match format 'ORD-XXXX' (e.g. 'ORD-1001').")
        return cleaned

    @field_validator("amount_cents")
    @classmethod
    def _check_amount_cents(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("amount_cents must be a positive integer.")
        return value

    @field_validator("reason")
    @classmethod
    def _check_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("reason must be at least 3 characters long.")
        return cleaned


def build_refund_tool(
        gateway: IdempotentPaymentGateway,
        *,
        cancelled_keys: set[str],
        in_flight_keys: set[str],
) -> Tool:
    """Build a cancellation-safe, idempotent mutating tool bound to ``gateway``."""

    async def issue_refund(
            ctx: ToolContext,
            order_id: str,
            amount_cents: int,
            reason: str,
    ) -> dict[str, Any]:
        # Host-supplied tenant_id + workflow_id isolate tenants and survive retries across runs.
        # (Using ctx.run_id alone deduplicates only within a single run, not across host retries.)
        workflow_id = str(ctx.metadata.get("workflow_id", "")).strip()
        tenant_id = str(ctx.metadata.get("tenant_id", "")).strip()
        if not tenant_id or not workflow_id:
            raise ToolDomainError(
                "Missing tenant_id or workflow_id in ToolContext.metadata; refusing non-idempotent refund.",
                hint="Report this configuration error to the operator.",
                retryable=False,
            )

        # Avoid firing an external mutation when the run wall-clock budget is nearly exhausted.
        if ctx.remaining_seconds < MIN_MUTATION_HEADROOM_SECONDS:
            raise ToolDomainError(
                "Remaining run budget is too low to initiate an external refund safely.",
                hint="Stop retrying and inform the caller to retry in a fresh request.",
                error_code=ToolErrorCode.TEMPORARY_FAILURE,
                retryable=True,
            )

        idempotency_key = f"{tenant_id}:{workflow_id}:{order_id}"
        in_flight_keys.add(idempotency_key)
        try:
            return await gateway.create_refund(
                idempotency_key=idempotency_key,
                tenant_id=tenant_id,
                order_id=order_id,
                amount_cents=amount_cents,
                reason=reason,
            )
        except IdempotencyConflictError as exc:
            # Controlled business refusal: cached in failed_actions, no ERROR traceback, hashed in JSONL.
            raise ToolDomainError(
                str(exc),
                hint="Do not retry with a different amount; explain the existing refund conflict to the user.",
                retryable=False,
            ) from exc
        except asyncio.CancelledError:
            # Never swallow CancelledError: record/clean up local state and propagate immediately.
            cancelled_keys.add(idempotency_key)
            raise
        finally:
            in_flight_keys.discard(idempotency_key)

    return Tool(
        name="issue_refund",
        description=(
            "Issue an idempotent customer refund via the payment gateway. "
            "If a temporary timeout occurs, retrying with the exact same order_id and amount_cents is safe."
        ),
        fn=issue_refund,
        args_model=IssueRefundArgs,
        timeout_seconds=0.35,  # Tight per-tool timeout to trigger Scenario 1 response stall deterministically.
        concurrency_safe=False,  # Mutating tools must stay exclusive (default).
        takes_context=True,
        strict=True,
    )


REFUND_AGENT_PROMPT = (
    "You are a billing operations assistant. When asked to refund an order, call issue_refund with the "
    "exact order_id, amount_cents, and a brief reason. If issue_refund fails with a retryable temporary error, "
    "retry once with the exact same arguments. If it fails with a non-retryable conflict error, do not retry "
    "and explain the conflict clearly. Report the receipt_id and whether the refund was deduplicated."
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

    disconnect_committed = asyncio.Event()
    gateway = IdempotentPaymentGateway(
        stall_once_keys={"acme-corp:wf-refund-1001:ORD-1001"},
        disconnect_wait_keys={"acme-corp:wf-refund-2002:ORD-2002": disconnect_committed},
    )
    cancelled_keys: set[str] = set()
    in_flight_keys: set[str] = set()
    refund_tool = build_refund_tool(
        gateway,
        cancelled_keys=cancelled_keys,
        in_flight_keys=in_flight_keys,
    )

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
            repeat_limit=3,
            finalize_on_max_steps=True,
        ),
        budget=BudgetLimits(
            max_steps=5,
            max_seconds=30.0,
            max_tokens=12_000,
            max_cost=0.05,
        ),
        tool_defaults=ToolSettings(timeout_seconds=5.0, max_output_chars=4_000),
        system_prompt=REFUND_AGENT_PROMPT,
        tools=("issue_refund",),
    )

    with tempfile.TemporaryDirectory(prefix="det_spine_idempotent_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir, max_files=20) as trace_writer:
            async with AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=None,
                    max_retries=0,
            ) as client:
                services = build_agent_services(
                    {"refund_agent": config},
                    model_factory=lambda m: create_openai_responses_model(m, client=client),
                    trace_writer=trace_writer,
                    tools=[refund_tool],
                    max_concurrent_runs=2,
                    queue_timeout_seconds=10.0,
                )
                service = services["refund_agent"]

                # Scenario 1: upstream commit succeeds, response stalls past 0.35s tool timeout,
                # model retries on step 2, and gateway replays the original receipt without double refund.
                res_retry = await service.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content="Refund 4500 cents ($45.00) for order ORD-1001 because the parcel arrived damaged.",
                        )
                    ],
                    metadata={"workflow_id": "wf-refund-1001", "tenant_id": "acme-corp"},
                )

                # Scenario 2: same tenant_id + workflow_id + order_id with conflicting amount -> ToolDomainError(retryable=False).
                res_conflict = await service.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content="Refund 9900 cents ($99.00) for order ORD-1001 due to duplicate billing.",
                        )
                    ],
                    metadata={"workflow_id": "wf-refund-1001", "tenant_id": "acme-corp"},
                )

                # Scenario 3a: client disconnects mid-flight right after upstream commit on ORD-2002.
                cancelled_run_id: str | None = None
                async with service.stream(
                        [
                            SimpleNamespace(
                                role="user",
                                content="Refund 2500 cents ($25.00) for order ORD-2002 due to cancelled item.",
                            )
                        ],
                        metadata={"workflow_id": "wf-refund-2002", "tenant_id": "acme-corp"},
                ) as events:
                    async for event in events:
                        cancelled_run_id = event.run_id
                        if isinstance(event, ToolStartedEvent) and event.tool_name == "issue_refund":
                            await asyncio.wait_for(disconnect_committed.wait(), timeout=10.0)
                            # Simulate SSE/HTTP client disconnect while waiting for gateway response.
                            break

                # Scenario 3b: host retries the interrupted workflow with the exact same workflow_id.
                res_after_cancel = await service.run(
                    [
                        SimpleNamespace(
                            role="user",
                            content="Refund 2500 cents ($25.00) for order ORD-2002 due to cancelled item.",
                        )
                    ],
                    metadata={"workflow_id": "wf-refund-2002", "tenant_id": "acme-corp"},
                )

            assert trace_writer.flush()

        print_result("1. Tool timeout after upstream commit -> idempotent model retry", res_retry)
        print_result("2. Conflicting amount on same idempotency key -> ToolDomainError", res_conflict)
        print("-" * 72)
        print(
            "Scenario: 3a. Client disconnect mid-mutation (AgentService.stream early exit)\n"
            f"Status:   cancelled_run_id={cancelled_run_id} | "
            f"tool_saw_cancel={'acme-corp:wf-refund-2002:ORD-2002' in cancelled_keys} | "
            f"in_flight_leaked={len(in_flight_keys)}"
        )
        print_result("3b. Host retry after disconnect with same workflow_id -> deduplicated", res_after_cancel)

        # Verify exactly-once side-effect guarantees and clean cancellation cleanup.
        assert gateway.mutation_count("acme-corp", "ORD-1001") == 1, (
            f"Expected exactly 1 mutation for acme-corp/ORD-1001, "
            f"got {gateway.mutation_count('acme-corp', 'ORD-1001')}"
        )
        assert gateway.mutation_count("acme-corp", "ORD-2002") == 1, (
            f"Expected exactly 1 mutation for acme-corp/ORD-2002, "
            f"got {gateway.mutation_count('acme-corp', 'ORD-2002')}"
        )
        assert not in_flight_keys, f"Leaked in-flight keys after cancellation: {in_flight_keys}"
        assert res_retry.reason is TerminationReason.DONE_UNVERIFIED
        assert res_conflict.reason is TerminationReason.DONE_UNVERIFIED
        assert res_after_cancel.reason is TerminationReason.DONE_UNVERIFIED

        # Verify tenant isolation: another tenant reusing the same workflow_id and order_id
        # creates its own independent refund instead of replaying acme-corp's receipt.
        other_tenant_receipt = await refund_tool.fn(
            ToolContext(
                run_id="tenant-isolation-check",
                agent_name="refund_agent",
                step=1,
                remaining_seconds=10.0,
                metadata=MappingProxyType({"workflow_id": "wf-refund-1001", "tenant_id": "beta-corp"}),
            ),
            order_id="ORD-1001",
            amount_cents=4500,
            reason="damaged parcel",
        )
        assert other_tenant_receipt["tenant_id"] == "beta-corp"
        assert other_tenant_receipt["deduplicated"] is False
        assert gateway.mutation_count("acme-corp", "ORD-1001") == 1
        assert gateway.mutation_count("beta-corp", "ORD-1001") == 1

        # Verify PII-minimized trace audit: conflict details, order IDs, and metadata never leak to JSONL.
        assert res_conflict.trace_path is not None
        conflict_raw = Path(res_conflict.trace_path).read_text(encoding="utf-8")
        for secret in ("wf-refund-1001", "acme-corp", "ORD-1001", "amount_cents=4500"):
            assert secret not in conflict_raw, f"Sensitive payload leaked to JSONL trace: {secret!r}"

        conflict_tool_recs = [
            rec
            for line in conflict_raw.splitlines()
            if (rec := json.loads(line)).get("t") == "tool" and rec.get("error_code") == "domain_refused"
        ]
        assert conflict_tool_recs, "Expected a hashed domain_refused record in Scenario 2 trace"
        assert conflict_tool_recs[0]["message"] is None
        assert "error_hash" in conflict_tool_recs[0]

        if cancelled_run_id is not None:
            cancelled_trace_path = runs_dir / f"{cancelled_run_id}.jsonl"
            cancelled_recs = [
                json.loads(line)
                for line in cancelled_trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert any(
                rec.get("t") == "unexpected_error" and rec.get("kind") == "CancelledError"
                for rec in cancelled_recs
            ), "Expected CancelledError unexpected_error record in Scenario 3a trace"

        print("=" * 72)
        print(
            "Idempotency & trace audit passed: "
            f"acme-corp/ORD-1001 mutations={gateway.mutation_count('acme-corp', 'ORD-1001')}, "
            f"acme-corp/ORD-2002 mutations={gateway.mutation_count('acme-corp', 'ORD-2002')}, "
            f"beta-corp/ORD-1001 mutations={gateway.mutation_count('beta-corp', 'ORD-1001')}, "
            f"cancelled_keys={sorted(cancelled_keys)}"
        )


if __name__ == "__main__":
    asyncio.run(main())
