"""
Example 15: Embedding `AgentService.run()` inside a Temporal Activity on a local WorkflowEnvironment (ADR 0004).

Demonstrates:
  1. Worker-scoped initialization of `AsyncOpenAI(max_retries=0, timeout=None)`, `TraceWriter`, and
     `AgentService`, injected into a Temporal Activity class cleanly without adding `temporalio` to
     core `det_spine` dependencies.
  2. Propagating `tenant_id` and `workflow_id` from Temporal into `service.run(..., metadata=...)`
     so a `takes_context=True`, `concurrency_safe=False` mutating tool derives a deterministic
     tenant-scoped `idempotency_key` (never leaking `metadata` into Zero-PII JSONL traces).
  3. Clean separation between inner model retries (`RetrySettings`: connect + non-quota HTTP 429 only)
     and outer Temporal Activity retries (`RetryPolicy`):
     - `AgentQueueTimeoutError`, `LLM_TIMEOUT`, and `LLM_ERROR` -> retryable `ApplicationError`,
     - `POSTCONDITION_ERROR` and `ValueError`/`TypeError` -> `non_retryable=True` `ApplicationError`,
     - `DONE` -> verified business outcome; `POSTCONDITION_FAILED` / `BUDGET_*` / loop / overflow ->
       structured unverified outcome returned to the Workflow without wasted Activity retries.
  4. Three end-to-end Temporal workflows on `WorkflowEnvironment.start_time_skipping()`:
     - Workflow 1: injected `LLM_TIMEOUT` after an idempotent tool commit on attempt 1 -> Temporal
       retries attempt 2 -> tool replays receipt (`deduplicated=True`, exactly 1 applied mutation).
     - Workflow 2: injected `AgentQueueTimeoutError` on attempt 1 -> Temporal retries attempt 2 -> succeeds.
     - Workflow 3: `POSTCONDITION_ERROR` -> `non_retryable=True` -> stops immediately after 1 attempt.

Additional dependencies (not bundled with det_spine):
  temporalio (loaded on demand via `uv run --with temporalio ...`)

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)

Run:
  uv run --with temporalio python examples/15_temporal_activity_worker.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings
from temporalio import activity, workflow
from temporalio.client import WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import UnsandboxedWorkflowRunner, Worker

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentService,
    BudgetLimits,
    ModelSettings,
    RetrySettings,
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

TASK_QUEUE = "det-spine-catalog-queue"
MIN_MUTATION_HEADROOM_SECONDS = 0.25


@dataclass
class EnrichmentRequest:
    """Serializable Temporal workflow/activity input payload."""

    tenant_id: str
    sku_id: str
    raw_description: str
    simulate_queue_timeout_once: bool = False
    simulate_verifier_bug: bool = False


@dataclass
class EnrichmentOutcome:
    """Structured workflow outcome returned for verified or handled non-retryable terminations."""

    status: str
    reason: str
    verified: bool
    answer: str | None
    run_id: str
    attempts: int


class IdempotentCatalogStore:
    """Simulated external catalog store enforcing PRIMARY KEY (tenant_id, idempotency_key)."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._mutations: dict[tuple[str, str], int] = {}

    def apply_update(
            self,
            *,
            tenant_id: str,
            idempotency_key: str,
            sku_id: str,
            normalized_title: str,
    ) -> dict[str, Any]:
        store_key = (tenant_id, idempotency_key)
        existing = self._records.get(store_key)
        if existing is not None:
            return {**existing, "deduplicated": True}

        receipt = {
            "tenant_id": tenant_id,
            "sku_id": sku_id,
            "normalized_title": normalized_title,
            "status": "updated",
        }
        self._records[store_key] = receipt
        mut_key = (tenant_id, sku_id)
        self._mutations[mut_key] = self._mutations.get(mut_key, 0) + 1
        return {**receipt, "deduplicated": False}

    def mutation_count(self, tenant_id: str, sku_id: str) -> int:
        return self._mutations.get((tenant_id, sku_id), 0)


class TimeoutOnceAfterToolCommitModel(WrapperModel):
    """
    WrapperModel injecting one non-retryable TimeoutError on the synthesis step AFTER the tool commits.

    Forces `det_spine` to terminate Attempt 1 with `TerminationReason.LLM_TIMEOUT` (never retried inside
    the model loop), proving Temporal Activity retry + idempotent tool replay without duplicate writes.
    """

    def __init__(self, wrapped: Model, *, marker: str) -> None:
        super().__init__(wrapped)
        self._marker = marker
        self._tripped = False

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # Step 2+ has a ToolReturnPart in `messages` after `apply_catalog_update` already executed.
        has_tool_return = any(
            getattr(part, "part_kind", None) == "tool-return"
            for msg in messages
            for part in getattr(msg, "parts", ())
        )
        if not self._tripped and has_tool_return and any(self._marker in str(msg) for msg in messages):
            self._tripped = True
            raise TimeoutError(f"Simulated LLM_TIMEOUT after tool commit for {self._marker}")
        return await self.wrapped.request(messages, model_settings, model_request_parameters)


class ApplyUpdateArgs(BaseModel):
    """Strict JSON Schema arguments for the idempotent mutating tool."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str = Field(min_length=1, description="Target SKU identifier, e.g. 'SKU-T-101'.")
    normalized_title: str = Field(min_length=3, description="Concise normalized English product title.")


def build_catalog_update_tool(store: IdempotentCatalogStore) -> Tool:
    """Create an exclusive, context-aware mutating tool keyed by (tenant_id, workflow_id, sku_id)."""

    async def apply_catalog_update(
            ctx: ToolContext,
            sku_id: str,
            normalized_title: str,
    ) -> dict[str, Any]:
        tenant_id = str(ctx.metadata.get("tenant_id", "")).strip()
        workflow_id = str(ctx.metadata.get("workflow_id", "")).strip()
        if not tenant_id or not workflow_id:
            raise ToolDomainError(
                "Missing tenant_id or workflow_id in ToolContext.metadata.",
                hint="Report this worker orchestration error.",
                retryable=False,
            )

        # Avoid firing an external mutation when the run wall-clock budget is nearly exhausted.
        if ctx.remaining_seconds < MIN_MUTATION_HEADROOM_SECONDS:
            raise ToolDomainError(
                "Remaining run budget is too low to initiate an external catalog update safely.",
                hint="Stop retrying and inform the caller to retry in a fresh activity attempt.",
                error_code=ToolErrorCode.TEMPORARY_FAILURE,
                retryable=True,
            )

        idempotency_key = f"{workflow_id}:{sku_id}"
        return store.apply_update(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            sku_id=sku_id,
            normalized_title=normalized_title,
        )

    return Tool(
        name="apply_catalog_update",
        description="Apply an idempotent catalog title update for a SKU.",
        fn=apply_catalog_update,
        args_model=ApplyUpdateArgs,
        concurrency_safe=False,  # Mutating tools must remain exclusive.
        takes_context=True,
        strict=True,
    )


def check_non_empty_confirmation(answer: str) -> tuple[bool, str]:
    if len(answer.strip()) < 5:
        return False, "Confirm the updated SKU and normalized title in one concise sentence."
    return True, "ok"


def buggy_postcondition(_answer: str) -> tuple[bool, str]:
    """Simulated verifier bug producing TerminationReason.POSTCONDITION_ERROR."""
    raise RuntimeError("Simulated verifier crash: rule table unavailable")


class AgentActivities:
    """Temporal Activity host holding worker-scoped AgentService and attempt counters."""

    def __init__(self, service: AgentService) -> None:
        self._service = service
        self.attempts_by_workflow: dict[str, int] = {}

    @activity.defn
    async def run_catalog_enrichment(self, req: EnrichmentRequest) -> EnrichmentOutcome:
        info = activity.info()
        workflow_id = info.workflow_id
        attempt = info.attempt
        self.attempts_by_workflow[workflow_id] = attempt

        # Optional deterministic queue-timeout simulation on Attempt 1 (exercises retryable mapping).
        if req.simulate_queue_timeout_once and attempt == 1:
            try:
                raise AgentQueueTimeoutError("Simulated worker concurrency pool saturation on attempt 1.")
            except AgentQueueTimeoutError as exc:
                raise ApplicationError(
                    str(exc),
                    type="AgentQueueTimeoutError",
                    non_retryable=False,
                ) from exc

        try:
            run_kwargs: dict[str, Any] = {
                "metadata": {
                    "tenant_id": req.tenant_id,
                    "workflow_id": workflow_id,
                },
            }
            if req.simulate_verifier_bug:
                run_kwargs["postcondition"] = buggy_postcondition
                run_kwargs["postcondition_name"] = "broken_rule"

            result = await self._service.run(
                [
                    SimpleNamespace(
                        role="user",
                        content=(
                            f"SKU: {req.sku_id}\n"
                            f"Raw description: {req.raw_description}\n"
                            "Call apply_catalog_update once with a concise normalized English title, "
                            "then confirm the result in one short sentence."
                        ),
                    )
                ],
                **run_kwargs,
            )
        except AgentQueueTimeoutError as exc:
            # Worker pool busy: let Temporal retry with backoff.
            raise ApplicationError(
                str(exc),
                type="AgentQueueTimeoutError",
                non_retryable=False,
            ) from exc
        except (ValueError, TypeError) as exc:
            # Caller input contract violation: never retry.
            raise ApplicationError(
                str(exc),
                type=type(exc).__name__,
                non_retryable=True,
            ) from exc

        # Map TerminationReason cleanly between outer Temporal retries and Workflow-level routing.
        if result.reason in (TerminationReason.LLM_TIMEOUT, TerminationReason.LLM_ERROR):
            raise ApplicationError(
                f"Transient provider failure ({result.reason.value}) on run {result.run_id}.",
                type=result.reason.value,
                non_retryable=False,
            )

        if result.reason is TerminationReason.POSTCONDITION_ERROR:
            raise ApplicationError(
                f"Postcondition verifier crashed on run {result.run_id}; alerting owner.",
                type=result.reason.value,
                non_retryable=True,
            )

        if result.reason is TerminationReason.DONE:
            return EnrichmentOutcome(
                status="published",
                reason=result.reason.value,
                verified=result.verified,
                answer=result.answer,
                run_id=result.run_id,
                attempts=attempt,
            )

        # POSTCONDITION_FAILED, BUDGET_*, NO_PROGRESS, REPEATED_ACTION, CONTENT_FILTER, CONTEXT_OVERFLOW, etc.:
        # return structured outcome to the Workflow for moderation/escalation instead of blind retries.
        return EnrichmentOutcome(
            status="escalated",
            reason=result.reason.value,
            verified=result.verified,
            answer=result.answer,
            run_id=result.run_id,
            attempts=attempt,
        )


@workflow.defn
class CatalogEnrichmentWorkflow:
    """Durable Temporal workflow invoking the bounded det_spine AgentService activity."""

    @workflow.run
    async def run(self, req: EnrichmentRequest) -> EnrichmentOutcome:
        return await workflow.execute_activity(
            AgentActivities.run_catalog_enrichment,
            req,
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=RetryPolicy(
                initial_interval=timedelta(seconds=1),
                backoff_coefficient=2.0,
                maximum_attempts=3,
            ),
        )


WORKER_AGENT_PROMPT = (
    "You are a catalog update agent. Always call apply_catalog_update(sku_id, normalized_title) once "
    "to persist the normalized English title, then confirm the applied update in one concise sentence."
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
    store = IdempotentCatalogStore()
    update_tool = build_catalog_update_tool(store)

    with tempfile.TemporaryDirectory(prefix="det_spine_temporal_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir) as trace_writer:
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
                    return TimeoutOnceAfterToolCommitModel(base, marker="SKU-T-101")

                services = build_agent_services(
                    {
                        "temporal_catalog_agent": AgentConfig(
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
                                repeat_limit=2,
                                postcondition_limit=1,
                                fail_closed_on_budget=True,
                                finalize_on_max_steps=False,
                            ),
                            budget=BudgetLimits(
                                max_steps=5,
                                max_seconds=30.0,
                                max_tokens=12_000,
                                max_cost=0.05,
                            ),
                            # Inner model retries stay limited to fast connect/429 errors;
                            # outer cross-attempt retries are owned by Temporal RetryPolicy.
                            retry=RetrySettings(max_retries=1, backoff_seconds=0.5, min_timeout_seconds=5.0),
                            tool_defaults=ToolSettings(timeout_seconds=5.0, max_output_chars=4_000),
                            system_prompt=WORKER_AGENT_PROMPT,
                            tools=("apply_catalog_update",),
                            postcondition="non_empty_confirmation",
                        ),
                    },
                    model_factory=build_model,
                    trace_writer=trace_writer,
                    tools=[update_tool],
                    postconditions={"non_empty_confirmation": check_non_empty_confirmation},
                    max_concurrent_runs=4,
                    queue_timeout_seconds=5.0,
                )

                activities = AgentActivities(services["temporal_catalog_agent"])

                async with await WorkflowEnvironment.start_time_skipping() as env:
                    # Production deployments keep @workflow.defn in a pure module under the default sandbox.
                    # This single-file example uses UnsandboxedWorkflowRunner to avoid reloading SDK clients.
                    async with Worker(
                            env.client,
                            task_queue=TASK_QUEUE,
                            workflows=[CatalogEnrichmentWorkflow],
                            activities=[activities.run_catalog_enrichment],
                            workflow_runner=UnsandboxedWorkflowRunner(),
                    ):
                        # Workflow 1: LLM_TIMEOUT after tool commit on attempt 1 -> Temporal retries attempt 2 ->
                        # idempotent replay ensures exactly 1 catalog mutation.
                        wf1_id = "wf-catalog-101"
                        out1 = await env.client.execute_workflow(
                            CatalogEnrichmentWorkflow.run,
                            EnrichmentRequest(
                                tenant_id="tenant-acme-secret",
                                sku_id="SKU-T-101",
                                raw_description="industrial led floodlight 50w ip65 aluminum body",
                            ),
                            id=wf1_id,
                            task_queue=TASK_QUEUE,
                        )
                        print("-" * 76)
                        print(
                            f"Workflow 1 (LLM_TIMEOUT retry + idempotency): status={out1.status} | "
                            f"verified={out1.verified} | attempts={out1.attempts} | "
                            f"mutations={store.mutation_count('tenant-acme-secret', 'SKU-T-101')}"
                        )
                        print(f"Answer: {out1.answer}")

                        # Workflow 2: AgentQueueTimeoutError on attempt 1 -> Temporal retries attempt 2 -> succeeds.
                        wf2_id = "wf-catalog-202"
                        out2 = await env.client.execute_workflow(
                            CatalogEnrichmentWorkflow.run,
                            EnrichmentRequest(
                                tenant_id="tenant-acme-secret",
                                sku_id="SKU-T-202",
                                raw_description="compact workshop lamp 30w ip54 polycarbonate",
                                simulate_queue_timeout_once=True,
                            ),
                            id=wf2_id,
                            task_queue=TASK_QUEUE,
                        )
                        print("-" * 76)
                        print(
                            f"Workflow 2 (AgentQueueTimeoutError retry): status={out2.status} | "
                            f"verified={out2.verified} | attempts={out2.attempts} | "
                            f"mutations={store.mutation_count('tenant-acme-secret', 'SKU-T-202')}"
                        )

                        # Workflow 3: POSTCONDITION_ERROR -> non_retryable=True -> fails immediately on attempt 1.
                        wf3_id = "wf-catalog-303"
                        non_retryable_verified = False
                        try:
                            await env.client.execute_workflow(
                                CatalogEnrichmentWorkflow.run,
                                EnrichmentRequest(
                                    tenant_id="tenant-acme-secret",
                                    sku_id="SKU-T-303",
                                    raw_description="warehouse luminaire 120w ip66 steel housing",
                                    simulate_verifier_bug=True,
                                ),
                                id=wf3_id,
                                task_queue=TASK_QUEUE,
                            )
                        except WorkflowFailureError as exc:
                            cause = exc.cause
                            app_err = cause.cause if isinstance(cause, ActivityError) else None
                            non_retryable_verified = (
                                    isinstance(app_err, ApplicationError)
                                    and app_err.type == TerminationReason.POSTCONDITION_ERROR.value
                                    and app_err.non_retryable is True
                            )
                            print("-" * 76)
                            print(
                                f"Workflow 3 (POSTCONDITION_ERROR non-retryable): "
                                f"attempts={activities.attempts_by_workflow[wf3_id]} | "
                                f"app_error_type={app_err.type if isinstance(app_err, ApplicationError) else None}"
                            )

            assert trace_writer.flush()

        # Verify retry separation, idempotency, and non-retryable failure contracts.
        assert out1.verified and out1.attempts == 2
        assert store.mutation_count("tenant-acme-secret", "SKU-T-101") == 1
        assert out2.verified and out2.attempts == 2
        assert store.mutation_count("tenant-acme-secret", "SKU-T-202") == 1
        assert non_retryable_verified and activities.attempts_by_workflow[wf3_id] == 1

        # Zero-PII audit: tenant_id and workflow_id from metadata must never appear in JSONL traces.
        trace_files = list(runs_dir.glob("*.jsonl"))
        assert trace_files, "Expected JSONL traces written by worker TraceWriter."
        for trace_file in trace_files:
            raw = trace_file.read_text(encoding="utf-8")
            for secret in ("tenant-acme-secret", wf1_id, wf2_id, wf3_id):
                assert secret not in raw, f"Metadata leaked to JSONL trace: {secret!r}"
            for line in raw.splitlines():
                if line.strip():
                    json.loads(line)

        print("=" * 76)
        print(f"Temporal integration checks passed ({len(trace_files)} JSONL traces audited, zero PII leaks).")


if __name__ == "__main__":
    asyncio.run(main())
