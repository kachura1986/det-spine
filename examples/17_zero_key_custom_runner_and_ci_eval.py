"""
Example 17: Zero-key custom StreamingAgentRunner, deterministic CI evaluation, and Zero-SDK core isolation.

Demonstrates: direct `ToolRegistry` + `TraceWriter` + `AgentService` assembly without SDKs, custom
`StreamingAgentRunner` with `guard_event_sink`, duck-typed `estimate()` metadata, and 4 offline CI
scenarios (happy-path, validation/`ToolDomainError`, `POSTCONDITION_FAILED`, Zero-PII/Zero-SDK stream).

Environment: None (runs offline with zero API keys).

Run:
  uv run python examples/17_zero_key_custom_runner_and_ci_eval.py
"""

import asyncio
import json
import logging
import re
import sys
import tempfile
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from det_spine import (
    EVENT_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    AgentEvent,
    AgentPolicy,
    AgentResult,
    AgentService,
    Budget,
    BudgetLimits,
    ContextLimits,
    EventSink,
    Finalization,
    FinishedEvent,
    PostconditionCheckedEvent,
    Reply,
    RunStartedEvent,
    StepStartedEvent,
    StreamingAgentRunner,
    TariffRates,
    Task,
    TerminationReason,
    Tool,
    ToolCall,
    ToolContext,
    ToolDomainError,
    ToolFinishedEvent,
    ToolRegistry,
    ToolStartedEvent,
    ToolStatus,
    Trace,
    TraceWriter,
    emit_agent_event,
    evaluate_postcondition_async,
    get_current_run_id,
    validate_event_sink,
)
from det_spine.context import PreflightEstimate
from det_spine.domain import (
    guard_event_sink,
    resolve_postcondition_name,
    validate_output_schema,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

REASONING_TAG_RE = re.compile(r"<(?:reasoning|think)>.*?(?:</(?:reasoning|think)>|$)", flags=re.DOTALL)
UNKNOWN_TOOL_NAME = "<unknown>"

TICKETS_DB: dict[str, dict[str, Any]] = {
    "TCK-1042": {
        "ticket_id": "TCK-1042",
        "customer_name": "Alice Smith",
        "severity": "high",
        "expected_sla_hours": 4,
        "status": "open",
        "details": "Checkout webhook returning HTTP 502 for enterprise storefront.",
    },
}


# --- Domain schemas & tools -----------------------------------------------
class LookupTicketArgs(BaseModel):
    """Strict read-tool schema enforcing ticket identifier format."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(
        pattern=r"^TCK-\d{4}$",
        description="Support ticket identifier in format 'TCK-XXXX'.",
    )


class ArchiveTicketArgs(BaseModel):
    """Strict mutating-tool schema for attempting ticket archival."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(pattern=r"^TCK-\d{4}$", description="Ticket identifier to archive.")
    reason: str = Field(min_length=3, description="Short reason for archival.")


class TicketResolution(BaseModel):
    """Declarative output_schema verified and canonicalized into AgentResult.data."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(pattern=r"^TCK-\d{4}$")
    severity: Literal["low", "medium", "high"]
    sla_hours: int = Field(gt=0, le=72)
    summary: str = Field(min_length=5)


def build_tools() -> list[Tool]:
    """Build context-aware read and domain-refusal tools for offline replay."""

    async def lookup_ticket(ctx: ToolContext, ticket_id: str) -> dict[str, Any]:
        # Confirm ContextVar correlation matches the ToolContext injected by the runner.
        assert get_current_run_id() == ctx.run_id
        tenant_id = str(ctx.metadata.get("tenant_id", "default-tenant"))
        record = TICKETS_DB.get(ticket_id)
        if record is None:
            return {"error": f"Ticket '{ticket_id}' not found."}
        return {"tenant_id": tenant_id, **record}

    async def archive_ticket(ctx: ToolContext, ticket_id: str, reason: str) -> dict[str, Any]:
        del ctx, reason
        record = TICKETS_DB.get(ticket_id)
        if record is not None and record["status"] == "open":
            # Controlled non-retryable business refusal: hashed in Trace.tool() (message=None).
            raise ToolDomainError(
                f"Ticket {ticket_id} belonging to {record['customer_name']} cannot be archived while open.",
                hint="Resolve the ticket before attempting archival.",
                retryable=False,
            )
        return {"ticket_id": ticket_id, "archived": True}

    return [
        Tool(
            name="lookup_ticket",
            description="Fetch ticket severity, status, and SLA policy by strict ticket_id ('TCK-XXXX').",
            fn=lookup_ticket,
            args_model=LookupTicketArgs,
            concurrency_safe=True,
            takes_context=True,
            strict=True,
        ),
        Tool(
            name="archive_ticket",
            description="Archive a closed ticket record.",
            fn=archive_ticket,
            args_model=ArchiveTicketArgs,
            concurrency_safe=False,
            takes_context=True,
            strict=True,
        ),
    ]


def verify_resolution_sla(canonical_json: str) -> tuple[bool, str]:
    """Domain postcondition run after output_schema: checks SLA hours against severity policy."""
    parsed = json.loads(canonical_json)
    record = TICKETS_DB.get(parsed["ticket_id"])
    if record is None:
        return False, f"Unknown ticket_id '{parsed['ticket_id']}'."
    if parsed["severity"] != record["severity"]:
        return False, f"severity must match ticket record '{record['severity']}'."
    if parsed["sla_hours"] != record["expected_sla_hours"]:
        return (
            False,
            f"sla_hours={parsed['sla_hours']} violates SLA policy "
            f"(expected {record['expected_sla_hours']}h for severity='{record['severity']}').",
        )
    return True, "sla_verified_ok"


# --- Custom SDK-free StreamingAgentRunner ---------------------------------
def _strip_reasoning_tags(text: str) -> str:
    """Strip <reasoning>/<think> blocks using stdlib regex."""
    return REASONING_TAG_RE.sub("", text).strip()


def _elapsed_ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


@dataclass(frozen=True, slots=True)
class ScriptedTurn:
    """Single deterministic LLM turn replayed by DeterministicReplayRunner."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    in_tokens: int = 120
    out_tokens: int = 45
    cached_tokens: int = 0
    reasoning_tokens: int = 0


class DeterministicReplayRunner:
    """
    SDK-free custom runner structurally implementing `StreamingAgentRunner`.

    Exposes optional duck-typed properties read by `AgentService` and `AgentService.estimate()`
    while omitting `base_tool_schema_chars` / `dynamic_pool_schema_chars` to demonstrate the
    external-runner assumption flag in `PreflightEstimate`.
    """

    def __init__(
            self,
            *,
            registry: ToolRegistry,
            known_tools: Sequence[str],
            policy: AgentPolicy,
            tariff: TariffRates,
            context_limits: ContextLimits,
            model_name: str = "deterministic-replay-v1",
            configured_max_tokens: int = 512,
            sink_timeout_seconds: float | None = 5.0,
    ) -> None:
        self._registry = registry
        self._known_tools = frozenset(known_tools)
        self._policy = policy
        self._tariff = tariff
        self._context_limits = context_limits
        self._model_name = model_name
        self._configured_max_tokens = configured_max_tokens
        self._sink_timeout_seconds = sink_timeout_seconds
        self._scripts: deque[tuple[ScriptedTurn, ...]] = deque()

    def enqueue_script(self, turns: Sequence[ScriptedTurn]) -> None:
        """Queue a scripted sequence of turns for the next run() / run_streaming() invocation."""
        self._scripts.append(tuple(turns))

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def max_attachment_bytes(self) -> int | None:
        return self._context_limits.max_attachment_bytes

    @property
    def sink_timeout_seconds(self) -> float | None:
        return self._sink_timeout_seconds

    @property
    def context_limits(self) -> ContextLimits:
        return self._context_limits

    @property
    def tariff(self) -> TariffRates:
        return self._tariff

    @property
    def policy(self) -> AgentPolicy:
        return self._policy

    @property
    def configured_max_tokens(self) -> int:
        return self._configured_max_tokens

    async def run(self, task: Task, *, trace: Trace) -> AgentResult:
        """Execute `task` without streaming events; caller owns `with trace:` closure."""
        return await self._run_impl(task, trace=trace, event_sink=None)

    async def run_streaming(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink,
    ) -> AgentResult:
        """Execute `task` and emit full lifecycle events through an idempotently guarded sink."""
        validated_sink = validate_event_sink(event_sink)
        with guard_event_sink(
                validated_sink,
                run_id=trace.run_id,
                agent_name=trace.agent_name,
                timeout_seconds=self._sink_timeout_seconds,
        ) as guarded_sink:
            return await self._run_impl(task, trace=trace, event_sink=guarded_sink)

    @staticmethod
    def _finish(
            *,
            trace: Trace,
            budget: Budget,
            reason: TerminationReason,
            answer: str | None,
            history_len: int,
            data: dict[str, Any] | None = None,
    ) -> AgentResult:
        elapsed = budget.elapsed()
        trace.finish(reason, budget, answer, finalization=Finalization.NONE, elapsed_seconds=elapsed)
        return AgentResult(
            run_id=trace.run_id,
            agent_name=trace.agent_name,
            reason=reason,
            verified=(reason is TerminationReason.DONE),
            answer=answer,
            data=data,
            steps=budget.steps,
            tokens=budget.tokens,
            in_tokens=budget.in_tokens,
            out_tokens=budget.out_tokens,
            cached_tokens=budget.cached_tokens,
            cache_write_tokens=budget.cache_write_tokens,
            reasoning_tokens=budget.reasoning_tokens,
            cost=round(budget.cost, 6),
            seconds=round(elapsed, 2),
            history_len=history_len,
            trace_path=str(trace.path) if trace.path is not None else None,
            finalization=Finalization.NONE,
        )

    async def _run_impl(
            self,
            task: Task,
            *,
            trace: Trace,
            event_sink: EventSink | None,
    ) -> AgentResult:
        if not self._scripts:
            raise RuntimeError("No scripted turns enqueued on DeterministicReplayRunner.")
        script = self._scripts.popleft()
        turns_iter = iter(script)

        budget = Budget(limits=task.budget_limits)
        window: list[dict[str, Any]] = list(task.initial_messages)
        postcondition_retries = 0
        finished_emitted = False

        if event_sink is not None:
            await emit_agent_event(
                event_sink,
                RunStartedEvent(run_id=trace.run_id, agent_name=trace.agent_name),
            )

        try:
            result = await self._execute_loop(
                task=task,
                trace=trace,
                budget=budget,
                window=window,
                turns_iter=turns_iter,
                postcondition_retries=postcondition_retries,
                event_sink=event_sink,
            )
            if event_sink is not None:
                finished_emitted = True
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status="completed",
                        result=result,
                    ),
                )
            return result
        except asyncio.CancelledError:
            if event_sink is not None and not finished_emitted:
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status="cancelled",
                    ),
                )
            raise
        except Exception as exc:
            if event_sink is not None and not finished_emitted:
                await emit_agent_event(
                    event_sink,
                    FinishedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        status="failed",
                        result=None,
                        error_code=type(exc).__name__,
                    ),
                )
            raise

    async def _execute_loop(
            self,
            *,
            task: Task,
            trace: Trace,
            budget: Budget,
            window: list[dict[str, Any]],
            turns_iter: Any,
            postcondition_retries: int,
            event_sink: EventSink | None,
    ) -> AgentResult:
        while budget.can_start_step():
            turn: ScriptedTurn | None = next(turns_iter, None)
            if turn is None:
                return self._finish(
                    trace=trace,
                    budget=budget,
                    reason=TerminationReason.NO_PROGRESS,
                    answer=None,
                    history_len=len(window),
                )

            budget.steps += 1
            if event_sink is not None:
                await emit_agent_event(
                    event_sink,
                    StepStartedEvent(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        step=budget.steps,
                    ),
                )

            step_cost = self._tariff.calculate_cost(
                in_tokens=turn.in_tokens,
                out_tokens=turn.out_tokens,
                cached_tokens=turn.cached_tokens,
                reasoning_tokens=turn.reasoning_tokens,
            )
            budget.record_llm(
                turn.in_tokens,
                turn.out_tokens,
                step_cost,
                cached_tokens=turn.cached_tokens,
                reasoning_tokens=turn.reasoning_tokens,
            )

            cleaned_text = _strip_reasoning_tags(turn.text)
            reply = Reply(
                text=cleaned_text,
                tool_calls=list(turn.tool_calls),
                model=self._model_name,
                in_tokens=turn.in_tokens,
                out_tokens=turn.out_tokens,
                cached_tokens=turn.cached_tokens,
                reasoning_tokens=turn.reasoning_tokens,
                cost=step_cost,
            )

            window_chars = sum(len(str(msg.get("content") or "")) for msg in window)
            trace.step(
                budget.steps,
                window,
                reply,
                budget,
                latency_ms=5,
                system_prompt=task.system_prompt,
                known_tools=self._known_tools,
                dropped_msgs=0,
                window_chars=window_chars,
                tool_schema_chars=0,
                multimodal_parts=0,
            )

            exceeded = budget.exceeded_without_steps()
            if exceeded is not None:
                candidate = None if self._policy.fail_closed_on_budget else (cleaned_text or None)
                return self._finish(
                    trace=trace,
                    budget=budget,
                    reason=exceeded,
                    answer=candidate,
                    history_len=len(window),
                )

            if turn.tool_calls:
                window.append({
                    "role": "assistant",
                    "content": cleaned_text or None,
                    "tool_calls": list(turn.tool_calls),
                })
                for call in turn.tool_calls:
                    event_tool_name = (
                        call["name"] if call["name"] in self._known_tools else UNKNOWN_TOOL_NAME
                    )
                    if event_sink is not None:
                        await emit_agent_event(
                            event_sink,
                            ToolStartedEvent(
                                run_id=trace.run_id,
                                agent_name=trace.agent_name,
                                step=budget.steps,
                                tool_call_id=call["id"],
                                tool_name=event_tool_name,
                            ),
                        )

                    tool_ctx = ToolContext(
                        run_id=trace.run_id,
                        agent_name=trace.agent_name,
                        step=budget.steps,
                        remaining_seconds=budget.remaining_seconds(),
                        metadata=MappingProxyType(task.metadata),
                    )
                    t0 = time.monotonic()
                    tool_res = await self._registry.invoke(
                        call,
                        timeout=budget.remaining_seconds(),
                        context=tool_ctx,
                    )
                    dur_ms = _elapsed_ms(t0)
                    trace.tool(budget.steps, call, tool_res, dur_ms)

                    if event_sink is not None:
                        tool_status: Literal["ok", "error"] = (
                            "ok" if tool_res.status is ToolStatus.OK else "error"
                        )
                        await emit_agent_event(
                            event_sink,
                            ToolFinishedEvent(
                                run_id=trace.run_id,
                                agent_name=trace.agent_name,
                                step=budget.steps,
                                tool_call_id=call["id"],
                                tool_name=event_tool_name,
                                status=tool_status,
                                duration_ms=dur_ms,
                                error_code=tool_res.error.error_code.value if tool_res.error else None,
                                retryable=tool_res.error.retryable if tool_res.error else None,
                                truncated=tool_res.truncated,
                            ),
                        )

                    window.append({
                        "role": "tool",
                        "name": call["name"],
                        "tool_call_id": call["id"],
                        "content": tool_res.to_model(),
                    })
                continue

            # Final-answer candidate path.
            window.append({"role": "assistant", "content": cleaned_text})

            if task.output_schema is None and task.postcondition is None:
                return self._finish(
                    trace=trace,
                    budget=budget,
                    reason=TerminationReason.DONE_UNVERIFIED,
                    answer=cleaned_text,
                    history_len=len(window),
                )

            attempt = postcondition_retries + 1
            remaining_retries = budget.remaining_steps()
            if self._policy.postcondition_limit is not None:
                remaining_retries = min(
                    remaining_retries,
                    max(0, self._policy.postcondition_limit - postcondition_retries),
                )

            canonical_data: dict[str, Any] | None = None
            candidate_for_pc = cleaned_text

            if task.output_schema is not None:
                schema_cls = validate_output_schema(task.output_schema, name=task.output_schema_name)
                schema_rule = f"output_schema:{task.output_schema_name or schema_cls.__name__}"
                t0 = time.monotonic()
                try:
                    parsed_model = schema_cls.model_validate_json(cleaned_text)
                    canonical_data = parsed_model.model_dump(mode="json")
                    candidate_for_pc = json.dumps(
                        canonical_data,
                        sort_keys=True,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    schema_status: Literal["passed", "failed"] = "passed"
                    schema_note = "ok"
                except (ValidationError, ValueError) as exc:
                    schema_status = "failed"
                    schema_note = str(exc)
                schema_ms = _elapsed_ms(t0)

                trace.postcondition(
                    step=budget.steps,
                    rule=schema_rule,
                    status=schema_status,
                    attempt=attempt,
                    retries=postcondition_retries,
                    remaining_retries=remaining_retries,
                    note=schema_note,
                    latency_ms=schema_ms,
                    budget=budget,
                )
                if event_sink is not None:
                    await emit_agent_event(
                        event_sink,
                        PostconditionCheckedEvent(
                            run_id=trace.run_id,
                            agent_name=trace.agent_name,
                            step=budget.steps,
                            rule=schema_rule,
                            status=schema_status,
                            attempt=attempt,
                            retries=postcondition_retries,
                            remaining_retries=remaining_retries,
                            duration_ms=schema_ms,
                        ),
                    )

                if schema_status == "failed":
                    if (
                            self._policy.postcondition_limit is not None
                            and postcondition_retries >= self._policy.postcondition_limit
                    ):
                        return self._finish(
                            trace=trace,
                            budget=budget,
                            reason=TerminationReason.POSTCONDITION_FAILED,
                            answer=cleaned_text,
                            history_len=len(window),
                            data=None,
                        )
                    postcondition_retries += 1
                    window.append({"role": "user", "content": f"[observation] Schema error: {schema_note}"})
                    continue

            if task.postcondition is not None:
                pc_rule = resolve_postcondition_name(task.postcondition, task.postcondition_name)
                t0 = time.monotonic()
                try:
                    ok, note = await evaluate_postcondition_async(task.postcondition, candidate_for_pc)
                except Exception as exc:  # noqa: BLE001
                    err_ms = _elapsed_ms(t0)
                    trace.postcondition_error(
                        step=budget.steps,
                        rule=pc_rule,
                        attempt=attempt,
                        retries=postcondition_retries,
                        remaining_retries=remaining_retries,
                        exc=exc,
                        latency_ms=err_ms,
                        budget=budget,
                    )
                    if event_sink is not None:
                        await emit_agent_event(
                            event_sink,
                            PostconditionCheckedEvent(
                                run_id=trace.run_id,
                                agent_name=trace.agent_name,
                                step=budget.steps,
                                rule=pc_rule,
                                status="error",
                                attempt=attempt,
                                retries=postcondition_retries,
                                remaining_retries=remaining_retries,
                                duration_ms=err_ms,
                            ),
                        )
                    return self._finish(
                        trace=trace,
                        budget=budget,
                        reason=TerminationReason.POSTCONDITION_ERROR,
                        answer=candidate_for_pc,
                        history_len=len(window),
                        data=None,
                    )

                pc_ms = _elapsed_ms(t0)
                pc_status: Literal["passed", "failed"] = "passed" if ok else "failed"
                trace.postcondition(
                    step=budget.steps,
                    rule=pc_rule,
                    status=pc_status,
                    attempt=attempt,
                    retries=postcondition_retries,
                    remaining_retries=remaining_retries,
                    note=note,
                    latency_ms=pc_ms,
                    budget=budget,
                )
                if event_sink is not None:
                    await emit_agent_event(
                        event_sink,
                        PostconditionCheckedEvent(
                            run_id=trace.run_id,
                            agent_name=trace.agent_name,
                            step=budget.steps,
                            rule=pc_rule,
                            status=pc_status,
                            attempt=attempt,
                            retries=postcondition_retries,
                            remaining_retries=remaining_retries,
                            duration_ms=pc_ms,
                        ),
                    )

                if not ok:
                    if (
                            self._policy.postcondition_limit is not None
                            and postcondition_retries >= self._policy.postcondition_limit
                    ):
                        return self._finish(
                            trace=trace,
                            budget=budget,
                            reason=TerminationReason.POSTCONDITION_FAILED,
                            answer=candidate_for_pc,
                            history_len=len(window),
                            data=None,
                        )
                    postcondition_retries += 1
                    window.append({"role": "user", "content": f"[observation] Postcondition failed: {note}"})
                    continue

            return self._finish(
                trace=trace,
                budget=budget,
                reason=TerminationReason.DONE,
                answer=candidate_for_pc,
                history_len=len(window),
                data=canonical_data,
            )

        return self._finish(
            trace=trace,
            budget=budget,
            reason=TerminationReason.BUDGET_STEPS,
            answer=None,
            history_len=len(window),
            data=None,
        )


def print_estimate(est: PreflightEstimate) -> None:
    print("-" * 76)
    print(
        f"Preflight (external runner): fits_context={est.fits_context} | "
        f"base_schemas={est.base_tool_schema_chars} | "
        f"est_in_tokens={est.estimated_in_tokens} | "
        f"upper_bound=${est.estimated_upper_bound_cost:.6f}"
    )
    print(f"Assumptions: {list(est.assumptions)}")


def print_result(title: str, result: AgentResult) -> None:
    print("-" * 76)
    print(f"Scenario: {title}")
    print(
        f"Status:   reason={result.reason.value} | verified={result.verified} | steps={result.steps} | "
        f"tokens={result.tokens} (in={result.in_tokens}, out={result.out_tokens}, "
        f"reasoning={result.reasoning_tokens}) | cost=${result.cost:.6f}"
    )
    print(f"Data:     {result.data}")
    print(f"Answer:   {result.answer}")


async def main() -> None:
    tools = build_tools()
    registry = ToolRegistry(
        tools,
        default_timeout_seconds=5.0,
        max_output_chars=4_000,
    )
    policy = AgentPolicy(
        empty_limit=2,
        repeat_limit=3,
        postcondition_limit=1,
        fail_closed_on_budget=True,
        finalize_on_max_steps=False,
    )
    tariff = TariffRates(
        input_cost_per_million=0.50,
        output_cost_per_million=1.50,
        reasoning_output_cost_per_million=2.00,
    )
    context_limits = ContextLimits(
        max_messages=20,
        max_estimated_chars=16_000,
        reserved_output_chars=2_000,
        chars_per_token=3.5,
    )
    budget_limits = BudgetLimits(
        max_steps=5,
        max_seconds=20.0,
        max_tokens=8_000,
        max_cost=0.05,
    )

    runner = DeterministicReplayRunner(
        registry=registry,
        known_tools=[t.name for t in tools],
        policy=policy,
        tariff=tariff,
        context_limits=context_limits,
    )
    assert isinstance(runner, StreamingAgentRunner)

    system_prompt = (
        "You are a support triage engine. Look up the ticket via lookup_ticket and return a JSON "
        "object with keys: ticket_id, severity, sla_hours, summary."
    )
    prompt = [
        SimpleNamespace(
            role="user",
            content="Triage support ticket TCK-1042 for customer Alice Smith and confirm SLA.",
        )
    ]
    run_metadata = {
        "tenant_id": "TENANT-PRIVATE-77",
        "operator_email": "ops@secret.local",
    }

    with tempfile.TemporaryDirectory(prefix="det_spine_zero_key_") as tmp_dir:
        runs_dir = Path(tmp_dir)
        with TraceWriter(runs_dir, max_files=20) as trace_writer:
            # Assemble AgentService directly without build_agent_services() to preserve Zero-SDK isolation.
            service = AgentService(
                runner=runner,
                system_prompt=system_prompt,
                trace_writer=trace_writer,
                budget_limits=budget_limits,
                semaphore=asyncio.Semaphore(2),
                agent_name="offline_triage_ci",
                queue_timeout_seconds=5.0,
                output_schema=TicketResolution,
                output_schema_name="ticket_resolution",
                postcondition=verify_resolution_sla,
                postcondition_name="verify_resolution_sla",
            )

            # Verify external-runner pre-flight contract (zero I/O, no trace created).
            est = service.estimate(prompt)
            print_estimate(est)
            assert est.fits_context is True
            assert est.base_tool_schema_chars == 0
            assert "tool_schema_chars_unavailable_for_external_runner" in est.assumptions

            # --- Scenario 1: Happy-path (lookup_ticket + <think> stripping + output_schema + postcondition) ---
            runner.enqueue_script([
                ScriptedTurn(
                    tool_calls=(
                        {"id": "call_1", "name": "lookup_ticket", "arguments": {"ticket_id": "TCK-1042"}},
                    ),
                    in_tokens=180,
                    out_tokens=30,
                ),
                ScriptedTurn(
                    text=(
                        "<think>Secret internal chain-of-thought: Alice Smith has a high-severity 502.</think>"
                        + json.dumps({
                            "ticket_id": "TCK-1042",
                            "severity": "high",
                            "sla_hours": 4,
                            "summary": "Checkout webhook returning 502; escalated to payments on-call.",
                        })
                    ),
                    in_tokens=260,
                    out_tokens=75,
                    reasoning_tokens=25,
                ),
            ])
            res_happy = await service.run(prompt, metadata=run_metadata)
            print_result("1. Happy-path (output_schema + postcondition + ToolRegistry)", res_happy)
            assert res_happy.reason is TerminationReason.DONE
            assert res_happy.verified is True
            assert res_happy.data == {
                "ticket_id": "TCK-1042",
                "severity": "high",
                "sla_hours": 4,
                "summary": "Checkout webhook returning 502; escalated to payments on-call.",
            }
            assert res_happy.answer == json.dumps(res_happy.data, sort_keys=True, ensure_ascii=False)
            assert "<think>" not in res_happy.answer
            assert res_happy.cost > 0
            assert res_happy.reasoning_tokens == 25

            # --- Scenario 2: Tool validation self-correction + ToolDomainError(retryable=False) ---
            runner.enqueue_script([
                ScriptedTurn(
                    tool_calls=(
                        # Invalid format triggers ToolErrorCode.VALIDATION (retryable=True).
                        {"id": "call_bad_id", "name": "lookup_ticket", "arguments": {"ticket_id": "1042"}},
                    ),
                    in_tokens=150,
                    out_tokens=25,
                ),
                ScriptedTurn(
                    tool_calls=(
                        {"id": "call_good_id", "name": "lookup_ticket", "arguments": {"ticket_id": "TCK-1042"}},
                        {
                            "id": "call_archive",
                            "name": "archive_ticket",
                            "arguments": {"ticket_id": "TCK-1042", "reason": "Force close for Alice Smith"},
                        },
                    ),
                    in_tokens=230,
                    out_tokens=45,
                ),
                ScriptedTurn(
                    text=json.dumps({
                        "ticket_id": "TCK-1042",
                        "severity": "high",
                        "sla_hours": 4,
                        "summary": "Ticket remains open (archival refused); escalated under 4h SLA.",
                    }),
                    in_tokens=310,
                    out_tokens=60,
                ),
            ])
            res_recovery = await service.run(prompt, metadata=run_metadata)
            print_result("2. Validation self-correction + ToolDomainError(retryable=False)", res_recovery)
            assert res_recovery.reason is TerminationReason.DONE
            assert res_recovery.verified is True

            # --- Scenario 3: Verification failure past postcondition_limit=1 ---
            runner.enqueue_script([
                ScriptedTurn(
                    tool_calls=(
                        {"id": "call_pc_1", "name": "lookup_ticket", "arguments": {"ticket_id": "TCK-1042"}},
                    ),
                    in_tokens=170,
                    out_tokens=30,
                ),
                ScriptedTurn(
                    text=(
                        "<think>Attempt 1 wrong SLA</think>"
                        + json.dumps({
                            "ticket_id": "TCK-1042",
                            "severity": "high",
                            "sla_hours": 48,
                            "summary": "Initial draft with wrong 48h SLA.",
                        })
                    ),
                    in_tokens=240,
                    out_tokens=55,
                ),
                ScriptedTurn(
                    text=(
                        "<think>Attempt 2 still wrong SLA</think>"
                        + json.dumps({
                            "ticket_id": "TCK-1042",
                            "severity": "high",
                            "sla_hours": 24,
                            "summary": "Second draft still violating 4h SLA.",
                        })
                    ),
                    in_tokens=290,
                    out_tokens=55,
                ),
            ])
            res_pc_fail = await service.run(prompt, metadata=run_metadata)
            print_result("3. Verification failure past postcondition_limit=1", res_pc_fail)
            assert res_pc_fail.reason is TerminationReason.POSTCONDITION_FAILED
            assert res_pc_fail.verified is False
            assert res_pc_fail.data is None
            assert res_pc_fail.answer is not None
            assert "<think>" not in res_pc_fail.answer
            assert json.loads(res_pc_fail.answer)["sla_hours"] == 24

            # --- Scenario 4: Streaming lifecycle events + Zero-PII & Zero-SDK verification ---
            runner.enqueue_script([
                ScriptedTurn(
                    tool_calls=(
                        {"id": "call_stream_1", "name": "lookup_ticket", "arguments": {"ticket_id": "TCK-1042"}},
                    ),
                    in_tokens=180,
                    out_tokens=30,
                ),
                ScriptedTurn(
                    text=json.dumps({
                        "ticket_id": "TCK-1042",
                        "severity": "high",
                        "sla_hours": 4,
                        "summary": "Streamed triage confirmed 4h high-severity SLA.",
                    }),
                    in_tokens=250,
                    out_tokens=50,
                ),
            ])
            streamed_events: list[AgentEvent] = []
            started_tool_ids: list[str] = []
            finished_tool_ids: list[str] = []

            async with service.stream(prompt, metadata=run_metadata) as events:
                async for event in events:
                    assert event.schema_version == EVENT_SCHEMA_VERSION
                    streamed_events.append(event)
                    if isinstance(event, ToolStartedEvent):
                        started_tool_ids.append(event.tool_call_id)
                    elif isinstance(event, ToolFinishedEvent):
                        finished_tool_ids.append(event.tool_call_id)
                res_stream = events.result

            assert res_stream is not None
            print_result("4. AgentService.stream() lifecycle pairing & schema_version", res_stream)
            assert res_stream.reason is TerminationReason.DONE
            assert res_stream.verified is True
            assert started_tool_ids == ["call_stream_1"]
            assert finished_tool_ids == started_tool_ids
            assert isinstance(streamed_events[0], RunStartedEvent)
            assert isinstance(streamed_events[-1], FinishedEvent)
            assert streamed_events[-1].status == "completed"
            assert any(isinstance(ev, PostconditionCheckedEvent) for ev in streamed_events)

            assert trace_writer.flush()

        # Verify Scenario 2 trace records for VALIDATION and hashed ToolDomainError.
        assert res_recovery.trace_path is not None
        recovery_recs = [
            json.loads(line)
            for line in Path(res_recovery.trace_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_rec = next(
            rec for rec in recovery_recs if rec.get("t") == "tool" and rec.get("error_code") == "validation"
        )
        assert val_rec["retryable"] is True
        assert val_rec["args_keys"] == []

        refusal_rec = next(
            rec for rec in recovery_recs if rec.get("t") == "tool" and rec.get("error_code") == "domain_refused"
        )
        assert refusal_rec["retryable"] is False
        assert refusal_rec["message"] is None
        assert isinstance(refusal_rec.get("error_hash"), str) and len(refusal_rec["error_hash"]) == 12
        assert refusal_rec.get("error_chars", 0) > 0

        # Zero-PII audit across every JSONL trace file.
        trace_files = sorted(runs_dir.glob("*.jsonl"))
        assert len(trace_files) == 4
        for trace_file in trace_files:
            raw_jsonl = trace_file.read_text(encoding="utf-8")
            for line in raw_jsonl.splitlines():
                if line.strip():
                    rec = json.loads(line)
                    assert rec["schema_version"] == TRACE_SCHEMA_VERSION
            for secret in (
                    "TENANT-PRIVATE-77",
                    "ops@secret.local",
                    "Alice Smith",
                    "TCK-1042",
                    "Secret internal chain-of-thought",
                    "Checkout webhook returning 502",
            ):
                assert secret not in raw_jsonl, f"Sensitive data leaked into JSONL trace: {secret!r}"

    # Final Zero-SDK core isolation guard: none of the LLM/HTTP SDKs may be imported.
    forbidden_loaded = [mod for mod in ("pydantic_ai", "openai", "httpx", "httpx2") if mod in sys.modules]
    assert not forbidden_loaded, f"SDK modules unexpectedly loaded into sys.modules: {forbidden_loaded}"

    print("=" * 76)
    print(
        f"All 4 offline CI scenarios passed | streamed_events={len(streamed_events)} | "
        "Zero-PII & Zero-SDK isolation verified."
    )


if __name__ == "__main__":
    asyncio.run(main())
