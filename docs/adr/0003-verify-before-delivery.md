# ADR 0003: Verify-Before-Delivery and Result Invariant

**Status:** Accepted

## Context

Reasoning models frequently emit internal chain-of-thought blocks wrapped in
`<think>` or `<reasoning>` tags (including unclosed tags on truncated outputs).
Stripping those tags can change the visible response or reveal that the model
produced no user-facing answer at all. In addition, production agents enforce
domain-specific output contracts via `Task.output_schema` (structured JSON
validation and canonicalization) and synchronous or asynchronous
`Task.postcondition` / `PostconditionSpec` verifiers.

If raw token deltas or unverified drafts are treated as trusted answers before
tag sanitization and verification checks complete, downstream consumers can act
on leaked reasoning blocks or invalid payloads.

## Decision

`det_spine` enforces a verify-before-delivery pipeline and an unambiguous
verification invariant on `AgentResult`:

1. **Sanitize before verification and delivery.** Every candidate model text
   response passes through `strip_reasoning_tags` before empty-response guards,
   `output_schema` parsing/canonicalization, `postcondition` evaluation, or
   `AgentResult` construction. Failed `output_schema` or `postcondition` checks
   feed `[observation]` retry guidance back to the model while step, token,
   cost, time, and `postcondition_limit` budgets permit.
2. **Lifecycle streaming without unverified token deltas.** `AgentService.stream()`
   and `EventSink` stream structural lifecycle milestones (`EVENT_SCHEMA_VERSION`:
   `RunStartedEvent`, `StepStartedEvent`, `ToolStartedEvent`, `ToolFinishedEvent`,
   `PostconditionCheckedEvent`, `FinalizingEvent`, `FinishedEvent`) and never emit
   raw LLM text deltas or raw exception messages (`status='failed'` carries only
   `error_code=type(exc).__name__`). On handled completion, the terminal
   `FinishedEvent(status='completed', result=...)` delivers the completed
   `AgentResult` once after the run loop finishes.
3. **Strict `AgentResult` verification and structured-data invariants.**
   `AgentResult` enforces at construction time:

   - `verified is True <==> reason is TerminationReason.DONE`
   - `data is not None ==> verified is True` (and `answer` is a non-empty,
     non-whitespace string)

   `AgentResult.answer` may still hold a cleaned, **unverified** string when
   `verified is False`—specifically on `DONE_UNVERIFIED` (no `output_schema` or
   `postcondition` configured, or disabled via `output_schema=None` /
   `postcondition=None`), on `POSTCONDITION_FAILED` / `POSTCONDITION_ERROR`
   (cleaned candidate preserved for inspection), on `BUDGET_STEPS`
   synthesis/fallback (`Finalization.LLM` / `FALLBACK`, which skips
   `output_schema` and `postcondition` verification), or on final-step
   `BUDGET_*` overruns unless `AgentPolicy.fail_closed_on_budget=True` (which
   forces `answer=None` and `Finalization.NONE` across all `BUDGET_*` outcomes).
   `AgentResult.data` is strictly `None` on every non-`DONE` outcome—including
   `Finalization.LLM` / `FALLBACK` even when the finalizer produces valid JSON.

## Consequences

- **No leaked `<think>` blocks:** Reasoning tags are stripped consistently across
  verified answers, preserved unverified candidates, and finalization outputs.
- **Unambiguous trust check:** Downstream business logic must gate automated
  acceptance on `result.verified` (equivalently `result.reason is TerminationReason.DONE`)
  rather than `result.answer is not None` (and may safely assume `result.data`
  is verified whenever it is not `None`), and may enable
  `fail_closed_on_budget=True` when unverified budget-exhaustion answers must be
  suppressed completely. Future verification extensions (such as verifying
  finalizer outputs) must preserve `verified <==> reason is DONE` and
  `data is not None ==> verified is True`.
- **Intentional TTFT trade-off:** Full output verification completes before final
  answer delivery; any future token-streaming extension must buffer reasoning tags
  and separate unverified draft deltas from verified final delivery.