# Operational Manual

Practical guidelines and runtime caveats for configuring parallel tools, tool contracts, lifecycle event streaming, structured output and async postconditions, providers, retries, context and attachment limits, pre-flight estimation, dynamic tool search, JSONL tracing, logging correlation, reasoning models, and production outcome routing in `det_spine`.

For contract evolution guarantees, benchmarks, and core architectural rationales, see:
- [Benchmarks](./benchmarks.md)
- [Deprecation and Contract Evolution Policy](./deprecation-policy.md)
- Architectural Decision Records (`docs/adr/`):
  - [ADR 0001: Financially Safe Retries](./adr/0001-financially-safe-retries.md)
  - [ADR 0002: Zero-PII Trace Boundary](./adr/0002-zero-pii-trace-boundary.md)
  - [ADR 0003: Verify-Before-Delivery and Result Invariant](./adr/0003-verify-before-delivery.md)
  - [ADR 0004: External Durable Orchestration](./adr/0004-external-durable-orchestration.md)
  - [ADR 0005: PydanticAI Integration Contract](./adr/0005-pydantic-ai-integration-contract.md)

- [Parallel Tools & Two-Level Concurrency](#parallel-tools--two-level-concurrency)
- [Tool Contracts](#tool-contracts)
  - [Cancellation, Timeouts & External Side Effects](#cancellation-timeouts--external-side-effects)
- [Lifecycle Event Streaming](#lifecycle-event-streaming)
- [Postconditions & Async Verification](#postconditions--async-verification)
  - [Structured Output (`output_schema` & `AgentResult.data`)](#structured-output-output_schema--agentresultdata)
- [Providers, Retries & Fail-Closed Guardrails](#providers-retries--fail-closed-guardrails)
  - [Hardened Profile](#hardened-profile)
- [Context Limits](#context-limits)
  - [Pre-Flight Estimation (`AgentService.estimate()` & `estimate_preflight_cost`)](#pre-flight-estimation-agentserviceestimate--estimate_preflight_cost)
- [BM25 Search Scope](#bm25-search-scope)
- [JSONL Trace Anatomy & `TraceWriter` Limits](#jsonl-trace-anatomy--tracewriter-limits)
- [Logging & `run_id` Correlation](#logging--run_id-correlation)
- [Tuning for Reasoning & Frontier Models](#tuning-for-reasoning--frontier-models)
- [Routing Outcomes in Production](#routing-outcomes-in-production)

---

## Parallel Tools & Two-Level Concurrency

**Applies to:** `Tool(..., concurrency_safe=True)`, `AgentPolicy.max_concurrent_tools`, `AgentConfig.max_concurrent_runs`, and `build_agent_services(..., agent_semaphores=...)`

### Two-Level Run Concurrency

`det_spine` supports an optional per-agent (or agent-group) semaphore in addition to the global concurrency limit: configure a per-agent cap via `AgentConfig.max_concurrent_runs` or inject shared semaphores via `build_agent_services(..., agent_semaphores={...})` (mutually exclusive per agent; each must be a distinct instance from the global `semaphore`). `AgentService.run()` acquires **`agent_semaphore` → global `semaphore`** in fixed order under one shared `queue_timeout_seconds` deadline, rolling back any partially acquired permit on timeout or cancellation — so a burst of requests to one slow agent cannot starve the global pool. `BudgetLimits.max_seconds` starts **after** both slots are acquired, so queue wait is excluded from the run budget.

### Parallel Tool Execution Within a Batch

By default, every `Tool` runs **exclusively** (`concurrency_safe=False`). Within a single LLM step returning multiple tool calls, `det_spine` coordinates execution through a writer-preference reader/writer gate (`ToolConcurrencyGate`):

- `concurrency_safe=True` tools run concurrently up to `AgentPolicy.max_concurrent_tools` (default `4`, valid range `1..32`).
- `concurrency_safe=False` tools wait for active safe calls to finish, block new safe callers while waiting (preventing writer starvation), and run alone.
- Identical calls within a batch (same tool name + normalized arguments fingerprint) are automatically serialized via per-fingerprint locks (`fp_locks`), so `failed_actions` caching and `repeat_limit` remain exact.

### Checklist Before Enabling Parallel Execution

Enable `concurrency_safe=True` **only** when all of the following hold:

1. **No side effects (or strict idempotency):** The tool performs read-only lookups (CRM/ERP queries, SQL `SELECT`, search, `get_datetime`) or strictly idempotent operations where overlapping execution cannot corrupt external state or double-apply mutations (see [Cancellation, Timeouts & External Side Effects](#cancellation-timeouts--external-side-effects) for mutating tools).
2. **No shared mutable state:** The tool does not mutate shared in-memory objects (e.g. a non-thread-safe SQLite connection, shared list/dict accumulator, or mutable client state) without its own synchronization.
3. **Read-only `ToolContext.metadata`:** `ToolContext.metadata` is exposed via `MappingProxyType` (shallow-immutable). Do not mutate nested mutable objects inside `metadata` across concurrent tool calls.
4. **Upstream rate limits & connection pools:** Size `AgentPolicy.max_concurrent_tools` together with your run limits. Worst-case concurrent backend calls from one agent are bounded by **`min(agent_limit, global_limit) * max_concurrent_tools`** (or `global_limit * max_concurrent_tools` when no per-agent limit is set). Keep this within your database connection pool and downstream API rate limits.

### Runtime Guarantees on Parallel Batches

- **Deterministic fallback ordering:** `last_tool_ok` (used by `Finalization.FALLBACK`) is selected by the tool's `(step, index)` declaration order in the model response, not by which coroutine happened to finish last.
- **Zero-drop tracing on batch abort:** If one tool in a parallel batch aborts the run (e.g. `REPEATED_ACTION` or `BUDGET_COST`), sibling tools that already finished execution still record `Trace.tool(...)` and update `has_tool_results` / `failed_actions` / `activated_tools` before propagating the abort.
- **Fan-out cap:** `AgentPolicy.max_tool_calls_per_step` defaults to `8` (`DEFAULT_MAX_TOOL_CALLS_PER_STEP`) to prevent a model from emitting dozens of tool calls in a single step; adjust it or pass `None` (`null` in YAML) to disable.

---

## Tool Contracts

**Applies to:** `ToolDomainError`, `ToolErrorCode.DOMAIN_REFUSED`, `ToolSettings.temporary_failure_log_level`, `Tool(..., strict=True)`, `ToolOutput`, and tool output truncation

### Controlled Business Refusals (`ToolDomainError`)

Uncaught exceptions inside a tool are logged via `logger.error` with a full traceback and converted into a generic `"failed due to an internal error"` message. For expected domain or business refusals (e.g. an order is already refunded, insufficient balance, or access policy rejection), raise (or return) `ToolDomainError`:

```python
from det_spine import ToolDomainError


async def refund_order(order_id: str) -> str:
    if is_already_refunded(order_id):
        raise ToolDomainError(
            f"Order {order_id} has already been refunded.",
            hint="Ask the user to confirm another order ID.",
            retryable=False,
        )
    ...
```

- **Model & retry semantics:** `retryable=False` (default) caches the `(tool, args)` fingerprint in `failed_actions` and surfaces `ToolFailed` so identical retries are blocked; `retryable=True` surfaces `ModelRetry` without caching so the model can retry after `retry_after` seconds.
- **Clean application logs & `temporary_failure_log_level`:** Both raised/returned `ToolDomainError` and directly returned `ToolError` pass through `domain_refusal_result()` without `logger.error` tracebacks (preserving `is_user_message=True` for PII-minimized trace hashing):
  - `ToolErrorCode.EXECUTION_FAILED` always logs at `WARNING` without `exc_info`.
  - `ToolErrorCode.TEMPORARY_FAILURE` logs without `exc_info` at `ToolSettings.temporary_failure_log_level` (`'warning' | 'info' | 'debug'`, default `'warning'`; also configurable directly on `ToolRegistry(..., temporary_failure_log_level=...)`). Lower it to `'info'` or `'debug'` in YAML (`tool_defaults: {temporary_failure_log_level: info}`) when transient domain/upstream flaps are expected and handled via retries.
  - `ToolErrorCode.DOMAIN_REFUSED` (default) and `ToolErrorCode.VALIDATION` always log at `DEBUG`.
  - **Scope boundary:** `temporary_failure_log_level` applies **only** to controlled `ToolError` returns and raised/returned `ToolDomainError` instances with `ToolErrorCode.TEMPORARY_FAILURE`. Uncaught exceptions classified as temporary (`TimeoutError`, `ConnectionError`, HTTP `429`/`5xx`) in `handle_execution_exception()` always log at `ERROR` with full `exc_info`.
- **PII-minimized trace protection:** Because domain refusal messages often contain user or entity identifiers, `Trace.tool()` redacts `message` to `None` and stores only `error_hash` and `error_chars` computed from the model-facing `ToolError.message` *after* its 2,000-character truncation (unlike `unexpected_error` and `postcondition_error`, which hash the full `str(exc)`). `ToolErrorCode.UNKNOWN_TOOL` is forbidden on `ToolDomainError` and returned `ToolError` values.

### Strict Tool Schemas (`Tool.strict`)

Setting `Tool(..., strict=True)` forwards `strict=True` in the provider `ToolDefinition` to enable OpenAI Structured Outputs schema enforcement. `Tool` and `ToolRegistry` validate the generated JSON Schema fail-fast at initialization and reject schemas that violate provider strict-mode constraints:

1. **Closed object schemas (`additionalProperties: false`):** Every object node in the schema (the root `args_model`, nested `BaseModel`s, list-item models, and `anyOf`/`oneOf` branches) must declare `ConfigDict(extra='forbid')`. Free-form `dict[str, Any]` fields omit `additionalProperties: false` and are rejected.
2. **All properties listed in `required`:** Optional fields with default values (e.g. `limit: int = 10`) are omitted from `required` in JSON Schema and are rejected when `strict=True`. Use required nullable fields without a default (`limit: int | None`) instead.
3. **Empty argument models:** Zero-argument tools (`class EmptyArgs(BaseModel): model_config = ConfigDict(extra='forbid')`) automatically receive `"required": []` when prepared for the model.

### Output Truncation Contract

Tool outputs are bounded in two distinct stages:

1. **Primary truncation in `ToolRegistry.invoke()` (`max_output_chars`):** Every tool return is capped to `min(tool.max_output_chars or tool_defaults.max_output_chars, 500_000)` characters (the **500,000-character** hard memory ceiling applies even when `Tool(..., truncate=False)`):
   - **`str` returns (including pre-serialized JSON):** Truncated in place as plain text via `truncate_text` with a 2/3 head + 1/3 tail around `…[truncated N chars]…` — plain-text truncation breaks JSON syntax for oversized JSON strings.
   - **`dict` / `list` / Pydantic / dataclass returns:** Normalized to JSON-safe values (cycles → `"<cycle>"`, non-finite floats → `"nan"`/`"inf"`, deep nesting → `"<max-depth>"`) and shrunk in structure-preserving priority order, keeping **valid JSON** whenever `max_chars >= 1` and the **outer container type** (`[]` / `{}`) whenever `max_chars >= 2`: lists drop trailing items and append `{"_truncated": true, "returned": K, "total": N}` (preserving `total` across repeated history trims); dicts recurse into the largest nested container first, then truncate long strings (`"...[truncated N chars]"`), then drop whole fields recorded in `"_truncated_fields"` (or `"_truncated_fields_1"` on key collision).
2. **Model-history trimming to `ContextLimits.per_tool_msg_limit`:** Before **every** model request (including the first LLM step reading a just-executed `ToolReturnPart`, and `finalize_after_max_steps()`), oversized `ToolReturnPart` payloads are trimmed to `per_tool_msg_limit` (default `4_000`), so the model-visible ceiling is `min(max_output_chars, per_tool_msg_limit)` — while `max_output_chars` still governs `ToolRegistry.invoke()`, `bytes_out` in `Trace.tool()`, and `last_tool_ok` for `Finalization.FALLBACK`. To expose larger outputs to the model, raise `per_tool_msg_limit` together with `max_output_chars`. Raw `dict` / `list` payloads and valid serialized JSON object/array strings (`{...}` / `[...]`) are parsed and shrunk structurally with per-run memoization (`O(1)` across steps without re-running `json.loads`), falling back to plain-text truncation for non-JSON strings, already-corrupted JSON, or excessive nesting.
- **Rule of thumb:** Return `dict` or `list` from async tools whenever structured data may exceed `max_output_chars` or `ContextLimits.per_tool_msg_limit`.

### Dynamic Tool Activation (`ToolOutput`)

Tools that activate deferred members of a dynamic `Toolset` return `ToolOutput(content=..., activate_tools=...)`. `ToolOutput.__post_init__` validates `activate_tools` fail-fast:

- Rejects `str`, `bytes`, `bytearray`, `memoryview`, `Mapping`, and non-iterable objects with `TypeError` (preventing a bare tool name string such as `activate_tools="my_tool"` from silently splitting into individual characters).
- Rejects non-string elements with `TypeError` and empty or whitespace-only strings with `ValueError`.
- Normalizes any other valid iterable of non-empty strings (such as `list[str]`) into an immutable `tuple[str, ...]`.
- **Dynamic `Toolset.resolver` output validation:** Before each step, the runtime strictly validates the value returned by a dynamic `Toolset.resolver` inside the resolver timeout scope, rejecting `str`, `bytes`, `bytearray`, `memoryview`, `Mapping`, non-iterables, and non-string items with `TypeError`. Validation failures (like resolver exceptions and per-resolver timeouts) record `t='error', kind='toolset_resolve_error'` and obey `on_resolve_error` (`'fallback'` applies `fallback_tools`; `'fail'` terminates the run with `TerminationReason.LLM_ERROR`).

### Cancellation, Timeouts & External Side Effects

Async tools can receive `asyncio.CancelledError` from four sources:

1. **Per-tool timeout:** `asyncio.wait_for(...)` inside `ToolRegistry.invoke()` (`Tool.timeout_seconds` / `ToolSettings.timeout_seconds`).
2. **Run wall-clock budget:** Exhaustion of `BudgetLimits.max_seconds`.
3. **Sibling failure in a parallel batch:** Cancellation propagated by `TaskGroup` when another tool in the same batch aborts.
4. **External cancellation / disconnect:** Caller task cancellation or `AgentEventStream.aclose()` when an SSE/WebSocket client disconnects.

**Why retries can replay an already-committed mutation:** A local timeout or client disconnect can cancel the tool coroutine *after* the external API or database has already accepted and committed the side effect. When that happens, a retryable `TEMPORARY_FAILURE` (`ModelRetry`) inside the same run or a retry from the host orchestrator can invoke the tool again with the same business intent.

Follow these five rules for any mutating tool (see also [ADR 0004: External Durable Orchestration](./adr/0004-external-durable-orchestration.md)):

1. **Keep `concurrency_safe=False` (default):** Executes exclusively under `ToolConcurrencyGate` and avoids cancellation triggered by a failing sibling call in a parallel batch.
2. **Derive a deterministic `idempotency_key` via `takes_context=True`:** Combine a host-owned identifier from `ctx.metadata` (`request_id` / `workflow_id`) with the business parameters, and isolate keys by `tenant_id` in the external store (e.g. `PRIMARY KEY (tenant_id, idempotency_key)`). Unlike `ctx.run_id` — which deduplicates retries only *within a single run* — a host-supplied key also deduplicates retries across separate `AgentService.run()` / `stream()` calls and worker crash restarts.
3. **Check `ctx.remaining_seconds` and state before acting:** Skip initiating a new external mutation when the remaining wall-clock budget is too low, and check operation status (check-before-act) before sending the write request.
4. **Never swallow `asyncio.CancelledError`:** Clean up local markers and re-raise `asyncio.CancelledError` immediately. If the external call already succeeded and a short local receipt/outbox write must finish atomically, wrap *only* that brief finalization step in `asyncio.shield(...)` and still re-raise the cancellation afterward.
5. **Report business conflicts with `ToolDomainError`:** Use `retryable=False` for parameter mismatches or duplicate closed operations (cached in `failed_actions`, no `ERROR` tracebacks, hashed in JSONL) and `retryable=True` for transient in-flight locks.

See [`examples/08_idempotent_side_effects.py`](../examples/08_idempotent_side_effects.py) for a complete runnable end-to-end example covering timeout-after-commit retries, `ToolDomainError` conflicts, and mid-flight SSE disconnect recovery, and [`examples/20_human_in_the_loop_approval.py`](../examples/20_human_in_the_loop_approval.py) for HMAC-signed human-in-the-loop approval gating exclusive mutating tools.

---

## Lifecycle Event Streaming

**Applies to:** `AgentService.stream()`, `AgentEventStream`, `AgentService.run(..., event_sink=...)`, `EventSink`, `AgentEvent`, `EVENT_SCHEMA_VERSION`, `DEFAULT_EVENT_QUEUE_SIZE`, `DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS`, `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`, `validate_event_sink`, `emit_agent_event` (exported from `det_spine` and `det_spine.domain`), `guard_event_sink` (exported from `det_spine.domain`), and `StreamingAgentRunner`

`det_spine` provides push- and pull-based **lifecycle event streaming** (run, step, tool, postcondition, finalization, and completion milestones) while keeping raw LLM token streaming out of scope so `<think>` stripping, `output_schema`, and `postcondition` verification finish before final output delivery (see [ADR 0003](./adr/0003-verify-before-delivery.md)).

### Versioned Wire Contract (`EVENT_SCHEMA_VERSION`)

Every lifecycle event dataclass (`RunStartedEvent`, `StepStartedEvent`, `ToolStartedEvent`, `ToolFinishedEvent`, `PostconditionCheckedEvent`, `FinalizingEvent`, and `FinishedEvent`) carries `schema_version: int = EVENT_SCHEMA_VERSION` (`1`, exported from `det_spine` and `det_spine.domain`). SSE/WebSocket serializers (including `serialize_agent_event()` in [`examples/07_fastapi_integration.py`](../examples/07_fastapi_integration.py)) emit `"schema_version"` in every JSON payload so downstream clients and contract tests can assert against `EVENT_SCHEMA_VERSION` (see [Deprecation Policy](./deprecation-policy.md#5-evolution-of-versioned-wire-schemas)).

### Consuming `AgentService.stream()` Safely

Always consume `AgentService.stream()` inside an `async with` block — or wrap it in `contextlib.aclosing(...)` when passing the iterator across generator boundaries:

```python
import contextlib
from det_spine import FinishedEvent

# Pattern 1: native async context manager
async with service.stream(messages, metadata={"tenant_id": "acme"}) as events:
    async for event in events:
        if isinstance(event, FinishedEvent) and event.result is not None:
            print(event.result.answer)

# Pattern 2: stdlib contextlib.aclosing()
async with contextlib.aclosing(service.stream(messages)) as events:
    async for event in events:
        if should_stop_early(event):
            break
```

- **Guaranteed cleanup on early exit or disconnect:** Exiting `async with` or `contextlib.aclosing()` (via `break`, an exception, or an SSE/WebSocket client disconnect) immediately awaits `events.aclose()`, which cancels the background producer `asyncio.Task` (interrupting in-flight tools via `asyncio.CancelledError`; see [Cancellation, Timeouts & External Side Effects](#cancellation-timeouts--external-side-effects)) and shields/awaits full resource teardown — releasing both `agent_semaphore` and global `semaphore`, closing `Trace` cleanly without `ResourceWarning`, and resetting the producer task's `run_id` `ContextVar` (without attempting to deliver `FinishedEvent` to an already-closed consumer).
- **Abandoned stream safety net (`weakref.finalize`):** If an iterated `AgentEventStream` is garbage-collected without calling `aclose()`, a `weakref.finalize` callback closes the internal sink, cancels the in-flight producer task (releasing both semaphores and `Trace`), and emits a diagnostic `ResourceWarning`. Rely on `async with` / `aclosing()` for deterministic cleanup.
- **Lazy execution & synchronous input staging:** `service.stream(...)` synchronously validates `max_queue_size` (default `DEFAULT_EVENT_QUEUE_SIZE = 64`), `queue_put_timeout_seconds` (default `DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS = 30.0`), `messages` (including `max_attachment_bytes`), `postcondition`, `output_schema`, `budget_limits`, and `metadata`, deep-snapshots all non-binary message containers, and shallow-copies `dict(metadata)`. When the cumulative size of all mutable `bytearray` / `memoryview` buffers in `messages` is below `1 MiB`, all mutable buffers are frozen synchronously too; when the cumulative size reaches `1 MiB`, all mutable buffers are deferred until the start of iteration for `asyncio.to_thread()` freezing. Closing an uniterated `AgentEventStream` never acquires concurrency slots or opens a `Trace`.
- **Bounded queue, backpressure & stalled-consumer timeout (`queue_put_timeout_seconds`):** `AgentEventStream` buffers events in `asyncio.Queue(maxsize=max_queue_size)`, applying backpressure to the producer when the consumer lags without dropping the terminal `FinishedEvent` on normal completion. Both `queue.put(event)` and the terminal sentinel enqueue are bounded by `queue_put_timeout_seconds` (default `DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS = 30.0`; pass `None` to wait indefinitely). If a stalled consumer stops reading a full queue for longer than `queue_put_timeout_seconds`, the producer closes the internal queue sink, logs a `WARNING` (`error_code='stream_consumer_timeout'`), records `TimeoutError`, and aborts via `asyncio.CancelledError` — deterministically releasing both semaphores, `Trace`, and `ContextVar`; if the consumer later resumes reading, its next `__anext__()` immediately closes the stream and raises that `TimeoutError` without hanging. In JSONL traces, a mid-run stalled consumer (before `t='finish'`) records `t='error', kind='stream_consumer_timeout'` immediately before `t='unexpected_error', kind='CancelledError'`, distinguishing it from an external client disconnect / `aclose()` (which records only `t='unexpected_error', kind='CancelledError'`). If the queue times out while delivering `FinishedEvent` itself (after `t='finish'` has already been recorded), `t='finish'` remains the final JSONL record without `unexpected_error` and `stream.result` is `None`. By contrast, if `FinishedEvent` was already placed onto the queue and the timeout occurs on the terminal end-of-stream sentinel, no extra trace record is written and `stream.result` remains populated (`aclose()` does not clear it) even though the consumer still receives `TimeoutError`.

### Event Sequence & Tool Pairing Contract

Every event below carries `run_id`, `agent_name`, `kind`, and `schema_version` (`EVENT_SCHEMA_VERSION = 1`):

| Event (`event.kind`) | When Emitted | Key Fields & Invariants |
| :--- | :--- | :--- |
| `RunStartedEvent` (`'run_started'`) | Once after concurrency slots and `Trace` are acquired | `run_id`, `agent_name`, `schema_version` |
| `StepStartedEvent` (`'step_started'`) | Immediately before each LLM attempt | 1-based `step` matching `Budget.steps` (increments on transient LLM retries) |
| `ToolStartedEvent` (`'tool_started'`) | Before each tool execution or handled short-circuit path | `step`, `tool_call_id`, `tool_name` (`'<unknown>'` for unregistered/hidden tools) |
| `ToolFinishedEvent` (`'tool_finished'`) | Paired 1-to-1 with `ToolStartedEvent` by `tool_call_id` | `status` (`'ok'` / `'error'`), required `duration_ms: int` (`0` on short-circuit `failed_actions` / unmanaged validation / unknown-tool paths), `error_code`, `retryable`, `truncated`. Guaranteed for every `ToolStartedEvent` on all handled paths (including `BUDGET_TIME` interrupts), except forced external `asyncio.CancelledError` / consumer `aclose()` mid-tool. |
| `PostconditionCheckedEvent` (`'postcondition_checked'`) | After each `output_schema` (`rule='output_schema:<name>'`) or `postcondition` attempt (Zero-PII: no raw notes or answers) | `step`, `rule`, `status` (`'passed'` / `'failed'` / `'error'`), `attempt`, `retries`, `remaining_retries`, `duration_ms` |
| `FinalizingEvent` (`'finalizing'`) | When entering `finalize_after_max_steps()` on `BUDGET_STEPS` | `step` (equals `max_steps`; finalization does not increment `step`) |
| `FinishedEvent` (`'finished'`) | Terminal event emitted once at run end | `status == 'completed'` (`result: AgentResult`, `error_code=None`, covering all handled `TerminationReason` values); `status == 'failed'` (`result=None`, `error_code=type(exc).__name__`, never raw `str(exc)`); `status == 'cancelled'` (`result=None`, `error_code=None`). |

- **Custom runners (`StreamingAgentRunner`):** `@runtime_checkable` `StreamingAgentRunner` defines a dedicated `run_streaming(task, *, trace, event_sink)` method while leaving `AgentRunner.run(task, *, trace)` unchanged (preventing false `isinstance()` matches on plain runners because Python's `@runtime_checkable` checks method names rather than signatures). Plain `AgentRunner` implementations still work with `service.stream()` and `service.run(..., event_sink=...)`, emitting service-level `RunStartedEvent` and `FinishedEvent`. See [`examples/17_zero_key_custom_runner_and_ci_eval.py`](../examples/17_zero_key_custom_runner_and_ci_eval.py) for a complete offline `StreamingAgentRunner` implementation.

### Non-Blocking `EventSink` Requirements

When passing a custom `EventSink` to `await service.run(messages, event_sink=my_sink)` or `runner.run_streaming(...)`:

- **Fail-fast async validation (`is_async_callable`):** `validate_event_sink()` (exported from both `det_spine` and `det_spine.domain`) checks `is_async_callable(getattr(event_sink, 'on_event', None))` before slot acquisition and rejects synchronous `def on_event` methods (including sync methods returning awaitables) immediately with `TypeError`.
- **Fail-open on `Exception`, per-run anti-spam & transparent cancellation:** `emit_agent_event()` (exported from both `det_spine` and `det_spine.domain`) stays pure and stateless, catching `Exception` (including `TimeoutError` when `timeout_seconds` is supplied) and logging a `WARNING` (`error_code='event_sink_error'`) without aborting the run or altering `Budget` or `Trace`, and never catching `asyncio.CancelledError`. Managed runs (`AgentService.run(..., event_sink=...)` and `PydanticAgentRunner.run_streaming()`) wrap user sinks with `det_spine.domain.guard_event_sink()` (idempotent across nested scopes) so only the first `Exception` in a run is logged at `WARNING` with `exc_info` (`error_code='event_sink_error'`); subsequent events still call `on_event` (allowing transient recovery) while counting suppressed failures without stack traces, and a single summary `WARNING` without `exc_info` (`error_code='event_sink_errors_suppressed'`, `suppressed_count`) is emitted at run end when `suppressed_count > 0`.
- **Per-event `sink_timeout_seconds` ceiling & non-blocking design:** Managed runs enforce a per-event `asyncio.timeout(sink_timeout_seconds)` ceiling (default `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS = 5.0`, exported from `det_spine` and `det_spine.domain`; configurable on `PydanticAgentRunner`, `build_pydantic_runner`, and `AgentService`, or `None` to disable) across **every** event — including boundary events (`RunStartedEvent`, `FinalizingEvent`, and terminal `FinishedEvent`) that execute outside `BudgetLimits.max_seconds` — so a stalled custom sink fails open and cannot block semaphore or `Trace` release. Direct calls to `emit_agent_event()` enforce a timeout only when `timeout_seconds` is passed explicitly. Still keep `on_event` fast and non-blocking (in-memory enqueueing or lightweight metrics) so a slow sink does not burn run wall-clock budget.

---

## Postconditions & Async Verification

**Applies to:** `Postcondition`, `AsyncPostcondition`, `PostconditionSpec`, `PostconditionInput`, `AgentConfig.output_schema`, `build_agent_services(..., postconditions=..., output_schemas=...)`, `AgentService`, `AgentResult.data`, and `det_spine.domain.validate_output_schema`

Final-answer verifiers passed via the `postconditions` catalog, `AgentService(..., postcondition=...)`, `service.run(..., postcondition=...)`, or `service.stream(..., postcondition=...)` accept three forms (`PostconditionInput`):

1. **Synchronous callable (`def check(answer: str) -> tuple[bool, str]`):** For fast CPU-light checks (JSON Schema / Pydantic validation, regex/grounding checks).
2. **Bare async callable (`async def check(answer: str) -> tuple[bool, str]`):** Awaited on the event loop under the run's remaining wall-clock budget (`budget.remaining_seconds()`).
3. **`PostconditionSpec(fn=..., name=..., timeout_seconds=...)`:** Frozen slotted wrapper adding an explicit rule `name` and/or an individual per-attempt `timeout_seconds` ceiling for async verifiers (e.g. external DB/API checks).

```python
from det_spine import PostconditionSpec


async def verify_citations(answer: str) -> tuple[bool, str]:
    ok = await citation_service.check(answer)
    return (True, "ok") if ok else (False, "Cite only document IDs present in context.")


citations_rule = PostconditionSpec(
    fn=verify_citations,
    name="verified_citations",
    timeout_seconds=2.0,
)
```

### Structured Output (`output_schema` & `AgentResult.data`)

`det_spine` supports declarative structured JSON output via a **schema-as-verification** contract over `output_type=str` (no native `output_type=BaseModel` coupling to PydanticAI; see [ADR 0005](./adr/0005-pydantic-ai-integration-contract.md)):

- **Configuration & catalog wiring:** Configure `AgentConfig.output_schema` by name and pass `output_schemas={"classification": Classification}` to `build_agent_services()` / `build_agent_services_from_yaml()` (all catalog entries are validated fail-fast in Phase 1 before `model_factory()` is called), or pass `output_schema` / `output_schema_name` directly to `AgentService`, `service.run()`, `service.stream()`, or `Task` / `Task.create_async()`.
- **Prompting contract:** `det_spine` does **not** automatically inject the Pydantic JSON Schema into `system_prompt` on regular steps — describe the expected JSON object and fields explicitly in `system_prompt` (see [`examples/01_classification.py`](../examples/01_classification.py)).
- **Schema constraints (`det_spine.domain.validate_output_schema`):**
  - Must be a concrete `pydantic.BaseModel` subclass (bare `BaseModel` is rejected with `ValueError`; non-`BaseModel` values raise `TypeError`).
  - Both validation and serialization JSON Schema roots must resolve to `type == 'object'` (rejecting `RootModel[list[...]]`, scalar/union roots, and custom `@model_serializer` returning non-objects so `AgentResult.data` is always a `dict[str, Any]`).
  - Recursively rejects `set` and `frozenset` fields anywhere in the schema to prevent `PYTHONHASHSEED`-dependent ordering in canonical JSON and `window_hash`.
- **Fail-closed parsing & canonicalization:** After `strip_reasoning_tags()`, the parser unwraps **at most one** outer ```` ```json ```` or ```` ``` ```` fence only when it wraps the entire response (never extracting `{...}` from surrounding prose). It validates with `schema.model_validate_json(...)`, rejects non-finite `float` / `Decimal` values (`NaN`, `Infinity`, `-Infinity` across fields, `model_extra`, `model_computed_fields`, and nested dataclasses), dumps canonical data via `parsed.model_dump(mode='json')` (without `by_alias=True`), and serializes `AgentResult.answer` with `json.dumps(..., sort_keys=True, ensure_ascii=False, allow_nan=False)`.
- **Composition with `postcondition` & shared retry budget:** When both `output_schema` and `postcondition` are configured, verification runs in strict order **`output_schema` → `canonical_json` → `postcondition(canonical_json)`** within a **single** step `attempt` and shared `AgentPolicy.postcondition_limit` (no double increment). Schema checks emit `t='postcondition'` and `PostconditionCheckedEvent` under `rule='output_schema:<name>'` (falling back to the class name when `output_schema_name` is `None`). `AgentResult.data` is populated **only** after every configured rule passes (`verified=True`, `reason=TerminationReason.DONE`).
- **Per-run overrides & finalizer behavior:** `service.run()` and `service.stream()` use the same `UNSET` / `None` / override semantics as `postcondition`: passing `output_schema=None` on a service with a default schema disables schema verification for that run and logs a one-shot `WARNING` (`error_code='output_schema_disabled_for_run'`, `rule='output_schema:<name>'`). On `BUDGET_STEPS` finalization (`finalize_after_max_steps()`), `FINALIZE_ANCHOR` is suffixed with a raw-JSON instruction when `task.output_schema` is set, but `AgentResult.data` remains `None` across **all** non-`DONE` outcomes (including `Finalization.LLM` even if the finalizer returns valid JSON).

See [`examples/21_multimodal_document_reconciliation.py`](../examples/21_multimodal_document_reconciliation.py) for exact `Decimal` serialization in `output_schema` combined with `postcondition_limit=1` candidate preservation and `fail_closed_on_budget=True`.

### Fail-Fast Validation & Nested Timeout Semantics

- **Identity & fail-fast construction guards:** `validate_postcondition_input()` preserves valid inputs by object identity (`is`). Setting `timeout_seconds` on a synchronous callable (`not is_async_callable(fn)`) fails immediately with `ValueError` because synchronous code cannot be cancelled by `asyncio.timeout()`. Providing an external `postcondition_name` (or catalog key) that differs from a non-`None` `PostconditionSpec.name` also fails fast with `ValueError`.
- **Stray awaitable protection:** If a synchronous function dynamically returns a coroutine/awaitable at runtime, `evaluate_postcondition()` and `evaluate_postcondition_async()` explicitly call `res.close()` on the coroutine before raising `TypeError` (mapped to `TerminationReason.POSTCONDITION_ERROR`), preventing unawaited-coroutine `RuntimeWarning` errors under strict `filterwarnings = ["error"]`.
- **Three-way `TimeoutError` classification:** Async verifiers execute inside nested `asyncio.timeout(budget.remaining_seconds())` (`budget_cm`) and optional `asyncio.timeout(spec.timeout_seconds)` (`spec_cm`) context managers:
  1. **Run wall-clock budget expired** (`budget_cm.expired()` or `budget.remaining_seconds() <= 0`): records `t='error', kind='budget_time'` and terminates with `TerminationReason.BUDGET_TIME` (`answer=None`).
  2. **Individual `spec.timeout_seconds` expired while run budget remains** (`spec_cm.expired()`): logs `'Postcondition verification timed out.'`, records `postcondition_error` + `PostconditionCheckedEvent(status='error')`, and terminates with `TerminationReason.POSTCONDITION_ERROR` (**preserving** the candidate `answer` with `verified=False`).
  3. **Verifier raised its own internal `TimeoutError` before either deadline expired:** logs `'Postcondition verification failed.'`, records `postcondition_error` + `PostconditionCheckedEvent(status='error')`, and terminates with `TerminationReason.POSTCONDITION_ERROR` (**preserving** the candidate `answer` with `verified=False`).

### Local Async Verifiers & Decision Models

When backing an async `PostconditionSpec` with a locally hosted decision model (such as `aminroudaki/decisio-gemma` via Ollama `/v1/systemone`, requiring Ollama `0.40.4+`):

- **Pre-warm model weights (`keep_alive`):** Cold weight loading easily exceeds `5.0s` and terminates the run with `TerminationReason.POSTCONDITION_ERROR`. Warm up the model with `keep_alive` before accepting traffic.
- **Size both timeouts & compose deterministic checks:** Allow headroom for local inference in both `PostconditionSpec.timeout_seconds` (per-attempt limit) and `BudgetLimits.max_seconds` (overall run budget including retries), and compose a fast (~0 ms) synchronous deterministic check ahead of the model call to reject obvious mismatches immediately.
- **Disable client read timeouts on `httpx2`:** Construct the judge client using the core dependency as `httpx2.AsyncClient(timeout=httpx2.Timeout(None, connect=5.0))` so `PostconditionSpec.timeout_seconds` and `BudgetLimits.max_seconds` remain the sole deadlines.
- **Zero-PII boundary & threshold calibration:** A local judge keeps database rows and candidate answers out of external judge APIs (while JSONL traces remain Zero-PII), but a *fully local* Zero-PII contour requires running the primary agent locally as well (for example, via `create_openai_chat_model` against Ollama `/v1/chat/completions`). Treat `threshold=0.85` for base `aminroudaki/decisio-gemma` (fixed temperature `3.592`) as a starting reference point to calibrate on your target data.
- **Model tags, disk & RAM footprint:** Current multimodal tags `latest` / `q4_k_m` (~7.8 GB on disk) and `q8_0` (~12.8 GB on disk; ~11.1–15.9 GB RAM at 8k context) require Ollama `0.40.4+` and support base64 `"images"`; older `*-ollama0.40.3` tags are text-only.

See [`examples/09_decisio_gemma_postcondition.py`](../examples/09_decisio_gemma_postcondition.py) for a runnable NL2SQL integration example.

---

## Providers, Retries & Fail-Closed Guardrails

**Applies to:** `create_openai_responses_model`, `create_openai_chat_model`, `ModelSettings` (`parallel_tool_calls`, `seed`, `extra_body`, `strict_usage`), `parse_agent_configs`, `AgentConfig.retry` (`RetrySettings`), per-run `budget_limits`, and `AgentPolicy` (`fail_closed_on_budget`, `postcondition_limit`, `truncation_limit`)

### Responses API vs. Chat Completions Gateways

Both factories validate `AsyncOpenAI(..., max_retries=0, timeout=None)` — or a connect-only **`httpx2.Timeout(None, connect=...)`** (specifically `httpx2`, **not** `httpx`; `validate_openai_client()` rejects `httpx.Timeout` with `ValueError`) — fail-fast:

- **`create_openai_responses_model(settings, client=client)`:** Targets `/v1/responses`, enforces `openai_store=False` so prompts and outputs are not persisted upstream, and rejects `settings.seed is not None` fail-fast with `ValueError` (the Responses API does not support `seed`).
- **`create_openai_chat_model(settings, client=client, profile=None)`:** Targets `/v1/chat/completions`, forwards `seed`, and intentionally **omits** `openai_store` because strict OpenAI-compatible gateways (vLLM, Ollama, TGI, Mistral) reject an unknown `store` field with HTTP 400. For gateways that require legacy `max_tokens` instead of `max_completion_tokens`, pass a profile override:

```python
from pydantic_ai.profiles.openai import OpenAIModelProfile
from det_spine import create_openai_chat_model

model = create_openai_chat_model(
    settings,
    client=client,
    profile=OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False),
)
```

- **Multi-model gateway parameters (`ModelSettings`):** Both factories forward `parallel_tool_calls` (strict `bool | None`) and an isolated deep copy of `extra_body` (acyclic, strictly JSON-serializable `dict` with strict `str` keys and no `NaN`/`Infinity`, e.g. OpenRouter provider routing or vLLM sampling fields). For in-memory configuration dictionaries loaded from databases or APIs, validate via `parse_agent_configs(raw, source=...)` (exported from `det_spine`).
- **Per-run `budget_limits` overrides:** `AgentService.run()`, `AgentService.stream()`, and `AgentService.estimate()` accept `budget_limits: BudgetLimits | Unset = UNSET`. Omitting it inherits the service default; passing a `BudgetLimits` instance validates `max_tokens >= MIN_EXPECTED_TOKENS` fail-fast before slot acquisition and forwards the override to `Task` and the `t='start'` trace header without mutating the service default.
- **Automatic provider inference & `provider` sensitivity:** `infer_provider()` automatically unwraps `WrapperModel` layers at any depth (cycle-safely) and recognizes `OpenAIResponsesModel` and `OpenAIChatModel` as `provider="openai"` (including behind a custom `base_url`). Setting `provider="openai"` explicitly on `ModelSettings` or `build_agent_services()` is only needed for custom non-OpenAI `Model` implementations. Note that `provider` is **not normalized** (case- and whitespace-sensitive): passing `"OpenAI"` disables HTTP `429` retries and emits a one-shot startup `WARNING`.

### Per-Agent Transient Retries (`AgentConfig.retry` / `RetrySettings`)

Transient LLM retries are configured per agent via `AgentConfig.retry` (`RetrySettings`; see [ADR 0001](./adr/0001-financially-safe-retries.md) for the financial-safety rationale):

| Field | Default | Range | Purpose |
| :--- | :---: | :---: | :--- |
| `max_retries` | `1` | `0..2` | Max retries after an initial transient failure (`0` disables retries). Each retry consumes a step in `BudgetLimits.max_steps` (`max_steps=1` also disables retries). |
| `backoff_seconds` | `1.0` | `>= 0` | Base sleep before a retry, automatically capped at `remaining_seconds / 4` (`0` disables sleep). |
| `min_timeout_seconds` | `5.0` | `> 0` | Minimum wall-clock budget that must remain *after* backoff to permit a retry attempt. |

Only confirmed connect-phase errors (`ConnectError`, `ConnectTimeout`) and non-quota HTTP `429` rate limits (for `provider='openai'`) are eligible for retry. HTTP `5xx`, quota/billing `429`, `x-should-retry: false`, post-stream errors (`in_stream=True`), and post-connect timeouts (`LLM_TIMEOUT`) are never retried.

### Strict Accounting & Fail-Closed Pipelines

For financial, compliance, or automated ETL pipelines where unverified partial answers or missing billing metrics must never pass silently:

- **`model.strict_usage: true`:** Fails closed (`TerminationReason.LLM_ERROR` on regular steps; `accounting_failed` fallback in the finalizer) if the model or proxy omits token usage (`usage is None`, missing input/output counts, or both `0`).
- **`policy.fail_closed_on_budget: true`:** Forces `answer=None` and `Finalization.NONE` on every `BUDGET_*` termination (skipping `finalize_after_max_steps()` on `BUDGET_STEPS`), guaranteeing that unverified partial answers are never returned on budget exhaustion.
- **`policy.postcondition_limit` (`0..10`, default `None`):** Bounds failed `output_schema` / `postcondition` retries before terminating with `TerminationReason.POSTCONDITION_FAILED` (preserving the last candidate `answer` with `verified=False` and `data=None`). When exhausted on `step == max_steps`, `POSTCONDITION_FAILED` takes precedence over `BUDGET_STEPS`.
- **`policy.truncation_limit` (`0..3`, default `1`):** Bounds `IncompleteReason.MAX_OUTPUT_TOKENS` replies without intervening progress before terminating with `TerminationReason.OUTPUT_TRUNCATED` (decoupled from `empty_limit`).

### Hardened Profile

For production pipelines that require fail-closed accounting, strict budget enforcement, and tight retry caps on verification and truncation, apply the following preset:

```yaml
model:
  model_name: gpt-4o-mini
  temperature: 0.0
  reasoning_effort: null
  max_tokens: 1024
  strict_usage: true
  tariff:
    input_cost_per_million: 0.15
    output_cost_per_million: 0.60
policy:
  empty_limit: 2
  repeat_limit: 2
  truncation_limit: 1
  postcondition_limit: 1
  fail_closed_on_budget: true
  finalize_on_max_steps: false
```

```python
from det_spine import AgentPolicy, ModelSettings, TariffRates

hardened_model = ModelSettings(
    model_name="gpt-4o-mini",
    temperature=0.0,
    reasoning_effort=None,
    max_tokens=1024,
    strict_usage=True,
    tariff=TariffRates(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
)

hardened_policy = AgentPolicy(
    empty_limit=2,
    repeat_limit=2,
    truncation_limit=1,
    postcondition_limit=1,
    fail_closed_on_budget=True,
    finalize_on_max_steps=False,
)
```

---

## Context Limits

**Applies to:** `AgentConfig.context` (`ContextLimits`), `prepare_context()`, `AgentService.estimate()`, `det_spine.context.PreflightEstimate`, `det_spine.context.estimate_preflight_cost`, `det_spine.tracing.calibrate_chars_per_token`, `Task.create_async()`, `validate_initial_messages()`, and `snapshot_initial_messages_async()`

`ContextLimits` bounds the conversation history and visible tool schemas sent to the model on every step and during `finalize_after_max_steps()`:

| Field | Default | Purpose |
| :--- | :---: | :--- |
| `max_messages` | `40` | Maximum canonical messages kept in the trimmed window |
| `max_estimated_chars` | `60_000` | Approximate total character budget (system prompt + visible tool schemas + history + output reserve) |
| `reserved_output_chars` | `8_000` | Headroom reserved for model output and estimation error (`max_estimated_chars > reserved_output_chars`) |
| `per_tool_msg_limit` | `4_000` | Per-message character cap applied in place to `ToolReturnPart` payloads during history trimming |
| `multimodal_part_weight` | `1_000` | Approximate character weight assigned to each non-text multimodal part (`ImageUrl`, `BinaryContent`, etc.) |
| `chars_per_token` | `4.0` | Approximate characters per token (`float`, positive finite; integers in YAML remain compatible) used by the pre-flight minimum input cost heuristic (set lower, e.g. `2.5` for mixed prompts or `2` for Cyrillic/CJK workloads) |
| `max_attachment_bytes` | `20_971_520` *(20 MiB)* | Cumulative byte ceiling across all binary attachments (`BinaryContent` buffers and decoded inline `data:` URIs in `image_url` / `ImageUrl`) in `initial_messages` for a single run; `None` (`null` in YAML) disables the cap |

### Important Caveats

- **Character heuristic, not exact token counting:** `ContextLimits` measures prompt, history, and tool-schema sizes in **characters**, not model-specific tokens. It is a fast, zero-dependency safeguard against runaway prompt growth, not a hard guarantee that a request fits a provider's exact BPE token window.
- **Visible tool JSON schemas are counted (`tool_schema_chars`):** On every regular LLM step, `InstrumentedModel` computes (and memoizes per run by `ToolDefinition` value) the compact JSON character weight of the `function_tools` actually visible on that step (`name`, `description`, `parameters_json_schema`, `strict` — reflecting static tools, dynamic push resolvers, and newly activated deferred tools; `0` during tool-less `finalize_after_max_steps()`). `prepare_context(..., tool_schema_chars=...)` checks system-prompt overflow first (`ContextOverflow('system_prompt_too_large', ...)`) and then subtracts `tool_schema_chars`, raising `ContextOverflow('tool_schemas_too_large', ...)` (`TerminationReason.CONTEXT_OVERFLOW`) if visible tool schemas exhaust the remaining character budget. Both `window_chars` (cumulative estimated size of kept canonical messages, including `content`, multimodal weights, and `tool_calls` names/arguments) and `tool_schema_chars` are stored on `AgentContextWindow` and recorded in `t='step'` / `t='finalize'` JSONL trace events.
- **Migration guidance for large static tool catalogs:** If an agent exposes many static tools (or verbose JSON schemas) and begins trimming history aggressively or hitting `ContextOverflow('tool_schemas_too_large', ...)` / `BUDGET_COST` pre-flight, inspect the actual `tool_schema_chars` recorded in `t='step'` JSONL trace events. Either raise `context.max_estimated_chars` to accommodate the schema footprint alongside conversation history, or move the catalog onto `create_tool_search_toolset()` so only relevant tools are visible on each step.
- **Pre-flight minimum input cost heuristic:** Before each LLM step (when `max_cost > 0` and `tariff` is set), `det_spine` estimates a conservative lower-bound input cost via `int((len(system) + window_chars + tool_schema_chars) / ContextLimits.chars_per_token)` multiplied by the lowest configured input/cache tariff rate (excluding completion tokens). Because this still relies on the static `chars_per_token` character heuristic rather than a provider tokenizer, the default `4.0` (tuned for ASCII/English) underestimates token counts on Cyrillic, CJK, or dense JSON/schema prompts (configure `chars_per_token: 2.5` for mixed non-ASCII/JSON prompts, or `2` for Cyrillic/CJK agents) and may overestimate on long repetitive ASCII sequences where BPE merges repeated characters into fewer tokens.
- **Leave headroom in `reserved_output_chars`:** When using languages or dense tool schemas with higher token-per-character density, tune `chars_per_token` and keep sufficient headroom in `reserved_output_chars` (or raise `max_estimated_chars` for large-context models).
- **Truncation behavior:** User and assistant messages are never split mid-text — whole indivisible turns (including `ToolCallPart` ↔ `ToolReturnPart` pairs) are dropped instead. The initial turn (group `0`) is soft-pinned: retained ahead of intermediate turns while budget permits, but dropped cleanly before raising `ContextOverflow` when mandatory active turns need the space. Oversized `ToolReturnPart` payloads are trimmed in place (see [Output Truncation Contract](#output-truncation-contract)).

### Pre-Flight Estimation (`AgentService.estimate()` & `estimate_preflight_cost`)

Before calling `service.run()` or `service.stream()`, host applications can run a synchronous, zero-I/O pre-flight check via `service.estimate(messages, budget_limits=...)` or the standalone `det_spine.context.estimate_preflight_cost(...)`, returning a frozen `det_spine.context.PreflightEstimate`. Neither acquires semaphores, creates a `Trace`, copies binary buffers, computes SHA-256 digests, nor invokes async dynamic toolset resolvers.

- **Prepared request ceiling and two-stage toolset model:**
  - `base_tool_schema_chars`: sum of serialized schemas guaranteed visible on every step (native tools + `ToolsetMode.STATIC` + `ToolsetMode.DYNAMIC.always_visible`).
  - `dynamic_pool_schema_chars`: sum of all remaining unique tools across connected `ToolsetMode.DYNAMIC` toolsets (covering push resolvers, deferred pull activation, and `fallback_tools` without double-counting `always_visible`).
  - Prepared input ceiling: $C = \text{max\_estimated\_chars} - \text{reserved\_output\_chars}$ (`max_step_input_chars`). Every runtime request passing `prepare_context()` satisfies $\text{system\_chars} + \text{window\_chars} + \text{tool\_schema\_chars} \le C$.
  - Step-1 upper input bound: $B_1 = \min(C,\ \text{system\_chars} + \text{window\_chars} + \text{base\_tool\_schema\_chars} + \text{dynamic\_pool\_schema\_chars})$ (`max_step1_input_chars`), while steps `2..max_steps` (plus the optional post-`max_steps` finalizer when `finalize_on_max_steps and not fail_closed_on_budget`) are bounded above by $C$.
- **Three semantic contracts recorded in `PreflightEstimate.assumptions`:**
  1. **Static parity (`has_dynamic_toolsets=False`):** `fits_context`, `overflow_code`, `system_chars`, `window_chars`, `base_tool_schema_chars`, `dropped_msgs`, and `multimodal_parts` match the first runtime `t='step'` (or step-0 `ContextOverflow`) character-for-character.
  2. **Dynamic baseline (`has_dynamic_toolsets=True`):** `fits_context` checks whether the request fits under the `always_visible` baseline (`'fits_context_uses_always_visible_baseline'`), not a guarantee for an arbitrary runtime resolver response.
  3. **Heuristic token and cost bounds:** `estimated_in_tokens`, `estimated_min_input_cost`, `estimated_max_first_step_cost`, and `estimated_upper_bound_cost` are heuristic projections derived from character budgets and `chars_per_token_used` (`'token_and_cost_estimates_use_chars_per_token_heuristic'`), not a guaranteed provider billing ceiling.
- **External runners:** Services wrapping an external `PydanticAgentRunner(agent)` (constructed outside `build_pydantic_runner()`) or a custom `AgentRunner` without schema-size properties report `base_tool_schema_chars=0` and include `'tool_schema_chars_unavailable_for_external_runner'` in `assumptions` (see [`examples/17_zero_key_custom_runner_and_ci_eval.py`](../examples/17_zero_key_custom_runner_and_ci_eval.py)).

See [`examples/16_structured_output_and_preflight.py`](../examples/16_structured_output_and_preflight.py) for an end-to-end demonstration and [`examples/18_stateful_plan_chat.py`](../examples/18_stateful_plan_chat.py) for multi-turn `estimate()` / `dropped_msgs` parity with `per_tool_msg_limit` structural JSON trimming.

### Calibrating `chars_per_token` from JSONL Traces

Instead of guessing `ContextLimits.chars_per_token`, calibrate it directly from recorded `t='step'` JSONL trace records using `det_spine.tracing.calibrate_chars_per_token(source, *, agent_name=UNSET, exclude_legacy_without_multimodal_field=False)` (returning `dict[str | None, AgentTokenCalibration]`):

$$\text{observed\_density} = \frac{\text{system\_chars} + \text{window\_chars} + \text{tool\_schema\_chars}}{\text{in\_tokens}}$$

The numerator matches `estimated_chars` in the runtime pre-flight cost check (`estimate_window_min_input_cost` / `estimate_preflight_cost`) exactly, and `recommended_chars_per_token = max(1.0, round(p20_chars_per_token, 2))` uses linear percentile interpolation.

- **Direction of tuning:** A **lower** `chars_per_token` produces a **higher** estimated token count and stricter pre-flight `BUDGET_COST` cutoffs. Use a lower percentile (`p10`–`p25` of `observed_density`) when you want strict pre-flight protection on Cyrillic, CJK, or dense JSON workloads, or use `p50` (or slightly above) to keep pre-flight conservative without false `preflight_cost` aborts while relying on exact post-step accounting in `Budget.record_llm()`.
- **Four sources of systematic bias:**
  - **Multimodal attachments:** `window_chars` adds a synthetic `multimodal_part_weight` (default `1000` chars per non-text part), not proportional to provider image tile tokens; steps with `multimodal_parts > 0` are excluded automatically (pass `exclude_legacy_without_multimodal_field=True` to also skip `0.11.x` traces lacking the field).
  - **Provider framing overhead:** roles, `tool_call_id` fields, and protocol JSON wrappers consume tokens not counted in character sums — most visible on very short prompts.
  - **Rejected `postcondition` drafts:** rejected answers stay billed in `in_tokens` but are omitted from `window_chars`, biasing density downward; steps after a failed `t='postcondition'` in the same `run_id` are skipped.
  - **Historical `SystemPromptPart` items:** billed in `in_tokens` but excluded from `window_chars` — **cannot be filtered from Zero-PII JSONL traces**.
- **Practical sampling rule:** Do **not** subtract `cached_tokens` or `cache_write_tokens` from `in_tokens` — `in_tokens` already represents the total input prompt tokens billed for that step.

### Binary Attachment Limits, `Task.create_async()` & `asyncio.to_thread()` Buffer Ownership

- **Pre-copy cumulative byte accounting (`max_attachment_bytes`):** Attachment sizes are validated **before** copying buffers, acquiring concurrency slots, or opening a `Trace` (via `validate_initial_messages` and `snapshot_initial_messages_async`, both exported from `det_spine` and `det_spine.domain`, as well as `det_spine.domain.stage_initial_messages` and `det_spine.domain.project_initial_messages_for_sizing`):
  - `BinaryContent.data` uses `data.nbytes` for `memoryview` (accounting for multi-byte item formats rather than element count `len()`) and `len(data)` for `bytes` / `bytearray`.
  - Inline `data:` URIs in `{"type": "image_url", ...}` and `ImageUrl` are measured by their **decoded** payload byte size in `O(n)` time and `O(1)` extra memory without allocating a decoded buffer (handling `;base64,` padding/whitespace/percent-encoding as well as UTF-8 text `data:` URIs; malformed `data:` URIs missing `','` raise `ValueError`; external `http(s)://` URLs are not counted).
- **`ContextLimits` vs. direct `AgentService` default:** `ContextLimits.max_attachment_bytes` defaults to `DEFAULT_MAX_ATTACHMENT_BYTES` (`20 * 1024 * 1024`, 20 MiB). For YAML agents handling > 20 MiB of attachments per run, raise the limit or set `context: {max_attachment_bytes: null}` explicitly. Direct `AgentService(..., max_attachment_bytes=None)` construction keeps `None` as its default for backward compatibility with custom runners (while taking `min(...)` with `runner.max_attachment_bytes` when wrapping a `PydanticAgentRunner` configured with a byte cap).
- **Zero-copy `bytes` & worker-thread freezing (`asyncio.to_thread()`):**
  - `BinaryContent` items backed by immutable `bytes` (`type(data) is bytes`) with `vendor_metadata is None` skip `copy.deepcopy`.
  - Mutable `bytearray` and `memoryview` buffers are frozen to immutable `bytes` so queued mutations cannot alter the run. When cumulative mutable buffers reach `1 MiB` (`LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES`), all mutable buffers are offloaded for freezing via `asyncio.to_thread()` (executed immediately in `AgentService.run()`, `Task.create_async()`, and `snapshot_initial_messages_async()`, or at the start of stream iteration before slot acquisition in `AgentService.stream()`). **CPython GIL note:** in standard CPython with the GIL, `bytes(bytearray)` and `memoryview.tobytes()` still hold the GIL during the C memory copy. Under the default `<= 20 MiB` cap this takes only a few milliseconds, whereas with `max_attachment_bytes=None` and very large (multi-hundred-MiB) payloads under high concurrency, pass immutable `bytes` to use the zero-copy fast path and avoid pressure on the default thread pool. If the caller task is cancelled mid-copy, `det_spine` shields and waits for the worker thread to finish reading source buffers before propagating `asyncio.CancelledError`.
  - **Direct `Task(...)` vs. `await Task.create_async(...)`:** Direct `Task(...)` / `Task.model_validate(...)` calls run `validate_initial_messages()` synchronously with `max_attachment_bytes=None` and without `asyncio.to_thread()` offloading (a later runner-level `max_attachment_bytes` check executes only after buffers have already been materialized synchronously). When invoking `AgentRunner.run(task, trace=...)` or `run_streaming(...)` directly outside `AgentService`, construct tasks with `await Task.create_async(..., max_attachment_bytes=..., to_thread_threshold_bytes=...)`, which validates lightweight fields (`system_prompt`, `budget_limits`, `metadata`, `postcondition` / `postcondition_name`, `output_schema` / `output_schema_name`) fail-fast before offloading large mutable buffers via `snapshot_initial_messages_async()`.
  - **Buffer ownership rule:** Callers **MUST NOT** concurrently mutate source `bytearray` or `memoryview` buffers passed in `messages` until snapshotting finishes (`Task.create_async()`, `snapshot_initial_messages_async()`, or `service.run()` has completed its snapshot, or `service.stream()` has begun iteration and finished buffer finalization) — neither from other OS threads nor from concurrent coroutines running on the same event loop. Similarly, `metadata` follows a shallow-immutability contract (`dict(metadata)` is copied up front; do not mutate nested objects inside `metadata` during an active run).

---

## BM25 Search Scope

**Applies to:** `InMemoryBM25SearchBackend` and `create_tool_search_toolset()`

`create_tool_search_toolset()` uses `InMemoryBM25SearchBackend` by default to provide zero-dependency hybrid (Push + Pull) tool discovery.

### How Ranking Works

- **Unicode normalization & splitting:** Normalizes non-ASCII input via Unicode `NFKC` (preventing NFD combining marks from splitting words), applies `casefold()` (handling German `ß` ↔ `ss`), folds Cyrillic `ё` → `е`, strips combining diacritics (Unicode category `Mn`) while preserving Cyrillic `й` (enabling diacritic-insensitive matching for accented Latin and Greek), and splits on `[\W_]+` (breaking `snake_case` tool names into individual words).
- **Weighted fields:** `name` and `aliases` (`3.0x`) > `tags` (`2.0x`) > `description` (`1.0x`).
- **Exact tokens vs. prefix stems:** Exact word matches carry weight `1.0`, while 4–6 character prefix stems carry weight `0.25`. Document field lengths (`doc_len`) are computed strictly from real words without stem inflation, so short 3-letter acronyms (`sku`, `eta`, `crm`, `hr`) and exact matches outrank stem-only matches.
- **Bounded Push memoization:** In hybrid mode (`preselect_top_k > 0`), the Push resolver memoizes successful lookups in a bounded per-toolset LRU cache (`256` entries shared by the `Toolset` instance, keyed by `(run_id, sha256(query))` so steps of each run stay isolated without retaining raw prompt text in memory). Steps `2..N` reuse step-1 preselection without re-querying `backend.search(...)`, while transient backend errors remain uncached so the next step can recover.

### Language Scope & When to Use a Custom Backend

- **Supported scripts:** Whitespace- and punctuation-delimited Unicode scripts (English, Russian, German, French, Greek, etc.).
- **Out of scope for the built-in tokenizer:** Unsegmented scripts without word spaces (such as **Chinese, Japanese, and Korean / CJK**) are treated as single long tokens rather than word-segmented.
- **Semantic / vector retrieval:** `InMemoryBM25SearchBackend` is purely lexical (add domain synonyms via `ToolSearchEntry(aliases=..., tags=...)` for best results). For CJK catalogs, cross-lingual queries, or embedding-based retrieval, pass a custom async `ToolSearchBackend` to `create_tool_search_toolset(..., backend=...)`.

For indexing latency, memory footprint, search `p50`/`p95` across `100`–`10,000` tools, and hybrid Push memoization speedups, see [Benchmarks: Tool Search Scalability](./benchmarks.md#tool-search-scalability-inmemorybm25searchbackend--hybrid-push).

---

## JSONL Trace Anatomy & `TraceWriter` Limits

**Applies to:** `Trace`, `TraceWriter`, `TRACE_SCHEMA_VERSION`, `MAX_FILE_BYTES`, and `prune_old_runs()`

Every line written to a `.jsonl` trace file — including regular event records and in-band degradation markers (`records_dropped` and `truncated_at_bytes`) — carries `"schema_version": 1` (`TRACE_SCHEMA_VERSION = 1`, exported from `det_spine` and `det_spine.tracing`), `run_id`, `ts` (UTC ISO-8601), and a record type `t`. Regular records also carry `agent` (`agent_name` or `null`), whereas system markers (`records_dropped`, `truncated_at_bytes`) omit `agent` (see [ADR 0002: Zero-PII Trace Boundary](./adr/0002-zero-pii-trace-boundary.md) and [`examples/19_prompt_injection_isolation.py`](../examples/19_prompt_injection_isolation.py) for unknown-tool `<unknown>` / `<unknown:<12hex>>` masking and `tool_fanout_exceeded` auditing).

| `t` | Purpose | Key Telemetry Fields |
| :--- | :--- | :--- |
| `start` | Run header emitted once on `with trace:` entry (worker-flushed immediately via `fh.flush()`) | `det_spine_version`, `model` (`str \| null`), `budget_limits` (`BudgetLimits` dict or `null`) |
| `step` / `finalize` | One LLM decision step or post-`max_steps` synthesis call | `step`, `model`, `in_tokens`, `out_tokens`, `cached_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cost`, `latency_ms`, `window_hash`, `window_msgs`, `window_chars` (estimated character weight of kept canonical `window` messages), `multimodal_parts` (count of non-text multimodal parts in `window`), `dropped_msgs` (canonical messages omitted by history trimming), `system_hash`, `system_chars`, `tool_schema_chars` (serialized character weight of visible tool schemas; `0` on `finalize` where tools are disabled), `decision` (`incomplete` / `tool_call` / `answer` / `empty`), `incomplete_reason`, `tools` (unknown/hidden names masked as `<unknown:<12hex>>`), `visible_tools` (sorted unique tool names sent on this step; `[]` means no tools, `null` means unspecified), `budget` snapshot |
| `tool` | One tool invocation (or `failed_actions` / validation / unknown-tool interception) | `step`, `tool` (`<unknown>` + `tool_name_hash` for unknown tools), `args_hash`, `args_keys` (schema-filtered field names only), `status`, `error_code`, `message` (`null` for user-sourced errors), `error_hash` + `error_chars` (for `ToolDomainError` / returned `ToolError`), `retryable`, `retry_after`, `truncated`, `bytes_out`, `duration_ms` |
| `postcondition` | Normal `output_schema` (`rule='output_schema:<name>'`) or `postcondition` outcome (`passed` / `failed`) | `kind` (`postcondition_passed` / `postcondition_failed`), `step`, `rule`, `status`, `attempt`, `retries`, `remaining_retries`, `diag_hash`, `diag_chars`, `latency_ms`, `budget` |
| `error` | Diagnostic or terminal runtime error (`llm_transient`, `llm_retry`, `llm_timeout`, `llm_error`, `preflight_tokens`, `preflight_cost`, `context_overflow` with `message` such as `system_prompt_too_large` / `tool_schemas_too_large` / `pinned_turns_too_large`, `tool_fanout_exceeded`, `toolset_resolve_error`, `postcondition_error` for `output_schema` or `postcondition`, `stream_consumer_timeout`, `finalization_fallback`, `finalization_overrun`, etc.) | `step`, `kind`, `message` (machine-readable code or exception type name — never raw `str(exc)`), `latency_ms`, `budget`; `postcondition_error` adds `rule`, `status="error"`, `attempt`, `retries`, `remaining_retries`, `diag_hash`, `diag_chars` |
| `unexpected_error` | Best-effort record emitted by `Trace.__exit__` on unhandled exceptions / cancellation | `kind` (exception class name), `message_hash`, `message_chars` |
| `finish` | Terminal run summary | `reason`, numeric totals (`steps`, `tokens`, `in_tokens`, `out_tokens`, `cached_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cost`, `seconds` aligned with `AgentResult`), stringified `budget` snapshot, `answer_chars`, `finalization` |

### Asynchronous Delivery, `max_file_bytes`, Crash Headers & `Trace.records()`

- **Per-file byte limit (`TraceWriter.max_file_bytes` & `Trace` inheritance):** `TraceWriter(..., max_file_bytes=MAX_FILE_BYTES)` configures the default per-run payload byte ceiling (default `MAX_FILE_BYTES = 10 * 1024 * 1024`, 10 MB; exposed via the read-only `writer.max_file_bytes` property) alongside directory retention (`max_files=500`, `ttl_days=7`). `Trace(writer)` (including traces opened inside `AgentService`) automatically inherits `writer.max_file_bytes` (or `MAX_FILE_BYTES` when `writer=None`), while `Trace(writer, max_file_bytes=...)` overrides the cap for a single run (passing `max_file_bytes=None` fails fast with `ValueError`).
- **In-band degradation markers:** `TraceWriter` writes asynchronously over a bounded in-memory queue (fail-open so disk stalls never block the event loop). If the queue overflows, dropped records are reported in-band via `t="records_dropped"` (`dropped_count`). If a trace file exceeds its effective `max_file_bytes`, further records are dropped after emitting a single `t="truncated_at_bytes"` (`limit_bytes`) marker.
- **Fail-open retention & shutdown diagnostics (`logging`):** Retention `OSError`s in `RetentionIndex` (other than `FileNotFoundError`) emit a one-shot `WARNING` with `error_code='trace_retention_failed'` and keep tracing running without pruning; unexpected errors while draining open run handles during worker shutdown emit a `WARNING` with `error_code='trace_shutdown_drain_failed'` and still close remaining handles best-effort.
- **Flushed `t="start"` header & process crash caveat:** Entering `with trace:` enqueues `t="start"` with `flush=True`, instructing the `TraceWriter` worker thread to call `fh.flush()` immediately after writing so runs killed mid-flight by OOM or `SIGKILL` still leave a non-empty diagnostic header on disk rather than a 0-byte file. Subsequent records remain buffered in memory on the background worker thread, so the unflushed tail of an interrupted run may still be lost on hard termination. Always close `TraceWriter` cleanly (`with TraceWriter(...)` or `trace_writer.close()`) during graceful shutdown.
- **`Trace.records()` is synchronous and blocking:** `trace.records(flush_timeout=5.0)` flushes the background writer and reads the JSONL file from disk. Parsing is strict: if the trace file contains a malformed or truncated JSONL line (for example, after an abrupt process crash), `Trace.records()` raises `json.JSONDecodeError`. It is intended for tests and offline post-mortem inspection — **never call it directly on an `asyncio` event loop** (wrap it in `await asyncio.to_thread(trace.records)` if needed in async code).

---

## Logging & `run_id` Correlation

**Applies to:** `RunIdLogFilter` and `get_current_run_id()`

During `AgentService.run()` and inside the background producer `asyncio.Task` of `AgentService.stream()`, `det_spine` binds the active `run_id` into a stdlib `contextvars.ContextVar` (inherited automatically by child `asyncio` tasks, including parallel `concurrency_safe=True` tool calls, without leaking into the stream consumer's outer context, and restored on exit).

### Attaching `RunIdLogFilter` to a Handler

In Python's `logging` architecture, filters attached to a `Logger` only run for records logged directly on that logger — **not** for records propagated upward from child loggers such as `det_spine.runtime.instrumentation` or `det_spine.tools.errors`. Attach `RunIdLogFilter` to a **`logging.Handler`** so every propagated record receives `record.run_id` before formatting (including `None` outside an active run, preventing `KeyError` on `%(run_id)s`):

```python
import logging
from det_spine import RunIdLogFilter

handler = logging.StreamHandler()
handler.addFilter(RunIdLogFilter())
handler.setFormatter(
    logging.Formatter("%(levelname)s [run_id=%(run_id)s] %(name)s: %(message)s")
)

root = logging.getLogger()
root.addHandler(handler)
root.setLevel(logging.INFO)
```

- **Preserves explicit `extra['run_id']`:** If a background worker thread or custom adapter passes a non-`None` `extra={'run_id': ...}`, `RunIdLogFilter` keeps it intact.
- **Direct access:** Call `get_current_run_id()` inside custom tools, resolvers, or structured-logging processors (e.g. `structlog` in the host app) to read the active `run_id` (`str | None`).
- **PII boundary:** Unlike JSONL traces, standard `logging` records full `exc_info` tracebacks on internal errors; configure PII redaction and log retention on your host logging pipeline (see [ADR 0002](./adr/0002-zero-pii-trace-boundary.md)).

---

## Tuning for Reasoning & Frontier Models

**Applies to:** `ModelSettings` (`reasoning_effort`, `max_tokens`, `request_timeout_seconds`), `ContextLimits`, and `AgentPolicy`

`det_spine` defaults are tuned for fast, cost-efficient production models (e.g., `gpt-4o-mini` / `flash` / `haiku` tiers) where tight guardrails prevent loops and context bloat. Frontier reasoning models (`reasoning_effort` set to `'medium'`, `'high'`, or `'xhigh'`) plan over longer horizons and consume output budgets differently; overly tight presets can degrade their accuracy and inflate step counts.

| Setting | Fast / Lower-Tier Models | Frontier / Reasoning Models | Why It Matters |
| :--- | :--- | :--- | :--- |
| `model.max_tokens` | `512` – `2_048` | `4_096` – `16_384+` | In both the Responses API (`max_output_tokens`) and Chat Completions (`max_completion_tokens` / `max_tokens`), this cap covers **both** `reasoning_tokens` and visible output/tool calls. A low cap causes reasoning starvation (`IncompleteReason.MAX_OUTPUT_TOKENS`), discarding the step toward `policy.truncation_limit` (default `1`, `OUTPUT_TRUNCATED`). |
| `model.request_timeout_seconds` | `30.0` – `120.0` (default) | `180.0` – `300.0+` | Deep reasoning steps can take >2 minutes before emitting the first token. Hitting `request_timeout_seconds` while run `max_seconds` remains aborts immediately with non-retryable `LLM_TIMEOUT`. |
| `context.per_tool_msg_limit` & `tool_defaults.max_output_chars` | `4_000` – `8_000` | `16_000` – `32_000+` | `max_output_chars` caps tool output in `ToolRegistry.invoke()` (and `bytes_out` in `Trace.tool()`), while `per_tool_msg_limit` bounds what the model sees: history preparation trims `ToolReturnPart` payloads before **every** model request — including the first step reading a just-received tool result — so raising `max_output_chars` above `4_000` requires raising `per_tool_msg_limit` in sync. Raising both prevents frontier models from losing table tails and issuing redundant follow-up queries. |
| `context.max_estimated_chars` | `60_000` (default) | `150_000` – `300_000` | Preserves multi-step evidence across longer analytical trajectories without prematurely dropping middle turns. |
| `policy.max_tool_calls_per_step` | `2` – `8` (default `8`) | `8` – `20` (or `null`) | Frontier models effectively batch parallel read-only (`concurrency_safe=True`) lookups. Setting fan-out too low discards valid batches (`tool_fanout_exceeded`) and wastes steps. |

### Prompting & Budget Visibility Caveats

- **Avoid procedural micromanagement on frontier models:** Lower-tier models benefit from explicit step-by-step workflows in `system_prompt`. On frontier reasoning models, overly prescriptive prompts and rigid tool-order rules restrict in-task adaptation and can increase token usage. State *what* must be achieved and verified, not *how* to sequence routine calls.
- **Upfront step-horizon hint:** To keep `system_hash` invariant across all regular steps (and preserve provider prompt caching), `det_spine` does **not** inject per-step budget counters into `system_prompt` — the model only sees a one-shot `soft_warning()` injected as a trailing `[observation]` on the active request once any budget dimension crosses **80%**. For multi-step research or analytical agents with a tight `budget.max_steps` (e.g., `<= 6`), mention the approximate step budget statically in `system_prompt` so a reasoning model can pace tool exploration before hitting the 80% warning.

---

## Routing Outcomes in Production

Every handled `AgentService.run()` call (and the terminal `FinishedEvent(status="completed")` from `AgentService.stream()`) returns a typed `AgentResult` with a deterministic `result.reason`, `result.verified` (`True` iff `result.reason == TerminationReason.DONE`), and `result.data` (populated only when `output_schema` is configured and `verified` is `True`; see [ADR 0003](./adr/0003-verify-before-delivery.md)):

| `result.reason` | Meaning | Recommended Host Application Action |
| :--- | :--- | :--- |
| `done` | Answer produced and verified by all configured `output_schema` and/or `postcondition` rules (`verified=True`; `result.data` populated when `output_schema` is set) | Accept automatically in the business pipeline |
| `done_unverified` | Answer produced without `output_schema` or `postcondition` verification (none configured or disabled via `output_schema=None` / `postcondition=None`; `verified=False`, `data=None`). Disabling a configured service default logs a one-shot `WARNING` (`error_code='output_schema_disabled_for_run'` / `'postcondition_disabled_for_run'`). | Accept or route to sampled QA |
| `budget_steps` | `max_steps` exhausted (`Finalization.LLM` or `FALLBACK` may populate `answer` unless `fail_closed_on_budget=True`; `data=None`) | Inspect `result.finalization` and `result.answer`; escalate to manual review if needed |
| `budget_time` / `budget_tokens` / `budget_cost` | Wall-clock, token, or cost limit reached (`data=None`) | Record partial answer (if present) and stop automatic retries |
| `output_truncated` | Consecutive `max_output_tokens` truncations exceeded `policy.truncation_limit` | Increase `model.max_tokens` or shorten the task/prompt before retrying |
| `content_filter` | Provider content filter or refusal blocked the response | Stop the run and surface a policy-compliant refusal or route to review |
| `no_progress` / `repeated_action` | Exceeded `empty_limit` (empty, incomplete `error`/`unknown`, or fan-out-exceeded replies beyond `max_tool_calls_per_step`), `UnexpectedModelBehavior`, or repeated identical tool calls past `repeat_limit` | Stop the run and route to an operator queue |
| `llm_timeout` | Per-call `request_timeout_seconds` or transport read/write/pool timeout while run time remains (not retried to avoid double-billing) | Retry later via an external orchestrator (Temporal / job queue) or raise `request_timeout_seconds` |
| `llm_error` | Non-retryable provider error, usage accounting failure (`strict_usage=True`), response normalization failure (`normalize_model_response`), leaked discarded placeholder (`discarded_response_leak`), malformed `tool_calls` envelope, or dynamic toolset resolver failure (`on_resolve_error='fail'`) | Retry later via an external orchestrator (Temporal / job queue) |
| `postcondition_failed` | `output_schema` or `postcondition` checks failed past `policy.postcondition_limit` (last cleaned candidate answer after `strip_reasoning_tags()` preserved with `verified=False`, `data=None`) | Inspect the unverified candidate or route to human review |
| `postcondition_error` | Exception raised inside `output_schema` validation or `postcondition`, invalid verifier return shape (not `(bool, str)` or unexpected awaitable from sync callable), or `PostconditionSpec.timeout_seconds` expired (cleaned candidate answer after `strip_reasoning_tags()` preserved with `verified=False`, `data=None`) | Alert the verifier owner (bug or timeout in verification code, not the model) |
| `context_overflow` | System prompt (`system_prompt_too_large`), visible tool JSON schemas (`tool_schemas_too_large`), or pinned turns (`pinned_turns_too_large` / `pinned_turns_too_many`) exceed the context budget | Shorten the input dialog or narrow visible tools on the host side and retry |

### Exceptions Raised by `AgentService.run()` & `AgentService.stream()` (`Returns` vs. `Raises`)

Not every failure becomes an `AgentResult`. Host applications and orchestrators should map the following propagated exceptions explicitly:

| Exception | When It Is Raised | Recommended Host Application Action |
| :--- | :--- | :--- |
| `AgentQueueTimeoutError` *(subclass of `TimeoutError`)* | Waiting for `agent_semaphore` / global `semaphore` exceeded `queue_timeout_seconds` before the run started (no slot leaked, no LLM steps executed) | Return HTTP `503 Service Unavailable` with `Retry-After` or requeue with backoff |
| `TimeoutError` *(stalled stream consumer)* | During `AgentService.stream()`, the consumer stopped draining a full event queue for longer than `queue_put_timeout_seconds` (`DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS = 30.0`), causing the producer to abort and release slots and `Trace` | Close the client connection / stream and treat as a slow-client timeout |
| `ValueError` / `TypeError` | Caller violated input contracts **before** slot acquisition (synchronously on `service.stream(...)` / `service.estimate(...)` or before queuing in `await service.run(...)`): empty `messages`, invalid roles or multimodal content items, malformed `data:` URIs, attachments exceeding `max_attachment_bytes`, cyclic structures, invalid `max_queue_size` or `queue_put_timeout_seconds`, invalid `postcondition` / `postcondition_name` / conflicting `PostconditionSpec.name`, invalid `output_schema` / `output_schema_name`, invalid `budget_limits` (or `max_tokens < MIN_EXPECTED_TOKENS`), non-`Mapping` `metadata`, or invalid `event_sink` | Treat as a caller/client error (e.g. HTTP `400` / `422`); do not retry |
| `asyncio.CancelledError` & unhandled internal runtime exceptions | Task cancellation (including early `aclose()` / `async with` exit on `AgentEventStream`) or an unexpected bug outside handled runner paths; when streaming, an unhandled runtime exception first emits `FinishedEvent(status="failed", result=None, error_code=type(exc).__name__)` and then re-raises while `Trace.__exit__` records `t="unexpected_error"` (hashed `message_hash` + `message_chars`) | Let cancellation propagate; alert on unexpected exceptions and correlate logs via `run_id` |