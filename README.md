<div align="center">

# Deterministic Spine (`det_spine`)

**A deterministic runtime for production LLM agents.**  
Strict control over budget, execution time, tool execution, and trace privacy.

[![Python](https://img.shields.io/badge/python-3.13%2B-blue?style=flat-square)](#)
[![Typing](https://img.shields.io/badge/typing-py.typed-informational?style=flat-square)](#)
[![Core](https://img.shields.io/badge/core-PydanticAI%20%7C%20Pydantic%20v2-black?style=flat-square)](#)

[Invariants](#invariants) · [Execution Loop](#execution-loop) · [Quickstart](#quickstart) · [Tools & Toolsets](#tools-and-toolsets) · [YAML Config](#yaml-config) · [Operational Manual](./docs/manual.md) · [Examples](#examples) · [Use Cases](#use-cases)

</div>

---

> Most agent frameworks answer the question *"how to give the model more freedom."*  
> **`det_spine` solves the opposite problem:** the model can make mistakes, while the runtime prevents infinite loops, uncontrolled spend, broken dialogue history, or raw prompts and answers leaking into JSONL traces.

---

<a id="invariants"></a>
## Runtime Invariants

| Scope | Invariant | Mechanism |
| :--- | :--- | :--- |
| **Budget & Time** | Bounds spend, latency, and prevents double-billing | 4 run limits (`max_steps`, `max_seconds`, `max_tokens`, `max_cost`), heuristic `preflight_cost` (`ContextLimits.chars_per_token`, default `4.0`; supports floats like `2.5` for mixed RU/EN + JSON or `2` for Cyrillic/CJK), per-call `request_timeout_seconds`, optional `strict_usage=True`, and configurable `RetrySettings` (`AgentConfig.retry`). Retries only connect-phase errors and non-quota HTTP `429` (`openai`); `5xx`, quota `429`, and post-connect timeouts (`LLM_TIMEOUT`) never retry. |
| **Trace Privacy** | Raw texts, metadata, and argument values never enter JSONL | Stores only 12-char unsalted SHA-256 hashes (`*_hash`), lengths, schema-filtered `args_keys`, step tool/trimming telemetry (`visible_tools`, `dropped_msgs`), and numeric `finish` totals (`steps`, `tokens`, `cost`, `seconds`) — never prompts, answers, `Task.metadata`, verifier notes, `ToolDomainError` text, or `str(exc)`. `TraceWriter` writes asynchronously (fail-open, 10 MB/file cap, auto-retention at 500 files / 7 days) — see [JSONL Trace Anatomy & `TraceWriter` Limits](./docs/manual.md#jsonl-trace-anatomy--tracewriter-limits). |
| **Degradation & Protocol** | Preserves valid turns and deterministic `AgentResult` outcomes | Configurable `ContextLimits` (drops whole indivisible turns, keeps `tool_call_id` pairs intact, soft-pins group `0`), one-shot 80% warning as a trailing `[observation]` (preserving `system_hash` and prefix caching), dedicated guards (`empty_limit`, `truncation_limit`, `CONTENT_FILTER`, `postcondition_limit`), and `BUDGET_STEPS` synthesis/fallback (or `fail_closed_on_budget=True`). |
| **Tool Resilience** | Validation and domain errors never crash the run; concurrency is opt-in | Invalid calls return actionable schema `Hint`s; `ToolDomainError` surfaces controlled refusals; `repeat_limit` and `failed_actions` stop loops. Tools run exclusively by default (`concurrency_safe=False`); `concurrency_safe=True` batches run in parallel up to `max_concurrent_tools` with per-fingerprint deduplication. |
| **Core Isolation** | Transport-agnostic, layered package for host embedding | AST-enforced layered imports with no web framework, no `structlog`, and no `os.environ` reads. Stdlib `contextvars` correlation (`get_current_run_id()`, `RunIdLogFilter`) and two-level concurrency limiting (`agent_semaphore` → global `semaphore`; `max_seconds` starts after slot acquisition). |

### Responsibility Boundary

| `det_spine` | Host Application |
| :--- | :--- |
| Agent loop (PydanticAI), budgets, financially safe retries, per-call timeouts, history trimming, and tool schema validation | Authentication, authorization, tenant ACLs, and external side-effect idempotency |
| Dialogue protocol integrity and deterministic `AgentResult` outcomes | HTTP/SSE/WebSocket transport, API rate limiting, and mapping `AgentResult` / queue timeouts to responses |
| PII-minimized, pseudonymized JSONL traces (no raw PII), non-blocking buffered writes, 10 MB cap, and single-writer retention | Multi-process retention (`prune_old_runs`), PII scrubbing in standard `logging`, secrets, and log rotation |
| Token and cost accounting from configured `TariffRates` and model-reported usage | Accuracy of configured tariffs (`cache_write_cost_per_million` for Anthropic/Bedrock TTLs, etc.) and upstream billing reconciliation |

---

<a id="execution-loop"></a>
## Execution Loop

`AgentService` acquires optional per-agent and global concurrency slots, opens a `Trace` context, and delegates execution to `PydanticAgentRunner`, always returning a typed `AgentResult` for handled termination paths:

```mermaid
flowchart LR
    START((START)) --> preflight[Pre-flight Context Check]
    preflight -->|overflow| finish[AgentResult]
    preflight -->|ok| step[Toolset Resolve + InstrumentedModel]
    step -->|tool_calls| tools[ToolRegistry / Managed Toolset]
    tools -->|ok / hint / error| step
    tools -->|budget / repeat_limit| finish
    step -->|text answer| validate[validate_output / postcondition]
    validate -->|ModelRetry| step
    validate -->|ok / postcondition_failed / postcondition_error| finish
    validate -->|BUDGET_STEPS + tool results| finalize
    step -->|BUDGET_STEPS + tool results| finalize[finalize_after_max_steps]
    finalize --> finish
    step -->|budget / llm_timeout / llm_error / guards| finish
    finish --> END((END))
```

**`AgentResult` vs. raised exceptions:** every handled run returns `AgentResult` with `reason: TerminationReason`, `verified: bool` (`True` iff `reason == TerminationReason.DONE`), `finalization: Finalization` (`none` / `llm` / `fallback`), `answer: str | None`, metrics (`steps`, `tokens`, `cost`, `seconds`, `history_len`), and attribution (`run_id`, `agent_name`, `trace_path`) — or delivers it inside the terminal `FinishedEvent(status="completed", result=...)` when streaming via `async with service.stream(...) as events:`. `AgentService.run()` and `AgentService.stream()` raise directly only for caller input errors (`ValueError` / `TypeError` before slot acquisition), queue backpressure (`AgentQueueTimeoutError`, a `TimeoutError` subclass), and `asyncio.CancelledError` or unhandled internal runtime exceptions (recorded as `t="unexpected_error"` in JSONL). See [Routing Outcomes in Production](./docs/manual.md#routing-outcomes-in-production) for the full status and exception contract.

---

<a id="quickstart"></a>
## Quickstart

```python
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from openai import AsyncOpenAI

from det_spine import (
    AgentConfig,
    AgentPolicy,
    BudgetLimits,
    ModelSettings,
    TariffRates,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_responses_model,
)

config = AgentConfig(
    model=ModelSettings(
        model_name="gpt-4o-mini",
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=1024,
        tariff=TariffRates(
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
        ),
    ),
    policy=AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True),
    budget=BudgetLimits(max_steps=6, max_seconds=30.0, max_tokens=20_000, max_cost=0.10),
    tool_defaults=ToolSettings(timeout_seconds=10.0, max_output_chars=15_000),
    system_prompt="You are a concise assistant. Use tools when up-to-date information is needed.",
    tools=("get_datetime",),
    postcondition="non_empty",
)


async def main() -> None:
    with TraceWriter(Path(".runs")) as trace_writer:
        async with AsyncOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            timeout=None,
            max_retries=0,
        ) as client:
            services = build_agent_services(
                {"assistant": config},
                model_factory=lambda m: create_openai_responses_model(m, client=client),
                trace_writer=trace_writer,
                postconditions={"non_empty": lambda a: (bool(a.strip()), "Answer must not be empty")},
                max_concurrent_runs=4,
                queue_timeout_seconds=5.0,
            )

            msg = SimpleNamespace(role="user", content="What time is it in Moscow right now?")
            result = await services["assistant"].run([msg])
            print(
                f"{result.reason} | verified={result.verified} | {result.finalization} | "
                f"${result.cost:.4f} | trace={result.trace_path}"
            )
            print(result.answer)


asyncio.run(main())
```

> [!IMPORTANT]
> **Client & Logging Contracts**
> - **OpenAI client:** Pass `AsyncOpenAI(..., max_retries=0, timeout=None)` (or connect-only `httpx2.Timeout(None, connect=...)` — specifically `httpx2`, not `httpx`). Use `create_openai_responses_model` for Responses API (`openai_store=False`) or `create_openai_chat_model(..., profile=...)` for `/v1/chat/completions` gateways — see [Providers, Retries & Fail-Closed Guardrails](./docs/manual.md#providers-retries--fail-closed-guardrails).
> - **Logging vs. Trace:** PII-minimized JSONL tracing applies strictly to trace files; standard `logging` receives full `exc_info`. Attach `RunIdLogFilter` to a `logging.Handler` for `%(run_id)s` correlation — see [Logging & `run_id` Correlation](./docs/manual.md#logging--run_id-correlation).

---

<a id="tools-and-toolsets"></a>
## Tools, Dynamic Toolsets & Context

- **Parallel tools & two-level concurrency:** Mark side-effect-free tools `concurrency_safe=True` (bounded by `AgentPolicy.max_concurrent_tools`, default `4`, and `max_tool_calls_per_step`, default `8`) and isolate slow agents via `AgentConfig.max_concurrent_runs` or `agent_semaphores` — see [Parallel Tools & Two-Level Concurrency](./docs/manual.md#parallel-tools--two-level-concurrency).
- **Tool contracts & output truncation:** Return `dict`/`list` for structure-preserving JSON truncation (instead of plain-text truncation on `str`), raise `ToolDomainError` (or return `ToolError`) for controlled business refusals (`DEBUG` by default; per-call `WARNING` without traceback on `EXECUTION_FAILED`, and configurable `'warning' | 'info' | 'debug'` via `ToolSettings.temporary_failure_log_level` on `TEMPORARY_FAILURE`), and set `Tool(..., strict=True)` with `ConfigDict(extra="forbid")` and `required`-only fields (no default values; use required nullable `T | None` instead) for provider Structured Outputs — see [Tool Contracts](./docs/manual.md#tool-contracts).
- **Lifecycle event streaming (`AgentService.stream()` & `EventSink`):** Consume structured Zero-PII progress events (`run_started`, `step_started`, `tool_started`, `tool_finished`, `postcondition_checked`, `finalizing`, `finished`) with bounded backpressure via `async with service.stream(messages) as events:` or push them to a fast, non-blocking `EventSink` via `await service.run(messages, event_sink=...)` — see [Lifecycle Event Streaming](./docs/manual.md#lifecycle-event-streaming).
- **Trace-excluded run metadata (`ToolContext`):** Pass `await service.run(messages, metadata={"tenant_id": "..."})` and declare `Tool(..., takes_context=True)` so `async def my_tool(ctx: ToolContext, ...)` reads `ctx.metadata` without exposing it to the LLM schema or JSONL trace.
- **Static, Dynamic & Hybrid Search Toolsets:** Group domain tools via `Toolset.static(...)`, `Toolset.dynamic(...)` (Push `resolver` and/or Pull `ToolOutput.activate_tools`), or `create_tool_search_toolset(...)` (zero-dependency Unicode BM25 Push preselection + `search_tools` Pull fallback — see [BM25 Search Scope](./docs/manual.md#bm25-search-scope)).
- **Multimodal input, async `PostconditionSpec` & `ContextLimits`:** Covariant `Message` objects accept `str` or multimodal `MessageContent` sequences (`{"type": "text" | "image_url", ...}`, `ImageUrl`, `BinaryContent`), enforced against `ContextLimits.max_attachment_bytes` (default `20 MiB`; set `max_attachment_bytes: null` in YAML to disable) and deep-snapshotted once before slot acquisition (offloading mutable buffer copies to `asyncio.to_thread()` once the cumulative size of mutable buffers reaches `1 MiB`). Pass sync callables, `async def` callables, or `PostconditionSpec(fn=..., timeout_seconds=...)` as final-answer verifiers (or `postcondition=None` to disable the service default for one run). Tune window sizing and pre-flight token density (`chars_per_token`, default `4.0`) via `AgentConfig.context` — see [Postconditions & Async Verification](./docs/manual.md#postconditions--async-verification) and [Context Limits](./docs/manual.md#context-limits).

---

<a id="yaml-config"></a>
## YAML Configuration

Load multiple immutable (`frozen=True`) agents via `build_agent_services_from_yaml(Path("agents.yaml"), ...)` with fail-fast startup validation of token floors (`>= 500`), tool/toolset uniqueness, and catalog references (see [Hardened Profile](./docs/manual.md#hardened-profile) for the fail-closed `classifier` preset):

<details>
<summary><b>Example <code>agents.yaml</code></b></summary>

```yaml
classifier:
  model:
    model_name: gpt-4o-mini
    temperature: 0.0
    reasoning_effort: null
    max_tokens: 512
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
  budget:
    max_steps: 3
    max_seconds: 15
    max_tokens: 8000
    max_cost: 0.05
  retry:
    max_retries: 1
    backoff_seconds: 1.0
    min_timeout_seconds: 5.0
  system_prompt: "Classify the user's request into a single category."
  tools: []  # [] = no native tools (omit tool_defaults when both tools and toolsets are empty).
             # WARNING: `tools:` (empty value) or `tools: null` means None = FULL catalog, not "none".
  postcondition: valid_json

ops_assistant:
  model:
    model_name: gpt-4o-mini
    temperature: 0.0
    reasoning_effort: null
    max_tokens: 1024
    request_timeout_seconds: 60.0
    tariff:
      input_cost_per_million: 0.15
      output_cost_per_million: 0.60
      cached_input_cost_per_million: 0.075
  policy:
    empty_limit: 2
    repeat_limit: 3
    finalize_on_max_steps: true
    max_tool_calls_per_step: 4
    max_concurrent_tools: 4
  budget:
    max_steps: 8
    max_seconds: 45
    max_tokens: 20000
    max_cost: 0.10
  context:
    max_messages: 40
    per_tool_msg_limit: 4000
  tool_defaults:
    timeout_seconds: 10.0
    max_output_chars: 8000
  max_concurrent_runs: 2
  system_prompt: "Answer concisely using available tools."
  tools: [get_datetime]
  toolsets: [enterprise_entities]
```

</details>

---

<a id="examples"></a>
## Examples

See [`examples/README.md`](./examples/README.md) for runnable end-to-end scripts covering strict JSON classification, tool validation and resilience guards, budget warnings and finalization, read-only NL2SQL with PII-minimized trace auditing, multi-agent YAML configuration, hybrid dynamic tool search, FastAPI HTTP and SSE integration, cancellation-safe idempotent side effects, and local decision-model postconditions via Ollama.

---

<a id="use-cases"></a>
## Use Cases

| Good Fit | Deliberate Limitations |
| :--- | :--- |
| Enterprise assistants over knowledge bases, CRMs, issue trackers, and ERPs (read & aggregation) | **Lifecycle event streaming only (no raw token streaming)** — `AgentService.stream()` and `EventSink` stream structured lifecycle events (`run_started`, `step_started`, `tool_*`, `postcondition_checked`, `finalizing`, `finished`) for SSE/WebSocket UIs, while raw LLM token deltas remain outside the scope of `0.10.x` (so `<think>` stripping and `postcondition` verification complete before final output delivery) |
| Deterministic ETL, triage, and batch pipelines with strict per-item cost ceilings and sync/async `postcondition` checks | **Text output only (`output_type=str`)** — `<think>`/`<reasoning>` blocks are stripped by the runtime, and strict JSON contracts are enforced via `postcondition` / `PostconditionSpec` rather than native `output_type=BaseModel` |
| Large tool catalogs (dozens to thousands of tools) via hybrid BM25 `create_tool_search_toolset` | **`postcondition` is skipped on `BUDGET_STEPS`** (and last-step budget overruns) — check `result.verified` or enable `AgentPolicy.fail_closed_on_budget=True` when verification is mandatory |
| Security-sensitive deployments on OpenAI Responses API (`create_openai_responses_model`, `openai_store=False`) **or** self-hosted `/v1/chat/completions` gateways (`vLLM`, `Ollama`, `TGI`, `Mistral`, `OpenRouter` via `create_openai_chat_model`) | **Exclusive tools by default** — parallel execution requires explicit `concurrency_safe=True`; **in-memory single-run state** — wrap `det_spine` inside an external orchestrator (e.g., Temporal Activity) for multi-day durable workflows |

---

## Testing

From the repository root (via `uv`):

```bash
# Default suite: unit, contract, property-based (Hypothesis), stress, and AST architecture isolation
uv run pytest

# Property-based and fuzz invariant tests (Hypothesis) — included in default `uv run pytest`
uv run pytest -m invariant

# High-concurrency stress tests (semaphores, ToolConcurrencyGate, TraceWriter) — included in default `uv run pytest`
uv run pytest -m stress

# Opt-in ToolSearch scalability & memoization benchmarks (100 / 1,000 / 10,000 tools) — excluded from default via `-m "not benchmark"`
uv run pytest -m benchmark -s

# FastAPI SSE integration tests (skipped by default without the `examples` dependency group)
uv run --group dev --group examples pytest tests/contract/test_streaming_fastapi.py
```

---

## License

This project is licensed under the [MIT License](./LICENSE).
The software is provided **"AS IS"**, without warranty of any kind, express or implied. The host application remains responsible for validating model outputs, external side effects, and configured billing tariffs.