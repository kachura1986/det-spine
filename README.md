<div align="center">

# Deterministic Spine (`det_spine`)

**A deterministic runtime for production LLM agents.**  
Strict control over budget, execution time, tool execution, and trace privacy.

[![CI](https://img.shields.io/github/actions/workflow/status/kachura1986/det-spine/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/kachura1986/det-spine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/det-spine?style=flat-square)](https://pypi.org/project/det-spine/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square)](./pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-py.typed-informational?style=flat-square)](./src/det_spine/py.typed)
[![Core](https://img.shields.io/badge/core-PydanticAI%20%7C%20Pydantic%20v2-black?style=flat-square)](./docs/adr/0005-pydantic-ai-integration-contract.md)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](./LICENSE)

[Invariants](#invariants) · [Execution Loop](#execution-loop) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart) · [Tools & Toolsets](#tools-and-toolsets) · [YAML Config](#yaml-config) · [Documentation](#documentation) · [Examples](#examples) · [Use Cases](#use-cases)

</div>

---

> Most agent frameworks answer the question *"how to give the model more freedom."*  
> **`det_spine` solves the opposite problem:** the model can make mistakes, while the runtime prevents infinite loops, uncontrolled spend, broken dialogue history, or raw prompts and answers leaking into JSONL traces.

---

<a id="invariants"></a>
## Runtime Invariants

| Scope | Invariant | Mechanism |
| :--- | :--- | :--- |
| **Budget & Time** | Bounds spend, latency, and prevents double-billing | 4 run limits (`max_steps`, `max_seconds`, `max_tokens`, `max_cost`) with per-run `budget_limits` overrides, synchronous zero-I/O `AgentService.estimate()` (`det_spine.context.PreflightEstimate`), heuristic `preflight_cost` over system prompt, history, and visible tool schemas (`ContextLimits.chars_per_token`, default `4.0`), per-call `request_timeout_seconds`, optional `strict_usage=True`, and `RetrySettings`. Retries only confirmed connect-phase errors and non-quota HTTP `429` (`openai`) — see [ADR 0001](./docs/adr/0001-financially-safe-retries.md). |
| **Trace Privacy** | Raw texts, metadata, and argument values never enter JSONL | Versioned PII-minimized / pseudonymized JSONL (`TRACE_SCHEMA_VERSION = 1`, `schema_version: 1`) with an immediately flushed `t="start"` crash header, unsalted 12-char SHA-256 digests (`*_hash`), character/token/multimodal metrics (`system_chars`, `window_chars`, `tool_schema_chars`, `multimodal_parts`, `dropped_msgs`), schema-filtered `args_keys`, 5 flat token counters in `finish`, and offline `det_spine.tracing.calibrate_chars_per_token()`. `TraceWriter` writes asynchronously (fail-open, configurable `max_file_bytes` default 10 MB inherited by `Trace`, auto-retention 500 files / 7 days) — see [ADR 0002](./docs/adr/0002-zero-pii-trace-boundary.md). |
| **Degradation & Protocol** | Preserves valid turns and deterministic `AgentResult` outcomes | `ContextLimits` budgets system prompt, visible `function_tools` schemas, and indivisible `tool_call_id` turns (soft-pinning group `0`), injects the one-shot 80% warning as a trailing `[observation]` (preserving `system_hash`), enforces `verified <==> reason == DONE` ([ADR 0003](./docs/adr/0003-verify-before-delivery.md)), and supports `BUDGET_STEPS` synthesis/fallback or `fail_closed_on_budget=True`. |
| **Tool Resilience** | Validation and domain errors never crash the run; concurrency is opt-in | Fail-fast `Tool` validation, actionable schema `Hint`s, controlled `ToolDomainError` refusals, `repeat_limit`, and `failed_actions` caching. Exclusive by default (`concurrency_safe=False`); `concurrency_safe=True` batches run up to `max_concurrent_tools` with per-fingerprint locks. |
| **Core Isolation** | Single-run, transport-agnostic package for host embedding | AST-enforced layered imports with no web framework, no `structlog`, and no `os.environ` reads. Stdlib `contextvars` correlation (`get_current_run_id()`, `RunIdLogFilter`), two-level concurrency (`agent_semaphore` → global `semaphore`), and external durable orchestration ([ADR 0004](./docs/adr/0004-external-durable-orchestration.md)). |

### Responsibility Boundary

| `det_spine` | Host Application |
| :--- | :--- |
| Agent loop (PydanticAI), budgets, financially safe retries, per-call timeouts, history/schema budgeting, and tool validation | Authentication, authorization, tenant ACLs, durable orchestration, and tenant-scoped external idempotency ([ADR 0004](./docs/adr/0004-external-durable-orchestration.md)) |
| Dialogue protocol integrity, versioned lifecycle events (`EVENT_SCHEMA_VERSION = 1`), and deterministic `AgentResult` outcomes | HTTP/SSE/WebSocket transport, API rate limiting, and mapping `AgentResult` / queue timeouts to responses |
| Versioned PII-minimized / pseudonymized JSONL traces, flushed `t="start"` headers, configurable `TraceWriter.max_file_bytes`, and single-writer retention | Multi-process retention (`prune_old_runs`), PII scrubbing in standard `logging`, secrets, and log rotation ([ADR 0002](./docs/adr/0002-zero-pii-trace-boundary.md)) |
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
    step -->|text answer| validate[validate_output / output_schema / postcondition]
    validate -->|ModelRetry| step
    validate -->|ok / postcondition_failed / postcondition_error| finish
    validate -->|BUDGET_STEPS + tool results| finalize
    step -->|BUDGET_STEPS + tool results| finalize[finalize_after_max_steps]
    finalize --> finish
    step -->|budget / llm_timeout / llm_error / guards| finish
    finish --> END((END))
```

**`AgentResult` vs. raised exceptions:** every handled run returns `AgentResult` (`reason`, `verified` — `True` iff `reason == TerminationReason.DONE` — `finalization`, `answer`, `data` — parsed JSON-normalized dict matching `output_schema` when `verified` is `True`, `None` otherwise — flat token breakdown `tokens`, `in_tokens`, `out_tokens`, `cached_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cost`, `seconds`, `run_id`, `agent_name`, `trace_path`), or delivers it inside `FinishedEvent(status="completed", result=...)` when streaming. `AgentService.run()` and `stream()` raise directly only on pre-slot input errors (`ValueError` / `TypeError`), queue timeouts (`AgentQueueTimeoutError`), stalled stream consumers (`TimeoutError` after `queue_put_timeout_seconds`), cancellation (`asyncio.CancelledError`), or unhandled internal bugs (`t="unexpected_error"`). See [Routing Outcomes in Production](./docs/manual.md#routing-outcomes-in-production).

---

<a id="benchmarks"></a>
## Raw PydanticAI vs. `det_spine`

Deterministic adversarial evaluation (`tests/contract/test_overhead_benchmark.py`, `pydantic-ai-slim==2.84.0`):

| Adversarial Scenario | Raw PydanticAI | `det_spine` |
| :--- | :--- | :--- |
| Infinite tool loop | `UsageLimitExceeded` (15 tool calls) | `repeated_action` (3 steps, 2 tool calls) |
| Fan-out bomb (12 calls/step) | `UsageLimitExceeded` (24 tool calls) | `no_progress` (3 steps, 0 tool calls) |
| Truncation + unclosed `<think>` | returned unstripped `<think>` | recovered (`done_unverified`, 2 steps, clean output) |
| Transient HTTP 429 | `ModelHTTPError` (0% recovery) | recovered (`done_unverified`, 2 steps) |
| Quota 429 / `ReadTimeout` | unhandled (`ModelHTTPError` / `ReadTimeout`) | fail-fast 0 retries (`llm_error` / `llm_timeout`) |
| Malformed tool envelope | `ToolRetriesExceeded` | `llm_error` (1 step, 0 tool calls) |

**Runtime overhead:** median `+0.57–1.33 ms/step` on `single_step` and `+0.85–1.64 ms/step` on `multi_step_4` (4 steps with tools, history trimming, and `postcondition` retry), with `~196–626 KB/run` peak traced allocation (Python 3.12.13, Windows 11, AMD Ryzen 7 5700X). See [Benchmarks (`docs/benchmarks.md`)](./docs/benchmarks.md) for full latency/memory tables and BM25 tool-search scalability, or reproduce locally with `uv run --frozen pytest -m benchmark -s`.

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

            msg = SimpleNamespace(role="user", content="What time is it in Berlin right now?")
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
> - **OpenAI client:** Pass `AsyncOpenAI(..., max_retries=0, timeout=None)` (or connect-only `httpx2.Timeout(None, connect=...)` — specifically `httpx2`, not `httpx`). Use `create_openai_responses_model` (`/v1/responses`, `openai_store=False`) or `create_openai_chat_model(..., profile=...)` (`/v1/chat/completions`) — see [Providers, Retries & Fail-Closed Guardrails](./docs/manual.md#providers-retries--fail-closed-guardrails).
> - **Logging vs. Trace:** PII-minimized / pseudonymized tracing guarantees apply strictly to JSONL trace files (using unsalted 12-char SHA-256 digests, not a cryptographic commitment against low-entropy enumeration — see [ADR 0002](./docs/adr/0002-zero-pii-trace-boundary.md)); standard `logging` receives full `exc_info`. Attach `RunIdLogFilter` to a `logging.Handler` for `%(run_id)s` correlation — see [Logging & `run_id` Correlation](./docs/manual.md#logging--run_id-correlation).

---

<a id="tools-and-toolsets"></a>
## Tools, Dynamic Toolsets & Context

- **Parallel tools & two-level concurrency:** Opt into parallel batches with `Tool(..., concurrency_safe=True)` (`max_concurrent_tools`, `max_tool_calls_per_step`) and isolate slow agents via `AgentConfig.max_concurrent_runs` or `agent_semaphores` — see [Parallel Tools & Two-Level Concurrency](./docs/manual.md#parallel-tools--two-level-concurrency).
- **Tool contracts & output truncation:** Return `dict`/`list` for structure-preserving JSON truncation, raise `ToolDomainError` for controlled business refusals (configurable log verbosity via `ToolSettings.temporary_failure_log_level`), and use `Tool(..., strict=True)` for Structured Outputs — see [Tool Contracts](./docs/manual.md#tool-contracts).
- **Versioned lifecycle streaming (`AgentService.stream()` & `EventSink`):** Consume `AgentEvent` items (`schema_version=EVENT_SCHEMA_VERSION`, bounded backpressure + `queue_put_timeout_seconds`) via `async with service.stream(messages) as events:`, or pass a custom async `EventSink` to `service.run(..., event_sink=...)` (protected by `sink_timeout_seconds` and per-run log anti-spam) — see [Lifecycle Event Streaming](./docs/manual.md#lifecycle-event-streaming).
- **Trace-excluded run metadata (`ToolContext`):** Pass `metadata={"tenant_id": "..."}` to `service.run()` / `stream()` and set `Tool(..., takes_context=True)` so tools read `ctx.metadata` without exposing it to the LLM schema or JSONL trace.
- **Static, Dynamic & Hybrid Search Toolsets:** Group tools via `Toolset.static(...)`, `Toolset.dynamic(...)`, or `create_tool_search_toolset(...)` (zero-dependency Unicode BM25 Push preselection + `search_tools` Pull fallback) — see [BM25 Search Scope](./docs/manual.md#bm25-search-scope).
- **Pre-flight estimation, calibration & multimodal `ContextLimits`:** Call synchronous zero-I/O `service.estimate(messages, budget_limits=...)` (or `det_spine.context.estimate_preflight_cost(...)`) to inspect context fit and heuristic cost bounds before execution, and calibrate `ContextLimits.chars_per_token` offline via `det_spine.tracing.calibrate_chars_per_token()`. Multimodal attachments enforce `ContextLimits.max_attachment_bytes` (default `20 MiB`) and offload `>= 1 MiB` mutable buffer copies via `asyncio.to_thread()` (for direct `AgentRunner` calls, use `await Task.create_async(...)`). Verify final answers with `output_schema`, sync/async callables, or `PostconditionSpec(timeout_seconds=...)` — see [Postconditions & Async Verification](./docs/manual.md#postconditions--async-verification) and [Context Limits](./docs/manual.md#context-limits).

---

<a id="yaml-config"></a>
## YAML Configuration

Load multiple immutable (`frozen=True`, `extra="forbid"`) agents from YAML via `build_agent_services_from_yaml(Path("agents.yaml"), ..., output_schemas=...)` or validate in-memory mappings via `parse_agent_configs(raw)` with fail-fast startup validation of token floors (`>= 500`), gateway parameters (`parallel_tool_calls`, `seed`, `extra_body`), tool/toolset uniqueness, and catalog references (see [Hardened Profile](./docs/manual.md#hardened-profile) for the fail-closed preset):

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
  system_prompt: >
    Classify the user's request into a single category.
    Respond strictly with a raw JSON object without markdown fences containing keys:
    intent, priority, and reason.
  tools: []  # [] = no native tools (omit tool_defaults when both tools and toolsets are empty).
             # WARNING: `tools:` (empty value) or `tools: null` means None = FULL catalog, not "none".
  output_schema: classification  # Resolved from output_schemas={"classification": Classification}.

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

<a id="documentation"></a>
## Documentation & Architecture

- **[Operational Manual (`docs/manual.md`)](./docs/manual.md):** Production configuration guide, trace & event schemas, streaming timeouts, context/attachment sizing, pre-flight estimation, BM25 scope, frontier-model tuning, and outcome routing.
- **[Benchmarks (`docs/benchmarks.md`)](./docs/benchmarks.md):** Runtime overhead vs. raw PydanticAI, adversarial resilience comparison, and BM25 / hybrid tool-search scalability (`uv run --frozen pytest -m benchmark -s`).
- **[Deprecation & Contract Evolution Policy (`docs/deprecation-policy.md`)](./docs/deprecation-policy.md):** Public contract boundary, minimum one-minor-release `DeprecationWarning` cycle, `frozen=True, extra='forbid'` migration rules, and `TRACE_SCHEMA_VERSION` / `EVENT_SCHEMA_VERSION` evolution.
- **[Architectural Decision Records (`docs/adr/`)](./docs/adr/):** Design rationales for core runtime contracts — [ADR 0001 (Financially Safe Retries)](./docs/adr/0001-financially-safe-retries.md), [ADR 0002 (Zero-PII Trace Boundary)](./docs/adr/0002-zero-pii-trace-boundary.md), [ADR 0003 (Verify-Before-Delivery)](./docs/adr/0003-verify-before-delivery.md), [ADR 0004 (External Durable Orchestration)](./docs/adr/0004-external-durable-orchestration.md), and [ADR 0005 (PydanticAI Integration Contract)](./docs/adr/0005-pydantic-ai-integration-contract.md).
- **[Changelog (`CHANGELOG.md`)](./CHANGELOG.md):** Release history, compatibility notes, and wire-schema additions across versions.
- **[Contributing Guide (`CONTRIBUTING.md`)](./CONTRIBUTING.md):** Local setup, CI verification commands (`ruff`, `mypy`, `pytest` markers, packaging smoke checks), architectural invariants, and deprecation rules.

---

<a id="examples"></a>
## Examples

See [`examples/README.md`](./examples/README.md) for a curated navigator of self-contained runnable end-to-end scripts covering core runtime guardrails, tool resilience and dynamic search, PII-minimized / pseudonymized tracing, multimodal VLM inspection, multi-agent YAML composition, FastAPI SSE streaming, durable batch orchestration, external Temporal worker integration, structured output with zero-I/O pre-flight estimation, offline zero-key CI runner isolation, stateful plan chat with optimistic locking, two-contour prompt-injection isolation, human-in-the-loop HMAC-signed approval, and multimodal document reconciliation with exact `Decimal` arithmetic.

---

<a id="use-cases"></a>
## Use Cases

| Good Fit | Deliberate Limitations |
| :--- | :--- |
| Enterprise assistants over knowledge bases, CRMs, issue trackers, and ERPs (read & aggregation) | **Lifecycle event streaming only (no raw token streaming)** — `AgentService.stream()` and `EventSink` stream versioned lifecycle events (`EVENT_SCHEMA_VERSION = 1`) without raw LLM token deltas so `<think>` stripping, `output_schema`, and `postcondition` checks finish before delivery ([ADR 0003](./docs/adr/0003-verify-before-delivery.md)) |
| Deterministic ETL, triage, and batch pipelines with strict per-item cost ceilings and sync/async `postcondition` checks | **Schema-as-verification over `output_type=str` (no native `output_type=BaseModel`)** — `<think>`/`<reasoning>` blocks are stripped by the runtime, and strict JSON contracts are enforced via `output_schema` / `output_schemas` (populating `AgentResult.data` and canonicalizing `answer`) and optional `postcondition` / `PostconditionSpec` rather than native PydanticAI `output_type=BaseModel` |
| Large tool catalogs (dozens to thousands of tools) via hybrid BM25 `create_tool_search_toolset` | **`output_schema` and `postcondition` are skipped on `BUDGET_STEPS`** (and last-step budget overruns) — gate acceptance on `result.verified` or enable `AgentPolicy.fail_closed_on_budget=True` ([ADR 0003](./docs/adr/0003-verify-before-delivery.md)) |
| Security-sensitive deployments on OpenAI Responses API (`create_openai_responses_model`, `openai_store=False`) **or** self-hosted `/v1/chat/completions` gateways (`vLLM`, `Ollama`, `TGI`, `Mistral`, `OpenRouter` via `create_openai_chat_model`) | **Exclusive tools & single-run in-memory state** — parallel execution requires `concurrency_safe=True`; delegate durable multi-step workflows to an external orchestrator such as Temporal with host-scoped idempotency keys ([ADR 0004](./docs/adr/0004-external-durable-orchestration.md)) |

---

## Testing

From the repository root (via `uv`):

```bash
# Default suite: unit, contract (including SQLite crash-recovery & adversarial eval), ENOSPC/EIO fault-injection, property-based/stateful (Hypothesis), stress, and AST guards
uv run pytest

# Property-based, stateful (RuleBasedStateMachine), and fuzz invariant tests (Hypothesis) — included in default `uv run pytest`
uv run pytest -m invariant

# High-concurrency stress tests (semaphores, ToolConcurrencyGate, TraceWriter) — included in default `uv run pytest`
uv run pytest -m stress

# Opt-in benchmarks (ToolSearch scalability, runtime overhead vs. raw PydanticAI, and comparative adversarial eval) — excluded from default via `-m "not benchmark"`
uv run pytest -m benchmark -s

# FastAPI SSE integration tests (skipped by default without the `examples` dependency group)
uv run --group dev --group examples pytest tests/contract/test_streaming_fastapi.py
```

---

## License

This project is licensed under the [MIT License](./LICENSE).
The software is provided **"AS IS"**, without warranty of any kind, express or implied. The host application remains responsible for validating model outputs, external side effects, and configured billing tariffs.