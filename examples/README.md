# `det_spine` Examples

Self-contained runnable scenarios covering `det_spine` from basic tool-less classification to NL2SQL with dynamic `postcondition` verification, PII-minimized trace auditing, YAML multi-agent composition, hybrid Push + Pull dynamic tool search, FastAPI HTTP & SSE integration, cancellation-safe idempotent side effects, local decision-model verification via Ollama, multi-model consilium routing, concurrent citation grounding, durable SQLite batch orchestration with token-density calibration, multimodal VLM infostyle QC, large category taxonomy search with interactive SSE moderation, Temporal Activity worker embedding, and structured output with zero-I/O pre-flight estimation.

## Installation & Environment Variables

Install the package from the repository root (via `uv` or `pip`):

```bash
uv sync --all-groups
# or: pip install -e .
```

Set the required environment variables before running any example:

```bash
export OPENAI_API_KEY="sk-..."                      # required
export MODEL_NAME="gpt-4o-mini"                     # required
export OPENAI_BASE_URL="https://api.openai.com/v1"  # optional (Responses API-compatible)
```

> **Note on endpoints:** The scripts below use `create_openai_responses_model` (`/v1/responses`, which sends `store=False`), except example `10` which uses `create_openai_chat_model` directly and examples `09`, `11`–`16` which also support `AGENT_API_MODE=chat`. For endpoints that only expose `/v1/chat/completions` (e.g. vLLM, Ollama, TGI, Mistral, or OpenRouter Chat Completions), swap the factory to `create_openai_chat_model(m, client=client)` — see [Providers, Retries & Fail-Closed Guardrails](../docs/manual.md#providers-retries--fail-closed-guardrails).
>
> **Note on FastAPI example (`07`):** `det_spine` stays transport-agnostic and does not depend on `fastapi` or `uvicorn`. Run example `07` with on-the-fly dependencies via `uv run --with fastapi --with uvicorn python examples/07_fastapi_integration.py` or install `fastapi` and `uvicorn` in your environment.
>
> **Note on local decision-model example (`09`):** Requires Ollama `0.40.4+` running locally (`ollama pull aminroudaki/decisio-gemma`). Uses the core `httpx2` dependency (`PostconditionSpec` over `http://localhost:11434/v1/systemone`). For a fully local Zero-PII contour, run the primary agent via Ollama as well (`AGENT_API_MODE=chat OPENAI_BASE_URL=http://localhost:11434/v1`).
>
> **Note on Temporal example (`15`):** `det_spine` stays orchestrator-agnostic and does not depend on `temporalio` ([ADR 0004](../docs/adr/0004-external-durable-orchestration.md)). Run example `15` on a local `WorkflowEnvironment` with `uv run --with temporalio python examples/15_temporal_activity_worker.py`.

---

## Examples Navigator

Run commands below assume the repository root as the working directory.

| File | What It Demonstrates | Key `det_spine` Mechanisms | Run |
| :--- | :--- | :--- | :--- |
| [`01_classification.py`](./01_classification.py) | Strict JSON ticket classification without tools, batch concurrency, and prompt-injection resilience | `AgentConfig(tools=())`, `output_schemas` catalog, `result.data`, `[observation]` self-correction, `max_concurrent_runs` | `uv run python examples/01_classification.py` |
| [`02_tools_resilience.py`](./02_tools_resilience.py) | Order support with strict arg validation, large output truncation, transient 429 retry hints, and broken APIs | `ToolRegistry`, `ValidationError` hints, `max_output_chars`, `Retry-After` (429), `failed_actions`, `REPEATED_ACTION` | `uv run python examples/02_tools_resilience.py` |
| [`03_budget_finalization.py`](./03_budget_finalization.py) | Research agent with strict step limits and graceful degradation when budget runs out | `BudgetLimits`, 80% `soft_warning()`, `Finalization.LLM`, `Finalization.FALLBACK` (`last_tool_ok`) | `uv run python examples/03_budget_finalization.py` |
| [`04_nl2sql_and_zero_pii_trace.py`](./04_nl2sql_and_zero_pii_trace.py) | Read-only NL2SQL analyst with grounded-number verification and disk PII-minimized trace audit | Guardrails in `args_model`, per-run `service.run(..., postcondition=...)`, `result.verified`, `TraceWriter`, `args_hash` / `args_keys` | `uv run python examples/04_nl2sql_and_zero_pii_trace.py` |
| [`05_yaml_multi_agent.py`](./05_yaml_multi_agent.py) (+ [`05_agents.yaml`](./05_agents.yaml)) | Multi-agent composition from YAML and multi-turn conversation history (`user` + `assistant`) | `build_agent_services_from_yaml`, shared `postconditions` catalog, multi-turn `messages` | `uv run python examples/05_yaml_multi_agent.py` |
| [`06_dynamic_tool_search.py`](./06_dynamic_tool_search.py) | Hybrid Push + Pull dynamic tool search across 25 enterprise entity tools with fallback resilience and PII-minimized trace audit | `create_tool_search_toolset`, `InMemoryBM25SearchBackend`, `ToolContext`, `concurrency_safe`, `toolset_resolve_error` | `uv run python examples/06_dynamic_tool_search.py` |
| [`07_fastapi_integration.py`](./07_fastapi_integration.py) | HTTP & `/chat/stream` SSE embedding with FastAPI `lifespan`, client-disconnect cancellation, `run_id` log/header correlation, tenant metadata, and `503` backpressure | `AgentService.stream()`, `AgentEvent`, `RunIdLogFilter`, `get_current_run_id`, `AgentQueueTimeoutError`, `ToolContext`, `Tool(strict=True)` | `uv run --with fastapi --with uvicorn python examples/07_fastapi_integration.py` |
| [`08_idempotent_side_effects.py`](./08_idempotent_side_effects.py) | Cancellation-safe, idempotent mutating tools: timeout after upstream commit + retry, business conflict, and mid-flight SSE disconnect recovery | `concurrency_safe=False`, `takes_context=True`, `Tool(strict=True)`, `ToolDomainError`, `failed_actions`, `AgentService.stream()`, `asyncio.CancelledError` | `uv run python examples/08_idempotent_side_effects.py` |
| [`09_decisio_gemma_postcondition.py`](./09_decisio_gemma_postcondition.py) | Read-only NL2SQL analyst with a local async decision-model verifier (`decisio-gemma` via Ollama `/v1/systemone`) composed over deterministic checks | Async `PostconditionSpec(timeout_seconds=...)`, `httpx2.AsyncClient`, `create_openai_chat_model` / `create_openai_responses_model`, `TraceWriter` | `uv run python examples/09_decisio_gemma_postcondition.py` |
| [`10_multi_model_consilium.py`](./10_multi_model_consilium.py) (+ [`10_consilium.yaml`](./10_consilium.yaml)) | Cascading multi-family LLM consilium with prefix routing, RUB tariffs, convergence scoring, and GREEN/YELLOW/RED traffic-light routing | `build_agent_services_from_yaml`, `create_openai_chat_model(..., profile=...)`, `agent_semaphores`, `strict_usage=True`, `TariffRates` | `uv run python examples/10_multi_model_consilium.py` |
| [`11_concurrent_citation_grounding.py`](./11_concurrent_citation_grounding.py) | Concurrent series-passport extraction with sibling-SKU protection, per-run evidence buffers, `(sku, value, verbatim_quote)` verification, and moderation escalation | `max_concurrent_runs`, `get_current_run_id()`, `RunStartedEvent`, `postcondition_limit=2`, `POSTCONDITION_FAILED` candidate preservation | `uv run python examples/11_concurrent_citation_grounding.py` |
| [`12_durable_batch_and_token_calculator.py`](./12_durable_batch_and_token_calculator.py) | Durable SQLite batch worker (`ADR 0004`), exhaustive 15-`TerminationReason` routing, unbounded batch tracing, and automatic `chars_per_token` + next-batch cost forecast | `TerminationReason` (all 15), `TraceWriter(..., max_files=None)`, `TRACE_SCHEMA_VERSION`, `det_spine.tracing.calibrate_chars_per_token`, `TariffRates.calculate_cost()` | `uv run python examples/12_durable_batch_and_token_calculator.py` |
| [`13_multimodal_media_and_infostyle_qc.py`](./13_multimodal_media_and_infostyle_qc.py) | Multimodal VLM photo inspection with zero-copy `BinaryContent`, `max_attachment_bytes` pre-flight rejection, and single-pass infostyle copy QC | `BinaryContent(data=bytes)`, `ContextLimits.max_attachment_bytes`, synchronous infostyle `postcondition` (with/without spaces, `; `, non-duplication) | `uv run python examples/13_multimodal_media_and_infostyle_qc.py` |
| [`14_taxonomy_search_and_moderation_sse.py`](./14_taxonomy_search_and_moderation_sse.py) | 1,200-attribute category taxonomy via hybrid BM25 search (`tool_schema_chars` compaction), interactive portal isolation from batch load, and versioned SSE streaming | `create_tool_search_toolset`, `InMemoryBM25SearchBackend`, `agent_semaphores`, `AgentService.stream()`, `EVENT_SCHEMA_VERSION` | `uv run python examples/14_taxonomy_search_and_moderation_sse.py` |
| [`15_temporal_activity_worker.py`](./15_temporal_activity_worker.py) | Reference embedding of `AgentService.run()` inside a Temporal Activity on local `WorkflowEnvironment` with idempotent side effects and split retry policies | `AgentService.run(..., metadata=...)`, `ToolContext`, `AgentQueueTimeoutError`, `TerminationReason` -> Temporal `ApplicationError` mapping | `uv run --with temporalio python examples/15_temporal_activity_worker.py` |
| [`16_structured_output_and_preflight.py`](./16_structured_output_and_preflight.py) | In-memory config parsing, structured output + domain postcondition, per-run `budget_limits`, zero-I/O `service.estimate()` parity (static, dynamic baseline, overflow gate), and offline trace calibration | `parse_agent_configs`, `output_schema`, `result.data`, `AgentService.estimate()`, `PreflightEstimate`, `budget_limits` override, `calibrate_chars_per_token` | `uv run python examples/16_structured_output_and_preflight.py` |

For JSONL trace fields, `TraceWriter` limits, and production `TerminationReason` / exception routing guidelines, see [JSONL Trace Anatomy & `TraceWriter` Limits](../docs/manual.md#jsonl-trace-anatomy--tracewriter-limits) and [Routing Outcomes in Production](../docs/manual.md#routing-outcomes-in-production).