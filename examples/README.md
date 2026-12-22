# `det_spine` Examples

Self-contained runnable scenarios covering `det_spine` from basic tool-less classification to NL2SQL with dynamic `postcondition` verification, PII-minimized trace auditing, YAML multi-agent composition, hybrid Push + Pull dynamic tool search, FastAPI HTTP & SSE integration, cancellation-safe idempotent side effects, and local decision-model verification via Ollama.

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

> **Note on endpoints:** The scripts below use `create_openai_responses_model` (`/v1/responses`, which sends `store=False`). For endpoints that only expose `/v1/chat/completions` (e.g. vLLM, Ollama, TGI, Mistral, or OpenRouter Chat Completions), swap the factory to `create_openai_chat_model(m, client=client)` — see [Providers, Retries & Fail-Closed Guardrails](../docs/manual.md#providers-retries--fail-closed-guardrails).
>
> **Note on FastAPI example (`07`):** `det_spine` stays transport-agnostic and does not depend on `fastapi` or `uvicorn`. Run example `07` with on-the-fly dependencies via `uv run --with fastapi --with uvicorn python examples/07_fastapi_integration.py` or install `fastapi` and `uvicorn` in your environment.
>
> **Note on local decision-model example (`09`):** Requires Ollama `0.40.4+` running locally (`ollama pull aminroudaki/decisio-gemma`). Uses the core `httpx2` dependency (`PostconditionSpec` over `http://localhost:11434/v1/systemone`). For a fully local Zero-PII contour, run the primary agent via Ollama as well (`AGENT_API_MODE=chat OPENAI_BASE_URL=http://localhost:11434/v1`).

---

## Examples Navigator

Run commands below assume the repository root as the working directory.

| File | What It Demonstrates | Key `det_spine` Mechanisms | Run |
| :--- | :--- | :--- | :--- |
| [`01_classification.py`](./01_classification.py) | Strict JSON ticket classification without tools, batch concurrency, and prompt-injection resilience | `AgentConfig(tools=())`, `postcondition`, `result.verified`, `[observation]` self-correction, `max_concurrent_runs` | `uv run python examples/01_classification.py` |
| [`02_tools_resilience.py`](./02_tools_resilience.py) | Order support with strict arg validation, large output truncation, transient 429 retry hints, and broken APIs | `ToolRegistry`, `ValidationError` hints, `max_output_chars`, `Retry-After` (429), `failed_actions`, `REPEATED_ACTION` | `uv run python examples/02_tools_resilience.py` |
| [`03_budget_finalization.py`](./03_budget_finalization.py) | Research agent with strict step limits and graceful degradation when budget runs out | `BudgetLimits`, 80% `soft_warning()`, `Finalization.LLM`, `Finalization.FALLBACK` (`last_tool_ok`) | `uv run python examples/03_budget_finalization.py` |
| [`04_nl2sql_and_zero_pii_trace.py`](./04_nl2sql_and_zero_pii_trace.py) | Read-only NL2SQL analyst with grounded-number verification and disk PII-minimized trace audit | Guardrails in `args_model`, per-run `service.run(..., postcondition=...)`, `result.verified`, `TraceWriter`, `args_hash` / `args_keys` | `uv run python examples/04_nl2sql_and_zero_pii_trace.py` |
| [`05_yaml_multi_agent.py`](./05_yaml_multi_agent.py) (+ [`agents.yaml`](./agents.yaml)) | Multi-agent composition from YAML and multi-turn conversation history (`user` + `assistant`) | `build_agent_services_from_yaml`, shared `postconditions` catalog, multi-turn `messages` | `uv run python examples/05_yaml_multi_agent.py` |
| [`06_dynamic_tool_search.py`](./06_dynamic_tool_search.py) | Hybrid Push + Pull dynamic tool search across 25 enterprise entity tools with fallback resilience and PII-minimized trace audit | `create_tool_search_toolset`, `InMemoryBM25SearchBackend`, `ToolContext`, `concurrency_safe`, `toolset_resolve_error` | `uv run python examples/06_dynamic_tool_search.py` |
| [`07_fastapi_integration.py`](./07_fastapi_integration.py) | HTTP & `/chat/stream` SSE embedding with FastAPI `lifespan`, client-disconnect cancellation, `run_id` log/header correlation, tenant metadata, and `503` backpressure | `AgentService.stream()`, `AgentEvent`, `RunIdLogFilter`, `get_current_run_id`, `AgentQueueTimeoutError`, `ToolContext`, `Tool(strict=True)` | `uv run --with fastapi --with uvicorn python examples/07_fastapi_integration.py` |
| [`08_idempotent_side_effects.py`](./08_idempotent_side_effects.py) | Cancellation-safe, idempotent mutating tools: timeout after upstream commit + retry, business conflict, and mid-flight SSE disconnect recovery | `concurrency_safe=False`, `takes_context=True`, `Tool(strict=True)`, `ToolDomainError`, `failed_actions`, `AgentService.stream()`, `asyncio.CancelledError` | `uv run python examples/08_idempotent_side_effects.py` |
| [`09_decisio_gemma_postcondition.py`](./09_decisio_gemma_postcondition.py) | Read-only NL2SQL analyst with a local async decision-model verifier (`decisio-gemma` via Ollama `/v1/systemone`) composed over deterministic checks | Async `PostconditionSpec(timeout_seconds=...)`, `httpx2.AsyncClient`, `create_openai_chat_model` / `create_openai_responses_model`, `TraceWriter` | `uv run python examples/09_decisio_gemma_postcondition.py` |

For JSONL trace fields, `TraceWriter` limits, and production `TerminationReason` / exception routing guidelines, see [JSONL Trace Anatomy & `TraceWriter` Limits](../docs/manual.md#jsonl-trace-anatomy--tracewriter-limits) and [Routing Outcomes in Production](../docs/manual.md#routing-outcomes-in-production).