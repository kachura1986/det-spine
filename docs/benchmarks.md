# Benchmarks

Reproducible runtime overhead, adversarial resilience, and tool-search scalability benchmarks for `det_spine` against raw `pydantic_ai.Agent`.

- [Measurement Passport & Reproduction](#measurement-passport--reproduction)
- [Runtime Overhead (`det_spine` vs. Raw PydanticAI)](#runtime-overhead-det_spine-vs-raw-pydanticai)
  - [Methodology](#methodology)
- [Adversarial Resilience Comparison](#adversarial-resilience-comparison)
- [Tool Search Scalability (`InMemoryBM25SearchBackend` & Hybrid Push)](#tool-search-scalability-inmemorybm25searchbackend--hybrid-push)

---

## Measurement Passport & Reproduction

Run the full opt-in benchmark suite from the repository root:

```bash
uv run --frozen pytest -m benchmark -s
```

Reference run environment:

| Parameter | Value |
| :--- | :--- |
| **`det_spine`** | `0.12.0` |
| **Python** | `3.12.13` |
| **OS** | `Windows 11 Pro 25H2` (`Windows-11-10.0.26200-SP0`, build `26200.7171`) |
| **CPU** | `AMD Ryzen 7 5700X` (8-Core, 3.40 GHz, `AMD64`) |
| **RAM** | `32 GB` |
| **Key Dependencies** | `pydantic-ai-slim==2.84.0`, `pydantic==2.14.4`, `openai==3.76.1`, `httpx2==2.18.2` |
| **Test Sources** | `tests/contract/test_overhead_benchmark.py`, `tests/tools/test_search_benchmark.py` |

---

## Runtime Overhead (`det_spine` vs. Raw PydanticAI)

Zero-I/O `FunctionModel` measurements (`[bench-overhead]`) comparing raw `pydantic_ai.Agent` against `det_spine` with tracing disabled, asynchronous `TraceWriter`, and `AgentService.stream()` + `TraceWriter`:

| Profile | Mode | p50 ms/step | p95 ms/step | Overhead vs. Raw (p50 ms/step) | Peak KB/run |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `single_step` | `raw_pydantic_ai` | 2.900 | 3.277 | baseline | 153.6 |
| `single_step` | `det_spine (no trace)` | 3.475 | 3.644 | +0.574 | 308.2 |
| `single_step` | `det_spine (TraceWriter)` | 4.230 | 4.611 | +1.329 | 340.8 |
| `single_step` | `det_spine (stream + TraceWriter)` | 4.232 | 4.579 | +1.332 | 196.3 |
| `multi_step_4` | `raw_pydantic_ai` | 2.826 | 3.003 | baseline | 192.9 |
| `multi_step_4` | `det_spine (no trace)` | 3.674 | 3.789 | +0.848 | 626.3 |
| `multi_step_4` | `det_spine (TraceWriter)` | 4.467 | 4.621 | +1.640 | 577.2 |
| `multi_step_4` | `det_spine (stream + TraceWriter)` | 4.352 | 4.471 | +1.526 | 279.6 |

### Methodology

- **Zero-I/O model stub:** Both raw `Agent` and `det_spine` run against an in-process `FunctionModel` so network latency and LLM inference time are excluded, isolating pure runtime overhead.
- **Profiles & sampling:**
  - `single_step` (`5` warmup / `50` timed iterations): 1 LLM step, no tools, no `postcondition`.
  - `multi_step_4` (`3` warmup / `30` timed iterations): 4 LLM steps (2 tool calls, 1 rejected draft + `postcondition` retry, 1 verified answer) over a 21-message initial dialog. Note that raw `Agent` passes all 21 messages untouched on every step, whereas `det_spine` trims the context window to `ContextLimits(max_messages=8)`, computes Zero-PII trace digests (`window_hash`, `system_hash`, `args_hash`), and enforces budget/policy checks on every step.
- **Separate memory pass (`tracemalloc`):** Peak traced allocation per run (`Peak KB/run`) is measured in a separate pass of `min(15, iterations)` runs after `gc.collect()` so `tracemalloc` hooks do not inflate wall-clock latency. In `stream + TraceWriter`, peak traced memory per run is lower than in `no trace` / `TraceWriter` because the background writer thread is already warmed and streaming consumes events incrementally.
- **Real-world context:** Adding `+0.57–1.64 ms/step` is negligible next to typical LLM response latencies (`300–3,000+ ms/step`).

---

## Adversarial Resilience Comparison

Deterministic outcomes (`[bench-eval]`) comparing raw `pydantic_ai.Agent` (`UsageLimits(request_limit=15)` for the loop case, `request_limit=2` for fan-out) against `det_spine` (`repeat_limit=2`, `max_tool_calls_per_step=4`, `truncation_limit=1`, `provider="openai"`). These outcomes are hardware-independent:

| Adversarial Scenario | Raw PydanticAI | `det_spine` |
| :--- | :--- | :--- |
| Infinite tool loop | `UsageLimitExceeded` (15 tool calls) | `repeated_action` (3 steps, 2 tool calls) |
| Fan-out bomb (12 calls/step) | `UsageLimitExceeded` (24 tool calls) | `no_progress` (3 steps, 0 tool calls) |
| Truncation + unclosed `<think>` | returned unstripped `<think>` | recovered (`done_unverified`, 2 steps, clean output) |
| Transient HTTP 429 | `ModelHTTPError` (0% recovery) | recovered (`done_unverified`, 2 steps) |
| Quota 429 / `ReadTimeout` | unhandled (`ModelHTTPError` / `ReadTimeout`) | fail-fast 0 retries (`llm_error` / `llm_timeout`) |
| Malformed tool envelope | `ToolRetriesExceeded` | `llm_error` (1 step, 0 tool calls) |

---

## Tool Search Scalability (`InMemoryBM25SearchBackend` & Hybrid Push)

Measured via `tests/tools/test_search_benchmark.py` on synthetic catalogs of `100`, `1,000`, and `10,000` tools using 8 multilingual lexical queries (English, German `ß`/`ss` casefolding and umlauts, and `snake_case` splitting). Anchor tools are placed at the **tail** of the catalog so early-index tie-breaking cannot skew recall.

### BM25 Indexing, Memory, Latency & Recall (`[bench-bm25]`)

| Catalog Size | Index Time (ms) | Index Memory (MB) | Peak Memory (MB) | Search p50 (ms) | Search p95 (ms) | Recall@1 | Recall@3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100` | 21.37 | 0.41 | 0.43 | 0.217 | 0.243 | 1.00 | 1.00 |
| `1,000` | 213.46 | 4.05 | 4.21 | 2.073 | 2.464 | 1.00 | 1.00 |
| `10,000` | 2,421.44 | 41.54 | 42.62 | 23.106 | 25.133 | 1.00 | 1.00 |

### Hybrid Push Memoization (`[bench-hybrid]`)

In hybrid mode (`create_tool_search_toolset(..., preselect_top_k=3)`), step 1 runs a cold Push lookup while steps `2..10` within the same run hit the bounded per-toolset LRU cache (`(run_id, sha256(query))`):

| Catalog Size | Cold Step 1 (ms) | Cached Steps 2..10 p50 (ms) | Cached Steps 2..10 p95 (ms) | Speedup | Backend Calls |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `100` | 0.481 | 0.0027 | 0.0087 | 178.0x | 1 / 10 |
| `1,000` | 3.441 | 0.0026 | 0.0072 | 1,323.3x | 1 / 10 |
| `10,000` | 34.499 | 0.0028 | 0.0170 | 12,321.2x | 1 / 10 |