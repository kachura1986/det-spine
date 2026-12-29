# ADR 0005: PydanticAI Integration Contract

**Status:** Accepted

## Context

`det_spine` delegates LLM request execution and tool-calling loops to
`pydantic-ai-slim[openai]` while enforcing its own deterministic guarantees:
four-axis run budgets, financially safe retries, Zero-PII JSONL tracing,
verify-before-delivery postconditions, and concurrency-gated tool execution.

Because `pydantic_ai` evolves independently and exposes both public extension
points (`WrapperModel`, `WrapperToolset`, `FunctionToolset`, `RunContext`,
`UsageLimits`) and internal `Agent` state, coupling to `pydantic_ai` without an
explicit architectural boundary would risk:

1. Leaking SDK imports into core domain, tracing, tool, or service modules.
2. Allowing PydanticAI's built-in retry caps or `UsageLimits` to preempt
   `det_spine`'s `Budget` and `AgentPolicy` termination semantics.
3. Silently accepting unmanaged `@agent.tool` or `@agent.output_validator` hooks
   on externally constructed `Agent` instances, bypassing `ToolRegistry`,
   `failed_actions`, `repeat_limit`, and Zero-PII tracing.
4. Silent breakage when a new `pydantic-ai-slim` release renames or restructures
   private attributes inspected by the runtime.

## Decision

`det_spine` isolates all `pydantic_ai` integration behind an explicit runtime
boundary with deterministic precedence rules, an explicit version compatibility
envelope, a two-layer canary defense, and an upstream-PR plan to eliminate
private workarounds:

1. **Strict layer isolation and lazy loading.**
   - `pydantic_ai` imports are permitted **only** inside `det_spine/runtime/`
     (enforced by `RUNTIME_ONLY_PACKAGES` and `LAYER_ISOLATION_RULES` in
     `tests/test_architecture.py`).
   - Top-level `det_spine` exports (`PydanticAgentRunner`,
     `build_pydantic_runner`, `create_openai_chat_model`,
     `create_openai_responses_model`) are loaded lazily via
     `det_spine.__getattr__` so `import det_spine` does not eagerly import
     `pydantic_ai`, `openai`, or `httpx2`.

2. **Singleton `Agent` with per-run isolated state.**
   - A single `pydantic_ai.Agent` is constructed once per configured agent at
     composition time (`build_pydantic_runner`) and shared safely across
     concurrent runs.
   - All mutable per-run state (budget, trace, progress counters, tool gate,
     per-fingerprint locks, event sink, per-run binary hash cache, and per-run
     `tool_trim_cache`) lives in a fresh `PydanticRunDeps` instance passed via
     `deps=...`, while per-step budgeting, retries, and tracing run inside a
     per-run `InstrumentedModel(WrapperModel)`. Because `pydantic_ai` retains
     untrimmed `ModelMessage` history across steps inside `Agent.run()`,
     `tool_trim_cache` memoizes oversized string `ToolReturnPart` truncation
     results per run (keyed by `(id(raw_str), limit)` with strong-reference
     identity checks) so subsequent steps reuse the trimmed payload in O(1)
     without re-running `json.loads`.
   - System instructions are attached to the latest `ModelRequest` via
     `ensure_system_instructions(..., force=True)` without mutating
     `system_hash` on regular steps (the one-shot 80% `soft_warning()` is
     injected as a trailing `[observation]` `UserPromptPart`).
   - Post-`max_steps` synthesis (`finalize_after_max_steps`) invokes
     `base_model.request(...)` directly outside `agent.run(...)` with tools
     disabled (`function_tools=[]`), closing any orphaned `ToolCallPart` with
     synthetic `ToolReturnPart` entries beforehand to preserve provider
     call/output pairing.

3. **`Budget` and `AgentPolicy` authority over SDK limits.**
   - Dynamic per-run tool and output retry quotas are sized via
     `_compute_retry_limits()` (`tools = max(max_steps * repeat_limit + 2, 8)`,
     `output = max_steps + 1`) and passed to `agent.run(..., retries=...)`,
     while `UsageLimits` is configured as a defense-in-depth ceiling
     (`request_limit = max_steps * (max_retries + 1) + 3`,
     `total_tokens_limit = None`). Because the singleton `FunctionToolset`'s
     static `max_retries` overrides per-run `agent.run(..., retries={'tools': ...})`
     and would otherwise cap runs whose per-run `budget_limits.max_steps`
     exceeds the startup default, `build_pydantic_runner()` constructs
     `FunctionToolset` with a high static safety ceiling
     (`max(tool_retries, _TOOLSET_MAX_RETRIES_CEILING)`) while authoritative
     step and anti-loop enforcement stays in `Budget`
     (`task.budget_limits.max_steps`) and `_preflight_tool_call`
     (`action_counts[fp] > policy.repeat_limit`). Together, these ensure
     `Budget` and `AgentPolicy` remain the sole owners of `BUDGET_STEPS`,
     `BUDGET_TOKENS`, `BUDGET_COST`, `BUDGET_TIME`, `NO_PROGRESS`,
     `OUTPUT_TRUNCATED`, `CONTENT_FILTER`, and `REPEATED_ACTION`.
   - Empty, incomplete, and fan-out-exceeded replies are converted into a
     flagged placeholder (`_discarded_model_response`, using
     `_DISCARDED_RESPONSE_SENTINEL` and `provider_details`) that forces
     `validate_output()` (`ModelRetry`) while being filtered out of canonical
     history and subsequent model requests.
   - Tool failures route to native PydanticAI signals: retryable errors raise
     `ModelRetry`, while non-retryable errors cache in `failed_actions` and
     raise `ToolFailed`.
   - `BaseExceptionGroup` raised from parallel tool batches is unwrapped by
     `_extract_expected_from_group()` using `_TERMINATION_REASON_PRIORITY` as
     the single source of truth for racing abort precedence.

4. **Fail-fast validation of externally constructed `Agent` instances.**
   - `PydanticAgentRunner.__init__()` validates runner settings before calling
     `ensure_agent_configured(agent)`, which marks configured instances via a
     per-instance `_det_spine_configured` attribute (immune to GC `id()` reuse).
   - `_validate_external_agent(agent)` rejects external `Agent` instances that
     carry custom `_output_validators` (directing callers to
     `Task.postcondition` / `Task.output_schema`) or unmanaged tools/toolsets
     lacking the `_det_spine_toolset` marker (directing callers to
     `ToolRegistry` and `build_pydantic_runner`).
   - External `PydanticAgentRunner(agent)` instances constructed outside
     `build_pydantic_runner()` leave `base_tool_schema_chars` and
     `dynamic_pool_schema_chars` as `None`, causing `AgentService.estimate()`
     to record `'tool_schema_chars_unavailable_for_external_runner'` in
     `PreflightEstimate.assumptions`.

5. **Tested version range, inventory of upstream touchpoints, and canary defense.**
   - **Verified compatibility range:** `pyproject.toml` declares
     `pydantic-ai-slim[openai]>=2.73.0,<3.0.0`, pinned to the exact tested
     baseline in `uv.lock` for deterministic CI (`lint-and-typecheck`, `test`,
     and `package-smoke`) and continuously tested against the latest `2.x`
     release in the nightly `canary-upstream` workflow.
   - **Inventory of private and coupling-sensitive touchpoints** in
     `det_spine/runtime/` (plus one import-free runtime-type check in
     `det_spine/domain/`):
     - `Agent`: `_output_validators`, `_function_toolset`, `_user_toolsets`,
       `_dynamic_toolsets`, `_cap_toolsets` (inspected in
       `det_spine/runtime/instrumentation.py`).
     - `WrapperModel`: `_settings` and `wrapped` (read directly in
       `det_spine/runtime/models.py` for cycle-safe unwrapping without
       triggering recursive `WrapperModel.settings` / `WrapperModel.model_name`
       delegation).
     - `_DISCARDED_RESPONSE_SENTINEL` (`TextPart` text payload in
       `det_spine/runtime/instrumentation.py`) paired with
       `_DISCARDED_RESPONSE_FLAG` (`ModelResponse.provider_details` metadata
       key in `det_spine/runtime/_internal.py`, inspected in
       `det_spine/runtime/history/adaptation.py` and
       `det_spine/runtime/output.py` to force `output_validator` retry on
       empty/incomplete/fan-out responses and block sentinel leaks).
     - `RunContext.messages`: inspected in `validate_output()`
       (`det_spine/runtime/output.py`) under the assumption that `ctx.messages`
       is non-empty during output validation and that `ctx.messages[-1]` is the
       just-received `ModelResponse` checked via `is_discarded_model_response()`
       for `discarded_response_leak`. When `ctx.messages` is absent or empty,
       the guard degrades best-effort fail-open (covered by
       `test_run_context_messages_latest_response_in_output_validator_canary`
       in `tests/runtime/test_external_agent.py`).
     - `RetryFeedbackPart` and `RetryInfo` (`pydantic_ai.messages`, used in
       `det_spine/runtime/finalizer.py` to attach pending postcondition
       observations to the trailing active turn and in
       `det_spine/runtime/history/adaptation.py` to detect output-validation
       retries).
     - `capture_run_messages` (context manager in `det_spine/runtime/runner.py`
       capturing in-flight `ModelMessage` history for `finalize_after_max_steps`
       and final `history_len` accounting).
     - `ToolDefinition`: dataclass field `strict` (set in
       `det_spine/runtime/toolset.py`).
     - `WrapperToolset`: subclassed by `_SpineDynamicToolset` (registered in
       `Agent._user_toolsets` with `_det_spine_toolset = True`).
     - `pydantic_ai.exceptions`: `ModelConnectionError`,
       `ModelQuotaExceededError`, and `ModelRateLimitError` (imported directly
       in `det_spine/runtime/errors.py`, relying on `ModelAPIError` inheritance,
       constructor signatures, and `phase`, `in_stream`, `provider_error_code`,
       and `provider_error_type` attributes).
     - `ImageUrl` / `BinaryContent` module check and `vendor_metadata` cloning
       in `det_spine/domain/_snapshot.py` (`cls.__module__.startswith('pydantic_ai.')`
       without importing `pydantic_ai`, shared by `validate_initial_messages()`,
       `snapshot_initial_messages_async()`, `stage_initial_messages()`, and
       `project_initial_messages_for_sizing()`); note that while `ImageUrlLike`
       and `BinaryContentLike` in `det_spine/domain/types.py` are structural
       `Protocol` types for static typing, the runtime accepts only native
       `pydantic_ai.messages.ImageUrl` / `BinaryContent` instances and
       OpenAI-style mappings.
   - **Two-layer canary defense:**
     - **Unit canary tests** across `tests/runtime/test_external_agent.py`
       (`test_private_agent_attrs_contract`,
       `test_spine_dynamic_toolset_wrapper_contract_with_validate_external_agent`,
       and `test_run_context_messages_latest_response_in_output_validator_canary`),
       `tests/runtime/test_models.py`
       (`test_private_wrapper_model_settings_contract`),
       `tests/runtime/test_toolset.py`
       (`test_tool_definition_strict_canary_and_make_tool_prepare_contract` and
       `test_function_toolset_max_retries_does_not_cap_per_run_budget_override_canary`),
       and `tests/runtime/test_errors.py`
       (`test_pydantic_exception_contracts_canary`, verifying
       `ModelConnectionError`, `ModelQuotaExceededError`, and
       `ModelRateLimitError` inheritance, constructor parameters, and attributes
       in `pydantic_ai.exceptions`).
     - **Nightly upstream CI job** (`canary-upstream` in
       `.github/workflows/ci.yml`) upgrading `pydantic-ai-slim`, `openai`, and
       `httpx2` within their declared semver bounds and running the full test
       suite.

6. **Upstream-PR plan (goal: remove the sentinel hack and private accessors).**
   The private touchpoints above are treated as temporary integration debt, not
   permanent architecture. Planned upstream contributions to `pydantic-ai`:
   - **Native discard/retry semantics:** allow a `WrapperModel` or
     pre-output hook to discard an incomplete, empty, or fan-out-exceeded
     `ModelResponse` and trigger `ModelRetry` directly without injecting
     `_DISCARDED_RESPONSE_SENTINEL` into `TextPart` and filtering it back out
     via `provider_details`.
   - **First-class pre-request / history-trimming hook:** expose a supported
     hook for per-step message trimming and schema-budget inspection ahead of
     `Model.request()`.
   - **Public cycle-safe wrapper settings accessor:** expose a non-recursive
     accessor on `WrapperModel` so `resolve_model_settings()` no longer reads
     private `_settings`.

## Consequences

- **Clean core architecture:** Domain, context, tools, tracing, providers, and
  service layers remain completely decoupled from `pydantic_ai` and testable
  without loading the runtime SDK.
- **Fail-fast upgrade detection:** Breaking upstream changes in `pydantic_ai`
  internals fail loudly in unit canaries and nightly CI rather than silently
  disabling external-agent validation or schema strictness.
- **Explicit maintenance surface:** Any upgrade of `pydantic-ai-slim` that
  touches the listed private attributes requires updating the adapter in
  `det_spine/runtime/` and keeping all canary tests in
  `tests/runtime/test_external_agent.py`, `tests/runtime/test_models.py`,
  `tests/runtime/test_toolset.py`, and `tests/runtime/test_errors.py` green
  until the upstream-PR plan retires those workarounds.