# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.12.1] - 2026-12-30

### Added
- **Reference examples `17`–`21` (`examples/`):**
  - `17_zero_key_custom_runner_and_ci_eval.py` — offline, zero-API-key custom `StreamingAgentRunner` and CI eval with `sys.modules` zero-SDK isolation.
  - `18_stateful_plan_chat.py` — multi-turn dialog backed by an external versioned `SessionStore` (ADR 0004) with optimistic-lock retries and store-grounded `output_schema` + `postcondition`.
  - `19_prompt_injection_isolation.py` — two-contour privilege isolation (`untrusted_reader` → Python gateway → `privileged_executor`) plus deterministic security drills (`UNKNOWN_TOOL`, fan-out cutoff, `CONTENT_FILTER`).
  - `20_human_in_the_loop_approval.py` — `Draft → Approve (HMAC-SHA256) → Execute` workflow with out-of-band `metadata` injection and idempotent payout deduplication.
  - `21_multimodal_document_reconciliation.py` — multimodal VLM invoice reconciliation using `BinaryContent`, exact `Decimal` `output_schema`, and `fail_closed_on_budget=True`.
- **Benchmarks report, ADR index & env template:** added `docs/benchmarks.md` (reproducible overhead, adversarial eval, and BM25/hybrid tool-search scaling tables via `uv run --frozen pytest -m benchmark -s`), `docs/adr/README.md` (ADR 0001–0005 index), and root `.env.example` (included in `sdist`).

### Changed
- **Examples alignment (`examples/`):** migrated `10`–`13` from manual JSON parsing inside `postcondition` to declarative `output_schema` / `output_schemas` and `result.data`, standardized headers across `01`–`21`, and removed private-symbol references.
- **Docs & packaging (`README.md`, `docs/`, `CONTRIBUTING.md`, `examples/README.md`, `pyproject.toml`):** added the `Raw PydanticAI vs. det_spine` comparison table and live badges in `README.md`, aligned `PII-minimized / pseudonymized` wording (ADR 0002), documented `aminroudaki/decisio-gemma` tags/resources in `docs/manual.md`, standardized 3-tier docstring and single-backtick markup conventions, aligned package metadata on `runtime`, and bumped version to `0.12.1`.
- **In-code hygiene (`src/det_spine/`):** switched internal imports in `providers/errors.py`, `providers/openai.py`, and `runtime/errors.py` to package-relative form and synchronized RST-free `Field(description=...)` text and docstrings without altering runtime logic.

## [0.12.0] - 2026-12-29

### Added
- **Declarative structured output (`det_spine.domain.postcondition`, `det_spine.domain.result`, `det_spine.domain.task`, `det_spine.config`, `det_spine.builder`, `det_spine.service`, `det_spine.runtime.*`):**
  - Added `validate_output_schema()` in `det_spine.domain` (`det_spine.domain.__all__`, intentionally omitted from root `det_spine.__all__`), validating concrete `pydantic.BaseModel` subclasses fail-fast (requiring an object JSON Schema root in both validation and serialization modes and recursively rejecting unordered `set` / `frozenset` fields for deterministic JSON canonicalization and `window_hash`).
  - Added fail-closed structured JSON verification over `output_type=str` (preserving zero new private PydanticAI touchpoints per ADR 0005): strips reasoning tags, unwraps at most one outer ```` ```json ```` / ```` ``` ```` fence only when wrapping the entire text (no prose extraction), rejects non-finite `float` / `Decimal` values (`NaN`, `Infinity`, `-Infinity`), canonicalizes `AgentResult.answer` via `json.dumps(..., sort_keys=True, ensure_ascii=False, allow_nan=False)`, and populates `AgentResult.data` only when `verified is True` and `reason is TerminationReason.DONE` (enforcing `data is not None ==> verified is True`).
  - Added `AgentConfig.output_schema`, the `output_schemas` catalog in `build_agent_services()` / `build_agent_services_from_yaml()` (validated fail-fast in Phase 1 before `model_factory()`), `Task.output_schema` / `output_schema_name` (including `Task.create_async()`), and `AgentService` default + per-run `UNSET` / `None` / override support (with one-shot `WARNING` `error_code='output_schema_disabled_for_run'` when disabling a configured service default).
  - Composed `output_schema` and `postcondition` in strict order (`output_schema` → canonical JSON → `postcondition`) within a single step attempt and shared `AgentPolicy.postcondition_limit`, tracing schema checks under `rule='output_schema:<name>'`; suffixed `FINALIZE_ANCHOR` with a raw-JSON instruction during `finalize_after_max_steps()` while keeping `AgentResult.data = None` across all non-`DONE` outcomes.
- **Flat 5-field token breakdown & offline density calibration (`det_spine.domain.budget`, `det_spine.domain.result`, `det_spine.context.context_window`, `det_spine.tracing.recorder`, `det_spine.tracing.calibration`, `det_spine.runtime.*`):**
  - Added `in_tokens`, `out_tokens`, `cached_tokens`, `cache_write_tokens`, and `reasoning_tokens` (`ge=0`, default `0`) to `Budget`, `AgentResult`, and `Trace.finish()` (`t='finish'`), forwarded from `ExtractedUsage` on regular steps and finalization and accumulated atomically in `Budget.record_llm()` via single-pass `_LLMUsage` validation (preserving `Budget.snapshot()` format and direct `Budget(..., tokens=...)` construction).
  - Added `multimodal_parts: int = 0` on `AgentContextWindow`, `count_message_multimodal_parts()` in `det_spine.context.context_window`, per-window counting in `_trim_model_messages_with_budget()`, and validated keyword-only `multimodal_parts: int = 0` in `Trace.step()`, `Trace.finalize()`, and `Trace._record_llm_call()`.
  - Added `AgentTokenCalibration` and `calibrate_chars_per_token(source, *, agent_name=UNSET, exclude_legacy_without_multimodal_field=False)` in `det_spine.tracing` (`det_spine.tracing.__all__`), computing linearly interpolated character-per-token percentiles and `recommended_chars_per_token = max(1.0, round(p20_chars_per_token, 2))` from clean pure-text `t='step'` JSONL records (filtering multimodal steps and post-failure postcondition runs, tracking legacy `0.11.x` steps via `legacy_steps_without_multimodal_field`, and documenting unfilterable bias from historical `SystemPromptPart` items).
- **Gateway parameters, in-memory config parser & per-run `budget_limits` (`det_spine.config`, `det_spine.runtime.models`, `det_spine.service`, `det_spine.__init__`):**
  - Added public pure function `parse_agent_configs(raw, *, source=None) -> dict[str, AgentConfig]` in `det_spine.config` (exported in root `det_spine.__all__`) and delegated `load_agent_configs()` to it.
  - Extended `ModelSettings` with `parallel_tool_calls: bool | None = None` (strict `bool`), `seed: int | None = None` (strict `int`), and `extra_body: dict[str, Any] | None = None` (acyclic, strictly JSON-serializable `dict` with strict `str` keys, `allow_nan=False`, deep-copied). Forwarded `parallel_tool_calls` and deep-copied `extra_body` in both `create_openai_chat_model()` and `create_openai_responses_model()`; forwarded `seed` in `create_openai_chat_model()` and rejected `settings.seed is not None` fail-fast in `create_openai_responses_model()`.
  - Added per-run `budget_limits: BudgetLimits | Unset = UNSET` override to `AgentService.run()` and `AgentService.stream()` (validated fail-fast with the `MIN_EXPECTED_TOKENS` floor before concurrency slot acquisition and `Trace` creation, and forwarded to `Task`, `Trace(..., budget_limits=...)` for `t='start'`, and non-streaming event fallback accounting).
- **Public zero-I/O pre-flight estimator (`det_spine.context.preflight`, `det_spine.domain._snapshot`, `det_spine.tools.tool`, `det_spine.context.context_window`, `det_spine.runtime.runner`, `det_spine.service`):**
  - Added `PreflightEstimate` and `estimate_preflight_cost()` in `det_spine.context` (`det_spine.context.__all__`, intentionally omitted from root `det_spine.__all__`) plus synchronous advisory zero-I/O `AgentService.estimate(messages, *, budget_limits=UNSET) -> PreflightEstimate` (never invoking async dynamic toolset resolvers, acquiring semaphores, modifying `ContextVar`, or creating `Trace` files).
  - Added SDK-free zero-copy, zero-hash `project_initial_messages_for_sizing()` in `det_spine.domain` (`det_spine.domain.__all__` / `DOMAIN_ONLY_EXPORTS`), sharing structural and `max_attachment_bytes` validation with `validate_initial_messages()`.
  - Modeled static vs. dynamic toolsets via `base_tool_schema_chars` (native + `STATIC` + `DYNAMIC.always_visible`) and `dynamic_pool_schema_chars` (remaining unique dynamic tools), ceiling `C = max_estimated_chars - reserved_output_chars`, step-1 cap `B_1 = min(C, system_chars + window_chars + base_tool_schema_chars + dynamic_pool_schema_chars)`, and explicit `assumptions` flags (`'fits_context_uses_always_visible_baseline'`, `'token_and_cost_estimates_use_chars_per_token_heuristic'`, and `'tool_schema_chars_unavailable_for_external_runner'`).
  - Added optional precomputed `base_tool_schema_chars`, `dynamic_pool_schema_chars`, and `has_dynamic_toolsets` parameters (populated by `build_pydantic_runner()`; `None` for external `PydanticAgentRunner(agent)`) along with read-only pre-flight properties (`context_limits`, `tariff`, `policy`, `configured_max_tokens`, `base_tool_schema_chars`, `dynamic_pool_schema_chars`, `has_dynamic_toolsets`) on `PydanticAgentRunner`.
- **Examples & test coverage (`examples/`, `tests/`):**
  - Added `examples/16_structured_output_and_preflight.py` combining `parse_agent_configs()`, gateway settings, `output_schema` + `postcondition`, per-run `budget_limits`, `AgentService.estimate()` parity and dynamic baseline checks, 5-field token breakdown, `calibrate_chars_per_token()`, and Zero-PII trace auditing.
  - Added `tests/tracing/test_calibration.py`, `tests/context/test_preflight.py`, 5 structured-output adversarial eval profiles in `tests/_testing/adversarial.py` / `tests/contract/test_adversarial_eval.py`, and the `FunctionToolset.max_retries` per-run budget canary in `tests/runtime/test_toolset.py`.

### Changed
- **Internal architecture consolidation (`det_spine.runtime.*`, `det_spine.tools.*`, `det_spine.context.*`, `det_spine._utils`):**
  - Extracted `ToolConcurrencyGate` into leaf module `det_spine.runtime.gate` (registered in `LAYER_ISOLATION_RULES`, preserving re-export `det_spine.runtime.toolset.ToolConcurrencyGate` and switching `ToolRunState.from_policy()` to a top-level import).
  - Moved `validation_hint` and its stdlib helpers into `det_spine._utils` (preserving re-export `det_spine.tools.errors.validation_hint` and supporting answer-oriented labels for structured output).
  - Consolidated tool schema sizing behind `INTERNAL` helpers `measure_tool_schema_chars()` and `estimate_tool_schema_chars()` in `det_spine.tools.tool` (reused by `InstrumentedModel._estimate_tool_definition_chars()`), turn-group selection behind `INTERNAL` `select_context_groups()` in `det_spine.context.context_window` (reused by `det_spine.runtime.history.trimming`), and pre-flight minimum input cost estimation behind `INTERNAL` `estimate_window_min_input_cost()` in `det_spine.context.preflight` (reused by `det_spine.runtime.instrumentation` and `det_spine.runtime.finalizer`, removing the `finalizer -> instrumentation` import edge).
  - Raised the singleton `FunctionToolset` static retry ceiling (`_TOOLSET_MAX_RETRIES_CEILING = 1_000_000`) in `build_pydantic_runner()` so per-run `budget_limits.max_steps` overrides above the startup default are never preempted by `FunctionToolset.max_retries` while `Budget` and `_preflight_tool_call` remain authoritative (ADR 0005 §3).
- **Examples, documentation & version bump (`examples/`, `docs/`, `README.md`, `pyproject.toml`, `src/det_spine/_version.py`, `uv.lock`):**
  - Updated `examples/01_classification.py` to use `output_schema` / `output_schemas` and `result.data`, `examples/07_fastapi_integration.py` to expose `data` in `ChatResponse` / `serialize_agent_event()` and 5 token fields in `ChatUsage`, and `examples/12_durable_batch_and_token_calculator.py` to call `det_spine.tracing.calibrate_chars_per_token()`.
  - Synchronized `docs/manual.md` (including clarifying that `per_tool_msg_limit` applies before every model request), `docs/adr/0003-verify-before-delivery.md`, `docs/adr/0005-pydantic-ai-integration-contract.md`, `README.md`, and `examples/README.md`.
  - Bumped package version from `0.11.3` to `0.12.0` in `pyproject.toml`, `src/det_spine/_version.py`, and `uv.lock`.

### Removed
- **Transitional 2-argument `execute_with_retry()` arity (`det_spine.runtime.retry`):**
  - Removed the deprecated `operation(settings, timeout)` 2-argument compatibility branch and `_operation_takes_timeout()` (deprecated in `0.11.3` and scheduled for removal in `0.12.0`); `execute_with_retry()` now strictly expects `operation: Callable[[PydanticModelSettings], Awaitable[T]]`.

### Compatibility Notes
- **Additive wire schemas (`TRACE_SCHEMA_VERSION = 1`, `EVENT_SCHEMA_VERSION = 1`):**
  - `t='step'` and `t='finalize'` trace records add `multimodal_parts: int` (default `0`), and `t='finish'` adds `in_tokens`, `out_tokens`, `cached_tokens`, `cache_write_tokens`, and `reasoning_tokens`. Both changes are additive within `TRACE_SCHEMA_VERSION = 1`.
  - Legacy `0.11.x` JSONL traces lacking `multimodal_parts` remain readable by `calibrate_chars_per_token()` by default (counted in `legacy_steps_without_multimodal_field`); pass `exclude_legacy_without_multimodal_field=True` to skip them strictly.
- **Public facade boundaries:** To keep root `det_spine.__all__` compact ahead of `1.0.0`, only `parse_agent_configs` is added to root `det_spine.__all__`. `PreflightEstimate` and `estimate_preflight_cost` are exported from `det_spine.context`; `AgentTokenCalibration` and `calibrate_chars_per_token` from `det_spine.tracing`; and `validate_output_schema` and `project_initial_messages_for_sizing` from `det_spine.domain`.
- **Responses API `seed` restriction:** Setting `ModelSettings.seed` to a non-`None` integer is supported only on Chat Completions (`create_openai_chat_model()`) and raises fail-fast `ValueError` in `create_openai_responses_model()`.
- **Internal `execute_with_retry()` arity:** Callers invoking internal `det_spine.runtime.retry.execute_with_retry()` directly must pass a 1-argument `operation(effective_settings)` callable.

## [0.11.3] - 2026-12-27

### Changed
- **Per-run memoization of oversized JSON tool-return truncation (`det_spine.runtime.deps`, `det_spine.runtime.history.trimming`, `det_spine.runtime.instrumentation`, `det_spine.runtime.finalizer`, `det_spine.runtime.runner`):**
  - Added per-run `tool_trim_cache` (`dict[tuple[int, int], tuple[str, str]]`, keyed by `(id(raw_str), limit)` with strong-reference identity checks) on `PydanticRunDeps` and forwarded it across pre-flight, regular steps, and `finalize_after_max_steps()`, allowing repeated `prepare_model_history()` calls inside `Agent.run()` to reuse trimmed oversized string `ToolReturnPart` payloads in O(1) without re-running `json.loads`.
- **Explicit `INTERNAL` runtime boundaries & transitional `execute_with_retry()` arity (`det_spine.runtime.*`):**
  - Added explicit `INTERNAL` module-docstring notices across non-exported `det_spine.runtime.*` modules (clarifying that only `det_spine.runtime.__all__` and `ToolConcurrencyGate` are covered by public backward-compatibility guarantees per `docs/deprecation-policy.md §1`).
  - Restored temporary arity-based compatibility in `execute_with_retry()` for legacy callbacks declaring two or more required positional parameters (`operation(settings, timeout)`), emitting a `DeprecationWarning` scheduled for removal in `0.12.0` while keeping 1-argument callbacks with optional/default parameters, `*args`, keyword-only parameters, or `AsyncMock` on the 1-argument path without warnings.
- **Contract docstrings, JSON Schema cleanup, documentation & examples alignment (`src/det_spine/`, `docs/`, `CONTRIBUTING.md`, `examples/`):**
  - Stripped Sphinx/RST roles (`:func:`, `:class:`) and double backticks from Pydantic `Field(description=...)` strings in `det_spine.config`, `det_spine.domain.policy`, `det_spine.domain.budget`, and `det_spine.domain.result` so generated `model_json_schema()` stays clean.
  - Synchronized contract and internal docstrings across `AgentPolicy.empty_limit`, `Task._from_validated`, `ModelSettings`, `AgentService.run()` / `stream()`, `AgentEventStream.result`, `ToolRegistry.invoke()`, `InMemoryBM25SearchBackend`, `_PreselectResolver` / `create_tool_search_toolset()`, `is_temporary_failure()`, `_is_object_schema()`, `validate_openai_client()` (`connect=<positive finite float | None>`), `classify_retry()` / `extract_http_status()`, `validate_output()`, `LLMRunConfig` / `ToolRunState`, `resolve_model_settings()` / `build_effective_model_settings()`, `PydanticAgentRunner`, `_preflight_tool_call()`, `retry.py` / `instrumentation.py`, `history/adaptation.py`, `truncate_text()`, and `TraceWriter.__exit__()`.
  - Updated `docs/manual.md` (separating primary `ToolRegistry.invoke()` truncation from `per_tool_msg_limit` history re-trimming with memoization, removing private `_`-prefixed symbols and version-specific phrasing, clarifying per-toolset BM25 LRU caching, and documenting `discarded_response_leak`, `in_stream=True` retry veto, `Toolset.resolver` validation, and `trace_retention_failed` / `trace_shutdown_drain_failed`), `docs/adr/0005-pydantic-ai-integration-contract.md` (`RunContext.messages[-1]`, `tool_trim_cache`, and updated canary paths), `docs/deprecation-policy.md`, `CONTRIBUTING.md`, and examples `09_decisio_gemma_postcondition.py`, `10_consilium.yaml`, `10_multi_model_consilium.py`, and `13_multimodal_media_and_infostyle_qc.py`.
- **Test suite decomposition, deduplication & reliability hardening (`tests/`):**
  - Consolidated shared invalid-input constants, stubs (`FakeStreamingRunner`, `HangingEventSink`, `SpySearchBackend`), factory (`make_pydantic_runner`), and helpers (`spy_to_thread`, `percentile`, `build_clean_subprocess_env`, `collect_tool_ids`, extended `assert_no_resource_warnings`) in `tests/_testing/`, registered Hypothesis `default` / `ci` profiles in `tests/conftest.py`, moved `service_kwargs` to `tests/service/conftest.py`, and extracted tracing fault-injection helpers into `tests/tracing/_io_faults.py` behind a single `.resolve()`-based `Path.open` dispatcher.
  - Split oversized and mixed-responsibility test modules into focused files (`tests/domain/test_task.py`, `tests/tools/test_tool_models.py`, `tests/runtime/test_instrumentation.py`, `tests/runtime/test_concurrency_gate.py`, `tests/runtime/test_toolset_fp_locks.py`, `tests/service/test_service_stream_timeouts.py`, `tests/service/test_service_stream_gc.py`, and `tests/contract/test_streaming_asgi_sse.py`), merged redundant legacy `OSError` / AST-guard / adversarial / parametrization cases, and removed dead test helper parameters and unused exports.
  - Expanded coverage and tightened assertions across `RunContext.messages[-1]` canary (`tests/runtime/test_external_agent.py`), `ImportError` diagnostics in `tests/runtime/test_errors.py`, `_operation_takes_timeout()` edge-case callback signatures in `tests/runtime/test_retry.py`, end-to-end `tool_trim_cache` memoization with `str`-subclass exclusion and `id()`-reuse guards in `tests/runtime/test_history_trimming.py`, `model_json_schema()` field-description RST hygiene in `tests/domain/test_models_contract.py`, per-toolset `_PreselectResolver` LRU cache isolation in `tests/tools/test_search.py`, `EVENT_SCHEMA_VERSION` checks in `tests/contract/test_streaming_events.py` and `tests/service/test_service_stream.py`, double-fault streaming tracebacks, slow custom `Iterable` resolvers, `CancelledError` injection in `fp_locks`, diagnostic `caplog` checks (`trace_retention_failed`, `response.cost()`, split `record_llm` vs. `normalize_model_response`, handle-close `DEBUG` logs), `Trace.finished` under queue saturation, `ToolFailed` retry-quota preservation, direct `_inspect_pydantic_exception()`, full facade-boundary invariants in `tests/test_architecture.py`, explicit `_SKIP_NO_HTTPX` parametrization, deterministic concurrency/stress barriers, dynamically measured `max_file_bytes` thresholds, baseline assertions in `test_overhead_benchmark.py`, and `ExitStack` resource protection in Hypothesis state machines.
  - Bumped package version from `0.11.2` to `0.11.3` in `pyproject.toml`, `src/det_spine/_version.py`, and `uv.lock`.

### Fixed
- **Preserved original exception traceback on double-fault streaming timeout (`det_spine.service`, `det_spine.runtime.runner`):**
  - Logged unhandled `Exception` instances with full `exc_info` (`error_code='unexpected_error'`, `run_id`, `agent`) inside the `except asyncio.CancelledError:` branch around `FinishedEvent(status='failed')` emission in `PydanticAgentRunner._run_impl()` and `AgentService._run_non_streaming_with_events()`, preventing stack traces from being lost when a saturated stream queue times out during an unhandled runner crash (without duplicating logs on normal failures).
- **Deadline enforcement for `Toolset.resolver` output validation (`det_spine.runtime.toolset`):**
  - Moved `_validate_resolved_tool_names()` inside the nested `asyncio.timeout(ts.resolve_timeout_seconds)` block in `_SpineDynamicToolset.get_tools()` with an explicit post-iteration deadline check so slow custom `Iterable` returns cannot bypass `resolve_timeout_seconds` or `on_resolve_error`.
- **Whitespace-only `warning` handling in `prepare_context()` (`det_spine.context.context_window`):**
  - Stripped `warning` before checking emptiness in `prepare_context()` so whitespace-only strings do not append a blank `\n\n` separator to `effective_system` or alter `system_hash`.
- **Explicit `ImportError` diagnostics for `pydantic_ai.exceptions` (`det_spine.runtime.errors`):**
  - Wrapped direct imports of `ModelConnectionError`, `ModelQuotaExceededError`, and `ModelRateLimitError` in `try`/`except ImportError` with a clear diagnostic message referencing `pydantic-ai-slim[openai]>=2.73.0,<3.0.0` and ADR 0005.

### Compatibility Notes
- **Internal `det_spine.runtime.*` modules:** Non-re-exported modules under `det_spine.runtime.*` (outside `det_spine.runtime.__all__`, except the documented `ToolConcurrencyGate` primitive) are explicitly marked `INTERNAL` per `docs/deprecation-policy.md §1` and excluded from backward-compatibility guarantees.
- **`execute_with_retry()` callback arity (`det_spine.runtime.retry`):** Passing a legacy callback declaring two or more required positional parameters (`operation(settings, timeout)`, simplified to `operation(settings)` in `0.11.2`) is temporarily supported in `0.11.3` with a `DeprecationWarning` and scheduled for removal in `0.12.0`. No public-API `DeprecationWarning` is emitted in `0.11.x`.
- **Deadline enforcement for `Toolset.resolver` output iteration:** While strict `TypeError` validation of invalid `Toolset.resolver` return types was introduced in `0.11.2`, `0.11.3` moves iteration of the returned `Iterable` inside the `resolve_timeout_seconds` and `BudgetLimits.max_seconds` timeout scopes (with a post-iteration deadline check), so slow custom iterables exceeding the deadline route through `on_resolve_error` (`'fallback'` / `'fail'`) or terminate with `TerminationReason.BUDGET_TIME`.

## [0.11.2] - 2026-12-26

### Changed
- **Internal deduplication, named constants & code cleanup (`det_spine._utils`, `det_spine.domain`, `det_spine.providers`, `det_spine.tools`, `det_spine.tracing`, `det_spine.runtime`, `det_spine.service`):**
  - Consolidated shared cross-module constants and helpers without changing layer boundaries: `STABLE_HASH_CHARS`, `UNKNOWN_TOOL_PLACEHOLDER`, `CONSUMER_TIMED_OUT_ATTR`, and `extract_http_status_code()` in `det_spine._utils`; `_is_budget_time_expired()` in `det_spine.runtime._internal` (reused across `retry.py`, `output.py`, `runner.py`, and `toolset.py`); `_format_system_marker()` and `_fail_run_handle()` in `det_spine.tracing.writer`; single-call `logger.log(...)` in `domain_refusal_result()`; and `_QueueEventSink.bind_run_id()`.
  - Simplified `execute_with_retry()` by removing the unused second `_timeout` parameter from `operation`, removed duplicate top-level buffer materialization in `_deep_snapshot()`, extracted named constants (`_BUDGET_WARNING_RATIO`, `_TOKENS_PER_MILLION`, `_DEFAULT_SEARCH_LIMIT`, `_MAX_QUOTA_SCAN_ITEMS`, `_SECONDS_PER_DAY`, `_DEFAULT_TRACE_FLUSH_TIMEOUT_SECONDS`), renamed `_with_keys` to `_attach_args_keys` in `det_spine.tools.registry`, and flattened nested conditionals/ternaries in `AgentEventStream._finalize_unclosed()`, `_run_stream_producer()`, and `_record_usage_and_trace()`.
- **In-code documentation, ADR & manual alignment (`src/det_spine/`, `docs/`, `CONTRIBUTING.md`):**
  - Reconciled `CONTRACT:`, `Args:`, and `Raises:` docstrings across `TerminationReason`, `build_agent_services()` / `build_agent_services_from_yaml()` (Google-style `Args:` formatting), `is_async_callable()`, `PostconditionSpec.is_async`, `ToolRegistry.invoke()`, `Toolset`, `adapt_initial_messages()`, `AgentEventStream`, `Trace.finished`, `Trace.records()`, `retry_after_seconds()`, and `_truncate_tool_return_parts()`, qualified cross-module Sphinx/RST references, consolidated duplicated contracts into single sources of truth linked to ADRs 0001–0005, removed stale `harness` / `0.11.0` / `0.11.x` references, and restored canonical `agents.yaml` naming in `resolve_postcondition_name()` and test paths.
  - Updated `docs/manual.md` (separating `FinishedEvent` vs. `_STREAM_END` queue timeout outcomes and documenting strict `json.JSONDecodeError` parsing in `Trace.records()`), `docs/adr/0005-pydantic-ai-integration-contract.md` (direct `pydantic_ai.exceptions` contract, `RetryFeedbackPart` / `RetryInfo`, `_snapshot.py` / sentinel touchpoints, and `test_pydantic_exception_contracts_canary`), and `CONTRIBUTING.md` (complete `LAYER_ISOLATION_RULES` coverage, root-module private-import scopes, and `tests/runtime/test_errors.py` canary reference).
- **Examples, test suite hardening & CI reliability (`examples/`, `tests/`, `.github/workflows/`):**
  - Updated `examples/12_durable_batch_and_token_calculator.py` to calibrate `chars_per_token` using the lower `p20` percentile (matching `docs/manual.md`), wrapped background `batch_tasks` in `try`/`finally` cancellation cleanup in `examples/14_taxonomy_search_and_moderation_sse.py`, removed unused `ToolCallPart` code and added the `MIN_MUTATION_HEADROOM_SECONDS` guard in `examples/15_temporal_activity_worker.py`, and deduplicated the calibration note in `examples/09_decisio_gemma_postcondition.py`.
  - Expanded `LAYER_ISOLATION_RULES` in `tests/test_architecture.py` to cover 100% of `src/det_spine/**/*.py` (`shared_internal`, `runtime`, `composition_root` plus `test_layer_isolation_rules_cover_all_source_files()`), added `test_pydantic_exception_contracts_canary()` in `tests/runtime/test_errors.py`, replaced private `asyncio.Queue._putters` polling in `tests/service/test_service_stream.py` with a deterministic `_RaceQueue` signal, ran real raw `pydantic_ai.Agent` calls in Scenario 5 of `tests/contract/test_overhead_benchmark.py`, consolidated `EXPECTED_PAYLOAD_KEYS` and `assert_tool_events_paired()` into `tests/_testing/helpers.py`, widened timing margins for `windows-latest`, added `ru-RU`/`de-DE` Windows UCRT locales with `CI=true` fail-on-skip enforcement in `tests/tools/test_datetime.py` alongside `sudo locale-gen ru_RU.UTF-8` across all Ubuntu jobs in `.github/workflows/ci.yml` and `.github/workflows/release.yml`, and expanded unit/stateful coverage (`RecursionError` JSON-trimming fallback, `Trace.finished`, truncated-tail `Trace.records()`, `_drain_on_shutdown`, `_handle_open`, and the `raising_pydantic` streaming profile).
  - Bumped package version from `0.11.1` to `0.11.2` in `pyproject.toml`, `src/det_spine/_version.py`, and `uv.lock`.

### Fixed
- **Reference-counted cleanup of `deps.tools.fp_locks` (`det_spine.runtime.deps`, `det_spine.runtime.toolset`):**
  - Replaced retained `dict[str, asyncio.Lock]` entries with reference-counted `FingerprintLock` slots managed by `_fingerprint_lock()` using a strictly synchronous (no-`await`) `finally` release/eviction path, eliminating memory growth across distinct tool calls on long runs while remaining cancellation-safe across active owners and queued duplicate waiters.
- **Stream consumer timeout tracing & post-finish `Trace.__exit__()` guard (`det_spine.service`, `det_spine.runtime.runner`, `det_spine.domain.events`, `det_spine.tracing.recorder`):**
  - Caught `asyncio.CancelledError` around `FinishedEvent(status='failed')` emission inside `except Exception:` in `PydanticAgentRunner._run_impl()` and `AgentService._run_non_streaming_with_events()`, recording `t='error', kind='stream_consumer_timeout'` before re-raising when a saturated queue times out on an unhandled runner crash.
  - Added `and not self._finished` to `Trace.__exit__()` so exceptions or `CancelledError` raised after `Trace.finish()` (including a queue timeout delivering `FinishedEvent`) leave `t='finish'` as the final JSONL record without appending `t='unexpected_error'`.
  - Isolated internal stream-timeout checks behind the strict identity check `getattr(..., '_det_spine_consumer_timed_out', False) is True` (preserving `_GuardedEventSink.consumer_timed_out` as a pass-through property) so user `EventSink` objects with a truthy `consumer_timed_out` attribute or `MagicMock` never trigger false `stream_consumer_timeout` trace records on external cancellation.
- **Unhandled runner exception logging (`det_spine.service`):**
  - Logged unhandled `Exception` subclasses in `AgentService._execute_prepared_run()` inside `bind_run_id()` with full `exc_info=True` (`error_code='unexpected_error'`, `run_id`, `agent`) before re-raising (without catching `asyncio.CancelledError` or other `BaseException`s), preserving full tracebacks in standard `logging` per ADR 0002 even when `AgentService.stream()` consumers exit immediately after `FinishedEvent(status='failed')`.
- **Dynamic `Toolset.resolver` validation & deterministic activation warnings (`det_spine.runtime.toolset`):**
  - Moved `Toolset.resolver` output validation (`_validate_resolved_tool_names()`) inside `_SpineDynamicToolset.get_tools()`'s `try`/`except` block, rejecting `str`, bytes-like objects, `Mapping`, non-iterables, and non-string items with `TypeError` so invalid returns obey `on_resolve_error` instead of bypassing it or iterating string characters.
  - Sorted and deduplicated `disallowed` tool names in `_commit_tool_outcome()` so `WARNING` logs remain deterministic across `PYTHONHASHSEED` values when `ToolOutput.activate_tools` is given a set or frozenset.
- **Fail-closed discarded-sentinel guard & separated usage/normalization handling (`det_spine.runtime.output`, `det_spine.runtime.instrumentation`, `det_spine.runtime.finalizer`):**
  - Added a metadata-based fail-closed check (`is_discarded_model_response`) in `validate_output()` blocking leaked discarded placeholder responses when `pending_retry_observation` is `None` (`error_code='discarded_response_leak'`, `TerminationReason.LLM_ERROR`) while allowing legitimate model outputs containing literal sentinel text.
  - Split `extract_response_usage()` + `budget.record_llm()` from `normalize_model_response()` + `Reply(...)` into separate `try`/`except` blocks in `InstrumentedModel._record_usage_and_trace()` and `finalize_after_max_steps()` for accurate error logs without altering JSONL trace codes, and logged unexpected non-`LookupError` failures from `response.cost()` at `DEBUG`.
- **Tracing retention & shutdown diagnostics (`det_spine.tracing.retention`, `det_spine.tracing.writer`, `det_spine.tracing.recorder`):**
  - Added a one-shot `WARNING` (`error_code='trace_retention_failed'`) in `RetentionIndex` on the first non-`FileNotFoundError` `OSError` in `_seed()` or `evict_stale()` while preserving fail-open behavior.
  - Added `WARNING` logging (`error_code='trace_shutdown_drain_failed'`) with fallback handle closure in `TraceWriter._drain_on_shutdown()`, and replaced silent `except Exception: pass` blocks in handle/trace closing paths with `logger.debug(..., exc_info=True)` (keeping `atexit` and `weakref.finalize` free of logging).
- **HTTP error classification, header lookup, OpenAI timeout diagnostics & strict history adaptation (`det_spine._utils`, `det_spine.providers.errors`, `det_spine.providers.openai`, `det_spine.tools.errors`, `det_spine.runtime.history.adaptation`, `det_spine.domain._snapshot`):**
  - Bounded temporary HTTP 5xx status detection in `is_temporary_failure()` to `500 <= status < 600` (excluding `>= 600`).
  - Split `headers.get(...)` and fallback `headers.items()` into independent `try`/`except` blocks with `DEBUG` logging in `get_header_ci()` so a failing `.get()` never blocks `.items()` fallback or hides `x-should-retry: false`.
  - Updated `_has_quota_or_billing_error()` to read public `response.content` when `getattr(response, 'is_stream_consumed', False) is True` before falling back to `_content`, without initiating unread stream I/O.
  - Included the qualified timeout class (`module.qualname`) and updated the `asyncio.wait_for` wording to `asyncio.timeout` in `validate_openai_client()` error messages to distinguish `httpx.Timeout` from `httpx2.Timeout`.
  - Replaced the silent `str(raw_content)` fallback in `_adapt_user_content()` with `ValueError` and replaced the unreachable `return 0` branch in `_validate_and_measure_user_content_item()` with `AssertionError`.

### Compatibility Notes
- **Strict `Toolset.resolver` return validation:** Returning `str`, bytes-like objects (`bytes`, `bytearray`, `memoryview`), `Mapping`, non-iterables, or non-string items from a dynamic `Toolset.resolver` raises `TypeError` and routes through `on_resolve_error` (`'fallback'` / `'fail'`).
- **`Trace.__exit__()` post-finish guard:** Exceptions or `asyncio.CancelledError` raised when exiting `with trace:` after `Trace.finish()` has already been called on an active trace (including when `t='finish'` was dropped due to queue saturation or capped by `max_file_bytes`) no longer append `t='unexpected_error'`.

## [0.11.1] - 2026-12-25

### Added
- **Stream consumer timeout tracing (`det_spine.service`, `det_spine.runtime.runner`, `det_spine.domain.events`, `det_spine.tracing.recorder`):**
  - Added read-only `Trace.finished` property (set in `Trace.finish()`), `_QueueEventSink.consumer_timed_out`, and pass-through `_GuardedEventSink.consumer_timed_out` so stalled stream consumers hitting `queue_put_timeout_seconds` mid-run (before `t='finish'`) record `t='error', kind='stream_consumer_timeout', message='TimeoutError'` (with live `Budget` in `PydanticAgentRunner._run_impl()` or synthetic `Budget` in `AgentService._run_non_streaming_with_events()` for plain `AgentRunner`s) immediately before `Trace.__exit__` writes `t='unexpected_error', kind='CancelledError'`, distinguishing stalled consumers from external client disconnects / `aclose()`.
- **Stateful, fault-injection, adversarial eval & overhead benchmark suites (`tests/`):**
  - Added Hypothesis `RuleBasedStateMachine` suites (`@pytest.mark.invariant`) in `tests/service/test_service_stream_stateful.py` (`AgentEventStreamStateMachine`) and `tests/tracing/test_writer_stateful.py` (`RunMarkerTrackerStateMachine` and `TraceWriterStateMachine`).
  - Added cross-platform `ENOSPC` / `EIO` fault-injection helpers (`_IOFaultInjector` in `tests/tracing/conftest.py`) and full failure-matrix coverage in `tests/tracing/test_writer_io_errors.py` across `TraceWriter`, `RetentionIndex`, `prune_old_runs()`, and `AgentService.run()` / `stream()`.
  - Added reusable adversarial `FunctionModel` stubs (`tests/_testing/adversarial.py`), deterministic CI eval suite (`tests/contract/test_adversarial_eval.py`), and opt-in runtime overhead & comparative adversarial eval benchmarks (`tests/contract/test_overhead_benchmark.py`, `@pytest.mark.benchmark`).
- **Architecture, governance & applied examples (`docs/`, `CONTRIBUTING.md`, `examples/`):**
  - Added `docs/adr/0005-pydantic-ai-integration-contract.md` (layer isolation, tested `pydantic-ai-slim[openai]>=2.73.0,<3.0.0` range, private upstream touchpoints including `capture_run_messages`, canary defense, and upstream-PR plan) and root `CONTRIBUTING.md` (included in `sdist` via `pyproject.toml`), linked from `README.md` and `docs/manual.md`.
  - Added runnable applied examples `examples/10_multi_model_consilium.py` (+ `examples/10_consilium.yaml`), `examples/11_concurrent_citation_grounding.py`, `examples/12_durable_batch_and_token_calculator.py`, `examples/13_multimodal_media_and_infostyle_qc.py`, `examples/14_taxonomy_search_and_moderation_sse.py`, and `examples/15_temporal_activity_worker.py` (Temporal Activity integration via `uv run --with temporalio`), and updated `examples/README.md`.
- **Release CI gate & pinned GitHub Actions (`.github/workflows/`):**
  - Pinned `actions/checkout`, `astral-sh/setup-uv`, and `pypa/gh-action-pypi-publish` to full commit SHAs in `.github/workflows/ci.yml` and `.github/workflows/release.yml`, and added a `verify-ci` gate job in `release.yml` requiring a passing non-scheduled `ci.yml` run on the release commit before publishing to PyPI.

### Changed
- **Two-phase fail-fast agent builder (`det_spine.builder`):**
  - Split `_build_agent_services()` into two phases so all agent names, tool/toolset/postcondition catalogs, cross-toolset name collisions, and `ToolRegistry` instances are validated fail-fast before logging `tracing_disabled`, loading `det_spine.runtime`, or invoking `model_factory()`.
- **Documentation & docstring hardening (`docs/manual.md`, `det_spine.runtime.models`, `det_spine.tools.tool`):**
  - Documented all four systematic bias sources in the `ContextLimits.chars_per_token` calibration formula (multimodal weights, provider framing overhead, rejected drafts on postcondition retries, and historical `SystemPromptPart` items) and the `TimeoutError`-after-`FinishedEvent` `stream.result` preservation contract in `docs/manual.md`.
  - Added a `CONTRACT:` docstring on `resolve_model_name()` explaining why `WrapperModel` layers must be skipped to avoid `RecursionError` on cyclic wrapper chains, and updated `Tool` docstrings for structural JSON string truncation during history re-trimming.
  - Bumped package version from `0.11.0` to `0.11.1` in `pyproject.toml`, `src/det_spine/_version.py`, and `uv.lock`.

### Fixed
- **JSON-preserving history re-trimming (`det_spine.runtime.history.trimming`):**
  - Updated `_truncate_tool_return_parts()` to parse oversized serialized JSON object/array strings (after `lstrip()`) and shrink them structurally via `truncate_for_model()`, preserving valid JSON and idempotence when `ContextLimits.per_tool_msg_limit < max_output_chars` while falling back to `truncate_text()` for non-JSON strings.
- **Pre-flight cost check in `finalize_after_max_steps()` (`det_spine.runtime.finalizer`, `det_spine.runtime.instrumentation`):**
  - Promoted `estimate_preflight_min_cost()` for cross-module reuse within `det_spine.runtime` and added finite `remaining_cost <= 0.0` and pre-flight minimum input cost checks in `finalize_after_max_steps()` (skipping paid LLM calls with `finalization_fallback(message='budget_exhausted')` while preserving free-model `max_cost == 0` behavior).
- **Fail-fast `ToolOutput.activate_tools` validation (`det_spine.tools.tool`, `det_spine.tools.registry`):**
  - Added `ToolOutput.__post_init__()` rejecting `str`, bytes-like objects, `Mapping`, non-iterables, non-string items, and blank strings (preventing bare tool name strings from splitting into characters) while normalizing valid iterables of non-empty strings into `tuple[str, ...]`.
- **Transient `OSError` recovery in `RetentionIndex` (`det_spine.tracing.retention`):**
  - Updated `RetentionIndex._seed()` to return a success flag, merge disk entries with in-memory tracked runs, and retry seeding after transient `os.scandir()` errors (treating `FileNotFoundError` as an empty directory), and updated `evict_stale()` to retain entries in `_known_files` for retry when `unlink()` fails with a non-`FileNotFoundError` `OSError`.
- **Stream sentinel timeout `run_id` preservation (`det_spine.service`):**
  - Stored `run_id` on `_StreamState` at `Trace` creation (with fallback in `_QueueEventSink.on_event()`) so `stream_consumer_timeout` warnings on `_STREAM_END` retain the run's `run_id` even when the producer exited with an unhandled exception (`state.result is None`).
- **Deterministic Windows CI stress test (`tests/contract/test_concurrency_stress.py`):**
  - Adjusted `max_files = 6` (`< max_concurrent`) and `max_queue_size = 32` in `test_concurrent_stress_storm_preserves_invariants` so retention eviction (`len(trace_paths) > max_files`) is guaranteed deterministically under slow Windows NTFS I/O.

## [0.11.0] - 2026-12-24

### Added
- **Python 3.12 support & CI matrix (PR #1):**
  - Lowered `requires-python` from `>=3.13` to `>=3.12` in `pyproject.toml`, added the `"Programming Language :: Python :: 3.12"` classifier, switched `.python-version`, `[tool.ruff] target-version = "py312"`, and `[tool.mypy] python_version = "3.12"`, updated the Python badge in `README.md` to `3.12+`, and expanded `.github/workflows/ci.yml` with a `["3.12", "3.13"]` matrix (`package-smoke` pinned to `3.12`).
- **Non-blocking `Task.create_async()` factory (PR #3):**
  - Added `await Task.create_async(..., max_attachment_bytes=..., to_thread_threshold_bytes=LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES)` in `det_spine.domain.task` for direct `AgentRunner` callers. Validates lightweight arguments (`system_prompt`, `budget_limits`, `metadata`, `postcondition` / `postcondition_name`) synchronously and shallow-copies `dict(metadata)` before awaiting `snapshot_initial_messages_async()`, avoiding `asyncio.to_thread()` scheduling on invalid inputs and constructing the frozen task via `_from_validated()`.
- **Configurable `TraceWriter.max_file_bytes` & `TraceWriter` stress test (PR #4):**
  - Moved `MAX_FILE_BYTES` (`10 * 1024 * 1024`, 10 MB) to `det_spine.tracing.retention` alongside `MAX_TRACE_FILES` and `TRACE_TTL_DAYS` (keeping re-exports in `det_spine.tracing.recorder` and `det_spine.tracing`), added validated keyword-only `max_file_bytes: int = MAX_FILE_BYTES` and read-only `writer.max_file_bytes` on `TraceWriter`, and updated `Trace.__init__()` to inherit `writer.max_file_bytes` automatically via an internal sentinel (or `MAX_FILE_BYTES` when `writer=None`).
  - Added `tests/tracing/test_writer_stress.py` (`@pytest.mark.stress`): 1,200 concurrent overlapping runs under `max_queue_size=2` with injected I/O delays and parallel `flush()` / `close()`, verifying `records_dropped` → `truncated_at_bytes` ordering, absence of `'agent'` in markers, exact record accounting on non-truncated runs, and full cleanup of all 8 `_RunMarkerTracker` collections with zero `ResourceWarning`.
- **Versioned schemas v1, flushed `t='start'` header & character-weight telemetry (PR #5):**
  - Added leaf module `det_spine._version` exporting `__version__` and `TRACE_SCHEMA_VERSION: Final[int] = 1` (registered in `_SHARED_INTERNAL_MODULES` and re-exported from `det_spine.tracing.recorder`, `det_spine.tracing`, and `det_spine`) and exported `EVENT_SCHEMA_VERSION: Final[int] = 1` from `det_spine.domain.events`, `det_spine.domain`, and `det_spine`.
  - Added `schema_version: int = EVENT_SCHEMA_VERSION` to all 7 `AgentEvent` dataclasses (`RunStartedEvent`, `StepStartedEvent`, `ToolStartedEvent`, `ToolFinishedEvent`, `PostconditionCheckedEvent`, `FinalizingEvent`, `FinishedEvent`) and `"schema_version": event.schema_version` to the manual `FinishedEvent` branch in `serialize_agent_event()` (`examples/07_fastapi_integration.py`).
  - Added `'schema_version': TRACE_SCHEMA_VERSION` to every JSONL trace record (including `records_dropped` and `truncated_at_bytes` markers) and reserved `'schema_version'` in `_RESERVED_FIELDS`.
  - Added optional keyword-only `model: str | None = None` and `budget_limits: BudgetLimits | None = None` to `Trace.__init__()` (forwarded by `AgentService._execute_prepared_run()` via safe read-only `PydanticAgentRunner.model_name` without calling `infer_model()`). Entering `with trace:` now emits a single `t='start'` record (`det_spine_version`, `model`, `budget_limits`) with `flush=True`, triggering fail-open worker-side `fh.flush()` so killed/OOM runs still leave a non-empty header on disk.
  - Added `window_chars: int = 0` and `tool_schema_chars: int = 0` to `AgentContextWindow` and validated keyword-only `window_chars` / `tool_schema_chars` parameters to `Trace.step()`, `Trace.finalize()`, and `Trace._record_llm_call()` (with `tool_schema_chars=0` during tool-less finalization), enabling `(system_chars + window_chars + tool_schema_chars) / in_tokens` density calibration in `0.12.0`.
- **Visible tool JSON-schema budgeting (PR #5):**
  - Added per-run value-memoized character sizing of visible `model_request_parameters.function_tools` (`ToolDefinition` fields `name`, `description`, `parameters_json_schema`, `strict`) in `InstrumentedModel`, forwarded `tool_schema_chars` through `prepare_model_history()` / `trim_model_messages()` into `prepare_context()` (raising `ContextOverflow('tool_schemas_too_large', ...)` after `system_prompt_too_large`), and included `window_chars + tool_schema_chars` in `_estimate_preflight_min_cost()`.
- **Streaming timeouts, `guard_event_sink` & SQLite crash-recovery contract test (PR #6):**
  - Added `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS = 5.0` (exported from `det_spine` and `det_spine.domain`), `DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS = 30.0` (exported from `det_spine`), optional keyword-only `timeout_seconds` on stateless `emit_agent_event()`, and idempotent context manager `guard_event_sink(...)` (exported from `det_spine.domain`).
  - Added `sink_timeout_seconds` on `build_pydantic_runner()`, `PydanticAgentRunner` (read-only property), and `AgentService` (`UNSET` inherits `runner.sink_timeout_seconds` or `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS`), plus `queue_put_timeout_seconds` on `AgentService.stream()` and `AgentEventStream` bounding both `queue.put(event)` and the terminal `_STREAM_END` sentinel (internal `_QueueEventSink` is guarded with `timeout_seconds=None` so short `sink_timeout_seconds` values never cut off backpressured stream events).
  - Added self-contained cross-platform subprocess test `tests/contract/test_idempotency_crash_recovery.py` verifying `os._exit(137)` immediately after durable SQLite commit (`PRAGMA journal_mode = DELETE`, `PRAGMA synchronous = FULL`, `PRIMARY KEY (tenant_id, idempotency_key)`) and flushed `t='start'` header, idempotent replay under a new `run_id`, conflicting-amount `ToolDomainError(retryable=False)` refusal, multi-tenant key isolation, and Zero-PII / `schema_version` auditing.
- **Root facade symmetry & governance docs (PR #2, PR #7):**
  - Promoted `emit_agent_event`, `validate_event_sink`, and `validate_initial_messages` into `det_spine.__all__` alongside `det_spine.domain.__all__` (updating the `Facade boundary` docstring in `det_spine/domain/__init__.py`).
  - Added `docs/deprecation-policy.md` (public contract boundary, minimum one-minor-release `warnings.warn(..., DeprecationWarning)` cycle compatible with Python `>=3.12`, `frozen=True, extra='forbid'` migration pattern, and wire-schema evolution rules) and four baseline ADRs in `docs/adr/`: `0001-financially-safe-retries.md`, `0002-zero-pii-trace-boundary.md`, `0003-verify-before-delivery.md`, and `0004-external-durable-orchestration.md`.

### Changed
- **Type annotation unification, quote preservation & test cleanup (PR #1, PR #2):**
  - Updated `stream_chat_sse(...)` return annotation in `examples/07_fastapi_integration.py` from `AsyncGenerator[str]` (PEP 696, Python 3.13+) to `AsyncGenerator[str, None]` for Python 3.12 compatibility.
  - Replaced string forward return annotations with `typing.Self` on class methods and `@model_validator`s across `AgentConfig`, `ContextLimits`, `AgentResult`, `Task`, `ToolRunState`, `PydanticRunDeps`, `Toolset`, `Trace`, and `TraceWriter`; converted internal `RetryFailureKind` in `det_spine.runtime.retry` to PEP 695 `type RetryFailureKind = Literal[...]`; kept `ReasoningEffort = Literal[...]` as a plain assignment (with comment) so `typing.get_args(ReasoningEffort)` continues to work.
  - Added `[tool.ruff.format]` with `quote-style = "preserve"` in `pyproject.toml` (keeping flake8-quotes rule `"Q"` disabled to preserve `git blame`).
  - Renamed `test_public_exports_include_0_10_x_symbols_without_duplicates` in `tests/test_architecture.py` to `test_public_exports_resolve_without_duplicates`, expanded resolution checks across all of `det_spine.__all__`, and split monolithic `tests/_testing.py` into package `tests/_testing/` (`stubs.py`, `factories.py`, `configs.py`, `helpers.py`, `__init__.py`).
- **Fail-fast constructor & invoke validation (PR #3):**
  - `Tool.__post_init__()` (`det_spine.tools.tool`) now validates `name` (non-empty `str`, `ValueError`, checked first), `description` (`str`, `TypeError`; `""` remains valid), `args_model` (`BaseModel` subclass, `TypeError`), and strict `truncate` (`bool`, `TypeError`). `ToolRegistry.invoke(..., truncate=...)` now rejects non-`bool` / non-`None` values with `TypeError` before parsing `call`.
  - `InMemoryBM25SearchBackend.__init__()` (`det_spine.tools.search`) now validates `k1 >= 0` and `0.0 <= b <= 1.0` via `validate_non_negative_finite_number` (excluding `bool`, `NaN`, `inf`, and overflowing `int`), storing both normalized to `float`.
  - `AgentService.__init__()` (`det_spine.service`) now validates `isinstance(system_prompt, str)` (`TypeError`; `""` remains allowed) and `agent_name` (`None` or non-empty `str`, `ValueError`); `Trace.__init__()` (`det_spine.tracing.recorder`) now validates `agent_name`, `model`, and `budget_limits` fail-fast before the `writer is None` early return.
- **`TraceWriter` decomposition & O(1) truncation drain (PR #4):**
  - Extracted non-thread-safe `_RunMarkerTracker` (`slots=True`) and command dataclasses `_CloseCmd` / `_TruncateCmd` into `det_spine/tracing/_tracker.py` (strictly owned under `TraceWriter._lock`), splitting `pending_truncations` (`inflight_counts > 0`) from `ready_truncations` (`inflight_counts == 0`) so `pop_ready_cmd()` drains ready closes and truncations in O(1) without linear scans while keeping `records_dropped` → `truncated_at_bytes` ordering and atomic `take_on_close()` deduplication. Preserved read-only `TraceWriter._active_runs` proxy for test compatibility.
- **Per-run `EventSink` error anti-spam & boundary timeout protection (PR #6):**
  - Kept public `emit_agent_event()` pure and stateless; managed runs (`AgentService.run(..., event_sink=...)` and `PydanticAgentRunner.run_streaming()`) now wrap user sinks via `guard_event_sink()` so only the first `Exception` per run logs at `WARNING` with `exc_info` (`error_code='event_sink_error'`), subsequent events keep invoking `on_event` for recovery while suppressing tracebacks, `asyncio.CancelledError` / other `BaseException` propagate untouched, and a single summary `WARNING` without `exc_info` (`error_code='event_sink_errors_suppressed'`, `suppressed_count`, `agent`) is emitted on run exit when `suppressed_count > 0`.
  - Stalled stream consumers hitting `queue_put_timeout_seconds` close `_QueueEventSink`, store `TimeoutError` in `_StreamState`, abort the producer via `asyncio.CancelledError` (deterministically releasing both semaphores, `Trace`, and `ContextVar`), and surface that `TimeoutError` on the next `AgentEventStream.__anext__()` call.
- **Documentation & test suite synchronization (PR #5, PR #6, PR #7):**
  - Updated `docs/manual.md` and `README.md` with v1 JSONL/SSE schemas, `t='start'`, `window_chars` / `tool_schema_chars`, `TraceWriter.max_file_bytes`, `Task.create_async()`, streaming timeouts, `EventSink` anti-spam, and links to `docs/deprecation-policy.md` and `docs/adr/`; removed the obsolete `"Tool JSON schemas are not counted"` caveat.
  - Updated byte-size and record-order assertions across `tests/tracing/`, `tests/service/`, `tests/context/`, `tests/runtime/`, and `tests/contract/` (including `max_file_bytes=550` in `test_size_cap_emits_single_marker` and `schema_version` checks in `test_streaming_fastapi.py`).
  - Bumped package version from `0.10.2` to `0.11.0` in `pyproject.toml`, `src/det_spine/_version.py`, and `uv.lock`.

### Fixed
- **Stream timeout wake-up race deadlock (`det_spine.service`):**
  - In `_run_stream_producer()`, when `sink.closed and state.error is not None` in `finally`, now enqueues `_STREAM_END` non-blockingly under `suppress(asyncio.QueueFull)` so a consumer that drained the last item in the same event-loop tick that `asyncio.timeout(queue_put_timeout_seconds)` cancelled the producer wakes immediately and raises the stored `TimeoutError` instead of hanging indefinitely in `queue.get()` (covered by deterministic queue-seam tests in `tests/service/test_service_stream.py`).
- **Timezone validation whitespace & Windows/Python 3.12 `OSError` handling (`det_spine.tools.base_tools`):**
  - `GetDatetimeArgs._check_timezone()` now explicitly rejects any whitespace characters (`any(ch.isspace() for ch in v)`) and catches `(ValueError, OSError)` (including `PermissionError` raised by `zoneinfo.load_tzdata` on Windows / Python 3.12 for invalid filename characters or trailing dots/spaces), converting them into `ValidationError` (`'Unknown IANA timezone'`) (covered in `tests/tools/test_base_tools.py`).
- **Exact `BUDGET_TIME` vs. per-call timeout classification on coarse OS timers (`det_spine.runtime.runner`, `det_spine.runtime.retry`, `det_spine.runtime.toolset`):**
  - `PydanticAgentRunner._execute_with_deps()` checks `run_timeout.expired()` alongside `budget.remaining_seconds() <= 0` in the `TimeoutError` handler so outer run wall-clock expiry maps accurately to `TerminationReason.BUDGET_TIME` while inner request timeouts while budget remains map to `TerminationReason.LLM_TIMEOUT`.
  - `execute_with_retry()`, `_invoke_under_gate()`, and `_SpineDynamicToolset.get_tools()` now wrap LLM calls, tool invocations, and dynamic toolset resolvers in nested `asyncio.timeout(remaining)` scopes and check `budget_cm.expired()` (setting `progress.termination_reason` before releasing `ToolConcurrencyGate`), preventing coarse-clock Windows/Python 3.12 `GetTickCount64` races from misclassifying run wall-clock expiry as `llm_timeout`, triggering resolver fallback, or launching queued batch tools (covered in `tests/runtime/test_runner.py`, `tests/runtime/test_retry.py`, and `tests/runtime/test_toolset.py`).
- **Cycle-safe `PydanticAgentRunner.model_name` (`det_spine.runtime.models`, `det_spine.runtime.runner`):**
  - Added `resolve_model_name()` iterating `iter_model_chain(model)` while skipping `WrapperModel` layers (avoiding recursive `WrapperModel.model_name` delegation that caused `RecursionError` on cyclic wrappers), and switched `PydanticAgentRunner.model_name` to use it for `Model` instances (covered in `tests/runtime/test_models.py` and `tests/runtime/test_runner.py`).
- **Thread-safe `TraceWriter._active_runs` snapshot (`det_spine.tracing.writer`):**
  - `TraceWriter._active_runs` now acquires `self._lock` and returns an immutable `frozenset(self._tracker.active_runs)` snapshot instead of exposing the live mutable `set[str]` (covered in `tests/tracing/test_writer_lifecycle.py`).
### Compatibility Notes
- **`agents.yaml` compatibility:** Existing `agents.yaml` files from `0.10.2` remain 100% compatible with no config changes required. No runtime `DeprecationWarning` is emitted in `0.11.0` (`docs/deprecation-policy.md` establishes the baseline ahead of `0.12.0`).
- **JSONL trace parsers (`TRACE_SCHEMA_VERSION = 1`):**
  - Every JSONL line (including `records_dropped` and `truncated_at_bytes`) now carries `"schema_version": 1`; `schema_version` is reserved in `Trace._write()`.
  - Runs entered via `with trace:` (including all `AgentService` runs) now begin with a flushed `t='start'` record (`det_spine_version`, `model`, `budget_limits`). External parsers assuming the first record is `step`, `error`, or `finish` should handle a leading `start` record.
  - `step` and `finalize` records add `window_chars` and `tool_schema_chars` (`0` on `finalize`).
  - Omitting `max_file_bytes` on `Trace(writer)` now inherits `writer.max_file_bytes`; passing explicit `max_file_bytes=None` fails fast with `ValueError`.
- **SSE / `AgentEvent` consumers (`EVENT_SCHEMA_VERSION = 1`):** All 7 lifecycle event dataclasses and SSE JSON payloads (including `FinishedEvent` in `examples/07_fastapi_integration.py`) add `schema_version: 1`.
- **Stricter runtime validation & behavioral defaults:**
  - `Tool(...)`, `ToolRegistry.invoke(..., truncate=...)`, `InMemoryBM25SearchBackend(...)`, `AgentService.__init__()`, and `Trace.__init__()` reject invalid argument types/bounds fail-fast (empty `""` remains valid for `Tool.description` and `AgentService.system_prompt`).
  - Visible tool JSON schemas now count toward `ContextLimits` (raising `ContextOverflow('tool_schemas_too_large', ...)`) and pre-flight `BUDGET_COST` estimation.
    - **Migration guidance for large static tool catalogs:** inspect actual `tool_schema_chars` values in `t='step'` JSONL trace records; if tightened headroom causes `ContextOverflow('tool_schemas_too_large', ...)` or early pre-flight `BUDGET_COST` aborts, raise `context.max_estimated_chars` or migrate the catalog to `create_tool_search_toolset()` so only relevant tool definitions are sent per step.
  - Managed runs now enforce `DEFAULT_EVENT_SINK_TIMEOUT_SECONDS = 5.0` per event and deduplicate sink error logs per run; `AgentService.stream()` enforces `DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS = 30.0` for stalled consumers (pass `None` to disable either timeout).
  - Minimum supported Python version is now `3.12` (down from `3.13`).

## [0.10.2] - 2026-12-22

### Added
- **Cancellation-safe idempotent side-effects example (`examples/08_idempotent_side_effects.py`):**
  - Added a runnable end-to-end example for mutating tools (exclusive execution, context-aware host-scoped idempotency keys from run metadata rather than per-run IDs alone, strict JSON Schema enforcement, pre-mutation remaining-budget checks, and transparent `asyncio.CancelledError` propagation): timeout after upstream commit followed by idempotent model retry without duplicate mutation, conflicting parameters returned as non-retryable domain refusals (cached against repeats, no `ERROR` tracebacks, hashed in JSONL), and mid-flight SSE stream disconnect followed by safe host retry.
- **Local async decision-model postcondition example (`examples/09_decisio_gemma_postcondition.py`):**
  - Added a runnable read-only NL2SQL example wrapping local Ollama `/v1/systemone` verification (`aminroudaki/decisio-gemma`, Ollama `0.40.4+`) as an async postcondition over the core `httpx2` dependency, composed on top of fast deterministic numeric grounding checks. Includes model pre-warming (`keep_alive`), disabled client read timeouts so postcondition and run budgets own deadlines, threshold-calibration and hardware/tag notes, guidance on hybrid vs. fully local Zero-PII contours, and Zero-PII JSONL trace verification.
- **Operational docs & expanded test coverage:**
  - Updated `docs/manual.md` with the *Cancellation, Timeouts & External Side Effects* subsection (plus cross-references from parallel tool execution and lifecycle streaming), guidance on local async decision-model verifiers, a warning about bypassing attachment byte limits and worker-thread buffer offloading when constructing tasks directly, and clarifications on preserved cleaned candidate answers and operational postcondition error causes (invalid return shape and per-rule timeout expiry).
  - Updated `README.md` (`Examples` count and entries `01`–`09`; `Testing` markers for Hypothesis invariants, stress tests, benchmarks, and running FastAPI SSE integration tests with the `examples` dependency group) and `examples/README.md`.
  - Added unit, Hypothesis property/fuzz, regression, and contract tests covering off-loop GC and closed event-loop stream cleanup, non-`Exception` `BaseException` propagation, `memoryview` exclusion, eager idle-run truncation draining, concurrent LRU cache misses, `functools.partial`-wrapped async callable detection, `data:` URI byte sizing fuzz tests against stdlib oracles (plus end-to-end boundary checks for interior `=` padding), mixed small/large mutable buffer offloading, numeric overflow edge cases, JSON Schema `prefixItems` and draft-7 `definitions` traversal, public domain facade export pinning, and synthetic mid-send ASGI SSE disconnects.

### Changed
- **Tool search push resolver refactoring (`det_spine.tools.search`):**
  - Replaced the closure-based push preselection resolver with a private `__slots__`-backed callable object that reads the cache size limit dynamically at call time so runtime monkeypatching remains intact.
- **Internal cleanup & facade consistency:**
  - Switched active in-flight tool-call tracking keys from object identity to a monotonic per-run integer counter (`det_spine.runtime.deps`, `det_spine.runtime.toolset`).
  - Simplified recursive initial-message snapshotting to use a local closure instead of threading internal traversal state through recursive arguments (`det_spine.domain`).
  - Consolidated internal imports to go through the public `det_spine.domain` facade instead of its task submodule (`det_spine.service`, `det_spine.runtime.history`).
- **In-code documentation deduplication & alignment:**
  - Reorganized docstrings and comments across package facades, domain models, configuration, builder, provider retry classification, context window, history adaptation/trimming, runtime orchestration/models/output/toolset, tools, and tracing around single-source-of-truth contracts with cross-references.
  - Converted termination and finalization enum comments into attribute docstrings (clarifying that cleaned candidate answers are preserved on postcondition failure and error), separated the low-level synchronous postcondition evaluator from the sync-only validator in facade docs, removed redundant facade mirroring in favor of referencing `det_spine.domain`, corrected per-node veto precedence notes for connect timeouts vs. global transport vetoes, documented strong-reference retention for the per-run binary hash cache and direct-task construction limits, fixed runtime usage-limit and trace-truncation comments, aligned structured truncation notes and `datetime.UTC` / RST formatting across `det_spine.tools` and its tests, and clarified trace writer shutdown and synchronous inspection semantics.
- **Test suite decomposition & CI synchronization:**
  - Split oversized test modules by responsibility (builder catalogs/validation/wiring, service inputs/concurrency/lifecycle/streaming, domain model contracts vs. snapshotting, log-filter correlation, OpenAI wire payload vs. error contracts, and core streaming events vs. FastAPI SSE integration), extracted shared test factories and stubs, merged duplicated cancellation and GC scenarios, replaced hardcoded version assertions with SemVer + metadata matching, pruned legacy monolith denylist entries, and updated `.github/workflows/ci.yml` to target the separated FastAPI SSE test module.

### Fixed
- **Non-`Exception` `BaseException` propagation in streaming (`det_spine.service`):**
  - Widened the shared stream outcome error slot to accept any `BaseException`, explicitly re-raising `asyncio.CancelledError` while capturing other fatal base exceptions (such as `KeyboardInterrupt`, `SystemExit`, or custom subclasses) so they reach the stream consumer instead of being silently swallowed during stream cleanup.
- **`memoryview` handling in latest user message extraction (`det_spine.runtime.toolset`):**
  - Excluded `memoryview` alongside `bytes` and `bytearray` when inspecting sequence-typed user prompt content for dynamic toolset resolution, preventing unnecessary byte iteration (and errors on multi-dimensional or released views) consistently with domain snapshotting and history adaptation.
- **Eager truncation-marker draining under foreign queue saturation (`det_spine.tracing.writer`):**
  - Separated latched truncation markers awaiting disk output from the per-run truncated flag (retained until run close so subsequent direct writes and truncations stay rejected), waking the worker and eagerly draining idle open runs (zero in-flight commands) together with their preceding dropped-record counts — preserving `records_dropped` → `truncated_at_bytes` ordering without waiting for trace close or flush and without busy-spinning on runs that still have active in-flight commands.
- **LRU ordering on concurrent push-resolver cache misses (`det_spine.tools.search`):**
  - Restored reordering to most-recently-used after writing to the bounded LRU cache so concurrent cache misses for the same `(run_id, query_digest)` keep the refreshed entry from being prematurely evicted.
- **Async callable detection for `functools.partial` and classes (`det_spine._utils`):**
  - Unwrapped nested `functools.partial` chains before inspecting `__call__` and explicitly rejected uninstantiated classes (`type` objects), ensuring wrappers around async callable instances are accepted while sync wrappers and classes with unbound async `__call__` methods are rejected consistently across all async-callback validators.

## [0.10.1] - 2026-12-19

### Changed
- **Shared validators, DRY helpers & module decomposition:**
  - Added non-negative integer and finite-number predicates/validators in `det_spine._utils` and consolidated numeric checks across budget calculations/snapshots, trace call/finish recording, retention limit validation, tool error field validation, tool search setup, and token usage extraction.
  - Extracted shared JSON Schema traversal (reused by strict schema validation and normalization), shared postcondition unpacking (re-exported from `det_spine.domain` and reused by async evaluation and output validation), and shared runtime tool-event emitters (reused across instrumentation and toolset handling).
  - Split message inspection, inline `data:` URI sizing, and two-phase buffer snapshotting from `det_spine.domain.task` into an internal snapshot module (re-exporting all public helpers from both `det_spine.domain.task` and `det_spine.domain`, including staged snapshot/staging, user-content mapping parsing, postcondition unpacking, and event-sink validation), and extracted a dedicated runtime execution helper in `det_spine.runtime.runner` to make non-optional per-run dependency invariants explicit and close active tool calls as non-retryable failures on unhandled exceptions.
- **Hot-path optimizations:**
  - Added an optional validation-skip flag to initial-message adaptation (`det_spine.runtime.history`) so the runner avoids a redundant O(n) pass immediately after its own attachment-limit validation while keeping fail-fast checks on direct calls.
  - Updated history trimming (`det_spine.runtime.history`) to reuse already-computed per-group canonical projections instead of performing a second conversion pass (falling back only if system prompt preservation changes the message count).
  - Added a per-run SHA-256 digest cache on runtime dependencies (forwarded across pre-flight, steps, finalization, and final history accounting) to memoize digests strictly for immutable `bytes` payloads by object identity within a single run.
  - Removed redundant LRU reordering on new key insertion in the push preselection resolver cache (`det_spine.tools.search`).
- **Documentation & docstring alignment:**
  - Aligned `1 MiB` mutable-buffer offload threshold descriptions across the domain snapshot layer, service layer, `README.md`, `docs/manual.md`, and `[0.10.0]` in `CHANGELOG.md` to state that the threshold applies to the **cumulative** size of all mutable `bytearray` / `memoryview` buffers in `messages` (freezing all synchronously below `1 MiB`, offloading/deferring all at `>= 1 MiB`), and clarified CPython GIL behavior during worker-thread buffer copies (recommending immutable `bytes` when attachment limits are disabled with very large payloads under high concurrency).
  - Updated context correlation, termination reason, lifecycle event timeout-scope (deduplicated between protocol and emitter), runner initialization (`Args:` section), and agent configuration docstrings alongside `README.md` (`0.10.x` in `Use Cases`) and `docs/manual.md` (unclosed stream finalizer and async event-sink notes).

### Fixed
- **Abandoned event stream leak (`det_spine.service`):**
  - Broke the strong reference from the background producer task to the event stream via shared outcome state and a module-level producer coroutine, added closed-sink checks before enqueuing the terminal sentinel, and registered a lazy `weakref.finalize` safety net on first iteration (detached on close) that closes the sink, cancels the in-flight producer task via its event loop (thread-safely via `call_soon_threadsafe` when garbage-collected off-loop), releases both semaphores and the trace, and emits a diagnostic `ResourceWarning`.
- **Fail-fast async event-sink & numeric validation gaps:**
  - Added fail-fast async-callable validation for event sinks (`det_spine.domain`) before concurrency slot acquisition in both standard and streaming runs, rejecting synchronous handlers (including sync methods returning awaitables) with `TypeError`.
  - Tightened numeric validation across queue timeouts, concurrency caps, trace flush/close timeouts, retention limits (`max_files`, `ttl_days`), data-queue capacity (`max_queue_size` in both the trace writer and event streaming), and tool error `retry_after` fields (on both structured error payloads and controlled domain-error exceptions) against `bool`, `float` where strict `int` is required, `NaN`, `inf`, and giant-`int` `OverflowError`.
- **Active tool-call registration race & zero-timeout guard (`det_spine.runtime.toolset`):**
  - Recorded active in-flight tool calls immediately after delivering the tool-started lifecycle event without re-acquiring the internal tool-state lock, and re-checked remaining wall-clock budget and termination state before invoking the tool — closing the cancellation window and preventing zero-timeout tool invocations after backpressure stalls (covered by streaming contract and toolset backpressure unit tests).
- **Base64 `data:` URI padding & `memoryview` byte counting:**
  - Updated inline `data:` URI byte estimation (`det_spine.domain`) to subtract at most two trailing `'='` / `%3D` / `%3d` markers from the right edge (preventing underestimation from non-final or excessive padding) and to preserve trailing payload whitespace on text `data:` URIs (verified against stdlib Base64 and percent-decoding oracle tests).
  - Updated canonical history normalization (`det_spine.runtime.history`) to use `.nbytes` for `memoryview` and excluded `memoryview` from sequence iteration during message adaptation and normalization.
- **FastAPI SSE example cleanup (`examples/07_fastapi_integration.py`):**
  - Wrapped SSE iterator closure in an async coroutine for Starlette background tasks (preventing unawaited-coroutine `RuntimeWarning` and ensuring generator closure on disconnect between yields), added exception handling after response start to prevent ASGI `RuntimeError` (emitting a sanitized `error` event only when the terminal `finished` event was not yet sent), and moved logging setup from module import time into lifespan and CLI startup.

## [0.10.0] - 2026-12-16

### Added
- **Lifecycle event streaming:**
  - Frozen slotted lifecycle event models (`RunStartedEvent`, `StepStartedEvent`, `ToolStartedEvent`, `ToolFinishedEvent` with required `duration_ms: int`, Zero-PII `PostconditionCheckedEvent`, `FinalizingEvent`, and invariant-checked `FinishedEvent` with `status: Literal['completed', 'failed', 'cancelled']`), `AgentEvent` union, `EventSink` protocol, and fail-open `emit_agent_event()` (catching `Exception` without affecting `Budget` or `Trace`, and never catching `asyncio.CancelledError`) in `det_spine.domain.events` (re-exported from `det_spine.domain` and `det_spine`).
  - `@runtime_checkable` `StreamingAgentRunner` protocol (`run_streaming(task, *, trace, event_sink)`) in `det_spine.runner` (re-exported from `det_spine`), keeping `AgentRunner.run(task, *, trace)` unchanged so plain `AgentRunner` implementations never trigger false-positive `isinstance(..., StreamingAgentRunner)` checks.
  - Push-based lifecycle event instrumentation across `PydanticAgentRunner.run_streaming()`, `InstrumentedModel`, `det_spine.runtime.toolset`, `validate_output()`, and `finalize_after_max_steps()`, featuring 1-based LLM `step` indexing (including transient retries) and guaranteed `ToolStartedEvent` ↔ `ToolFinishedEvent` pairing by `tool_call_id` on all handled paths (including `failed_actions` cache hits, unmanaged/unknown tool calls redacted to `'<unknown>'`, and handled `BUDGET_TIME` tool interrupts).
  - Bounded backpressure async iterator `AgentEventStream` (`DEFAULT_EVENT_QUEUE_SIZE = 64`, `result`, `closed`, `aclose()`, `async with` and `contextlib.aclosing()` support), `AgentService.stream(..., max_queue_size=...)` (synchronously validating arguments, deep-snapshotting non-binary structures, and deferring `asyncio.to_thread()` offloading of all mutable `bytearray` / `memoryview` buffers until iteration starts once their cumulative size reaches `LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES` (1 MiB)), and optional `event_sink: EventSink | None = None` on `AgentService.run()`, backed by a shared `_execute_prepared_run()` resource core with task-scoped `bind_run_id`.
  - FastAPI Server-Sent Events (`POST /chat/stream`) endpoint in `examples/07_fastapi_integration.py` demonstrating `async with agent_service.stream(...) as events:` and clean runner/resource cancellation on client disconnect.
- **Asynchronous postconditions & nested timeouts:**
  - `AsyncPostcondition`, `PostconditionFn`, `PostconditionSpec` (`fn`, optional `name`, optional `timeout_seconds` rejected fail-fast on synchronous callables), `PostconditionInput`, identity-preserving `validate_postcondition_input()` (with `spec.name` conflict checks), and `evaluate_postcondition_async()` (closing unexpected coroutines returned dynamically by synchronous callables via `res.close()` before raising `TypeError` to prevent `RuntimeWarning`) in `det_spine.domain.postcondition` (re-exported from `det_spine.domain` and `det_spine`).
  - Nested `asyncio.timeout(budget.remaining_seconds())` and `asyncio.timeout(spec.timeout_seconds)` scopes in `async def validate_output()` (`det_spine.runtime.output`), deterministically separating overall run wall-clock exhaustion (`TerminationReason.BUDGET_TIME`, `answer=None`), individual rule timeout (`TerminationReason.POSTCONDITION_ERROR` preserving candidate `answer`), and internal verifier `TimeoutError` (`TerminationReason.POSTCONDITION_ERROR` preserving candidate `answer`).
- **Attachment byte limits, zero-copy fast path & worker-thread snapshotting:**
  - `DEFAULT_MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024` (20 MiB) and `ContextLimits.max_attachment_bytes: int | None` in `det_spine.context.context_window` (re-exported from `det_spine.context` and `det_spine`), `max_attachment_bytes` enforcement in `validate_initial_messages()`, `snapshot_initial_messages_async()`, `stage_initial_messages()`, `AgentService`, and `PydanticAgentRunner`, rejecting oversized attachments before concurrency slot acquisition and `Trace` creation.
  - Pre-copy byte measurement using `data.nbytes` for `memoryview`, `len(data)` for `bytes` / `bytearray`, and O(n)-time / O(1)-memory decoded byte sizing for inline `data:` URIs in `image_url` / `ImageUrl` (rejecting malformed `data:` URIs missing `','` and ignoring external `http(s)://` URLs), zero-copy snapshot pass-through for `BinaryContent` with immutable `bytes` and `vendor_metadata is None`, and `asyncio.to_thread()` offloading (with shielded drain on cancellation) for all mutable `bytearray` / `memoryview` buffers once their cumulative size reaches `LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES` (1 MiB).
- **Configurable temporary tool-failure log level:**
  - `TemporaryFailureLogLevel = Literal['warning', 'info', 'debug']` (`det_spine.tools.tool`, re-exported from `det_spine.tools` and `det_spine`), `ToolSettings.temporary_failure_log_level` (default `'warning'`), and `temporary_failure_log_level` on `ToolRegistry`, `domain_refusal_result()`, and `handle_execution_exception()` (wired from `AgentConfig.tool_defaults` in `det_spine.builder`), controlling standard log verbosity strictly for controlled `ToolError` returns and `ToolDomainError` refusals carrying `ToolErrorCode.TEMPORARY_FAILURE` without affecting `EXECUTION_FAILED` (`WARNING`), `DOMAIN_REFUSED`/`VALIDATION` (`DEBUG`), or uncaught temporary exceptions (`ERROR` with `exc_info`).

### Changed
- **Behavioral default (migration note):** `ContextLimits.max_attachment_bytes` now defaults to `DEFAULT_MAX_ATTACHMENT_BYTES` (`20 * 1024 * 1024`, 20 MiB; YAML and JSONL traces from `0.9.2` remain fully compatible). Agents built from `AgentConfig` / YAML that process more than 20 MiB of cumulative binary attachments or decoded inline `data:` URIs per run must either raise the byte limit or explicitly disable it via `max_attachment_bytes: null` under `context:` in YAML (`ContextLimits(max_attachment_bytes=None)` in Python). Direct `AgentService(..., max_attachment_bytes=None)` construction keeps `None` as its default for backward compatibility with custom runners in code and tests (combining via `min()` with `runner.max_attachment_bytes` when wrapping a `PydanticAgentRunner` with a non-`None` cap).
## [0.9.2] - 2026-12-11

### Added
- Added public keyword-only `snapshot: bool = True` (with `@overload` signatures) to `validate_initial_messages()` in `det_spine.domain.task` (`snapshot=False` validates message structure in place without deep-copying and returns `None`), replacing cross-layer imports of private `_validate_initial_messages`.
- Added optional keyword-only `elapsed_seconds: float | None = None` to `Budget.snapshot()` in `det_spine.domain.budget` with fail-fast validation against `bool`, negative, and non-finite values.
- Added cross-layer private import AST isolation guard (`test_cross_layer_private_imports_ast_guard`) in `tests/test_architecture.py` forbidding imports of `_`-prefixed symbols or private submodules across `det_spine` subpackages and root modules.

### Changed
- Widened `ContextLimits.chars_per_token` (`CHARS_PER_TOKEN = 4.0`) in `det_spine.context.context_window` from `int` to `float` (`gt=0`, `allow_inf_nan=False`, rejecting `bool`) and updated `_estimate_preflight_min_cost()` in `det_spine.runtime.instrumentation` to compute `int(estimated_chars / limits.chars_per_token)`, supporting fractional token densities (such as `2.5` for mixed RU/EN + JSON prompts) while staying backward-compatible with integer YAML values.
- Short-circuited inactive `Trace` instances (`writer=None`, closed, or size-capped) via `_is_active` in `det_spine.tracing.recorder` before computing `stable_hash(...)`, `sorted(set(known_tools))`, UTF-8 byte lengths, or `Budget.snapshot()`, while running fail-fast `O(1)` argument checks (including strict non-negative `int` validation for `dropped_msgs` in `Trace.step()` and `Trace.finalize()`) beforehand.
- Documented `ToolError` and synchronized `ToolDomainError` (`det_spine.tools.tool`) and `build_agent_services()` (`det_spine.builder`) docstrings with `domain_refusal_result()` logging (`DEBUG` by default; per-call `WARNING` without `exc_info` on `TEMPORARY_FAILURE` and `EXECUTION_FAILED`) and cycle-safe `WrapperModel` unwrapping in `infer_provider()`, alongside `docs/manual.md` and `README.md`.

### Fixed
- Passed the single pre-sampled `elapsed` value from `Trace.finish()` (`det_spine.tracing.recorder`) into `budget.snapshot(elapsed_seconds=elapsed)` so `finish['seconds']` and `finish['budget']['seconds']` stay synchronized across `.1f` rounding boundaries.
- Protected `Task._from_validated()` / `Task._check_initial_messages()` (`det_spine.domain.task`) with an identity-checked module-private sentinel (`_PREVALIDATED_TOKEN = object()`) so external `Task.model_validate(..., context=...)` calls cannot bypass initial-message validation or deep-snapshotting.

## [0.9.1] - 2026-12-10

### Added
- Added configurable `chars_per_token: int = 4` to `ContextLimits` (`AgentConfig.context`) so non-ASCII workloads (such as Cyrillic or CJK) can tune the pre-flight minimum input cost heuristic.
- Added numeric run totals (`steps`, `tokens`, `cost`, `seconds`) to `finish` JSONL trace records alongside the stringified `budget` snapshot, keeping `seconds` consistent with `AgentResult.seconds`.
- Added step-level tool visibility and history-trimming telemetry (`visible_tools` and `dropped_msgs`) to `step` and `finalize` JSONL trace records.
- Added the `Hardened Profile` configuration preset (`strict_usage=True`, `fail_closed_on_budget=True`, `postcondition_limit=1`, `truncation_limit=1`) to `docs/manual.md`.

### Changed
- `AgentService.run()` now emits a one-shot `WARNING` (`error_code='postcondition_disabled_for_run'`) per service instance when an explicit `postcondition=None` disables a configured default service `postcondition`.
- Returning a `ToolError` directly from a tool with `ToolErrorCode.EXECUTION_FAILED` or `ToolErrorCode.TEMPORARY_FAILURE` now logs at `WARNING` (with `retryable` in `extra`) instead of `DEBUG`, while preserving `is_user_message=True` so `Trace.tool()` hashes the error message.
- Eliminated redundant deep-snapshot passes over `initial_messages` during `AgentService.run()` so starting conversation history is validated and snapshotted once per run while preserving full validation on `Task(...)`.
- Clarified in `Trace.tool()` and `docs/manual.md` that `error_hash` and `error_chars` are computed from `ToolError.message` after its 2,000-character truncation, and synchronized `README.md` and `docs/manual.md`.

## [0.9.0] - 2026-12-09

### Added
- **Domain statuses & verification:**
  - `IncompleteReason` `StrEnum` (`MAX_OUTPUT_TOKENS`, `CONTENT_FILTER`, `ERROR`, `UNKNOWN`) in `det_spine.domain.types` (re-exported from `det_spine`), replacing raw string literals on `Reply.incomplete_reason`.
  - Dedicated `TerminationReason` outcomes in `det_spine.domain.reason`: `LLM_TIMEOUT`, `OUTPUT_TRUNCATED`, `CONTENT_FILTER`, and `POSTCONDITION_FAILED`.
  - `AgentResult.verified: bool` field in `det_spine.domain.result` enforcing the invariant `verified is True` if and only if `reason is TerminationReason.DONE`.
  - Singleton sentinel `Unset` / `UNSET` (`det_spine.domain.types`, re-exported from `det_spine`) to distinguish omitted `postcondition` overrides from explicit `None`.
- **Policy & retry controls:**
  - Per-agent transient LLM retry configuration `RetrySettings` (`max_retries` `0..2`, default `1`; `backoff_seconds`, default `1.0`; `min_timeout_seconds`, default `5.0`) and `DEFAULT_RETRY_SETTINGS` in `det_spine.domain.policy` (re-exported from `det_spine`) wired via `AgentConfig.retry` (`det_spine.config`), plus shared retry execution helpers (`execute_with_retry`, `has_retry_budget`, `retry_backoff`, `RetrySuccess`, `RetryFailure`) in `det_spine.runtime.retry`.
  - Generation, verification, and fail-closed budget controls on `AgentPolicy` (`det_spine.domain.policy`):
    - `truncation_limit: int = 1` (`0..3`) bounding `IncompleteReason.MAX_OUTPUT_TOKENS` replies without intervening progress (`StepProgressState.truncation_steps_since_progress`, decoupled from `empty_limit` / `consecutive_no_progress_steps` and reset only on a valid progress step) before terminating with `TerminationReason.OUTPUT_TRUNCATED`.
    - `postcondition_limit: int | None = None` (`0..10`) bounding failed postcondition retries before terminating with `TerminationReason.POSTCONDITION_FAILED` while preserving the last candidate `answer` (`verified=False`).
    - `fail_closed_on_budget: bool = False` forcing `answer=None` and `Finalization.NONE` on all `BUDGET_*` terminations (skipping `finalize_after_max_steps()` on `BUDGET_STEPS`).
    - `DEFAULT_MAX_TOOL_CALLS_PER_STEP = 8` (re-exported from `det_spine`).
- **Billing, usage, providers & concurrency:**
  - Immutable `TariffRates` billing schedule (`input_cost_per_million`, `output_cost_per_million`, and optional `cached_input_cost_per_million`, `cache_write_cost_per_million`, `reasoning_output_cost_per_million` overrides) with `calculate_cost()` in `det_spine.domain.budget` (re-exported from `det_spine.domain` and `det_spine`).
  - Fail-closed token usage flag `strict_usage: bool = False` on `ModelSettings` (`det_spine.config`), `LLMRunConfig` (`det_spine.runtime.deps`), `build_pydantic_runner()` / `PydanticAgentRunner` (`det_spine.runtime.runner`), and `extract_response_usage()` (`det_spine.runtime.output`, forwarded by `det_spine.builder`): rejects responses lacking valid usage (`usage is None`, missing input/output token counts, or both `in_tokens == 0` and `out_tokens == 0`), mapping regular steps to `TerminationReason.LLM_ERROR` and finalizer calls to `Finalization.FALLBACK` / `NONE` (`accounting_failed`).
  - Chat Completions model factory `create_openai_chat_model(settings, *, client, profile=None)` in `det_spine.runtime.models` (re-exported from `det_spine.runtime` and lazily exposed from `det_spine`), validating `AsyncOpenAI` via `validate_openai_client()` without injecting `openai_store=False` for strict third-party `/v1/chat/completions` gateways and supporting `OpenAIModelProfile` compatibility overrides.
  - Non-connect request/transport timeout detector `is_timeout_error()` in `det_spine.providers.errors` (re-exported from `det_spine.providers`).
  - Two-level concurrency limiting via optional `AgentConfig.max_concurrent_runs`, `build_agent_services(..., agent_semaphores=...)`, and `AgentService(..., agent_semaphore=...)`: acquires `agent_semaphore -> semaphore` under a shared `queue_timeout_seconds` deadline so slow agents cannot starve the global pool, with safe permit rollback on timeout or cancellation.
- **Context window & pre-flight checks:**
  - Pre-flight step cost check in `InstrumentedModel._prepare_step_context()` (`det_spine.runtime.instrumentation`): enforces `remaining_cost <= 0.0` whenever `budget.remaining_cost()` is finite (`max_cost > 0`) — including when `tariff is None` — and estimates a conservative lower-bound input cost from `estimate_message_size()` (`chars // 4` multiplied by the lowest configured input/cache tariff rate) when `tariff is not None`, running strictly in `time -> tokens -> cost` order (`kind='preflight_cost'`, terminating with `TerminationReason.BUDGET_COST` before step increment).
  - Optional `tail_observation: str | None = None` parameter on `trim_model_messages()` and `prepare_model_history()` (`det_spine.runtime.history`) to attach an ephemeral trailing `[observation]` `UserPromptPart` to the active turn without mutating `system_prompt`.
  - Structural multimodal typing aliases `MessageContent` and `MultimodalContentItem` (`det_spine.domain.types`, re-exported from `det_spine`) and shared mapping parser `parse_user_content_mapping()` (`det_spine.domain.task`).
- **Tools, correlation & internal runtime:**
  - Controlled domain refusal exception `ToolDomainError` and `ToolErrorCode.DOMAIN_REFUSED` (`det_spine.tools.tool`, re-exported from `det_spine.tools` and `det_spine`), plus `ToolError.__post_init__` field validation (`error_code`, non-empty `message`, `hint`, `retryable`, finite non-negative `retry_after` coerced to `float`), `ToolError.is_user_message` (`kw_only=True`), and 2,000-char message cap: handled without `logger.error` (logged at `DEBUG`), cached in `failed_actions` when `retryable=False` (`ToolFailed`), surfaced via `ModelRetry` when `retryable=True`, and redacted to `message=None` with `error_hash` and `error_chars` in `Trace.tool()`.
  - Strict JSON Schema option `Tool.strict: bool | None = None` (`det_spine.tools.tool`) with fail-fast recursive validation (`validate_strict_json_schema()`) for `additionalProperties: false` and required properties, normalized (`required: []` on empty object schemas) and forwarded to `ToolDefinition.strict` in `_make_tool_prepare()` (`det_spine.runtime.toolset`).
  - Zero-dependency `run_id` context correlation backed by stdlib `contextvars` (`get_current_run_id()` and `RunIdLogFilter` in `det_spine._context`, re-exported from `det_spine.tracing` and `det_spine`, designed for `logging.Handler.addFilter(...)` with `%(run_id)s` formatters), plus `'run_id': get_current_run_id()` injected into `extra` across internal `det_spine` log records.
  - Shared internal runtime module `det_spine.runtime._internal` consolidating cross-module runtime signals and constants (`_TERMINATION_REASON_PRIORITY`, `_merge_termination_reason`, `_RunnerAbort`, `_PostconditionAbort`, `_TerminationAbort`, `_DISCARDED_RESPONSE_FLAG`, `_DET_SPINE_TOOLSET_ATTR`), enforced by `test_runtime_private_imports_hygiene_ast_guard`.

### Changed
- **BREAKING:** `AgentResult` now enforces `verified is True` iff `reason is TerminationReason.DONE` via `_check_verified_consistency`; callers constructing `AgentResult(reason=TerminationReason.DONE, ...)` directly must pass `verified=True`.
- **BREAKING:** `AgentService.run(..., postcondition=UNSET)` now defaults `postcondition` to `UNSET` (inheriting the service default) instead of `None`; passing `postcondition=None` explicitly disables final-answer verification for that run (`TerminationReason.DONE_UNVERIFIED`).
- **BREAKING:** `AgentPolicy.max_tool_calls_per_step` now defaults to `DEFAULT_MAX_TOOL_CALLS_PER_STEP` (`8`) instead of `None`; pass `None` (`null` in YAML) explicitly to disable single-step tool fan-out limits.
- **BREAKING:** Non-connect per-call request and transport timeouts (`ModelSettings.request_timeout_seconds`, `TimeoutError`, `openai.APITimeoutError`, `httpx2` / `httpx` read/write/pool timeouts) while overall run `BudgetLimits.max_seconds` remains now terminate immediately with `TerminationReason.LLM_TIMEOUT` (`kind='llm_timeout'`, never retried to prevent double-billing) instead of `TerminationReason.LLM_ERROR`.
- **BREAKING:** `IncompleteReason.CONTENT_FILTER` (including OpenAI Responses API refusal blocks) now terminates immediately with `TerminationReason.CONTENT_FILTER`, and `IncompleteReason.MAX_OUTPUT_TOKENS` is bounded independently by `AgentPolicy.truncation_limit` (`TerminationReason.OUTPUT_TRUNCATED`) instead of sharing `empty_limit` (`TerminationReason.NO_PROGRESS`).
- **BREAKING:** Replaced the five flat `*_cost_per_million` fields/parameters with `tariff: TariffRates` on `ModelSettings` (`det_spine.config`, `model.tariff.*` in YAML) and `tariff: TariffRates | None = None` on `LLMRunConfig` (`det_spine.runtime.deps`), `build_pydantic_runner()` / `PydanticAgentRunner.__init__()` (`det_spine.runtime.runner`), and `extract_response_usage()` (`det_spine.runtime.output`).
- **BREAKING:** `trace_writer` is now a required keyword-only argument on `build_agent_services()` and `build_agent_services_from_yaml()` (validated fail-fast against non-`TraceWriter` values and closed writers); passing `trace_writer=None` explicitly disables tracing and emits a startup `WARNING` (`error_code='tracing_disabled'`).
- When `AgentPolicy.postcondition_limit` is exhausted on the final allowed step (`step == max_steps`), `TerminationReason.POSTCONDITION_FAILED` takes precedence over `TerminationReason.BUDGET_STEPS` without invoking `finalize_after_max_steps()`.
- Updated `estimate_message_size()` in `det_spine.context.context_window` to count tool call names and compact JSON/raw arguments from `message.get('tool_calls')` alongside `content` (without altering `messages_to_canonical_history()`), preventing `content=None` tool-call turns from bypassing context budgets.
- Replaced unconditional hard-pinning of the initial turn (group `0`) in `_trim_model_messages_with_budget()` (`det_spine.runtime.history`) with soft-pinning: group `0` is retained ahead of intermediate turns while budget permits, but dropped cleanly before raising `ContextOverflow` when hard-pinned active or capability turns require the space.
- Moved the one-shot 80% `Budget.soft_warning()` injection in `InstrumentedModel._prepare_step_context()` from `system_prompt` to a trailing `[observation]` `UserPromptPart` on the active request, keeping `system_hash` invariant across all regular steps to preserve provider prefix caching (while `FINALIZE_ANCHOR` remains in system instructions during `finalize_after_max_steps()`).
- Made `Message(Protocol)` (`det_spine.service`) covariant via read-only `@property` attributes (`role`, `content: MessageContent`), and upgraded `validate_initial_messages()` / `AgentService.run()` to deep-snapshot nested multimodal structures (including `tuple`/`set`/`frozenset`, `vendor_metadata`, and freezing `bytearray`/`memoryview` buffers to `bytes`) while rejecting cyclic structures fail-fast with `ValueError` before semaphore acquisition.
- Decomposed flat `PydanticRunDeps` into structured sub-dataclasses (`LLMRunConfig`, `StepProgressState`, `ToolRunState`, and `PydanticRunDeps.create()`) in `det_spine.runtime.deps`, and made `ToolConcurrencyGate` public in `det_spine.runtime.toolset`.
- Updated `README.md`, `docs/manual.md`, `examples/README.md`, and `examples/` (`01`, `02`, `03`, `04`, `05`, `06`, `agents.yaml`) for `TariffRates`, `get_current_run_id()` / `RunIdLogFilter` handler attachment, `ToolDomainError`, `Tool.strict`, `postcondition=UNSET`/`None`, invariant `system_hash`, and `PRAGMA query_only = ON` + CTE (`WITH ... SELECT`) support in NL2SQL.

### Removed
- **BREAKING:** Removed the `structlog` runtime dependency from `det-spine/pyproject.toml` and `structlog.contextvars` binding from `det_spine.service` (enforced via AST isolation guard in `tests/test_architecture.py`).
- **BREAKING:** Removed legacy public and submodule exports: `AgentContextWindow` from `det_spine.__all__` and `det_spine.context.__all__`, `ToolRegistry.schemas()`, `MAX_ESTIMATED_CHARS` / `MAX_MESSAGES` / `PER_TOOL_MSG_LIMIT` / `RESERVED_OUTPUT_CHARS` from `det_spine.runtime.history.__all__`, and the `max_messages` parameter from `trim_model_messages()` and `prepare_model_history()`.

### Fixed
- Fixed `_valid_fallback()` in `det_spine.tools.truncation` to try the preferred empty-container literal (`"[]"` for lists, `"{}"` for dicts) before string/scalar fallbacks so `truncate_for_model()` preserves the outer JSON container type whenever `max_chars >= 2` (eliminating unreachable `'[]'` / `'{}'` / `'null'` branches), and synchronized `docs/manual.md` with `truncate_for_model()`.

## [0.8.2] - 2026-12-03

### Changed
- Added a one-shot `WARNING` log per distinct unrecognized explicit `provider` in `_build_agent_services()` (`det_spine.builder`) so configuration typos (e.g. `provider: OpenAI`) do not silently disable HTTP `429` retries.
- Keyed the Push preselect LRU cache in `create_tool_search_toolset()` (`det_spine.tools.search`) by `(run_id, sha256(query))` instead of raw `query` text to bound per-toolset memory on long prompts.
- Upgraded `_tokenize()` in `InMemoryBM25SearchBackend` (`det_spine.tools.search`) with Unicode `NFKC` normalization and combining-diacritics (`Mn`) stripping while preserving Cyrillic `й`, enabling NFD-safe and diacritic-insensitive matching for accented Latin, Greek, and Cyrillic queries.
- Compacted `InMemoryBM25SearchBackend` index storage (`slots=True` on `_IndexedDoc`, plain `dict[str, int]` term-frequency maps, and shared `_EMPTY_TF` for empty fields) and enforced upper `index_mem_mb` budgets in `tests/tools/test_search_benchmark.py`.
- Documented the point-in-time snapshot semantics of `ToolContext.remaining_seconds` (`det_spine.tools.context`), clarified PII-minimized pseudonymized tracing guarantees in `README.md`, and added contract tests for idempotent `ToolOutput.activate_tools` reactivation and `search_tools` `repeat_limit` enforcement.

### Fixed
- Moved the `remaining <= 0` wall-clock check ahead of `budget.steps += 1` in `InstrumentedModel._request_with_retry()` (`det_spine.runtime.instrumentation`) so expiring during retry backoff sleep does not consume an unstarted LLM step.
- Hardened `get_header_ci()` (`det_spine._utils`) for symmetric case-insensitive lookup and exception safety across both `Mapping` and non-`Mapping` header containers.
- Updated `_truncate_tool_return_parts()` (`det_spine.runtime.history`) to use `isinstance(part, ToolReturnPart)` instead of exact type matching so `ToolReturnPart` subclasses are truncated consistently during history trimming.

## [0.8.1] - 2026-12-02

### Added
- Fail-fast tariff validation (`validate_tariff_rates()` in `det_spine.runtime.deps`), invoked in `PydanticRunDeps.__post_init__` and `PydanticAgentRunner.__init__` before mutating external `Agent` instances: rejects incomplete base `input_cost_per_million` / `output_cost_per_million` pairs, orphan cache/reasoning tariff overrides without base rates, and negative, `bool`, or non-finite numbers.
- Canary contract tests in `tests/runtime/test_runner.py` verifying `WrapperModel._settings` / `wrapped` invariants (`test_private_wrapper_model_settings_contract`) and `_SpineDynamicToolset(WrapperToolset)` compatibility with `_validate_external_agent()`.
- Opt-in scalability, ranking-recall, and hybrid Push memoization benchmarks (`tests/tools/test_search_benchmark.py`, `@pytest.mark.benchmark`, excluded from default `pytest` runs) across synthetic catalogs of 100, 1,000, and 10,000 tools, plus a fifth `parallel_abort` workload profile in `tests/contract/test_concurrency_stress.py` verifying zero-drop parallel tool trace completeness under load.
- Operational manual (`docs/manual.md`, included in `sdist` and linked from `README.md`) covering `concurrency_safe=True` safety criteria, `ContextLimits` character-heuristic caveats, and `InMemoryBM25SearchBackend` Unicode language scope.

### Changed
- Added bounded per-run LRU memoization (`OrderedDict`, 256 entries keyed by `(run_id, query)`) to the Push preselect resolver in `create_tool_search_toolset()` (`det_spine.tools.search`) so steps 2..N reuse step-1 preselection results without hitting `backend.search(...)` again while leaving transient errors uncached.
- Upgraded `InMemoryBM25SearchBackend` (`det_spine.tools.search`) to Unicode `casefold()` and `[\W_]+` tokenization (supporting accented Latin, German `ß`/`ss`, Greek, Cyrillic, and other whitespace/punctuation-delimited Unicode scripts alongside `snake_case` splitting) and separated exact-token scoring (`_EXACT_WEIGHT = 1.0`) from 4–6 char prefix stems (`_STEM_WEIGHT = 0.25`) using true word-count field lengths without stem inflation.
- Made `httpx` an optional import in `det_spine.providers.errors` so environments installing only `det_spine`'s declared runtime dependencies (`httpx2` + `openai`) import and classify retryable errors without requiring `httpx`.
- Updated `resolve_model_settings()` in `det_spine.runtime.models` to read `getattr(current, '_settings', None)` on `WrapperModel` layers instead of delegating through `WrapperModel.settings`, preserving cycle safety across self-referential wrapper chains.
- Restructured and deduplicated the `tests/` suite to mirror package boundaries (`tests/tools/`, `tests/runtime/`, and `tests/contract/`), consolidating shared fixtures and helpers in `tests/_testing.py`.

### Fixed
- Fixed parallel tool batch accounting in `_make_tool_handler()` (`det_spine.runtime.toolset`) to record `Trace.tool()` and update `has_tool_results`, `last_tool_ok`, `activated_tools`, and `failed_actions` unconditionally in Phase 3 before checking `deps.termination_reason` or post-call budget exhaustion, preventing silent trace/state loss for in-flight sibling tool calls when a parallel batch aborts.
- Made `last_tool_ok` selection for `Finalization.FALLBACK` deterministic on parallel `concurrency_safe=True` batches by tracking `(step, index)` declaration order (`deps.tool_call_order` / `deps.last_tool_ok_order`) instead of wall-clock completion order.
- Unified parallel termination precedence via `_TERMINATION_REASON_PRIORITY` and `_merge_termination_reason()` (`det_spine.runtime.deps`), merging racing `deps.termination_reason` updates across `_make_tool_handler()` (`det_spine.runtime.toolset`) and ordering multiple `_TerminationAbort` leaves in `_extract_expected_from_group()` (`det_spine.runtime.runner`) (`BUDGET_TIME` > `BUDGET_TOKENS` > `BUDGET_COST` > `REPEATED_ACTION` > `BUDGET_STEPS` > `NO_PROGRESS` > `LLM_ERROR` > `CONTEXT_OVERFLOW`).

## [0.8.0] - 2026-12-01

### Added
- Cache and reasoning token billing support: added `cached_tokens` and `cache_write_tokens` to `Reply` and `Trace.step()` / `Trace.finalize()`, optional `cached_input_cost_per_million`, `cache_write_cost_per_million`, and `reasoning_output_cost_per_million` overrides to `ModelSettings` (falling back to base rates when `None` without double-counting), and `ExtractedUsage` in `det_spine.runtime.output` with `usage.details` fallback and inconsistent-gateway clamping.
- Configurable per-agent `ContextLimits` (`DEFAULT_CONTEXT_LIMITS`, `max_messages`, `max_estimated_chars`, `reserved_output_chars`, `per_tool_msg_limit`, `multimodal_part_weight`) on `AgentConfig.context` and `ModelSettings.request_timeout_seconds` (default `120.0`), propagated through pre-flight, regular steps, and `finalize_after_max_steps()`.
- Anti-fanout guard (`AgentPolicy.max_tool_calls_per_step`) discarding oversized tool batches before execution as no-progress steps toward `empty_limit` with `tool_fanout_exceeded` trace events.
- Opt-in parallel tool execution (`Tool.concurrency_safe = False` by default, `AgentPolicy.max_concurrent_tools = 4`) backed by a writer-preference RW gate (`_ToolConcurrencyGate`) and per-fingerprint batch deduplication (`fp_locks`).
- Read-only `ToolContext` (`det_spine.tools.context`, `Tool.takes_context = False`) and shallow-immutable `Task.metadata` / `AgentService.run(..., metadata=...)` (validated and snapshotted before semaphore acquisition, exposed via `MappingProxyType`).
- Side-channel tool activation (`ToolOutput.activate_tools` → `ToolResult.activated_tools`, scoped against `activatable_tools`), explicit `Toolset` abstraction (`ToolsetMode.STATIC` / `ToolsetMode.DYNAMIC`, `ToolSelectContext`, `ToolResolver`), `AgentConfig.toolsets`, `select_toolsets()`, and `_SpineDynamicToolset` adapter with multimodal `last_user_message` extraction and `on_resolve_error` (`'fallback'` / `'fail'`) handling.
- Zero-dependency hybrid (Push + Pull) tool search module `det_spine.tools.search` (`ToolSearchEntry`, `ToolSearchBackend`, `InMemoryBM25SearchBackend`, `create_tool_search_toolset`) re-exported from `det_spine.tools` and `det_spine`, plus E2E example `examples/06_dynamic_tool_search.py` across 25 enterprise entity tools.

### Changed
- **BREAKING (submodule import):** `extract_response_usage()` in `det_spine.runtime.output` now returns a frozen `ExtractedUsage` dataclass instead of a 4-tuple `(in_tokens, out_tokens, reasoning_tokens, cost)`; direct callers unpacking the positional tuple must switch to attribute access (`usage.in_tokens`, `usage.cost`, etc.). Standard `AgentService` / `PydanticAgentRunner` consumers are unaffected.
- Increased `Budget.snapshot()['cost']` string formatting precision from 4 to 6 decimal places (`.4f` → `.6f`, e.g. `'0.000001/0.5'`) to match `AgentResult.cost` and JSONL trace `cost` rounding; downstream consumers or tests matching the exact string format in snapshots or trace `budget` fields should update their expectations.
- `infer_provider()` in `det_spine.runtime.models` now recognizes `OpenAIChatModel` alongside `OpenAIResponsesModel` (including through `WrapperModel` layers) so HTTP `429` retries work out of the box for `/v1/chat/completions`.
- Updated `AgentConfig._check_tool_defaults` so `tool_defaults` is required whenever `tools` is non-empty/omitted or `toolsets` is non-empty (and forbidden only when both `tools == ()` and `toolsets == ()`).
- Marked built-in `get_datetime` tool in `create_base_tools()` with `concurrency_safe=True`.

### Security
- Redacted unknown (and currently hidden deferred) tool names in `Trace.step()` and `Trace.finalize()` as `<unknown:<12hex>>` matching `Trace.tool()` `tool_name_hash` when `known_tools` is provided.
- Enforced zero-PII isolation for `Task.metadata` (never exposed in LLM tool schemas or serialized into JSONL trace files).

## [0.7.1] - 2026-11-27

### Added
- `validate_initial_messages()` helper in `det_spine.domain.task` (re-exported from `det_spine.domain`) for fail-fast validation of starting conversation histories and multimodal user content items.
- Structural and behavioral canary tests in `tests/contract/test_tracing_and_wire_contracts.py` verifying all five private `pydantic_ai.Agent` attributes inspected by `_validate_external_agent()` (`_output_validators`, `_function_toolset`, `_user_toolsets`, `_dynamic_toolsets`, `_cap_toolsets`) and rejecting external agents with dynamic or capability toolsets.
- Runnable end-to-end examples in `examples/` (`01_classification.py`, `02_tools_resilience.py`, `03_budget_finalization.py`, `04_nl2sql_and_zero_pii_trace.py`, `05_yaml_multi_agent.py`, `agents.yaml`, and `examples/README.md`) covering strict JSON postconditions, tool validation/truncation/anti-loop resilience, 80% `soft_warning()` (`system_hash`) and `Finalization.LLM` / `FALLBACK`, read-only NL2SQL with zero-PII `TraceWriter` verification, and multi-agent YAML configuration with multi-turn history.

### Changed
- **BREAKING:** `Task.initial_messages` in `det_spine.domain.task` is now required and must be non-empty (no longer defaults to `[]`), enforcing `validate_initial_messages()` at construction time for roles (`'user'` / `'assistant'`) and multimodal user content items.
- Restored a defense-in-depth `UsageLimits(request_limit=task.budget_limits.max_steps * 2 + 3, total_tokens_limit=None)` ceiling in `PydanticAgentRunner.run()` while keeping `Budget` authoritative and preserving `finalization_overrun` / last-step answer retention.
- Documented the one-shot 80% `Budget.soft_warning()` policy and `system_hash` / `window_hash` stability contract in `det_spine.domain.budget` and `det_spine.runtime.instrumentation`.
- Narrowed `InstrumentedModel._record_usage_and_trace()` return value from 5 items to `(cleaned_response, reply, tool_calls)` while keeping raw `tool_calls` separate for `_audit_unmanaged_tool_calls()`.
- Updated `det_spine.runtime.instrumentation` and `det_spine.runtime.finalizer` to read `LLM_DEFAULT_TIMEOUT_SECONDS` via module reference (`_retry.LLM_DEFAULT_TIMEOUT_SECONDS`) for consistent test patching.

### Fixed
- Hardened usage accounting and `Reply` construction in `extract_response_usage()`, `normalize_model_response()`, `messages_to_canonical_history()`, `InstrumentedModel._record_usage_and_trace()`, and `finalize_after_max_steps()`: strictly validates `in_tokens`, `out_tokens`, `reasoning_tokens`, and `cost` (including `response.cost()` fallbacks), coerces non-string `ToolCallPart` `id`/`name` fields to `''`, and wraps the full accounting block so malformed metrics or tool envelopes map cleanly to `TerminationReason.LLM_ERROR` (`malformed_tool_call`) or `Finalization.FALLBACK` (`accounting_failed`) instead of raising unhandled `ValidationError`/`ValueError`.
- Added fail-fast `validate_initial_messages()` before semaphore acquisition in `AgentService.run()` and closed the fallback pass-through in `_adapt_user_content_item()` (`det_spine.runtime.history`), rejecting arbitrary non-string/non-mapping multimodal items with `ValueError` without consuming a concurrency slot or writing `unexpected_error` to `Trace`.
- Added `_close_unpaired_tool_calls()` in `finalize_after_max_steps()` (`det_spine.runtime.finalizer`) to append synthetic `ToolReturnPart` entries for any orphaned `ToolCallPart` before trimming, preserving the OpenAI Responses API `function_call` ↔ `function_call_output` pairing invariant on interrupted batches.

### Security
- Redacted hallucinated tool names in `Trace.tool()` (`det_spine.tracing.recorder`) for `ToolErrorCode.UNKNOWN_TOOL`: writes `tool='<unknown>'`, `tool_name_hash=stable_hash(raw_name)`, and static `message='Tool is not registered.'` so unvalidated model output cannot leak into JSONL trace files.

## [0.7.0] - 2026-11-25

### Added
- Optional per-agent `provider: str | None = None` field on `ModelSettings` (`det_spine.config`), overriding the global `provider` passed to `build_agent_services()` and `build_agent_services_from_yaml()` (validated non-empty when set).
- Wave-scheduled 200-run concurrent stress test (`tests/contract/test_concurrency_stress.py`) verifying semaphore balance, `structlog.contextvars` isolation, `TraceWriter` backpressure/retention, and zero-PII invariants under load.

### Changed
- **BREAKING:** Converted `Reply` in `det_spine.domain.types` from a slotted dataclass to an immutable Pydantic `BaseModel(frozen=True, extra='forbid')` enforcing non-negative `strict=True` integer token counts (`in_tokens`, `out_tokens`, `reasoning_tokens`) and finite non-negative `cost`.
- **BREAKING:** Hardened `PydanticAgentRunner` and `ensure_agent_configured()` to reject externally constructed `Agent` instances carrying custom `output_validators` (use `Task.postcondition` / `AgentService(..., postcondition=...)` instead) or unmanaged tools/toolsets outside `ToolRegistry`.
- Clamped per-call `max_tokens` to `budget.remaining_tokens()` via `_build_effective_model_settings()` in `InstrumentedModel._request_with_retry()` and `finalize_after_max_steps()` (cycle-safely unwrapping `WrapperModel` layers while preserving base `model_settings`) so a single LLM request never asks for more output tokens than remain in the run budget.
- Disabled PydanticAI's built-in `UsageLimits` (`request_limit=None`, `total_tokens_limit=None`) in `PydanticAgentRunner.run()` so `Budget` remains the sole owner of step and token termination (keeping `except UsageLimitExceeded` as a safeguard).
- Split PydanticAI retry quotas via `_compute_retry_limits()` into `retries={'tools': max(max_steps * repeat_limit + 2, 8), 'output': max_steps + 1}` across `build_pydantic_runner()`, `FunctionToolset(max_retries=...)`, and `PydanticAgentRunner.run()` so both composition-root and external `Agent` instances obey `Budget` and `policy.empty_limit` without premature `UnexpectedModelBehavior` failures.
- Mapped tool execution outcomes in `det_spine.runtime.toolset` onto native PydanticAI retry/failure signals (`ModelRetry` for retryable `ToolResult` errors and `ToolFailed` for non-retryable errors instead of plain error strings), and recorded `Trace.tool()` audit events for cached `failed_actions` hits.
- Extended `_truncate_tool_return_parts()` in `det_spine.runtime.history` to serialize and cap oversized `dict` and `list` `ToolReturnPart` payloads via `truncate_for_model()` to `PER_TOOL_MSG_LIMIT` (leaving small structured payloads untouched), and consolidated duplicate plain-text truncation helpers into `det_spine._utils.truncate_text()`.
- Renamed internal module `det_spine.runtime.capabilities` to `det_spine.runtime.instrumentation`, decomposed `InstrumentedModel.request()` and `PydanticAgentRunner.run()` into focused helpers, aligned the `AgentContextWindow` docstring with its canonical trace projection contract, and moved `pydantic_ai_harness` to `GLOBAL_DENYLIST` in `tests/test_architecture.py`.

### Removed
- Removed the `pydantic-ai-harness` dependency from `pyproject.toml` and `uv.lock`, along with `build_harness_capabilities()` (`ReinjectSystemPrompt`, `DetectLoops`, `ReportRemainingBudget`), `_UnreachableHarnessError`, `_LoopDetectedError`, and `_RunTimedOut`.
- Removed private `metadata['__pydantic_ai__']['request_scoped_tail']` inspection (`_request_scoped_tail_count` and `_non_ephemeral_parts`) from `det_spine.runtime.history`.

### Fixed
- Fixed `normalize_model_response()` in `det_spine.runtime.output` to map `finish_reason == 'error'` to `incomplete_reason = 'error'` (discarding broken fragments and tool calls) and to keep `ThinkingPart` blocks ahead of `TextPart` blocks for strict provider compatibility.
- Fixed `_ensure_system_instructions()` in `det_spine.runtime.instrumentation` to inspect the latest `ModelRequest` instead of short-circuiting on index `0`, and unified `effective_system` attachment via `force=True` in `InstrumentedModel`.
- Fixed `_adapt_user_content_item()` in `det_spine.runtime.history` to raise `ValueError` on unsupported dictionary content items or empty/malformed `image_url` entries instead of silently falling back to empty `BinaryContent(b'')`.
- Fixed `_normalize_user_content()` in `det_spine.runtime.history` to include stable PII-safe hashes (`url_hash` / `data_hash`) and metadata for `ImageUrl` and `BinaryContent` items so distinct images produce distinct `window_hash` digests.

## [0.6.0] - 2026-11-20

### Added
- `AgentRunner` protocol in `det_spine.runner` decoupling `AgentService` from concrete execution backends, with explicit caller-owned `Trace` lifecycle semantics.
- PydanticAI + `pydantic-ai-harness` execution runtime in `det_spine.runtime` (`PydanticAgentRunner`, `build_pydantic_runner`, `create_openai_responses_model`, `InstrumentedModel`, `FunctionToolset` adapter over `ToolRegistry`, `ReinjectSystemPrompt` / `DetectLoops` / `ReportRemainingBudget` capabilities, and `finalize_after_max_steps` with deterministic fallback), lazily exposed via `det_spine.__getattr__` so `import det_spine` does not eagerly load `pydantic_ai`, `pydantic_ai_harness`, or `openai`.
- Native `ModelMessage`-level history trimming (`trim_model_messages`, `prepare_model_history`) in `det_spine.runtime.history`: groups indivisible turns and `ToolCallPart` ↔ `ToolReturnPart` / retry pairs by `tool_call_id`, preserves active incomplete turns, `SystemPromptPart` deduplication, Harness `request_scoped_tail` metadata, and deferred capability metadata (`ToolAvailabilityDeltaPart`), caps oversized string `ToolReturnPart` payloads to `PER_TOOL_MSG_LIMIT` (4,000 chars), stays idempotent across tool steps, and keeps `Trace.step()` / `Trace.finalize()` `window_hash` aligned with the trimmed model payload.
- Financially safe, provider-aware retry classifier in `det_spine.providers.errors` (`classify_retry`, `RetryDecision`, `ErrorCategory`, `CANDIDATE_RETRY_STATUSES`, `NON_RETRYABLE_QUOTA_CODES`, `has_provider_rule`) and PydanticAI exception adapter in `det_spine.runtime.errors` (`classify_pydantic_llm_error`).
- Isolated `det_spine.providers` package (`validate_openai_client` in `det_spine.providers.openai`) and pure `det_spine.domain.types` (`ReasoningEffort`, `ToolCall`, frozen slotted `Reply`).
- Comprehensive contract test suite (`tests/contract/`), `ModelMessage` trimming unit/property tests (`tests/runtime/test_history_trimming.py`), retry classifier tests (`tests/test_errors.py`), OpenAI client validation tests (`tests/test_openai_client.py`), and layered AST import isolation matrix in `tests/test_architecture.py`.

### Changed
- **BREAKING:** Replaced the LangGraph execution engine (`det_spine.graph`) and custom LLM adapter layer (`det_spine.llm`) with `PydanticAgentRunner` and `pydantic-ai-slim[openai]` + `pydantic-ai-harness`.
- **BREAKING:** Updated `AgentService.__init__` to accept `runner: AgentRunner` instead of `llm`, `tools`, and `policy`. `AgentService.run()` now owns the `Trace` context manager (`with trace:`) inside `structlog.contextvars`, ensuring zero-PII `unexpected_error` recording and single-close semantics on unhandled runner exceptions.
- **BREAKING:** Updated `build_agent_services()` and `build_agent_services_from_yaml()` `model_factory` contract to return a PydanticAI `Model` (e.g. via `create_openai_responses_model(settings, client=client)`) instead of `LLMModel`.
- **BREAKING:** Tightened LLM retry classification to prevent double-billing: only confirmed connect-phase failures (`ConnectTimeout`, `ConnectError`, `ModelConnectionError(phase='connect')`) and non-quota HTTP `429` rate limits (for `provider='openai'`) are retried; HTTP `500`/`502`/`503`/`504`, 8 permanent quota/billing `429` codes, `x-should-retry: false` / `provider_retry_hint=False`, `ReadTimeout`/`WriteTimeout`/`PoolTimeout`, builtin `TimeoutError`, post-connect transport/protocol errors (`ReadError`, `WriteError`, `CloseError`, `RemoteProtocolError`, `LocalProtocolError`, `BrokenPipeError`, `ConnectionResetError`, `ConnectionAbortedError`), bare `ConnectionError`/`APIConnectionError`/`TransportError`, unknown providers, and unknown exceptions return non-retryable (`False`), with global vetoes taking priority across all unpruned `__cause__`/`__context__` branches.
- **BREAKING:** Moved `ReasoningEffort`, `Reply`, and `ToolCall` from `det_spine.llm.schemas` to `det_spine.domain.types` (still re-exported from `det_spine`); made `Reply` a frozen slotted dataclass with `model: str = ''` (replacing default `'fake'`).
- Consolidated `strip_reasoning_tags()` / `RE_REASONING_TAGS` into `det_spine._utils`, and added `langgraph`, `langchain`, and `langsmith` to the architectural `GLOBAL_DENYLIST`.
- Updated `README.md` Quickstart, architecture diagram, and runtime invariants for `PydanticAgentRunner` and `create_openai_responses_model`.

### Removed
- **BREAKING:** Removed `det_spine.graph` (`run_graph`, LangGraph nodes/services/state) and the `langgraph` dependency from `pyproject.toml`.
- **BREAKING:** Removed `det_spine.llm` (`LLMModel`, `BaseLLMModel`, `OpenAICompatibleModel`, `CANONICAL_ROLES`, `UnknownRoleError`).
- **BREAKING:** Removed `det_spine.context.messages` (`build_observation_message`, `build_tool_message`) and `build_context` from `det_spine.context` and top-level `det_spine` exports.

### Fixed
- Fixed missing `f`-string prefix in `validate_openai_client()` timeout `ValueError` message so the actual `client.timeout` value is interpolated.
- Fixed per-agent configuration tracking in `ensure_agent_configured()` / `mark_agent_configured()` to store a flag directly on the `Agent` instance instead of a global `set[int]` of object IDs, preventing GC address-reuse collisions.
- Fixed `finalize_after_max_steps()` to pass `FINALIZE_ANCHOR` solely via `warning=` (instructions) and attach `pending_postcondition_observation` via `RetryFeedbackPart`, preventing double-sending/double-budgeting of the anchor and keeping the active turn pinned on overflow.
- Fixed `_is_rejected_text_response()` in `det_spine.runtime.history` to inspect only the immediately following message (`index + 1`), preventing an output-validation retry from stripping earlier assistant turns in multi-turn dialogs.
- Fixed malformed JSON and non-object tool arguments for registered tools in `InstrumentedModel.request()` to enforce `repeat_limit`, record `trace.tool(...)`, and mark `has_tool_results = True` before PydanticAI rejects them prior to handler invocation.
- Restored diagnostic `WARNING` logs with token and `reasoning_tokens` counts for empty and discarded incomplete LLM responses in `InstrumentedModel.request()`.

## [0.5.3] - 2026-11-15

### Changed
- Unified assistant tool-call `name` validation in `OpenAICompatibleModel._format_assistant_tool_call()` via `is_non_empty_str()` (rejecting whitespace-only names consistently with `id` and `tool_call_id` checks), imported `validate_positive_int` and `validate_positive_finite_number` directly from `det_spine._utils` in `det_spine.tools.registry`, added an explicit `None` guard in `OpenAICompatibleModel._get_field()`, and converted `AgentService._validate_postcondition_args()` to a `@staticmethod`.
- Removed redundant class-name prefixes (`AgentService:`, `OpenAICompatibleModel:`, `ToolRegistry:`) from exception messages and validation labels across `det_spine.service`, `det_spine.llm.openai_compatible_model`, and `det_spine.tools.registry`.
- Aligned docstrings, `CONTRACT` notes, `Raises:` sections, comments, and Pydantic field descriptions with current runtime behavior across `AgentPolicy` (`empty_limit`, `finalize_on_max_steps`), `BudgetLimits.max_steps`, `AgentResult.answer`, `TerminationReason` (`BUDGET_TOKENS`, `LLM_ERROR`), `LLMModel.chat()`, `BaseLLMModel.chat()`, `OpenAICompatibleModel.chat()`, `AgentContext`, `FinalizeService.run()`, `LLMStepService._attempt()`, `ToolRegistry.fingerprint()`, `ToolResult.to_model()`, `create_base_tools()`, `get_datetime()`, and `stable_hash()`.
- Expanded `Raises:` documentation on `build_agent_services()` and `build_agent_services_from_yaml()`, and deduplicated forwarded parameter descriptions in `build_agent_services_from_yaml()`.
- Declared explicit `httpx2` dependency and tightened `ruff` and `mypy` checks in `pyproject.toml`.
- Deduplicated the test suite and replaced inline YAML fixtures with shared test factories.

### Fixed
- Fixed a minor spacing typo in `GetDatetimeArgs.timezone` field description.

## [0.5.2] - 2026-11-11

### Changed
- Consolidated shared internal validators, `TypeGuard` predicates (`is_async_callable`, `is_non_empty_str`, `is_positive_int`, `is_positive_finite_number`, `validate_positive_int`, `validate_positive_finite_number`), and 12-char SHA-256 hashing (`stable_hash`) into `det_spine._utils`, deduplicating checks across `builder`, `config`, `service`, `domain.postcondition`, `graph.nodes.decide`, `llm.openai_compatible_model`, `tools.tool`, `tools.registry`, and `tracing.recorder`.
- Hardened `Trace.__init__(max_file_bytes=...)` validation via `validate_positive_int()` to reject `bool`, `float`, and non-`int` values with `ValueError`.
- Renamed internal `GraphState` counter `consecutive_empty_steps` to `consecutive_no_progress_steps` (and updated the corresponding `decide_node` warning log) to reflect that both empty and discarded incomplete replies count toward `TerminationReason.NO_PROGRESS`.
- Decomposed internal helpers to reduce complexity: extracted `_get_field()`, `_is_transient_http_status()`, `_format_assistant_tool_call()`, `_format_tools()`, `_parse_tool_arguments()`, `_log_empty_response()`, and `_log_incomplete_response()` in `OpenAICompatibleModel`; extracted `_validate_postcondition_args()` and `_acquire_slot()` in `AgentService`; refactored `validation_hint()` in `det_spine.tools.errors` into table-driven `_format_single_error()`; extracted `FinalizeService._classify_invalid_final_reply()`, shared `elapsed_ms()` in `det_spine.graph._common`, and unified `ctx.trace.postcondition()` emission in `verify_node`.
- Reused a single UTC timestamp (`ts`) per `Trace._write()` call across both regular records and `truncated_at_bytes` markers.
- Streamlined boilerplate docstrings on internal validators and helpers while preserving `CONTRACT` / `INVARIANT` specifications on public and cross-module boundaries.

### Fixed
- Handled `OverflowError` in `is_positive_finite_number()` so huge integer values passed to `Tool` and `ToolRegistry` timeout limits raise `ValueError` instead of an unhandled `OverflowError`.
- Fixed minor spacing typos in `AgentConfig._check_budget_tokens` error text and `AgentConfig.tools` field description.

## [0.5.1] - 2026-11-09

### Added
- Incomplete LLM response handling across the Responses API adapter, graph loop, and tracing: added `Reply.incomplete_reason` and `OpenAICompatibleModel._extract_incomplete_reason()`, warning logs for incomplete replies, `decision='incomplete'` and `incomplete_reason` fields in `Trace.step()` / `Trace.finalize()`, automatic discard-and-retry with concise-rewrite observations on `max_output_tokens` (bounded by `empty_limit`; fail-fast `TerminationReason.NO_PROGRESS` on `content_filter`, and excluded from budget-overrun answer preservation), plus `incomplete_reply` fallback in `FinalizeService`.
- Absolute 500,000-character memory safety ceiling (`_HARD_MAX_OUTPUT_CHARS`) in `ToolRegistry.invoke()`, enforced on all tool outputs even when `truncate=False` or a higher `max_output_chars` is configured.
- Configurable `max_file_bytes` parameter on `Trace.__init__` (defaults to `MAX_FILE_BYTES`, validated `> 0`).

### Changed
- **BREAKING (submodule path):** Split `det_spine.trace` into the `det_spine.tracing` package (`recorder`, `retention`, `writer`; top-level `det_spine` exports `Trace`, `TraceWriter`, and `prune_old_runs` remain unchanged) and simplified `TraceWriter._worker()` into dedicated command handlers backed by `RetentionIndex`.
- Updated `OpenAICompatibleModel` transient error classification (`_is_transient_openai_error`) to traverse the full `__cause__` / `__context__` exception graph (cycle-safe), treat TCP/TLS `ConnectTimeout` (including when wrapped in `APITimeoutError`) as transient while keeping read/write/pool and `asyncio.wait_for` timeouts permanent, and restrict transient HTTP status codes to `429` and `500`–`599`.
- Relaxed `_validate_openai_client()` in `OpenAICompatibleModel` to accept a connect-only client `Timeout` (`read=write=pool=None`, positive finite `connect`) in addition to `timeout=None`.
- Hardened `Tool` and `ToolRegistry` limit validation to reject non-positive, non-finite, or `bool` values for `timeout_seconds`, `default_timeout_seconds`, and `max_output_chars` at construction time.
- Refactored internals and maintenance: extracted `_build_agent_services()` in `det_spine.builder` to remove `# type: ignore[call-overload]`, dropped leading underscores from internal helper functions in `det_spine.graph._common` and `det_spine.graph._fallback`, removed redundant type annotations from docstrings, and split trace tests into `recorder`, `retention`, and `writer` suites.

## [0.5.0] - 2026-11-06

### Added
- Non-blocking background `TraceWriter` (`flush`, `close`, `is_alive`, bounded open/write/close queues with deferred descriptor closing on close-queue overflow, automatic single-writer retention by `max_files` / `ttl_days` protecting open handles, and `atexit` shutdown fallback) decoupling filesystem I/O from the asyncio event loop, plus standalone `prune_old_runs` retention utility for offline or multi-process cleanup.
- In-band `records_dropped` JSONL markers emitted in FIFO order when the `TraceWriter` queue overflows (including on `Trace.close()`, `flush()`, and writer shutdown), and latched `truncated_at_bytes` emission so the size-cap marker is not lost under queue saturation.
- Postcondition verification telemetry in JSONL traces (`Trace.postcondition` and `Trace.postcondition_error`) recording rule identifier (`rule`), attempt/retry counters (`attempt`, `retries`, `remaining_retries`), verification latency, and hashed diagnostics (`diag_hash`, `diag_chars`) without persisting raw notes or exception messages.
- `postcondition_name` support across `Task`, `AgentService.__init__`, `AgentService.run()`, and `build_agent_services` / `build_agent_services_from_yaml`, plus `resolve_postcondition_name()` and `evaluate_postcondition()` helpers in `det_spine.domain.postcondition`.
- Per-agent `ToolSettings` (`timeout_seconds`, `max_output_chars`, `frozen=True`, `extra='forbid'`) configuration schema in `det_spine.config` (re-exported from `det_spine`).

### Changed
- **BREAKING:** Replaced `runs_dir: Path | None` with `trace_writer: TraceWriter | None` across `Trace`, `AgentService`, `build_agent_services`, and `build_agent_services_from_yaml` (disabled tracing now falls back when `trace_writer` is `None` or `trace_writer.closed`).
- **BREAKING:** `Trace.records(flush_timeout=5.0)` now flushes the active `TraceWriter` before reading and raises `TimeoutError` if the background worker fails to flush within `flush_timeout`.
- **BREAKING:** Made `system_prompt` required per-agent on `AgentConfig` and added conditional `tool_defaults` (`ToolSettings | None`): required when the agent can have tools (`tools` omitted or non-empty) and forbidden (must be omitted or `null`) when `tools` is empty (`[]`), removing `default_system_prompt`, `default_tool_timeout_seconds`, and `default_tool_max_output_chars` from `build_agent_services` and `build_agent_services_from_yaml`.
- **BREAKING:** Removed the built-in `SYSTEM_PROMPT` constant from `det_spine`; each agent must declare its `system_prompt` explicitly.
- **BREAKING:** `Task`, `AgentResult`, and `Budget` now set `extra='forbid'` in `model_config`; passing unknown keyword arguments or input keys now raises `pydantic.ValidationError` instead of being silently ignored.
- Counted `Trace._bytes_written` only for records accepted by `TraceWriter` so queue-overflow drops do not prematurely trigger `MAX_FILE_BYTES`.
- Made `default_timeout_seconds` and `max_output_chars` optional (`None` by default) in `ToolRegistry.__init__` when no tools are registered (still required for non-empty registries and validated as `> 0` whenever provided).
- Enforced `allow_inf_nan=False` on floating-point limits and rates in `ModelSettings` (`temperature`, `input_cost_per_million`, `output_cost_per_million`) and `BudgetLimits` (`max_seconds`, `max_cost`), and rejected empty or whitespace-only `ModelSettings.model_name` values.
- Hardened `load_agent_configs()` to validate that the YAML root is a mapping (returning `{}` for empty files) and that every agent name is a non-empty string, raising `ValueError` on malformed config files.
- Deduplicated retry-budget checks in `LLMStepService._can_retry()` and `FinalizeService._can_retry()` into shared `_has_retry_budget()` helper.

## [0.4.0] - 2026-10-29

### Added
- Named `postconditions` catalog support in `AgentConfig`, `select_postcondition()`, `build_agent_services`, and `build_agent_services_from_yaml`, plus per-run `postcondition` override in `AgentService.run()` and fail-fast synchronous callable validation (`validate_postcondition`) in `Task`.
- Fail-fast `AsyncOpenAI` client validation (`_validate_openai_client`: `timeout=None`, `max_retries=0`) in `OpenAICompatibleModel.__init__`.
- HTTP `429` and `5xx` status code detection in `is_temporary_failure()` and fallback `exc.headers` lookup in `retry_after_seconds()`.
- PEP 561 `py.typed` marker file for downstream static type checking.

### Changed
- **BREAKING:** `OpenAICompatibleModel` and `BaseLLMModel.is_transient_error()` now treat all timeouts (`APITimeoutError`, `httpx.TimeoutException`, `asyncio.wait_for` `TimeoutError`) as permanent errors to prevent double-billing already-accepted upstream requests.
- **BREAKING:** Enforced `extra='forbid'` on `ModelSettings`, `AgentConfig`, `BudgetLimits`, and `AgentPolicy` configuration schemas.
- **BREAKING:** Malformed JSON or non-mapping tool arguments in `OpenAICompatibleModel._extract_tool_calls()` now pass through to `ToolRegistry.invoke()` as model-facing `ToolErrorCode.VALIDATION` errors instead of raising `ValueError`/`TypeError`.
- Recorded `bytes_out` in `Trace.tool()` as UTF-8 encoded byte length (`len(res.content.encode())`) instead of character count.
- Normalized `None` tool call `arguments` to `{}` in `OpenAICompatibleModel._format_chat_messages()`.

### Fixed
- Hardened `Trace._prune_old_runs()` against concurrent file deletions (`FileNotFoundError` / `OSError` during `stat()`).

### Security
- Eliminated raw `str(exc)[:500]` persistence in `Trace.__exit__`: unhandled exceptions are now recorded as `message_hash` (12-char SHA-256) and `message_chars`.

## [0.3.4] - 2026-10-20

### Added
- Reasoning model support via `ReasoningEffort` (`'none'`, `'minimal'`, `'low'`, `'medium'`, `'high'`, `'xhigh'`) in `ModelSettings` and `OpenAICompatibleModel`.
- `reasoning_tokens` extraction from Responses API `usage.output_tokens_details` (supporting both object attributes and mapping payloads) and recording in `Reply`, `Trace.step()`, and `Trace.finalize()`.

### Changed
- **BREAKING:** Removed `DEFAULT_AGENT_KEY`, `require_default_agent()`, and the `require_default` parameter from `build_agent_services` and `build_agent_services_from_yaml`.
- **BREAKING:** `ModelSettings.temperature` is now nullable (`float | None`) and `ModelSettings.reasoning_effort` (`ReasoningEffort | None`) is required explicitly; `OpenAICompatibleModel.chat()` omits `temperature` and `reasoning` from the request payload when `None` instead of sending `null`.
- Replaced eager module-level graph compilation (`GRAPH`) with lazy `get_graph()` caching (`@lru_cache(maxsize=1)`).

## [0.3.3] - 2026-10-17

### Added
- Typed `@overload` signatures on `build_agent_services` and `build_agent_services_from_yaml` enforcing mutual exclusivity between `max_concurrent_runs` and `semaphore`.
- `store=False` enforcement on Responses API requests in `OpenAICompatibleModel.chat()` so prompts and model outputs are not persisted on provider servers.

### Changed
- **BREAKING:** Renamed the core library package from `agent_core` to `det_spine` and removed the embedded FastAPI application layer from the package repository.
- Updated `FinalizeService` to build its prompt through `build_context(..., FINALIZE_ANCHOR, history)` (handling `ContextOverflow` via `message='context_overflow'` fallback) and record `window_hash` / `window_msgs` in `Trace.finalize()`.
- Changed `GraphState.failed_actions` from `list[str]` to `dict[str, None]` for JSON-serializable state checkpointing and O(1) lookups.
- Updated `finalize_node` to fail fast with `RuntimeError` if invoked with `needs_finalization=False`.
- Included `run_id` in the fallback warning log when `Trace` initialization fails with `OSError` in `AgentService.run()`.

### Fixed
- Checked `repeat_limit` before `failed_actions` in `execute_node` so repeated irrecoverable tool calls terminate with `TerminationReason.REPEATED_ACTION` instead of looping on `already_failed` responses until step exhaustion.

## [0.3.2] - 2026-10-15

### Changed
- Removed redundant runtime `getattr(self._llm, 'chat', None)` check in `LLMStepService._attempt()`, invoking `self._llm.chat()` directly in accordance with the `LLMModel` protocol (matching `FinalizeService._call()`).

## [0.3.1] - 2026-10-14

### Added
- Automatic `run_id` binding in `structlog.contextvars` during `AgentService.run()` (restored via `reset_contextvars` on exit) for log-to-trace correlation.
- Structural envelope validation (`_is_valid_tool_call_envelope`) in `decide_node` rejecting malformed tool calls without valid string `id`/`name` as `TerminationReason.LLM_ERROR` (`malformed_tool_call`).
- Runtime return-contract check in `verify_node` ensuring `postcondition(answer)` returns a `(bool, str)` tuple (raising `TypeError` -> `TerminationReason.POSTCONDITION_ERROR` otherwise).
- `reasoning_tokens` and `incomplete_details` fields in `OpenAICompatibleModel.chat()` empty-response warning logs.

### Changed
- Made tracing fail-open across `AgentService.run()` and `Trace._write()`: `OSError` during trace file creation or write/flush falls back to no-op tracing with a one-shot warning (`trace_create_failed` / `trace_write_failed`) instead of aborting the run.
- Hardened `ToolRegistry.fingerprint()`, `Trace._hash()`, and `Trace.tool()` to tolerate malformed `call` shapes and non-JSON-serializable values (falling back to `repr`) without raising.
- Replaced direct `Enum(value)` casts in `api/endpoints/agent.py` with explicit mapping tables and safe fallbacks (`LLM_ERROR` / `NONE`) for unmapped domain enum values.

### Security
- Sanitized `RequestValidationError` logs in `ErrorHandler` by stripping raw `input` values and logging `request.url.path` instead of the full URL with query parameters.

## [0.3.0] - 2026-10-12

### Added
- Composition root helpers (`build_agent_services`, `build_agent_services_from_yaml`, `select_tools`) with fail-fast validation of limits, tool whitelists, and duplicate tool names.
- Per-agent `system_prompt` override support in `AgentConfig` (validated non-empty and preserved verbatim without stripping).
- Optional tracing mode (`runs_dir=None` in `Trace` and `AgentService`) that completely disables trace file creation and `ResourceWarning` finalizers.
- Strict per-call usage validation (`_LLMUsage`) in `Budget.record_llm()` rejecting negative token/cost increments, non-strict ints, and non-finite (`NaN`/`inf`) costs.
- Fail-fast `AgentConfig` validation rejecting `budget.max_tokens < MIN_EXPECTED_TOKENS` at config load time, plus file/agent context notes on `ValidationError`.
- `logging.NullHandler()` registration on the package root logger for library-safe logging.

### Changed
- **BREAKING:** Extracted the agent runtime, LLM adapters, tools, and domain models from `services/agent`, `services/llm`, `use_cases`, and `services/datetime_utils.py` into a standalone `agent_core` package decoupled from FastAPI and application settings (`core.config`).
- **BREAKING:** `AgentService.__init__` and `Trace.__init__` now accept `runs_dir: Path | None` instead of a required `Path`.
- Strengthened `AgentResult` validation to reject whitespace-only `answer` values when `finalization=Finalization.LLM`.
- Handled `Budget.record_llm()` failures in `FinalizeService.run()` by falling back cleanly with `message='accounting_failed'` instead of retrying an already-billed call.

### Fixed
- Prevented double JSON-encoding of `str` tool outputs in `ToolRegistry.invoke()` by introducing `_truncate_text()` for plain-text truncation.
- Updated `BaseLLMModel` reasoning-tag regex (`RE_REASONING_TAGS`) to strip unclosed trailing `<think>` / `<reasoning>` tags caused by output truncation.

## [0.2.1] - 2026-10-08

### Changed
- Made `AgentResult` immutable (`frozen=True`) to prevent accidental post-run mutation of execution outcomes and metrics.

### Fixed
- Caught `BaseException` (including `asyncio.CancelledError`) instead of only `Exception` in `PipelineDependencies.create()`, ensuring the `AsyncOpenAI` client and underlying `httpx` connection pool are closed cleanly if lifespan startup is cancelled.

## [0.2.0] - 2026-10-07

### Added
- Bounded concurrency queue wait via `queue_timeout_seconds` in `AgentService` (configured through `AGENT_QUEUE_TIMEOUT_SECONDS`, default `30.0s`) and `AgentQueueTimeoutError`.
- HTTP `503 Service Unavailable` error handler in `ErrorHandler` for `AgentQueueTimeoutError` with `Retry-After: 1` header.
- Diagnostic `WARNING` logging in `OpenAICompatibleModel.chat()` when postprocessed text and tool calls are both empty (catches upstream format shifts and reasoning-only outputs).

### Changed
- **BREAKING:** Removed synthetic tool call ID generation (`f'{name}:{index}'`) across `OpenAICompatibleModel._format_chat_messages`, `OpenAICompatibleModel._extract_tool_calls`, and `build_tool_message` — missing or whitespace-only `id` / `tool_call_id` / `call_id` / `name` now fail fast with `ValueError` instead of fabricating IDs.
- `AgentService.run()` now validates and snapshots `messages` before acquiring the concurrency semaphore, preventing queue slot waste on invalid inputs and isolating runs from caller mutation while queued.
- Decoupled HTTP API schemas (`api/schemas/agent.py`) from service-layer domain enums by introducing API-owned `TerminationReason` and `Finalization` `StrEnum` definitions.

### Fixed
- Guarded `AgentService.run()` semaphore acquisition so a `TimeoutError` while waiting in queue never triggers an unmatched `semaphore.release()`.

## [0.1.0] - 2026-10-01

### Added
- Initial agent runtime implemented as embedded application services (`services/agent`, `services/llm`, `use_cases/agent_service.py`) behind a FastAPI HTTP API (`/api/agent/chat`).
- Controlled LangGraph execution loop (`decide -> execute -> verify / finalize -> finish`) returning typed `AgentResult` outcomes (`TerminationReason`, `Finalization`, step/token/cost/time metrics).
- Four-axis run budget enforcement (`max_steps`, `max_seconds`, `max_tokens`, `max_cost`) with 80% soft warnings and `finalize_on_max_steps` synthesis / deterministic fallback from the last successful tool result.
- Anti-loop safeguards (`empty_limit`, `repeat_limit`, and `failed_actions` caching) plus budgeted context window management (`build_context` with turn eviction and `ContextOverflow` handling).
- `ToolRegistry` enforcing async-only tools, dual timeout caps, structured `ToolError` responses with LLM hints, recursive output truncation, and the built-in `get_datetime` tool.
- PII-minimized JSONL `Trace` logging (12-char SHA-256 hashes, lengths, schema-redacted `args_keys`) with a 10 MB per-file cap and automatic retention pruning (500 files / 7 days).
- `OpenAICompatibleModel` adapter for the Responses API (`<think>`/`<reasoning>` stripping) and YAML-based multi-agent configuration (`load_agent_configs`).