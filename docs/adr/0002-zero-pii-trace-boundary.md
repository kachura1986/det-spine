# ADR 0002: Zero-PII Trace Boundary

**Status:** Accepted

## Context

Execution traces (`*.jsonl`) are written to disk, retained across runs by
`RetentionIndex`, shipped to analytics pipelines, and shared during incident
triage. If raw user prompts, model completions, tool arguments/outputs, unvalidated
hallucinated tool or field names, tenant identifiers, or raw exception messages
(`str(exc)`) enter these files, every trace store becomes a regulated PII and
secret-leakage surface.

Conversely, host applications still need rich operational diagnostics (including
full Python tracebacks on unexpected failures) routed through their own logging
infrastructure.

## Decision

`det_spine` maintains a strict boundary between two observability channels:

1. **PII-minimized, pseudonymized JSONL traces (`Trace` and `TraceWriter`).**
   - Trace records (`t='start'`, `t='step'`, `t='tool'`, `t='postcondition'`,
     `t='finalize'`, `t='error'`, `t='unexpected_error'`, `t='finish'`, plus
     in-band degradation markers `records_dropped` and `truncated_at_bytes`) carry
     `schema_version` (`TRACE_SCHEMA_VERSION`) and strictly structural telemetry:
     package/model metadata, `budget_limits` and snapshots, message/character/byte
     and token counts (`system_chars`, `window_chars`, `tool_schema_chars`,
     `window_msgs`, `dropped_msgs`, `bytes_out`, `answer_chars`), costs, timings,
     and machine-readable status/error codes.
   - Free-text and payload identity is represented only via lengths and
     deterministic **12-char unsalted SHA-256 digests** (`stable_hash`:
     `system_hash`, `window_hash`, `args_hash`, `tool_name_hash`, `error_hash`,
     `diag_hash`, `message_hash`)—an anti-PII pseudonymization measure for
     free-text data rather than a cryptographic commitment against low-entropy
     enumeration.
   - Unvalidated model inputs are redacted at the boundary: `args_keys` is
     intersected with declared `args_model.model_fields` (and empty `[]` on
     validation or unknown-tool errors, with validation `hint` omitted); unknown
     or hidden deferred tool names are masked as `'<unknown>'` + `tool_name_hash`
     in `t='tool'` and `'<unknown:<12hex>>'` in `t='step'` / `t='finalize'`; and
     user-sourced tool errors (`ToolDomainError` / `is_user_message=True`) set
     `message=None` and record only `error_hash` + `error_chars`.
   - Raw prompts, conversation messages, `<think>` blocks, model answers, tool
     argument values/outputs, `Task.metadata`, postcondition notes, and raw
     `str(exc)` strings must never be written to JSONL trace files.
2. **Standard Python `logging` (`det_spine.*`).**
   - Internal runtime, provider, postcondition, and uncaught tool exceptions log
     full `exc_info` tracebacks to stdlib `logging` (correlated via `run_id` and
     `RunIdLogFilter`), while recurring operational events (such as
     `trace_queue_full`, `postcondition_disabled_for_run`, `event_sink_error`, and
     `event_sink_errors_suppressed`) are protected by one-shot or per-run
     anti-spam latches.
   - The host application owns log handlers, PII scrubbing/redaction, formatting,
     retention, and access controls for standard logs.

## Consequences

- **Safe long-term storage and analytics:** JSONL traces can be retained under
  `TraceWriter` size/TTL policies (`max_file_bytes`, `MAX_TRACE_FILES`,
  `TRACE_TTL_DAYS`) and queried for cost, context-window, and token-density
  calibration without exposing raw user content or secrets.
- **Strict isolation for future capture modes:** Any future deterministic replay
  or payload-capture mechanism that stores raw prompts or tool outputs must live
  outside the Zero-PII JSONL trace as an explicit, isolated, opt-in encrypted
  artifact.
- **Clear operator contract:** Investigating exact raw exception texts or payload
  contents relies on the host application's secured logging pipeline correlated by
  `run_id`, not on `.jsonl` trace files.