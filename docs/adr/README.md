# Architectural Decision Records (ADRs)

Core architectural decisions and runtime invariants governing `det_spine`.

| ADR | Title | Status | Summary |
| :--- | :--- | :--- | :--- |
| [0001](./0001-financially-safe-retries.md) | Financially Safe Retries | Accepted | Fail-closed retry policy: retries only confirmed connect-phase transport errors and non-quota HTTP `429` (`openai`), forbids hidden SDK retries (`max_retries=0`), and never auto-retries `5xx` or post-connect timeouts. |
| [0002](./0002-zero-pii-trace-boundary.md) | Zero-PII Trace Boundary | Accepted | Separates PII-minimized, pseudonymized JSONL traces (`TRACE_SCHEMA_VERSION`, 12-char SHA-256 hashes, redacted `args_keys` and errors) from standard Python `logging` (full `exc_info` tracebacks). |
| [0003](./0003-verify-before-delivery.md) | Verify-Before-Delivery and Result Invariant | Accepted | Strips `<think>`/`<reasoning>` tags and runs `output_schema` / `postcondition` checks before delivery (lifecycle events only, no raw token deltas); enforces `verified <==> reason is DONE` and `data is not None ==> verified is True`. |
| [0004](./0004-external-durable-orchestration.md) | External Durable Orchestration | Accepted | Keeps `det_spine` a single-run in-memory core, delegates cross-process durability to external orchestrators with host-scoped idempotency keys, and flushes `t='start'` trace headers for crash visibility. |
| [0005](./0005-pydantic-ai-integration-contract.md) | PydanticAI Integration Contract | Accepted | Isolates `pydantic_ai` strictly inside `det_spine/runtime/`, enforces `Budget`/`AgentPolicy` authority over SDK limits, validates external `Agent` instances fail-fast, and tracks private touchpoints with canary tests. |