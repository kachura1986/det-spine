# ADR 0004: External Durable Orchestration

**Status:** Accepted

## Context

Production agent workflows often require crash recovery across process restarts,
multi-day retries, distributed concurrency limits across worker replicas, and
durable workflow state. Embedding a custom durable execution engine (persistent
checkpoints, database drivers, distributed locks, and task schedulers) inside
`det_spine` would inflate the dependency footprint, couple the core to specific
storage backends, and duplicate specialized orchestration platforms.

## Decision

`det_spine` keeps a strictly single-run, in-memory execution scope and delegates
cross-process durability to external orchestrators and idempotent tool gateways:

1. **Single-run in-memory core.** `AgentService.run()` and
   `AgentService.stream()` execute one bounded agent run in memory using local
   `Budget` tracking, process-local `asyncio.Semaphore` guards, and per-run tool
   deduplication (`action_counts`, `failed_actions`, `fp_locks`). The package does
   not embed a checkpoint store or durable workflow scheduler.
2. **External orchestrators own durable execution.** Cross-process retries,
   worker crash recovery, and multi-step durable state machines are delegated to
   external orchestrators (such as Temporal, DBOS, or durable job queues) that
   invoke `det_spine` as an atomic activity or job unit.
3. **Host-scoped, cancellation-safe idempotency for side effects.** Because a
   restarted worker invokes `AgentService.run()` with a fresh `run_id` and empty
   in-memory state—and because per-tool timeouts, `BudgetLimits.max_seconds`, or
   client SSE disconnects (`AgentEventStream.aclose()`) can cancel a tool after an
   upstream mutation commits—mutating tools must:
   - keep exclusive execution (`concurrency_safe=False`) and read host context
     (`takes_context=True`);
   - derive a deterministic `idempotency_key` from host-supplied workflow/business
     identifiers in `ToolContext.metadata` (never from `ctx.run_id` alone) and
     isolate keys by `tenant_id` in the external store (e.g.,
     `PRIMARY KEY (tenant_id, idempotency_key)`);
   - check `ctx.remaining_seconds` headroom before initiating mutations, never
     swallow `asyncio.CancelledError`, and surface conflicting parameter replays
     on an existing key via `ToolDomainError(retryable=False)`.
4. **Non-blocking crash-visible trace header.** Upon entering `with trace:`,
   `Trace.__enter__()` enqueues a lightweight `t='start'` record (`schema_version`,
   `det_spine_version`, `model`, `budget_limits`) with `flush=True` onto
   `TraceWriter`, whose background worker thread immediately calls `fh.flush()`
   after writing (fail-open on queue overflow or `OSError`, without blocking the
   event loop or implying durable state checkpointing) so runs killed mid-flight
   by OOM or `SIGKILL` still leave a non-empty diagnostic trace stub on disk.

## Consequences

- **Storage-agnostic core:** `det_spine` stays lightweight and embeds cleanly into
  FastAPI services, CLI batch jobs, or external workflow workers without mandatory
  database or broker dependencies.
- **Clean fault boundary:** `det_spine` guarantees bounded per-run execution,
  cancellation cleanup, and Zero-PII tracing, while external orchestrators and
  tenant-scoped idempotent stores guarantee at-most-once business mutations across
  hard process crashes (verified by the SQLite `os._exit` crash-recovery contract
  test).
- **Explicit host responsibility:** Multi-worker concurrency coordination,
  multi-process trace pruning (`prune_old_runs` when sharing `runs_dir`), and
  external side-effect idempotency remain owned by the host application.