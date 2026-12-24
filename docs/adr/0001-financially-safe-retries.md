# ADR 0001: Financially Safe Retries

**Status:** Accepted

## Context

LLM API calls are metered per request and per token. Unlike idempotent read-only
RPCs against internal services, retrying a failed LLM request can silently trigger
double billing when the upstream provider has already started prompt processing or
token generation before the error surfaced.

At the same time, blind retries against quota-exhausted accounts (`429` with
billing/quota exhaustion), hidden SDK-level retries, or opaque server failures
(`5xx`) add latency, exhaust time budgets, and obscure operational incidents
without improving success rates.

## Decision

`det_spine` enforces a fail-closed, financially conservative retry policy across
`det_spine.providers.errors.classify_retry`, `det_spine.providers.openai.validate_openai_client`,
and `det_spine.runtime.retry.execute_with_retry`:

1. **Confirmed connect-phase transport retries only (no post-connect retries).**
   - Only confirmed pre-request connection failures (`ConnectTimeout`,
     `ConnectError`, or adapter-reported `phase='connect'`) are retryable at the
     transport layer.
   - Broad base wrappers without a confirmed connect-phase `__cause__`
     (`APIConnectionError`, `TransportError`, `ConnectionError`, bare
     `APITimeoutError`) and all post-connect failures (read/write/pool timeouts,
     protocol/stream read errors, socket resets) never retry. Non-connect request
     timeouts terminate immediately with `TerminationReason.LLM_TIMEOUT` while run
     wall-clock budget remains.
   - Explicit upstream retry vetoes (`x-should-retry: false` headers and
     `provider_retry_hint=False`) override every positive transport or status
     signal across the entire `__cause__` / `__context__` exception graph.
   - `validate_openai_client()` enforces `max_retries=0` and `timeout=None` (or a
     connect-only `httpx2.Timeout(None, connect=...)`) so the underlying SDK
     cannot perform hidden post-connect retries behind the runtime's back.
2. **Two-tier HTTP status gating and no blanket `5xx` retries.**
   - HTTP statuses outside `CANDIDATE_RETRY_STATUSES` (`{429, 502, 503, 504}`)—including
     HTTP `500`—are vetoed globally before consulting any provider rule.
   - Candidate statuses require an explicit registered rule in `provider_rules`
     (unrecognized providers disable HTTP status retries completely). The built-in
     `'openai'` rule (`_openai_retry_rule`) permits retries **only** on non-quota
     HTTP `429` / `ErrorCategory.RATE_LIMIT` and returns `NO_RETRY` for `502`,
     `503`, and `504` (even when an `Idempotency-Key` request header is present,
     because gateway errors can still occur after upstream billing).
3. **No quota or billing `429` retries.**
   - HTTP `429` responses carrying permanent quota or billing exhaustion codes
     (`NON_RETRYABLE_QUOTA_CODES`, such as `insufficient_quota` or
     `billing_hard_limit_reached`) are vetoed globally and never retried.
4. **Budget-accounted retry bounds.**
   - Transient retries are bounded per agent by `RetrySettings` (`max_retries` in
     `0..2`, `backoff_seconds` capped at `remaining_seconds / 4`, and
     `min_timeout_seconds` plus `MIN_EXPECTED_TOKENS` headroom), and each retry
     attempt on a regular decision step consumes a step in
     `BudgetLimits.max_steps`.

## Consequences

- **Predictable spend:** Per-run `Budget` and `BudgetLimits` are not silently
  amplified by hidden SDK retries or double-billed post-connect retries.
- **Explicit escalation:** Ambiguous post-connect timeouts (`LLM_TIMEOUT`), `5xx`
  errors (`LLM_ERROR`), and quota errors surface promptly to the caller or outer
  orchestrator, which can decide whether to re-run the task, alert operators, or
  fail over.
- **Explicit provider onboarding:** Supporting retries for additional providers
  requires registering explicit `provider_rules` and classification test matrices
  rather than loosening global retry defaults.