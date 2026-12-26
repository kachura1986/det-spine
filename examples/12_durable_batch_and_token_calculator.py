"""
Example 12: Durable SQLite batch worker (ADR 0004), exhaustive 15-reason routing, and token density calibrator.

Demonstrates:
  1. External durable batch orchestration in SQLite keyed by PRIMARY KEY (sku_id, attribute_id, version)
     per ADR 0004: Pass 1 processes a batch with one injected LLM_TIMEOUT failure; Pass 2 resumes from
     SQLite, skipping already-completed rows (zero double-billing) and retrying only `retry_scheduled`.
  2. Exhaustive routing of all 15 TerminationReason values via static `match` + `assert_never`, verified
     deterministically across the full enum matrix.
  3. Unbounded batch trace retention via `TraceWriter(..., max_files=None)` so high-volume batches do
     not evict earlier traces past the default 500-file cap.
  4. Automatic `ContextLimits.chars_per_token` calibration from pure-text `t='step'` JSONL records
     without preceding postcondition failures (`system_chars + window_chars + tool_schema_chars` vs.
     actual `in_tokens`, TRACE_SCHEMA_VERSION = 1) and cost/token forecast for the next 1,000-SKU batch
     via `TariffRates.calculate_cost()`.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL
  AGENT_API_MODE   - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)

Run:
  uv run python examples/12_durable_batch_and_token_calculator.py
"""

import asyncio
import json
import logging
import os
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, assert_never

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from det_spine import (
    TRACE_SCHEMA_VERSION,
    AgentConfig,
    AgentPolicy,
    AgentResult,
    AgentService,
    BudgetLimits,
    ContextLimits,
    Finalization,
    ModelSettings,
    TariffRates,
    TerminationReason,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


class NormalizedAttribute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku_id: str = Field(min_length=1)
    attribute_id: str = Field(min_length=1)
    normalized_value: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Target SQLite state transition produced by routing an AgentResult.reason."""

    db_status: str
    store_verified_value: bool
    store_candidate: bool
    operator_action: str


@dataclass(frozen=True, slots=True)
class BatchCalibration:
    pure_text_steps: int
    total_chars: int
    total_in_tokens: int
    total_out_tokens: int
    weighted_chars_per_token: float
    recommended_chars_per_token: float
    projected_batch_size: int
    projected_in_tokens: int
    projected_out_tokens: int
    projected_cost_usd: float


class FailOnceTimeoutForMarkerModel(WrapperModel):
    """WrapperModel injecting one non-retryable TimeoutError on a targeted SKU to exercise SQLite resume."""

    def __init__(self, wrapped: Model, *, marker: str) -> None:
        super().__init__(wrapped)
        self._marker = marker
        self._failed_once = False

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if not self._failed_once and any(self._marker in str(msg) for msg in messages):
            self._failed_once = True
            raise TimeoutError(f"Simulated per-request timeout for {self._marker}")
        return await self.wrapped.request(messages, model_settings, model_request_parameters)


def route_termination_reason(result: AgentResult) -> RouteDecision:
    """Exhaustively map all 15 TerminationReason values into durable SQLite job states."""
    match result.reason:
        case TerminationReason.DONE:
            return RouteDecision(
                db_status="done",
                store_verified_value=True,
                store_candidate=False,
                operator_action="auto_publish",
            )
        case TerminationReason.DONE_UNVERIFIED:
            return RouteDecision(
                db_status="qa_review",
                store_verified_value=False,
                store_candidate=True,
                operator_action="route_to_sampled_qa",
            )
        case TerminationReason.POSTCONDITION_FAILED:
            return RouteDecision(
                db_status="moderation",
                store_verified_value=False,
                store_candidate=True,
                operator_action="enqueue_moderator_with_candidate",
            )
        case TerminationReason.POSTCONDITION_ERROR:
            return RouteDecision(
                db_status="verifier_alert",
                store_verified_value=False,
                store_candidate=True,
                operator_action="alert_verifier_owner_no_retry",
            )
        case TerminationReason.LLM_TIMEOUT:
            return RouteDecision(
                db_status="retry_scheduled",
                store_verified_value=False,
                store_candidate=False,
                operator_action="retry_via_external_scheduler",
            )
        case TerminationReason.LLM_ERROR:
            return RouteDecision(
                db_status="retry_scheduled",
                store_verified_value=False,
                store_candidate=False,
                operator_action="retry_via_external_scheduler",
            )
        case TerminationReason.BUDGET_STEPS:
            return RouteDecision(
                db_status="manual_review",
                store_verified_value=False,
                store_candidate=True,
                operator_action="inspect_finalization_or_raise_max_steps",
            )
        case TerminationReason.BUDGET_TIME:
            return RouteDecision(
                db_status="budget_exhausted",
                store_verified_value=False,
                store_candidate=True,
                operator_action="stop_retries_raise_max_seconds",
            )
        case TerminationReason.BUDGET_TOKENS:
            return RouteDecision(
                db_status="budget_exhausted",
                store_verified_value=False,
                store_candidate=True,
                operator_action="stop_retries_raise_max_tokens",
            )
        case TerminationReason.BUDGET_COST:
            return RouteDecision(
                db_status="budget_exhausted",
                store_verified_value=False,
                store_candidate=True,
                operator_action="stop_retries_raise_max_cost",
            )
        case TerminationReason.OUTPUT_TRUNCATED:
            return RouteDecision(
                db_status="config_quarantine",
                store_verified_value=False,
                store_candidate=False,
                operator_action="raise_model_max_tokens_or_shorten_prompt",
            )
        case TerminationReason.CONTENT_FILTER:
            return RouteDecision(
                db_status="policy_blocked",
                store_verified_value=False,
                store_candidate=False,
                operator_action="surface_refusal_route_to_compliance",
            )
        case TerminationReason.NO_PROGRESS:
            return RouteDecision(
                db_status="operator_queue",
                store_verified_value=False,
                store_candidate=False,
                operator_action="stop_retries_route_to_operator",
            )
        case TerminationReason.REPEATED_ACTION:
            return RouteDecision(
                db_status="operator_queue",
                store_verified_value=False,
                store_candidate=False,
                operator_action="stop_retries_investigate_tool_loop",
            )
        case TerminationReason.CONTEXT_OVERFLOW:
            return RouteDecision(
                db_status="context_quarantine",
                store_verified_value=False,
                store_candidate=False,
                operator_action="shorten_input_or_narrow_tools",
            )
        case _ as unreachable:
            assert_never(unreachable)


def verify_all_15_termination_reasons() -> dict[str, str]:
    """Deterministically verify route_termination_reason() across every member of TerminationReason."""
    reasons = list(TerminationReason)
    assert len(reasons) == 15, f"Expected 15 TerminationReason values, got {len(reasons)}"

    routing_table: dict[str, str] = {}
    for reason in reasons:
        sample_result = AgentResult(
            run_id=f"matrix_{reason.value}",
            agent_name="batch_worker",
            reason=reason,
            verified=(reason is TerminationReason.DONE),
            answer='{"sku_id":"X","attribute_id":"A","normalized_value":"v"}'
            if reason
               in (
                   TerminationReason.DONE,
                   TerminationReason.DONE_UNVERIFIED,
                   TerminationReason.POSTCONDITION_FAILED,
                   TerminationReason.POSTCONDITION_ERROR,
               )
            else None,
            steps=1,
            tokens=100,
            cost=0.0001,
            seconds=0.1,
            history_len=2,
            finalization=Finalization.NONE,
        )
        decision = route_termination_reason(sample_result)
        routing_table[reason.value] = f"{decision.db_status} ({decision.operator_action})"

    return routing_table


def init_batch_db(db_path: Path) -> sqlite3.Connection:
    """Create durable SQLite state store keyed by (sku_id, attribute_id, version) per ADR 0004."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA journal_mode = DELETE;
        PRAGMA synchronous = FULL;

        CREATE TABLE IF NOT EXISTS enrichment_jobs (
            sku_id          TEXT    NOT NULL,
            attribute_id    TEXT    NOT NULL,
            version         INTEGER NOT NULL,
            raw_input       TEXT    NOT NULL,
            is_multimodal   INTEGER NOT NULL DEFAULT 0,
            status          TEXT    NOT NULL DEFAULT 'pending',
            termination     TEXT,
            verified        INTEGER NOT NULL DEFAULT 0,
            verified_value  TEXT,
            candidate_value TEXT,
            run_id          TEXT,
            trace_path      TEXT,
            attempts        INTEGER NOT NULL DEFAULT 0,
            tokens          INTEGER NOT NULL DEFAULT 0,
            cost_usd        REAL    NOT NULL DEFAULT 0.0,
            operator_action TEXT,
            updated_at      TEXT    NOT NULL,
            PRIMARY KEY (sku_id, attribute_id, version)
        );
        """
    )
    return conn


def seed_jobs(conn: sqlite3.Connection, rows: list[tuple[str, str, int, str]]) -> None:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    conn.executemany(
        """
        INSERT
        OR IGNORE INTO enrichment_jobs (
            sku_id, attribute_id, version, raw_input, status, updated_at
        ) VALUES (?, ?, ?, ?, 'pending', ?)
        """,
        [(sku, attr, ver, raw, now) for sku, attr, ver, raw in rows],
    )
    conn.commit()


def check_normalized_json(answer: str) -> tuple[bool, str]:
    """Synchronous postcondition validating normalized batch attribute output."""
    try:
        NormalizedAttribute.model_validate_json(answer)
    except ValidationError as exc:
        return False, (
            "Return strictly raw JSON with keys sku_id, attribute_id, normalized_value. "
            f"Validation error: {exc.errors(include_url=False)}"
        )
    return True, "ok"


async def run_batch_pass(
        *,
        conn: sqlite3.Connection,
        service: AgentService,
) -> list[tuple[str, str, int, AgentResult]]:
    """Process only pending or retry_scheduled rows from SQLite, persisting each outcome durably."""
    pending_rows = conn.execute(
        """
        SELECT sku_id, attribute_id, version, raw_input
        FROM enrichment_jobs
        WHERE status IN ('pending', 'retry_scheduled')
        ORDER BY sku_id, attribute_id, version
        """
    ).fetchall()

    executed: list[tuple[str, str, int, AgentResult]] = []
    for row in pending_rows:
        sku_id: str = row["sku_id"]
        attribute_id: str = row["attribute_id"]
        version: int = row["version"]
        raw_input: str = row["raw_input"]

        result = await service.run(
            [
                SimpleNamespace(
                    role="user",
                    content=(
                        f"sku_id={sku_id}\nattribute_id={attribute_id}\n"
                        f"Source text:\n{raw_input}"
                    ),
                )
            ]
        )
        decision = route_termination_reason(result)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        conn.execute(
            """
            UPDATE enrichment_jobs
            SET status          = ?,
                termination     = ?,
                verified        = ?,
                verified_value  = ?,
                candidate_value = ?,
                run_id          = ?,
                trace_path      = ?,
                attempts        = attempts + 1,
                tokens          = tokens + ?,
                cost_usd        = cost_usd + ?,
                operator_action = ?,
                updated_at      = ?
            WHERE sku_id = ?
              AND attribute_id = ?
              AND version = ?
            """,
            (
                decision.db_status,
                result.reason.value,
                1 if result.verified else 0,
                result.answer if decision.store_verified_value else None,
                result.answer if decision.store_candidate else None,
                result.run_id,
                result.trace_path,
                result.tokens,
                result.cost,
                decision.operator_action,
                now,
                sku_id,
                attribute_id,
                version,
            ),
        )
        conn.commit()
        executed.append((sku_id, attribute_id, version, result))

    return executed


def calibrate_tokens_and_forecast(
        *,
        runs_dir: Path,
        pure_text_run_ids: set[str],
        tariff: TariffRates,
        next_batch_size: int = 1_000,
) -> BatchCalibration:
    """
    Calibrate `ContextLimits.chars_per_token` from pure-text `t='step'` JSONL records and forecast next-batch cost.

    Uses `(system_chars + window_chars + tool_schema_chars) / in_tokens` strictly on completed pure-text
    steps (`schema_version == TRACE_SCHEMA_VERSION`) without a preceding failed `postcondition` record
    (`t='postcondition'`, `status='failed'`) in the same trace file, because rejected text drafts remain
    in the provider request (`in_tokens`) while being omitted from canonical `window_chars`.
    """
    step_ratios: list[float] = []
    total_chars = 0
    total_in_tokens = 0
    total_out_tokens = 0
    steps_per_run: dict[str, int] = {}

    for trace_file in sorted(runs_dir.glob("*.jsonl")):
        has_failed_postcondition = False
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec: dict[str, Any] = json.loads(line)
            if rec.get("schema_version") != TRACE_SCHEMA_VERSION:
                continue
            record_type = rec.get("t")
            if record_type == "postcondition":
                if rec.get("status") == "failed":
                    has_failed_postcondition = True
                continue
            if record_type != "step" or has_failed_postcondition:
                continue
            run_id = rec.get("run_id")
            if not isinstance(run_id, str) or run_id not in pure_text_run_ids:
                continue
            if rec.get("decision") not in ("answer", "tool_call"):
                continue

            in_tokens = int(rec.get("in_tokens") or 0)
            out_tokens = int(rec.get("out_tokens") or 0)
            if in_tokens <= 0:
                continue

            step_chars = (
                    int(rec.get("system_chars") or 0)
                    + int(rec.get("window_chars") or 0)
                    + int(rec.get("tool_schema_chars") or 0)
            )
            if step_chars <= 0:
                continue

            step_ratios.append(step_chars / in_tokens)
            total_chars += step_chars
            total_in_tokens += in_tokens
            total_out_tokens += out_tokens
            steps_per_run[run_id] = steps_per_run.get(run_id, 0) + 1

    if not step_ratios:
        raise RuntimeError("No pure-text step records with in_tokens > 0 found for calibration.")

    weighted_cpt = total_chars / total_in_tokens
    # Lower percentile (p20 of sorted observed step densities, clamped >= 1.0) balances strict
    # pre-flight protection against single short-prompt outliers (see docs/manual.md).
    sorted_ratios = sorted(step_ratios)
    p20_pos = (len(sorted_ratios) - 1) * 0.20
    lo_idx = int(p20_pos)
    hi_idx = min(lo_idx + 1, len(sorted_ratios) - 1)
    frac = p20_pos - lo_idx
    p20_cpt = sorted_ratios[lo_idx] * (1.0 - frac) + sorted_ratios[hi_idx] * frac
    conservative_cpt = max(1.0, round(p20_cpt, 2))
    # Validate the calibrated value directly against ContextLimits.
    calibrated_limits = ContextLimits(chars_per_token=conservative_cpt)

    pure_text_steps = len(step_ratios)
    avg_chars_per_step = total_chars / pure_text_steps
    avg_steps_per_item = pure_text_steps / max(len(steps_per_run), 1)
    avg_out_tokens_per_step = total_out_tokens / pure_text_steps

    projected_total_steps = next_batch_size * avg_steps_per_item
    projected_in_tokens = int(projected_total_steps * (avg_chars_per_step / calibrated_limits.chars_per_token))
    projected_out_tokens = int(projected_total_steps * avg_out_tokens_per_step)
    projected_cost_usd = tariff.calculate_cost(
        in_tokens=projected_in_tokens,
        out_tokens=projected_out_tokens,
    )

    return BatchCalibration(
        pure_text_steps=pure_text_steps,
        total_chars=total_chars,
        total_in_tokens=total_in_tokens,
        total_out_tokens=total_out_tokens,
        weighted_chars_per_token=round(weighted_cpt, 2),
        recommended_chars_per_token=calibrated_limits.chars_per_token,
        projected_batch_size=next_batch_size,
        projected_in_tokens=projected_in_tokens,
        projected_out_tokens=projected_out_tokens,
        projected_cost_usd=round(projected_cost_usd, 4),
    )


# Dense technical product specs with model codes and units demonstrate empirical chars_per_token calibration.
SAMPLE_BATCH_JOBS: list[tuple[str, str, int, str]] = [
    (
        "SKU-PWR-101",
        "power_rating",
        1,
        "Hammer drill PRO-850: rated input power 850 W, 13 mm keyless chuck, weight 2.1 kg, 230 V / 50 Hz.",
    ),
    (
        "SKU-PWR-102",
        "power_rating",
        1,
        "Angle grinder MASTER-1200: motor power 1200 W, 125 mm disc diameter, 11,000 rpm, M14 spindle.",
    ),
    (
        "SKU-PWR-103",
        "power_rating",
        1,
        "Rotary hammer BUILD-900: power consumption 900 W, impact energy 3.2 J, SDS-plus chuck.",
    ),
    (
        "SKU-PWR-104",
        "power_rating",
        1,
        "Electric jigsaw CUT-650: nominal power 650 W, max wood cutting depth 80 mm, variable stroke speed.",
    ),
]

NORMALIZER_PROMPT = (
    "You are a catalog attribute normalizer. Extract the requested attribute from the source text "
    "and format the normalized value concisely (e.g. '850 W'). "
    'Return strictly raw JSON without markdown fences: {"sku_id": "...", "attribute_id": "...", "normalized_value": "..."}.'
)


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        raise SystemExit(1)

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        raise SystemExit(1)

    api_mode = os.getenv("AGENT_API_MODE", "responses").strip().lower()
    if api_mode not in ("responses", "chat"):
        print("Error: AGENT_API_MODE must be 'responses' or 'chat'.", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None

    # 1. Verify exhaustive 15-reason routing table upfront.
    routing_table = verify_all_15_termination_reasons()
    print("Exhaustive 15-TerminationReason routing matrix verified:")
    for reason_name, target in routing_table.items():
        print(f"  {reason_name:<22} -> {target}")

    tariff = TariffRates(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    )

    with tempfile.TemporaryDirectory(prefix="det_spine_batch_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        runs_dir = tmp_path / "runs"
        db_path = tmp_path / "batch_state.sqlite3"
        conn = init_batch_db(db_path)

        try:
            seed_jobs(conn, SAMPLE_BATCH_JOBS)

            # max_files=None disables automatic 500-file pruning during large offline batch runs.
            with TraceWriter(runs_dir, max_files=None) as trace_writer:
                async with AsyncOpenAI(
                        api_key=api_key,
                        base_url=base_url,
                        timeout=None,
                        max_retries=0,
                ) as client:
                    def build_model(settings: ModelSettings) -> Model:
                        base: Model = (
                            create_openai_chat_model(settings, client=client)
                            if api_mode == "chat"
                            else create_openai_responses_model(settings, client=client)
                        )
                        # Inject a single transient LLM_TIMEOUT on SKU-PWR-103 during Pass 1.
                        return FailOnceTimeoutForMarkerModel(base, marker="SKU-PWR-103")

                    services = build_agent_services(
                        {
                            "batch_normalizer": AgentConfig(
                                model=ModelSettings(
                                    model_name=model_name,
                                    temperature=0.0,
                                    reasoning_effort=None,
                                    max_tokens=256,
                                    strict_usage=True,
                                    tariff=tariff,
                                ),
                                policy=AgentPolicy(
                                    empty_limit=2,
                                    repeat_limit=1,
                                    postcondition_limit=1,
                                    fail_closed_on_budget=True,
                                    finalize_on_max_steps=False,
                                ),
                                budget=BudgetLimits(
                                    max_steps=3,
                                    max_seconds=30.0,
                                    max_tokens=6_000,
                                    max_cost=0.02,
                                ),
                                context=ContextLimits(),
                                system_prompt=NORMALIZER_PROMPT,
                                tools=(),
                                postcondition="normalized_json",
                            ),
                        },
                        model_factory=build_model,
                        trace_writer=trace_writer,
                        postconditions={"normalized_json": check_normalized_json},
                        max_concurrent_runs=2,
                        queue_timeout_seconds=15.0,
                    )
                    worker = services["batch_normalizer"]

                    print("-" * 76)
                    print("Pass 1: processing 4 pending rows (SKU-PWR-103 simulates LLM_TIMEOUT)...")
                    pass1_executed = await run_batch_pass(conn=conn, service=worker)

                    print("Pass 2: resuming worker from SQLite (must skip 3 done rows, retry only SKU-PWR-103)...")
                    pass2_executed = await run_batch_pass(conn=conn, service=worker)

                assert trace_writer.flush()

            # Verify durable idempotent resume invariants.
            assert len(pass1_executed) == 4
            assert len(pass2_executed) == 1
            assert pass2_executed[0][0] == "SKU-PWR-103"
            assert pass2_executed[0][3].verified and pass2_executed[0][3].reason is TerminationReason.DONE

            db_rows = conn.execute(
                "SELECT sku_id, attribute_id, version, status, attempts, verified, verified_value "
                "FROM enrichment_jobs ORDER BY sku_id"
            ).fetchall()
            print("-" * 76)
            print("Final SQLite state table (sku_id, attribute_id, version):")
            for r in db_rows:
                print(
                    f"  ({r['sku_id']}, {r['attribute_id']}, v{r['version']}) | "
                    f"status={r['status']} | attempts={r['attempts']} | verified={bool(r['verified'])} | "
                    f"value={r['verified_value']}"
                )
                assert r["status"] == "done" and r["verified"] == 1

            # Collect pure-text run IDs (all executed runs in this text-only batch).
            pure_text_run_ids = {
                res.run_id for _, _, _, res in (*pass1_executed, *pass2_executed)
            }
            calibration = calibrate_tokens_and_forecast(
                runs_dir=runs_dir,
                pure_text_run_ids=pure_text_run_ids,
                tariff=tariff,
                next_batch_size=1_000,
            )

            print("-" * 76)
            print("Auto-calibrated token density & next-batch forecast:")
            print(
                f"  Observed pure-text steps: {calibration.pure_text_steps} | "
                f"total_chars={calibration.total_chars} | in_tokens={calibration.total_in_tokens} | "
                f"out_tokens={calibration.total_out_tokens}"
            )
            print(
                f"  Weighted density:         {calibration.weighted_chars_per_token} chars/token | "
                f"Recommended ContextLimits.chars_per_token={calibration.recommended_chars_per_token}"
            )
            print(
                f"  Next-batch forecast ({calibration.projected_batch_size} SKUs): "
                f"in_tokens={calibration.projected_in_tokens:,} | "
                f"out_tokens={calibration.projected_out_tokens:,} | "
                f"estimated_cost=${calibration.projected_cost_usd:.4f}"
            )
        finally:
            conn.close()


if __name__ == "__main__":
    asyncio.run(main())
