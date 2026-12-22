"""
Example 09: Read-only NL2SQL analyst with a local async decision-model PostconditionSpec (decisio-gemma).

Demonstrates:
  1. Local semantic verification via Ollama /v1/systemone (aminroudaki/decisio-gemma) wrapped in an
     async PostconditionSpec(name="decisio_gemma_check", timeout_seconds=15.0) — composed on top of
     (or usable instead of) the fast synchronous deterministic check make_grounded_numbers_postcondition()
     from examples/04_nl2sql_and_zero_pii_trace.py.
  2. Uses the core httpx2.AsyncClient dependency declared in pyproject.toml (no undeclared httpx).
  3. Pre-warms the local model with keep_alive before the run and sizes PostconditionSpec.timeout_seconds
     and BudgetLimits.max_seconds for local inference so cold weight loading (> 5.0s) does not abort
     the run with TerminationReason.POSTCONDITION_ERROR.
  4. Verifies Zero-PII JSONL tracing (rule="decisio_gemma_check", diag_hash, no raw SQL/PII/answers).

Zero-PII contour note:
  Running decisio-gemma locally avoids sending database rows and candidate answers to an external judge API
  (while det_spine JSONL traces remain Zero-PII with rule="decisio_gemma_check"). A fully local Zero-PII
  contour is achieved only when the primary agent also runs against a local endpoint (for example, Ollama
  /v1/chat/completions via create_openai_chat_model with AGENT_API_MODE=chat and
  OPENAI_BASE_URL=http://localhost:11434/v1); otherwise a cloud provider for the primary agent still sees
  SQL tool results in its prompt context.

Model, Ollama, memory, and threshold notes:
  - Setup: `ollama pull aminroudaki/decisio-gemma` (requires Ollama 0.40.4+).
  - Tags & memory: current multimodal tags `latest` / `q4_k_m` (~7.8 GB on disk) and `q8_0` (~12.8 GB on
    disk; ~11.1-15.9 GB RAM at 8k context) require Ollama 0.40.4+ and support base64 `"images"` (older
    `*-ollama0.40.3` tags are text-only).
  - Calibration: base `aminroudaki/decisio-gemma` is an undertrained Gemma 4 12B with fixed temperature
    3.592, so `threshold=0.85` is a starting reference point that should be calibrated on target data.

Environment variables:
  MODEL_NAME               - required primary agent model name (e.g. 'gpt-4o-mini' or a local Ollama model)
  OPENAI_API_KEY           - required API key for remote endpoints (optional when AGENT_API_MODE=chat with
                             a local OPENAI_BASE_URL; defaults to 'ollama')
  OPENAI_BASE_URL          - optional base URL (e.g. 'http://localhost:11434/v1' for local Ollama)
  AGENT_API_MODE           - optional: 'responses' (default) or 'chat' (uses create_openai_chat_model)
  OLLAMA_BASE_URL          - optional Ollama base URL (default: 'http://localhost:11434')
  DECISIO_MODEL            - optional decision model tag (default: 'aminroudaki/decisio-gemma')
  DECISIO_THRESHOLD        - optional noul probability threshold (default: '0.85'; calibrate on target data)
  DECISIO_TIMEOUT_SECONDS  - optional PostconditionSpec timeout in seconds (default: '15.0')
  DECISIO_KEEP_ALIVE       - optional Ollama keep_alive duration for warmup (default: '10m')

Run:
  # Hybrid (cloud primary agent + local decisio-gemma judge):
  uv run python examples/09_decisio_gemma_postcondition.py

  # Fully local Zero-PII contour (local Ollama primary agent + local decisio-gemma judge):
  AGENT_API_MODE=chat OPENAI_BASE_URL=http://localhost:11434/v1 MODEL_NAME=qwen2.5:7b \
    uv run python examples/09_decisio_gemma_postcondition.py
"""

import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import httpx2
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_ai.models import Model

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ModelSettings,
    Postcondition,
    PostconditionSpec,
    TariffRates,
    TerminationReason,
    Tool,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_chat_model,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_SYSTEMONE_URL = f"{DEFAULT_OLLAMA_BASE_URL}/v1/systemone"
DEFAULT_DECISIO_MODEL = "aminroudaki/decisio-gemma"
DEFAULT_DECISIO_THRESHOLD = 0.85
DEFAULT_DECISIO_TIMEOUT_SECONDS = 15.0
DEFAULT_DECISIO_KEEP_ALIVE = "10m"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

READ_ONLY_START_RE = re.compile(r"^(?:select|with)\b", flags=re.IGNORECASE)

FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    flags=re.IGNORECASE,
)

DECIMAL_AMOUNT_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*\.\d+\b|\b\d+\.\d+\b")


def _is_loopback_url(url: str) -> bool:
    """Return True if ``url`` targets a local loopback host."""
    hostname = urlsplit(url).hostname
    return hostname is not None and hostname.lower() in _LOOPBACK_HOSTS


def _extract_noul_score(data: dict[str, Any], question_key: str) -> float:
    """Extract and validate a finite ``noul`` probability score in ``[0.0, 1.0]``."""
    raw = data["answers"][question_key]["noul"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"Expected numeric noul score for {question_key!r}, got {type(raw).__name__}.")
    score = float(raw)
    if not (math.isfinite(score) and 0.0 <= score <= 1.0):
        raise ValueError(f"noul score for {question_key!r} must be finite in [0.0, 1.0], got {score!r}.")
    return score


def create_demo_db() -> sqlite3.Connection:
    """Create a read-only in-memory SQLite database populated with sample PII and order totals."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE customers
        (
            id        INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email     TEXT NOT NULL,
            segment   TEXT NOT NULL
        );

        CREATE TABLE orders
        (
            id          INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers (id),
            status      TEXT    NOT NULL,
            amount_usd  REAL    NOT NULL
        );

        INSERT INTO customers (id, full_name, email, segment)
        VALUES (1, 'John Smith', 'john.smith@example.com', 'enterprise'),
               (2, 'Jane Doe', 'jane.doe@example.com', 'enterprise'),
               (3, 'Bob Wilson', 'bob.wilson@example.com', 'smb');

        INSERT INTO orders (id, customer_id, status, amount_usd)
        VALUES (101, 1, 'paid', 1450.50),
               (102, 1, 'paid', 2300.00),
               (103, 2, 'paid', 4120.75),
               (104, 3, 'refunded', 390.00);

        PRAGMA query_only = ON;
        """
    )
    return conn


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunSelectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str = Field(
        min_length=6,
        max_length=1_000,
        description="Single read-only SELECT (or WITH ... SELECT) query with an explicit LIMIT clause.",
    )

    @field_validator("sql")
    @classmethod
    def _validate_read_only_select(cls, value: str) -> str:
        cleaned = value.strip().rstrip(";").strip()
        if ";" in cleaned:
            raise ValueError("Multiple SQL statements are forbidden; pass a single SELECT query.")
        if not READ_ONLY_START_RE.match(cleaned) or not re.search(r"\bselect\b", cleaned, flags=re.IGNORECASE):
            raise ValueError("Only read-only SELECT (or WITH ... SELECT) queries are allowed.")
        if FORBIDDEN_SQL_RE.search(cleaned):
            raise ValueError("DDL/DML keywords are forbidden; query must be strictly read-only.")
        if not re.search(r"\blimit\s+\d+\b", cleaned, flags=re.IGNORECASE):
            raise ValueError("Include an explicit LIMIT clause (e.g. LIMIT 20).")
        return cleaned


def build_sql_tools(
        conn: sqlite3.Connection,
        observed_numbers: set[str],
        observed_results: list[dict[str, Any]],
) -> list[Tool]:
    """Build read-only SQLite tools that record both raw numbers and structured SQL outputs."""

    async def get_schema() -> str:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        return "\n".join(f"{row['name']}: {row['sql']}" for row in rows)

    async def run_select(sql: str) -> str:
        try:
            cursor = conn.execute(sql)
            rows = [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as exc:
            return f"SQL_ERROR: {exc}"

        observed_results.append({"sql": sql, "rows": rows})
        serialized = json.dumps(rows, ensure_ascii=False)
        for token in re.findall(r"\d+(?:\.\d+)?", serialized):
            observed_numbers.add(f"{float(token):.2f}")
            observed_numbers.add(str(int(float(token))))
        return serialized

    return [
        Tool(
            name="get_schema",
            description="Return SQLite table schemas (tables and columns).",
            fn=get_schema,
            args_model=EmptyArgs,
        ),
        Tool(
            name="run_select",
            description="Execute a read-only SELECT ... LIMIT N query against the analytics database.",
            fn=run_select,
            args_model=RunSelectArgs,
            max_output_chars=4_000,
        ),
    ]


def make_grounded_numbers_postcondition(observed_numbers: set[str]) -> Postcondition:
    """Fast synchronous check from Example 04 ensuring every cited decimal amount came from SQL output."""

    def _verify(answer: str) -> tuple[bool, str]:
        if not observed_numbers:
            return False, "Run a SQL query via run_select first and rely strictly on its results."

        cited_amounts = DECIMAL_AMOUNT_RE.findall(answer)
        ungrounded = [
            num for num in cited_amounts if f"{float(num.replace(',', '')):.2f}" not in observed_numbers
        ]
        if ungrounded:
            return (
                False,
                f"Numbers {ungrounded} were not found in run_select results. "
                "Use only exact values returned by the database.",
            )
        return True, "grounded_ok"

    return _verify


async def warmup_decisio_gemma(
        http_client: httpx2.AsyncClient,
        *,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_DECISIO_MODEL,
        keep_alive: str = DEFAULT_DECISIO_KEEP_ALIVE,
        timeout_seconds: float = 60.0,
) -> None:
    """Preload ``decisio-gemma`` into Ollama memory so cold weight loading does not hit postcondition timeouts."""
    resp = await http_client.post(
        f"{ollama_base_url.rstrip('/')}/api/generate",
        json={"model": model, "keep_alive": keep_alive},
        timeout=timeout_seconds,
    )
    resp.raise_for_status()


def make_decisio_gemma_postcondition(
        http_client: httpx2.AsyncClient,
        user_question: str,
        observed_results: list[dict[str, Any]],
        threshold: float = DEFAULT_DECISIO_THRESHOLD,
        timeout_seconds: float = DEFAULT_DECISIO_TIMEOUT_SECONDS,
        *,
        model: str = DEFAULT_DECISIO_MODEL,
        systemone_url: str = DEFAULT_SYSTEMONE_URL,
        deterministic_check: Postcondition | None = None,
) -> PostconditionSpec:
    """
    Build a local async semantic verifier backed by ``decisio-gemma`` (Gemma 4 12B in Ollama >= 0.40.4).

    When ``deterministic_check`` is provided, it runs first at ~0 ms to reject obvious numeric mismatches
    before invoking the local 12B decision model. Pass ``deterministic_check=None`` to run ``decisio-gemma``
    standalone. Note: ``threshold=0.85`` is a starting reference point that should be calibrated on target data
    (base ``aminroudaki/decisio-gemma`` is an undertrained Gemma 4 12B with fixed temperature 3.592).
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"threshold must be a finite number in [0.0, 1.0], got {type(threshold).__name__}.")
    threshold = float(threshold)
    if not (math.isfinite(threshold) and 0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be finite in [0.0, 1.0], got {threshold!r}.")

    async def _verify(answer: str) -> tuple[bool, str]:
        if not observed_results:
            return False, "Run a SQL query via run_select first and rely strictly on its results."

        if deterministic_check is not None:
            ok, note = deterministic_check(answer)
            if not ok:
                return False, note

        state_text = (
            f"USER QUESTION:\n{user_question}\n\n"
            f"SQL RESULTS:\n{json.dumps(observed_results, ensure_ascii=False)}\n\n"
            f"ASSISTANT ANSWER:\n{answer}"
        )

        # Request format for decisio-gemma via Ollama /v1/systemone
        payload = {
            "model": model,
            "state": state_text,
            "questions": {
                "numbers_match": {
                    "type": "noul",
                    "instructions": (
                        "Do all numbers and monetary amounts in the assistant answer "
                        "accurately match the SQL results and query filters?"
                    ),
                    "criteria": {
                        "true": "All numbers and totals are accurate and match the SQL rows.",
                        "false": "Numbers are wrong, miscalculated, or missing from SQL results.",
                    },
                },
                "no_hallucinations": {
                    "type": "noul",
                    "instructions": (
                        "Is the assistant answer free of invented facts not supported by SQL results?"
                    ),
                    "criteria": {
                        "true": "Every claim is strictly grounded in SQL results.",
                        "false": "The answer contains unverified claims or assumptions.",
                    },
                },
            },
        }

        resp = await http_client.post(systemone_url, json=payload)
        resp.raise_for_status()
        data = resp.json()

        # For type "noul", /v1/systemone returns a direct score in [0..1] under data["answers"][key]["noul"].
        p_numbers = _extract_noul_score(data, "numbers_match")
        p_grounded = _extract_noul_score(data, "no_hallucinations")

        if p_numbers < threshold:
            return False, "Numbers or sums in your answer do not match the SQL query results."
        if p_grounded < threshold:
            return False, "Your answer contains facts not present in the database output."

        return True, "decisio_gemma_ok"

    return PostconditionSpec(
        fn=_verify,
        name="decisio_gemma_check",
        timeout_seconds=timeout_seconds,
    )


ANALYST_PROMPT = (
    "You are a SQL analyst. First call get_schema, then execute a read-only SELECT with LIMIT "
    "via run_select to answer the user's question. "
    "Report exact amounts with two decimal places (e.g., 1450.50) "
    "and never invent numbers or facts that were not returned by the database."
)


def print_result(result: AgentResult) -> None:
    print("-" * 72)
    print(
        f"Status: reason={result.reason.value} | verified={result.verified} | steps={result.steps} | "
        f"tokens={result.tokens} | time={result.seconds:.2f}s | cost=${result.cost:.5f}"
    )
    print(f"Answer:\n{(result.answer or '<None>').strip()}")


async def main() -> None:
    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        print("Example: export MODEL_NAME='gpt-4o-mini'", file=sys.stderr)
        raise SystemExit(1)

    api_mode = os.getenv("AGENT_API_MODE", "responses").strip().lower()
    if api_mode not in ("responses", "chat"):
        print("Error: AGENT_API_MODE must be 'responses' or 'chat'.", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        if api_mode == "chat" and base_url is not None and _is_loopback_url(base_url):
            # Local OpenAI-compatible gateways like Ollama ignore the API key value.
            api_key = "ollama"
        else:
            print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
            print("Example: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
            raise SystemExit(1)

    ollama_base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    systemone_url = f"{ollama_base_url}/v1/systemone"
    decisio_model = os.getenv("DECISIO_MODEL", DEFAULT_DECISIO_MODEL)
    try:
        threshold = float(os.getenv("DECISIO_THRESHOLD", str(DEFAULT_DECISIO_THRESHOLD)))
    except ValueError:
        print("Error: DECISIO_THRESHOLD must be a finite float in [0.0, 1.0].", file=sys.stderr)
        raise SystemExit(1) from None
    if not (math.isfinite(threshold) and 0.0 <= threshold <= 1.0):
        print("Error: DECISIO_THRESHOLD must be a finite float in [0.0, 1.0].", file=sys.stderr)
        raise SystemExit(1)
    postcondition_timeout = float(
        os.getenv("DECISIO_TIMEOUT_SECONDS", str(DEFAULT_DECISIO_TIMEOUT_SECONDS))
    )
    keep_alive = os.getenv("DECISIO_KEEP_ALIVE", DEFAULT_DECISIO_KEEP_ALIVE)

    conn = create_demo_db()
    observed_numbers: set[str] = set()
    observed_results: list[dict[str, Any]] = []
    sql_tools = build_sql_tools(conn, observed_numbers, observed_results)

    user_question = (
        "Find customer 'John Smith' (john.smith@example.com) and calculate "
        "the total of his paid orders (status = 'paid') in USD."
    )

    try:
        # Leave read timeout disabled on httpx2 so PostconditionSpec.timeout_seconds and
        # BudgetLimits.max_seconds remain the sole deadlines during verification.
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(None, connect=5.0)) as judge_http_client:
            try:
                print(f"Warming up local decision model '{decisio_model}' at {ollama_base_url} ...")
                await warmup_decisio_gemma(
                    judge_http_client,
                    ollama_base_url=ollama_base_url,
                    model=decisio_model,
                    keep_alive=keep_alive,
                )
            except httpx2.HTTPError as exc:
                print(
                    f"Error: failed to reach Ollama at {ollama_base_url} for model '{decisio_model}': {exc}",
                    file=sys.stderr,
                )
                print(
                    "Ensure Ollama >= 0.40.4 is running and pull the model first: "
                    f"ollama pull {decisio_model}",
                    file=sys.stderr,
                )
                raise SystemExit(1) from exc

            with tempfile.TemporaryDirectory(prefix="det_spine_decisio_") as tmp_dir:
                runs_dir = Path(tmp_dir)
                with TraceWriter(runs_dir, max_files=20) as trace_writer:
                    async with AsyncOpenAI(
                            api_key=api_key,
                            base_url=base_url,
                            timeout=None,
                            max_retries=0,
                    ) as client:
                        def build_model(settings: ModelSettings) -> Model:
                            if api_mode == "chat":
                                return create_openai_chat_model(settings, client=client)
                            return create_openai_responses_model(settings, client=client)

                        services = build_agent_services(
                            {
                                "sql_analyst": AgentConfig(
                                    model=ModelSettings(
                                        model_name=model_name,
                                        temperature=0.0,
                                        reasoning_effort=None,
                                        max_tokens=1024,
                                        tariff=TariffRates(
                                            input_cost_per_million=0.15,
                                            output_cost_per_million=0.60,
                                        ),
                                    ),
                                    policy=AgentPolicy(
                                        empty_limit=2,
                                        repeat_limit=2,
                                        postcondition_limit=2,
                                        finalize_on_max_steps=True,
                                    ),
                                    budget=BudgetLimits(
                                        max_steps=6,
                                        # Account for local decision-model inference time across retries.
                                        max_seconds=90.0,
                                        max_tokens=12_000,
                                        max_cost=0.05,
                                    ),
                                    tool_defaults=ToolSettings(
                                        timeout_seconds=5.0,
                                        max_output_chars=4_000,
                                    ),
                                    system_prompt=ANALYST_PROMPT,
                                    tools=("get_schema", "run_select"),
                                ),
                            },
                            model_factory=build_model,
                            trace_writer=trace_writer,
                            tools=sql_tools,
                            max_concurrent_runs=2,
                        )

                        postcondition = make_decisio_gemma_postcondition(
                            http_client=judge_http_client,
                            user_question=user_question,
                            observed_results=observed_results,
                            threshold=threshold,
                            timeout_seconds=postcondition_timeout,
                            model=decisio_model,
                            systemone_url=systemone_url,
                            # Fast deterministic check runs first; pass None to use decisio-gemma standalone.
                            deterministic_check=make_grounded_numbers_postcondition(observed_numbers),
                        )

                        result = await services["sql_analyst"].run(
                            [SimpleNamespace(role="user", content=user_question)],
                            postcondition=postcondition,
                        )

                    assert trace_writer.flush()

                print_result(result)
                assert result.verified and result.reason is TerminationReason.DONE

                # Verify PII-minimized guarantee on the persisted JSONL trace file.
                assert result.trace_path is not None
                raw_jsonl = Path(result.trace_path).read_text(encoding="utf-8")
                for pii_secret in ("John Smith", "john.smith@example.com", "SELECT", "3750.50"):
                    assert pii_secret not in raw_jsonl, f"PII leaked to trace: {pii_secret}"

                records = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
                pc_records = [rec for rec in records if rec.get("t") == "postcondition"]
                assert any(
                    rec.get("rule") == "decisio_gemma_check" and rec.get("status") == "passed"
                    for rec in pc_records
                ), f"Expected passed decisio_gemma_check record in trace, got: {pc_records}"

                print("-" * 72)
                print("PII-minimized JSONL audit trace (rule='decisio_gemma_check'; raw SQL/PII absent):")
                for rec in records:
                    summary = {
                        k: v
                        for k, v in rec.items()
                        if k
                           in (
                               "t",
                               "step",
                               "decision",
                               "tool",
                               "args_hash",
                               "args_keys",
                               "status",
                               "rule",
                               "diag_hash",
                               "reason",
                               "answer_chars",
                           )
                    }
                    print(" ", json.dumps(summary, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    asyncio.run(main())
