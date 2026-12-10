"""
Example 04: Read-only NL2SQL analyst with per-run postcondition and PII-minimized TraceWriter audit.

Demonstrates:
  1. Tool-layer & DB-layer SQL guardrails: SQLite PRAGMA query_only = ON enforces read-only execution
     at the database engine level, while RunSelectArgs validates single SELECT / WITH ... SELECT (CTE)
     queries with LIMIT fail-fast (ToolErrorCode.VALIDATION -> self-correction hint); SQLite runtime
     errors are returned as text so the model can fix column/table names.
  2. Dynamic per-run postcondition (service.run(..., postcondition=...)): verifies that every
     monetary number cited in the final answer actually came from SQL tool results.
  3. PII-minimized JSONL tracing (TraceWriter): writes a trace file to disk and verifies that raw
     SQL queries, customer PII (names, emails), and final answers never appear in JSONL —
     only window_hash, args_hash, redacted args_keys, diag_hash, and answer_chars.

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/04_nl2sql_and_zero_pii_trace.py
"""

import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ModelSettings,
    Postcondition,
    TariffRates,
    TerminationReason,
    Tool,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

READ_ONLY_START_RE = re.compile(r"^(?:select|with)\b", flags=re.IGNORECASE)

FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    flags=re.IGNORECASE,
)

DECIMAL_AMOUNT_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*\.\d+\b|\b\d+\.\d+\b")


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

        PRAGMA
        query_only = ON;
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


def build_sql_tools(conn: sqlite3.Connection, observed_numbers: set[str]) -> list[Tool]:
    """Build read-only SQLite tools that record numeric values returned to the model."""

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
            # Return DB errors as model-facing text (not uncaught exception) so the model can fix column names.
            return f"SQL_ERROR: {exc}"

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
    """Per-run verifier ensuring every decimal amount in the answer appeared in SQL results."""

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


ANALYST_PROMPT = (
    "You are a SQL analyst. First call get_schema, then execute a read-only SELECT with LIMIT "
    "via run_select to answer the user's question. "
    "Report exact amounts with two decimal places (e.g., 1450.50) "
    "and never invent numbers that were not returned by the database."
)


def print_result(result: AgentResult) -> None:
    print("-" * 72)
    print(
        f"Status: reason={result.reason.value} | verified={result.verified} | steps={result.steps} | "
        f"tokens={result.tokens} | time={result.seconds:.2f}s | cost=${result.cost:.5f}"
    )
    print(f"Answer:\n{(result.answer or '<None>').strip()}")


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        print("Example: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
        raise SystemExit(1)

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        print("Example: export MODEL_NAME='gpt-4o-mini'", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None

    conn = create_demo_db()
    observed_numbers: set[str] = set()
    sql_tools = build_sql_tools(conn, observed_numbers)

    user_question = (
        "Find customer 'John Smith' (john.smith@example.com) and calculate "
        "the total of his paid orders (status = 'paid') in USD."
    )

    try:
        with tempfile.TemporaryDirectory(prefix="det_spine_trace_") as tmp_dir:
            runs_dir = Path(tmp_dir)
            with TraceWriter(runs_dir, max_files=20) as trace_writer:
                async with AsyncOpenAI(
                        api_key=api_key,
                        base_url=base_url,
                        timeout=None,
                        max_retries=0,
                ) as client:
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
                                    finalize_on_max_steps=True,
                                ),
                                budget=BudgetLimits(
                                    max_steps=6,
                                    max_seconds=30.0,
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
                        model_factory=lambda m: create_openai_responses_model(m, client=client),
                        trace_writer=trace_writer,
                        tools=sql_tools,
                        max_concurrent_runs=2,
                    )

                    result = await services["sql_analyst"].run(
                        [SimpleNamespace(role="user", content=user_question)],
                        postcondition=make_grounded_numbers_postcondition(observed_numbers),
                        postcondition_name="grounded_sql_numbers",
                    )

                assert trace_writer.flush()

            print_result(result)
            assert result.verified and result.reason is TerminationReason.DONE

            # Verify PII-minimized guarantee on the persisted JSONL trace file.
            assert result.trace_path is not None
            raw_jsonl = Path(result.trace_path).read_text(encoding="utf-8")
            for pii_secret in ("John Smith", "john.smith@example.com", "SELECT", "3750.50"):
                assert pii_secret not in raw_jsonl, f"PII leaked to trace: {pii_secret}"

            print("-" * 72)
            print("PII-minimized JSONL audit trace (raw SQL, PII, and answer are absent):")
            for line in raw_jsonl.splitlines():
                rec = json.loads(line)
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
