"""Subprocess crash-recovery integration test for SQLite-backed idempotent side effects and tenant isolation."""
import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _testing import read_jsonl
from test_architecture import SUBPROCESS_ENV_ALLOWLIST

import det_spine
from det_spine import TRACE_SCHEMA_VERSION

_SOURCE_ROOT = Path(det_spine.__file__).resolve().parent.parent
_CRASH_EXIT_CODE = 137
_CRASH_MARKER_PREFIX = 'COMMITTED_BEFORE_CRASH:'
_PHASE2_RESULT_PREFIX = 'PHASE2_RESULT:'

_WORKER_SCRIPT = r"""
import asyncio
import contextlib
import hashlib
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ConfigDict
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentConfig,
    AgentPolicy,
    BudgetLimits,
    ModelSettings,
    TariffRates,
    Tool,
    ToolContext,
    ToolDomainError,
    ToolSettings,
    TraceWriter,
    build_agent_services,
)


class _RefundArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    order_id: str
    amount_cents: int
    reason: str


def _payload_digest(*, tenant_id: str, idempotency_key: str, amount_cents: int) -> str:
    blob = json.dumps(
        {
            'tenant_id': tenant_id,
            'idempotency_key': idempotency_key,
            'amount_cents': amount_cents,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


def _wait_for_non_empty_trace_header(trace_path: Path, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if trace_path.exists():
            try:
                raw = trace_path.read_bytes()
            except OSError:
                raw = b''
            if raw and b'\n' in raw:
                return
        time.sleep(0.01)
    raise TimeoutError(f'Trace header was not flushed to disk within {timeout}s: {trace_path}')


def _build_refund_tool(
        *,
        db_path: Path,
        runs_dir: Path,
        crash_after_commit: bool,
) -> Tool:
    async def _issue_refund(
            ctx: ToolContext,
            order_id: str,
            amount_cents: int,
            reason: str,
    ) -> dict[str, Any]:
        tenant_id = str(ctx.metadata['tenant_id'])
        workflow_id = str(ctx.metadata['workflow_id'])
        idempotency_key = f'{workflow_id}:{order_id}'
        digest = _payload_digest(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            amount_cents=amount_cents,
        )

        with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            conn.execute('PRAGMA synchronous = FULL')
            conn.execute('PRAGMA busy_timeout = 5000')
            row = conn.execute(
                (
                    'SELECT payload_digest, receipt_id, status, amount_cents '
                    'FROM receipts '
                    'WHERE tenant_id = ? AND idempotency_key = ?'
                ),
                (tenant_id, idempotency_key),
            ).fetchone()

            if row is not None:
                existing_digest, existing_receipt_id, existing_status, existing_amount = row
                if existing_digest != digest:
                    raise ToolDomainError(
                        f'Conflicting refund amount {amount_cents} for {order_id} '
                        f'(existing amount_cents={existing_amount}).',
                        hint='Do not retry with a different amount; report the conflict.',
                        retryable=False,
                    )
                return {
                    'receipt_id': existing_receipt_id,
                    'tenant_id': tenant_id,
                    'order_id': order_id,
                    'amount_cents': existing_amount,
                    'status': existing_status,
                    'reason': reason,
                    'deduplicated': True,
                }

            receipt_id = f'RFND-{uuid.uuid4().hex[:8]}'
            conn.execute(
                (
                    'INSERT INTO receipts '
                    '(tenant_id, idempotency_key, payload_digest, receipt_id, status, amount_cents) '
                    'VALUES (?, ?, ?, ?, ?, ?)'
                ),
                (tenant_id, idempotency_key, digest, receipt_id, 'refunded', amount_cents),
            )
            conn.execute(
                (
                    'INSERT INTO mutations_log '
                    '(tenant_id, idempotency_key, receipt_id, amount_cents) '
                    'VALUES (?, ?, ?, ?)'
                ),
                (tenant_id, idempotency_key, receipt_id, amount_cents),
            )
            conn.commit()

        if crash_after_commit:
            _wait_for_non_empty_trace_header(runs_dir / f'{ctx.run_id}.jsonl')
            print(f'COMMITTED_BEFORE_CRASH:{ctx.run_id}:{receipt_id}', flush=True)
            os._exit(137)

        return {
            'receipt_id': receipt_id,
            'tenant_id': tenant_id,
            'order_id': order_id,
            'amount_cents': amount_cents,
            'status': 'refunded',
            'reason': reason,
            'deduplicated': False,
        }

    return Tool(
        name='issue_refund',
        description='Issue an idempotent customer refund persisted in SQLite.',
        fn=_issue_refund,
        args_model=_RefundArgs,
        concurrency_safe=False,
        takes_context=True,
        strict=True,
    )


def _make_scripted_refund_model(
        *,
        order_id: str,
        amount_cents: int,
        reason: str,
) -> FunctionModel:
    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        for msg in reversed(messages):
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, ToolReturnPart):
                        return ModelResponse(
                            parts=[TextPart(content=f'TOOL_OUT:{part.model_response_str()}')],
                            usage=RequestUsage(input_tokens=25, output_tokens=10),
                        )

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='issue_refund',
                    args={
                        'order_id': order_id,
                        'amount_cents': amount_cents,
                        'reason': reason,
                    },
                    tool_call_id='refund_call_1',
                )
            ],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    return FunctionModel(_handler, model_name='scripted-sqlite-crash')


def _make_config() -> AgentConfig:
    return AgentConfig(
        model=ModelSettings(
            model_name='scripted-sqlite-crash',
            temperature=0.0,
            reasoning_effort=None,
            max_tokens=256,
            tariff=TariffRates(
                input_cost_per_million=0.0,
                output_cost_per_million=0.0,
            ),
        ),
        policy=AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True),
        budget=BudgetLimits(max_steps=4, max_seconds=30.0, max_tokens=10_000, max_cost=0.0),
        tool_defaults=ToolSettings(timeout_seconds=10.0, max_output_chars=4_000),
        system_prompt='Issue refunds using issue_refund.',
        tools=('issue_refund',),
    )


async def _run_worker(payload: dict[str, Any]) -> None:
    mode = payload['mode']
    db_path = Path(payload['db_path'])
    runs_dir = Path(payload['runs_dir'])

    if mode == 'phase1_crash':
        tool = _build_refund_tool(db_path=db_path, runs_dir=runs_dir, crash_after_commit=True)
        model = _make_scripted_refund_model(
            order_id=payload['order_id'],
            amount_cents=payload['amount_cents'],
            reason=payload['reason'],
        )
        with TraceWriter(runs_dir, max_files=None, ttl_days=None) as writer:
            services = build_agent_services(
                {'refund_agent': _make_config()},
                model_factory=lambda _settings: model,
                trace_writer=writer,
                tools=[tool],
                max_concurrent_runs=1,
            )
            await services['refund_agent'].run(
                [SimpleNamespace(role='user', content='Process refund now.')],
                metadata={
                    'tenant_id': payload['tenant_a'],
                    'workflow_id': payload['workflow_id'],
                },
            )
        raise AssertionError('Expected os._exit(137) before Phase 1 completed')

    if mode == 'phase2_recover':
        tool = _build_refund_tool(db_path=db_path, runs_dir=runs_dir, crash_after_commit=False)
        scenarios = [
            ('replay', payload['tenant_a'], payload['amount_cents']),
            ('conflict', payload['tenant_a'], payload['conflict_amount_cents']),
            ('tenant_b', payload['tenant_b'], payload['amount_cents']),
        ]
        results: dict[str, dict[str, Any]] = {}
        with TraceWriter(runs_dir, max_files=None, ttl_days=None) as writer:
            for name, tenant_id, amount_cents in scenarios:
                model = _make_scripted_refund_model(
                    order_id=payload['order_id'],
                    amount_cents=amount_cents,
                    reason=payload['reason'],
                )
                services = build_agent_services(
                    {'refund_agent': _make_config()},
                    model_factory=lambda _settings, m=model: m,
                    trace_writer=writer,
                    tools=[tool],
                    max_concurrent_runs=1,
                )
                res = await services['refund_agent'].run(
                    [SimpleNamespace(role='user', content=f'Process refund ({name}).')],
                    metadata={
                        'tenant_id': tenant_id,
                        'workflow_id': payload['workflow_id'],
                    },
                )
                entry: dict[str, Any] = {
                    'run_id': res.run_id,
                    'reason': res.reason.value,
                    'steps': res.steps,
                    'answer': res.answer,
                    'trace_path': res.trace_path,
                }
                if res.answer is not None and res.answer.startswith('TOOL_OUT:{'):
                    entry['tool_output'] = json.loads(res.answer.removeprefix('TOOL_OUT:'))
                results[name] = entry
            assert writer.flush()

        print(f'PHASE2_RESULT:{json.dumps(results)}', flush=True)
        return

    raise ValueError(f'Unknown mode: {mode!r}')


if __name__ == '__main__':
    asyncio.run(_run_worker(json.loads(sys.argv[1])))
"""


def _build_clean_subprocess_env() -> dict[str, str]:
    """Build a minimal cross-platform environment allowlist mirroring architecture tests."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in SUBPROCESS_ENV_ALLOWLIST
    }
    clean_env['PYTHONIOENCODING'] = 'utf-8'
    existing_pythonpath = os.environ.get('PYTHONPATH')
    clean_env['PYTHONPATH'] = (
        f'{_SOURCE_ROOT}{os.pathsep}{existing_pythonpath}'
        if existing_pythonpath
        else str(_SOURCE_ROOT)
    )
    return clean_env


def _init_gateway_db(db_path: Path) -> None:
    """Initialize durable SQLite receipts and mutations_log tables in ``db_path``."""
    with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
        conn.execute('PRAGMA journal_mode = DELETE')
        conn.execute('PRAGMA synchronous = FULL')
        conn.execute(
            """
            CREATE TABLE receipts
            (
                tenant_id       TEXT    NOT NULL,
                idempotency_key TEXT    NOT NULL,
                payload_digest  TEXT    NOT NULL,
                receipt_id      TEXT    NOT NULL,
                status          TEXT    NOT NULL,
                amount_cents    INTEGER NOT NULL,
                PRIMARY KEY (tenant_id, idempotency_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE mutations_log
            (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id       TEXT    NOT NULL,
                idempotency_key TEXT    NOT NULL,
                receipt_id      TEXT    NOT NULL,
                amount_cents    INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def _fetch_gateway_state(
        db_path: Path,
) -> tuple[list[tuple[str, str, str, str, int]], list[tuple[str, str, str, int]]]:
    """Read current receipts and mutations_log rows while always closing the SQLite connection."""
    with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
        receipts = list(
            conn.execute(
                """
                SELECT tenant_id, idempotency_key, receipt_id, status, amount_cents
                FROM receipts
                ORDER BY tenant_id, idempotency_key
                """
            ).fetchall()
        )
        mutations = list(
            conn.execute(
                """
                SELECT tenant_id, idempotency_key, receipt_id, amount_cents
                FROM mutations_log
                ORDER BY id
                """
            ).fetchall()
        )
    return receipts, mutations


def _run_worker_subprocess(
        *,
        args: Sequence[str],
        cwd: Path,
        timeout: float = 30.0,
) -> tuple[int, str, str]:
    """Execute ``_WORKER_SCRIPT`` in a clean subprocess with hard timeout and guaranteed kill/wait cleanup."""
    proc = subprocess.Popen(
        [sys.executable, '-c', _WORKER_SCRIPT, *args],
        cwd=cwd,
        env=_build_clean_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def test_idempotency_crash_recovery_and_tenant_isolation_on_sqlite(tmp_path: Path) -> None:
    """Process crash via os._exit(137) right after SQLite commit recovers idempotently with tenant isolation and Zero-PII traces."""
    db_path = tmp_path / 'gateway.sqlite3'
    runs_dir = tmp_path / 'runs'
    _init_gateway_db(db_path)

    tenant_a = 'tenant-alpha-9182'
    tenant_b = 'tenant-beta-7364'
    workflow_id = 'wf-crash-recovery-5521'
    order_id = 'ORD-8472'
    amount_cents = 4_873_195
    conflict_amount_cents = 9_314_726
    reason = 'damaged-parcel-secret-99'
    idempotency_key = f'{workflow_id}:{order_id}'

    base_payload: dict[str, Any] = {
        'db_path': str(db_path),
        'runs_dir': str(runs_dir),
        'tenant_a': tenant_a,
        'tenant_b': tenant_b,
        'workflow_id': workflow_id,
        'order_id': order_id,
        'amount_cents': amount_cents,
        'conflict_amount_cents': conflict_amount_cents,
        'reason': reason,
    }

    # --- Phase 1: hard crash via os._exit(137) right after SQLite commit and t='start' flush ---
    phase1_rc, phase1_stdout, phase1_stderr = _run_worker_subprocess(
        args=[json.dumps({**base_payload, 'mode': 'phase1_crash'})],
        cwd=tmp_path,
    )

    assert phase1_rc == _CRASH_EXIT_CODE, (
        f'Expected Phase 1 crash exit code {_CRASH_EXIT_CODE}, got {phase1_rc}.\n'
        f'STDOUT:\n{phase1_stdout}\nSTDERR:\n{phase1_stderr}'
    )

    marker_lines = [
        line.strip()
        for line in phase1_stdout.splitlines()
        if line.strip().startswith(_CRASH_MARKER_PREFIX)
    ]
    assert len(marker_lines) == 1, f'Expected commit marker in Phase 1 stdout, got:\n{phase1_stdout}'
    _, phase1_run_id, phase1_receipt_id = marker_lines[0].split(':', 2)

    receipts_p1, mutations_p1 = _fetch_gateway_state(db_path)
    assert receipts_p1 == [(tenant_a, idempotency_key, phase1_receipt_id, 'refunded', amount_cents)]
    assert mutations_p1 == [(tenant_a, idempotency_key, phase1_receipt_id, amount_cents)]

    phase1_trace_path = runs_dir / f'{phase1_run_id}.jsonl'
    assert phase1_trace_path.exists()
    assert phase1_trace_path.stat().st_size > 0
    phase1_records = read_jsonl(phase1_trace_path)
    assert len(phase1_records) >= 1
    assert phase1_records[0]['t'] == 'start'
    assert phase1_records[0]['schema_version'] == TRACE_SCHEMA_VERSION
    assert phase1_records[0]['run_id'] == phase1_run_id
    assert not any(rec.get('t') == 'finish' for rec in phase1_records)

    # --- Phase 2: fresh subprocess executes replay, conflicting-amount refusal, and tenant_b isolation ---
    phase2_rc, phase2_stdout, phase2_stderr = _run_worker_subprocess(
        args=[json.dumps({**base_payload, 'mode': 'phase2_recover'})],
        cwd=tmp_path,
    )

    assert phase2_rc == 0, (
        f'Phase 2 subprocess failed with exit code {phase2_rc}.\n'
        f'STDOUT:\n{phase2_stdout}\nSTDERR:\n{phase2_stderr}'
    )

    result_lines = [
        line.strip()
        for line in phase2_stdout.splitlines()
        if line.strip().startswith(_PHASE2_RESULT_PREFIX)
    ]
    assert len(result_lines) == 1, f'Expected Phase 2 JSON result line, got:\n{phase2_stdout}'
    phase2 = json.loads(result_lines[0].removeprefix(_PHASE2_RESULT_PREFIX))

    # (A) Replay with identical (tenant_a, workflow_id, order_id, amount_cents) deduplicates cleanly
    replay = phase2['replay']
    assert replay['run_id'] != phase1_run_id
    assert replay['reason'] == 'done_unverified'
    assert replay['steps'] == 2
    assert replay['tool_output']['deduplicated'] is True
    assert replay['tool_output']['receipt_id'] == phase1_receipt_id
    assert replay['tool_output']['amount_cents'] == amount_cents

    # (B) Conflicting amount_cents returns non-retryable ToolDomainError and hashes domain_refused in trace
    conflict = phase2['conflict']
    assert conflict['run_id'] not in {phase1_run_id, replay['run_id']}
    assert conflict['reason'] == 'done_unverified'
    assert conflict['steps'] == 2
    assert 'ERROR domain_refused.' in conflict['answer']
    assert 'Retrying with the same arguments will not help.' in conflict['answer']

    conflict_trace_records = read_jsonl(conflict['trace_path'])
    domain_refused_recs = [
        rec
        for rec in conflict_trace_records
        if rec.get('t') == 'tool' and rec.get('error_code') == 'domain_refused'
    ]
    assert len(domain_refused_recs) == 1
    assert domain_refused_recs[0]['retryable'] is False
    assert domain_refused_recs[0]['message'] is None
    assert len(domain_refused_recs[0]['error_hash']) == 12
    assert domain_refused_recs[0]['error_chars'] > 0

    # (C) tenant_b with the same (workflow_id, order_id) creates an independent receipt and mutation
    tenant_b_res = phase2['tenant_b']
    assert tenant_b_res['run_id'] not in {phase1_run_id, replay['run_id'], conflict['run_id']}
    assert tenant_b_res['reason'] == 'done_unverified'
    assert tenant_b_res['steps'] == 2
    assert tenant_b_res['tool_output']['deduplicated'] is False
    assert tenant_b_res['tool_output']['tenant_id'] == tenant_b
    tenant_b_receipt_id = tenant_b_res['tool_output']['receipt_id']
    assert tenant_b_receipt_id != phase1_receipt_id

    # (D) SQLite durability & isolation: 1 mutation for tenant_a, 1 independent mutation for tenant_b, unchanged amount
    receipts_p2, mutations_p2 = _fetch_gateway_state(db_path)
    assert receipts_p2 == [
        (tenant_a, idempotency_key, phase1_receipt_id, 'refunded', amount_cents),
        (tenant_b, idempotency_key, tenant_b_receipt_id, 'refunded', amount_cents),
    ]
    assert mutations_p2 == [
        (tenant_a, idempotency_key, phase1_receipt_id, amount_cents),
        (tenant_b, idempotency_key, tenant_b_receipt_id, amount_cents),
    ]

    # (E) Zero-PII audit and schema_version across all JSONL traces from Phase 1 and Phase 2
    jsonl_files = sorted(runs_dir.glob('*.jsonl'))
    assert len(jsonl_files) == 4
    pii_secrets = (
        tenant_a,
        tenant_b,
        workflow_id,
        order_id,
        str(amount_cents),
        str(conflict_amount_cents),
        reason,
    )
    for trace_file in jsonl_files:
        raw_text = trace_file.read_text(encoding='utf-8')
        for secret in pii_secrets:
            assert secret not in raw_text, f'Secret {secret!r} leaked into trace {trace_file.name}'
        recs = read_jsonl(trace_file)
        assert recs and all(rec['schema_version'] == TRACE_SCHEMA_VERSION for rec in recs)
