"""Event schema, RunIdLogFilter, and Zero-PII redaction tests for Trace (invoke-to-trace integration tests live in tools/test_tool_registry_invoke.py).

CONTRACT: det_spine/tracing/recorder.py is PII-critical — asserts reserved-field protection, agent_name tagging,
tool/postcondition/step/finalize/finish schemas, unknown-tool and user-error redaction, RunIdLogFilter behavior,
and deterministic hashing without raw PII.
"""
import hashlib
import io
import json
import logging
import re
from typing import Any

import pytest
from tracing.conftest import emit_all_trace_events

import det_spine.tracing.recorder as recorder_mod
from det_spine import (
    Budget,
    BudgetLimits,
    Finalization,
    Reply,
    RunIdLogFilter,
    TerminationReason,
    Trace,
)
from det_spine._context import bind_run_id
from det_spine._utils import stable_hash
from det_spine.tools import ToolError, ToolErrorCode, ToolResult, ToolStatus
from det_spine.tools.tool import _MAX_ERROR_MESSAGE_CHARS

# ---------------------------------------------------------------------------
# Trace.tool: schema, redaction, hashing, and error fields
# ---------------------------------------------------------------------------

def test_trace_tool_writes_args_keys_and_never_records_raw_values_or_extra_keys(trace):
    """Trace.tool records ``res.args_keys`` verbatim (as a JSON list) and never persists raw argument values or excluded keys."""
    trace.tool(
        1,
        {'name': 'echo', 'arguments': {'q': 'RAW-VALUE-MARKER-12345', 'extra_secret': 'leak'}},
        ToolResult(status=ToolStatus.OK, args_keys=('q',)),
        100,
    )

    tool_records = [r for r in trace.records() if r['t'] == 'tool']
    assert len(tool_records) == 1
    record = tool_records[0]
    serialized = json.dumps(record)
    # `extra_secret` never appears: it was excluded by invoke's intersection.
    assert record['args_keys'] == ['q']
    # Raw arguments are still hashed (never written) — invariants preserved.
    assert 'args_hash' in record
    assert 'extra_secret' not in serialized
    assert 'leak' not in serialized
    assert 'RAW-VALUE-MARKER-12345' not in serialized


def test_trace_tool_default_args_keys_is_empty(trace):
    """Trace.tool with a default-constructed ToolResult writes an empty list."""
    trace.tool(
        1,
        {'name': 'echo', 'arguments': {'q': 'hi'}},
        ToolResult(status=ToolStatus.OK),
        100,
    )

    tool_records = [r for r in trace.records() if r['t'] == 'tool']
    assert tool_records[0]['args_keys'] == []


def test_trace_tool_args_hash_is_deterministic_and_low_entropy_recoverable(trace):
    """
    args_hash is a deterministic SHA-256, not a cryptographic commitment: low-entropy values (top_k, min_price)
    are recoverable by enumeration. High-entropy values are not. This is a documented trade-off — determinism
    across runs is required for post-mortem diffing.
    """

    def _hash(obj):
        # Mirrors Trace.tool(): hashes only `arguments`, NOT {'n': ..., 'a': ...}.
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    # Determinism: same args → same hash across calls.
    call_a = {'name': 'search_products', 'arguments': {'query': 'vitamin c', 'top_k': 10}}
    call_b = {'name': 'search_products', 'arguments': {'query': 'vitamin c', 'top_k': 10}}
    trace.tool(1, call_a, ToolResult(status=ToolStatus.OK), 10)
    trace.tool(2, call_b, ToolResult(status=ToolStatus.OK), 10)
    records = [r for r in trace.records() if r['t'] == 'tool']
    assert records[0]['args_hash'] == records[1]['args_hash']

    # Low-entropy recoverable: top_k=10 and top_k=20 produce different hashes,
    # and each matches the recomputed SHA-256 — enumeration works.
    call_c = {'name': 'search_products', 'arguments': {'query': 'vitamin c', 'top_k': 20}}
    trace.tool(3, call_c, ToolResult(status=ToolStatus.OK), 10)
    records = [r for r in trace.records() if r['t'] == 'tool']
    assert records[0]['args_hash'] != records[2]['args_hash']
    assert records[2]['args_hash'] == _hash(call_c['arguments'])

    # Raw values themselves are still absent.
    serialized = json.dumps(records[0])
    assert 'vitamin c' not in serialized
    assert records[0]['args_hash'] == _hash(call_a['arguments'])
    assert len(records[0]['args_hash']) == 12
    assert records[0]['args_keys'] == []


@pytest.mark.parametrize('content,expected_bytes', [
    ('', 0),
    ('hello', 5),
    ('résumé', 8),  # 6 chars, 2 accented UTF-8 chars (2 bytes each) -> 8 bytes
    ('🚀', 4),  # 1 char, 4 bytes in UTF-8
])
def test_trace_tool_bytes_out_counts_utf8_bytes(trace, content: str, expected_bytes: int):
    """bytes_out records UTF-8 byte length rather than Python str character count."""
    trace.tool(
        1,
        {'name': 'echo', 'arguments': {}},
        ToolResult(status=ToolStatus.OK, content=content),
        10,
    )

    record = [r for r in trace.records() if r['t'] == 'tool'][0]
    assert record['bytes_out'] == expected_bytes


@pytest.mark.parametrize('malformed_call', [
    'not-a-mapping',
    123,
    {},
    {'name': None, 'arguments': {}},
    {'name': '', 'arguments': {}},
    {'name': '   ', 'arguments': {}},
    {'name': 42, 'arguments': {}},
])
def test_trace_tool_tolerates_malformed_call_and_records_question_mark(trace_writer, malformed_call):
    """Trace.tool records tool='?' for non-mapping calls or missing/blank/non-string names."""
    with Trace(trace_writer) as t:
        t.tool(1, malformed_call, ToolResult(status=ToolStatus.OK), 10)

    records = [r for r in t.records() if r['t'] == 'tool']
    assert len(records) == 1
    assert records[0]['tool'] == '?'
    assert re.fullmatch(r'[0-9a-f]{12}', records[0]['args_hash'])


def test_trace_tool_records_error_fields(trace_writer):
    """Trace.tool persists error_code, message, retryable, and retry_after when res.error is set."""
    err_result = ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.TEMPORARY_FAILURE,
            message="Tool 'fetch' is temporarily unavailable.",
            hint='Wait before retrying',
            retryable=True,
            retry_after=5.0,
        ),
        args_keys=('query',),
    )

    with Trace(trace_writer) as t:
        t.tool(1, {'name': 'fetch', 'arguments': {'query': 'secret'}}, err_result, 25)

    records = [r for r in t.records() if r['t'] == 'tool']
    assert len(records) == 1
    rec = records[0]
    assert rec['tool'] == 'fetch'
    assert rec['status'] == 'error'
    assert rec['error_code'] == 'temporary_failure'
    assert rec['message'] == "Tool 'fetch' is temporarily unavailable."
    assert rec['retryable'] is True
    assert rec['retry_after'] == 5.0
    assert rec['args_keys'] == ['query']
    assert 'hint' not in rec
    assert 'error_hash' not in rec
    assert 'error_chars' not in rec


@pytest.mark.parametrize(
    'tool_error',
    [
        ToolError(
            error_code=ToolErrorCode.DOMAIN_REFUSED,
            message='SECRET-CUSTOMER-IBAN-9988 refusal',
            hint='SECRET-HINT-TEXT',
            retryable=False,
        ),
        ToolError(
            error_code=ToolErrorCode.VALIDATION,
            message='SECRET-CUSTOMER-IBAN-9988 refusal',
            hint='SECRET-HINT-TEXT',
            retryable=True,
            is_user_message=True,
        ),
    ],
    ids=['domain_refused', 'explicit_is_user_message'],
)
def test_trace_tool_hashes_user_error_messages_for_zero_pii(trace_writer, tool_error: ToolError):
    """Trace.tool sets message=None and records error_hash/error_chars for DOMAIN_REFUSED and is_user_message=True errors."""
    err_result = ToolResult(
        status=ToolStatus.ERROR,
        error=tool_error,
        args_keys=('account_id',),
    )

    with Trace(trace_writer) as t:
        t.tool(1, {'name': 'transfer', 'arguments': {'account_id': 'ACC-1'}}, err_result, 12)

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    assert 'SECRET-CUSTOMER-IBAN-9988' not in raw
    assert 'SECRET-HINT-TEXT' not in raw

    rec = [r for r in t.records() if r['t'] == 'tool'][0]
    assert rec['tool'] == 'transfer'
    assert rec['status'] == 'error'
    assert rec['error_code'] == tool_error.error_code.value
    assert rec['message'] is None
    assert rec['error_hash'] == stable_hash(tool_error.message)
    assert len(rec['error_hash']) == 12
    assert rec['error_chars'] == len(tool_error.message)
    assert rec['args_keys'] == ['account_id']
    assert 'hint' not in rec


def test_trace_tool_hashes_post_truncation_user_error_message(trace_writer):
    """Trace.tool hashes the model-facing ToolError.message after 2000-char truncation in ToolError.__post_init__."""
    raw_msg = 'SECRET-HEAD-' + ('x' * (_MAX_ERROR_MESSAGE_CHARS + 500)) + '-SECRET-TAIL'
    tool_error = ToolError(
        error_code=ToolErrorCode.DOMAIN_REFUSED,
        message=raw_msg,
        retryable=False,
    )
    assert len(tool_error.message) <= _MAX_ERROR_MESSAGE_CHARS
    assert tool_error.message != raw_msg

    err_result = ToolResult(
        status=ToolStatus.ERROR,
        error=tool_error,
        args_keys=('account_id',),
    )

    with Trace(trace_writer) as t:
        t.tool(1, {'name': 'transfer', 'arguments': {'account_id': 'ACC-1'}}, err_result, 12)

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    assert 'SECRET-HEAD-' not in raw
    assert '-SECRET-TAIL' not in raw

    rec = [r for r in t.records() if r['t'] == 'tool'][0]
    assert rec['message'] is None
    assert rec['error_hash'] == stable_hash(tool_error.message)
    assert rec['error_hash'] != stable_hash(raw_msg)
    assert rec['error_chars'] == len(tool_error.message)
    assert rec['error_chars'] <= _MAX_ERROR_MESSAGE_CHARS


def test_trace_tool_redacts_unknown_tool_name_and_message(trace_writer):
    """Trace.tool redacts hallucinated tool names from both ``tool`` and ``message`` on UNKNOWN_TOOL."""
    hallucinated_name = 'SECRET-USER-PII-TOOL-NAME'
    err_result = ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.UNKNOWN_TOOL,
            message=f"Tool '{hallucinated_name}' is not registered.",
            hint='Choose a registered tool.',
            retryable=True,
        ),
    )

    with Trace(trace_writer) as t:
        t.tool(1, {'name': hallucinated_name, 'arguments': {'q': 'secret'}}, err_result, 0)

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    assert hallucinated_name not in raw

    records = [r for r in t.records() if r['t'] == 'tool']
    assert len(records) == 1
    rec = records[0]
    assert rec['tool'] == '<unknown>'
    assert rec['tool_name_hash'] == stable_hash(hallucinated_name)
    assert rec['status'] == 'error'
    assert rec['error_code'] == 'unknown_tool'
    assert rec['message'] == 'Tool is not registered.'
    assert rec['retryable'] is True
    assert rec['args_keys'] == []
    assert 'hint' not in rec


# ---------------------------------------------------------------------------
# RunIdLogFilter: stdlib logging correlation
# ---------------------------------------------------------------------------

def test_run_id_log_filter_populates_outside_inside_and_preserves_explicit_extra():
    """RunIdLogFilter sets None outside runs, active run_id inside bind_run_id, and preserves explicit extra['run_id']."""
    log_filter = RunIdLogFilter()
    formatter = logging.Formatter('%(run_id)s %(message)s')

    def _make_record(msg: str, *, extra_run_id: str | None = None) -> logging.LogRecord:
        record = logging.LogRecord(
            name='det_spine.test',
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg=msg,
            args=(),
            exc_info=None,
        )
        if extra_run_id is not None:
            record.run_id = extra_run_id
        assert log_filter.filter(record) is True
        return record

    # (A) Outside any run: run_id is set to None so '%(run_id)s' formatters do not raise KeyError
    outside = _make_record('outside')
    assert outside.run_id is None
    assert formatter.format(outside) == 'None outside'

    # (B) Inside bind_run_id: populates active run_id; explicit non-None extra['run_id'] is preserved
    with bind_run_id('20261208_120000_deadbeef'):
        inside = _make_record('inside')
        assert inside.run_id == '20261208_120000_deadbeef'
        assert formatter.format(inside) == '20261208_120000_deadbeef inside'

        explicit = _make_record('from-worker', extra_run_id='worker-explicit-id')
        assert explicit.run_id == 'worker-explicit-id'
        assert formatter.format(explicit) == 'worker-explicit-id from-worker'

    # (C) Restored after exiting bind_run_id
    after = _make_record('after')
    assert after.run_id is None


def test_run_id_log_filter_on_handler_formats_child_logger_records_inside_and_outside_bind():
    """Attaching RunIdLogFilter to a Handler enriches propagated child-logger records for %(run_id)s formatters without KeyError."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RunIdLogFilter())
    handler.setFormatter(logging.Formatter('%(levelname)s [run_id=%(run_id)s] %(name)s: %(message)s'))

    parent_logger = logging.getLogger('det_spine')
    child_logger = logging.getLogger('det_spine.runtime.instrumentation')
    prev_parent_level = parent_logger.level
    prev_child_level = child_logger.level
    prev_propagate = parent_logger.propagate

    parent_logger.addHandler(handler)
    parent_logger.setLevel(logging.INFO)
    child_logger.setLevel(logging.NOTSET)
    parent_logger.propagate = False
    try:
        child_logger.info('outside run')
        with bind_run_id('20261209_100000_cafebabe'):
            child_logger.info('inside run')
        child_logger.info('after run')
    finally:
        parent_logger.removeHandler(handler)
        parent_logger.setLevel(prev_parent_level)
        child_logger.setLevel(prev_child_level)
        parent_logger.propagate = prev_propagate

    lines = stream.getvalue().splitlines()
    assert lines == [
        'INFO [run_id=None] det_spine.runtime.instrumentation: outside run',
        'INFO [run_id=20261209_100000_cafebabe] det_spine.runtime.instrumentation: inside run',
        'INFO [run_id=None] det_spine.runtime.instrumentation: after run',
    ]


# ---------------------------------------------------------------------------
# agent_name: per-trace ownership (multi-agent readiness)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('agent_name', ['classifier_agent', None])
def test_agent_field_present_on_records(trace_writer, agent_name):
    """Every regular record carries the agent name supplied at construction (or None when omitted)."""
    with Trace(trace_writer, agent_name=agent_name) as t:
        t._write({'t': 'a'})
        t._write({'t': 'b'})

    assert [r['agent'] for r in t.records()] == [agent_name, agent_name]


def test_agent_name_property_readable_before_and_after_close(trace_writer):
    """Trace.agent_name is independent of _closed — safe to read after close()."""
    t = Trace(trace_writer, agent_name='x')
    assert t.agent_name == 'x'

    t.close()

    assert t.agent_name == 'x'
    assert t.closed is True


# ---------------------------------------------------------------------------
# Reserved fields (_RESERVED_FIELDS)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('use_disk', [True, False], ids=['disk', 'noop'])
@pytest.mark.parametrize('key', ['run_id', 'agent', 'ts'])
def test_write_rejects_reserved_fields(trace_writer, use_disk, key):
    """_write() raises ValueError on reserved keys and writes nothing, even on a no-op Trace where writer is None."""
    t = Trace(trace_writer if use_disk else None)
    try:
        with pytest.raises(ValueError, match=key):
            t._write({'t': 'step', key: 'override'})

        assert t.records() == []
    finally:
        t.close()


# ---------------------------------------------------------------------------
# PII redaction contracts (step, finalize, finish)
# ---------------------------------------------------------------------------

def test_step_finalize_and_finish_never_persist_raw_text(trace_writer):
    """step(), finalize(), and finish() store hashes/lengths only — never raw prompts, history, or answers."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    reply = Reply(
        text='SECRET-FINAL-ANSWER-999',
        model='gpt-4o-mini',
        in_tokens=10,
        out_tokens=5,
        cached_tokens=4,
        cache_write_tokens=2,
        reasoning_tokens=3,
        cost=0.001,
    )
    window = [{'role': 'user', 'content': 'SECRET-USER-MESSAGE-111'}]
    history = [
        {'role': 'user', 'content': 'SECRET-USER-MESSAGE-111'},
        {'role': 'assistant', 'content': 'SECRET-ASSISTANT-THOUGHT-222'},
    ]
    system_prompt = 'SECRET-SYSTEM-PROMPT-333'

    with Trace(trace_writer) as t:
        t.step(1, window, reply, budget, 42, system_prompt=system_prompt)
        t.finalize(2, history, reply, budget, 55, system_prompt=system_prompt)
        t.finish(TerminationReason.DONE, budget, 'SECRET-FINAL-ANSWER-999', finalization=Finalization.LLM)

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    for secret in (
            'SECRET-USER-MESSAGE-111',
            'SECRET-ASSISTANT-THOUGHT-222',
            'SECRET-SYSTEM-PROMPT-333',
            'SECRET-FINAL-ANSWER-999',
    ):
        assert secret not in raw

    records = t.records()
    assert [r['t'] for r in records] == ['step', 'finalize', 'finish']
    assert records[0]['cached_tokens'] == 4
    assert records[0]['cache_write_tokens'] == 2
    assert records[0]['reasoning_tokens'] == 3
    assert len(records[0]['window_hash']) == 12
    assert records[0]['dropped_msgs'] == 0
    assert records[0]['visible_tools'] is None
    assert len(records[0]['system_hash']) == 12
    assert records[0]['system_chars'] == len(system_prompt)
    assert records[1]['cached_tokens'] == 4
    assert records[1]['cache_write_tokens'] == 2
    assert records[1]['reasoning_tokens'] == 3
    assert len(records[1]['window_hash']) == 12
    assert records[1]['window_hash'] == stable_hash(history)
    assert records[1]['window_msgs'] == len(history)
    assert records[1]['dropped_msgs'] == 0
    assert records[1]['visible_tools'] is None
    assert len(records[1]['system_hash']) == 12
    assert records[2]['answer_chars'] == len('SECRET-FINAL-ANSWER-999')
    assert records[2]['steps'] == 0
    assert records[2]['tokens'] == 0
    assert records[2]['cost'] == 0.0
    assert isinstance(records[2]['seconds'], float)
    assert records[2]['seconds'] >= 0.0


def test_step_and_finalize_record_visible_tools_and_dropped_msgs(trace_writer):
    """step() and finalize() record sorted unique visible_tools (distinguishing [] from None) and dropped_msgs."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    reply = Reply(text='ok', model='gpt-4o-mini', in_tokens=10, out_tokens=5, cost=0.001)
    window = [{'role': 'user', 'content': 'hi'}]

    with Trace(trace_writer) as t:
        t.step(
            1,
            window,
            reply,
            budget,
            20,
            system_prompt='sys',
            known_tools=['zeta', 'alpha', 'zeta'],
            dropped_msgs=4,
        )
        t.finalize(
            1,
            window,
            reply,
            budget,
            15,
            system_prompt='sys',
            known_tools=(),
            dropped_msgs=2,
        )

    step_rec, fin_rec = t.records()
    assert step_rec['visible_tools'] == ['alpha', 'zeta']
    assert step_rec['dropped_msgs'] == 4
    assert fin_rec['visible_tools'] == []
    assert fin_rec['dropped_msgs'] == 2


def test_trace_finish_records_numeric_totals_and_honors_elapsed_seconds(trace_writer, monkeypatch):
    """Trace.finish() writes consistent numeric seconds and budget.seconds from a single elapsed sample."""
    samples = iter([1.24, 1.26, 9.99])
    monkeypatch.setattr(Budget, 'elapsed', lambda self: next(samples))
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    budget.steps = 3
    budget.tokens = 420
    budget.cost = 0.00123456

    with Trace(trace_writer) as t:
        t.finish(TerminationReason.DONE, budget, 'ok', finalization=Finalization.NONE)
        t.finish(
            TerminationReason.BUDGET_STEPS,
            budget,
            'synthesized',
            finalization=Finalization.LLM,
            elapsed_seconds=1.236,
        )

    rec_default, rec_explicit = t.records()

    assert rec_default['steps'] == 3
    assert rec_default['tokens'] == 420
    assert rec_default['cost'] == round(0.00123456, 6)
    assert rec_default['seconds'] == 1.24
    assert rec_default['budget'] == budget.snapshot(elapsed_seconds=1.24)
    assert rec_default['budget']['seconds'] == '1.2/60.0'

    assert rec_explicit['steps'] == 3
    assert rec_explicit['tokens'] == 420
    assert rec_explicit['cost'] == round(0.00123456, 6)
    assert rec_explicit['seconds'] == 1.24
    assert rec_explicit['budget'] == budget.snapshot(elapsed_seconds=1.236)
    assert rec_explicit['budget']['seconds'] == '1.2/60.0'

    # Only the default call sampled Budget.elapsed(), and only once
    assert next(samples) == 1.26


@pytest.mark.parametrize('mode', ['active', 'noop', 'closed', 'capped'])
@pytest.mark.parametrize('bad_dropped', [-1, True, False, 1.5, '0'], ids=['neg', 'true', 'false', 'float', 'str'])
def test_step_and_finalize_reject_invalid_dropped_msgs_even_when_inactive(
        trace_writer,
        mode: str,
        bad_dropped: Any,
):
    """step() and finalize() validate dropped_msgs fail-fast before early-return on inactive traces."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    reply = Reply(text='ok', model='gpt-4o-mini', in_tokens=10, out_tokens=5, cost=0.001)
    window = [{'role': 'user', 'content': 'hi'}]

    if mode == 'noop':
        t = Trace(None)
    elif mode == 'capped':
        t = Trace(trace_writer, max_file_bytes=200)
        t._write({'t': 'overflow', 'pad': 'x' * 250})
        assert t._capped is True
    else:
        t = Trace(trace_writer)
        if mode == 'closed':
            t.close()

    try:
        with pytest.raises(ValueError, match='dropped_msgs'):
            t.step(1, window, reply, budget, 10, system_prompt='sys', dropped_msgs=bad_dropped)
        with pytest.raises(ValueError, match='dropped_msgs'):
            t.finalize(1, window, reply, budget, 10, system_prompt='sys', dropped_msgs=bad_dropped)
    finally:
        t.close()


@pytest.mark.parametrize('mode', ['noop', 'closed', 'capped'])
def test_inactive_trace_validates_args_fail_fast_and_skips_heavy_work(
        trace_writer,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
):
    """Disabled, closed, and size-capped traces still validate O(1) args fail-fast and skip stable_hash/Budget.snapshot."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    reply = Reply(text='ok', model='gpt-4o-mini', in_tokens=10, out_tokens=5, cost=0.001)

    if mode == 'noop':
        t = Trace(None)
    elif mode == 'capped':
        t = Trace(trace_writer, max_file_bytes=200)
        t._write({'t': 'overflow', 'pad': 'x' * 250})
        assert t._capped is True
    else:
        t = Trace(trace_writer)
        t.close()

    hash_calls = 0
    snapshot_calls = 0
    real_hash = recorder_mod.stable_hash
    real_snapshot = Budget.snapshot

    def _spy_hash(obj: Any) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return real_hash(obj)

    def _spy_snapshot(self: Budget, *, elapsed_seconds: float | None = None) -> dict[str, str]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return real_snapshot(self, elapsed_seconds=elapsed_seconds)

    monkeypatch.setattr(recorder_mod, 'stable_hash', _spy_hash)
    monkeypatch.setattr(Budget, 'snapshot', _spy_snapshot)

    try:
        with pytest.raises(ValueError, match='status'):
            t.postcondition(
                1,
                rule='rule_a',
                status='invalid',  # type: ignore[arg-type]
                attempt=1,
                retries=0,
                remaining_retries=4,
                note='note',
                latency_ms=0,
                budget=budget,
            )
        with pytest.raises(ValueError, match='elapsed_seconds'):
            t.finish(TerminationReason.DONE, budget, 'ok', elapsed_seconds=-1.0)

        emit_all_trace_events(t)
        t.step(
            1,
            [{'role': 'user', 'content': 'hi'}],
            reply,
            budget,
            10,
            system_prompt='sys',
            known_tools=['beta', 'alpha'],
        )
        t.tool(
            1,
            {'name': 'transfer', 'arguments': {'k': 'v'}},
            ToolResult(
                status=ToolStatus.ERROR,
                error=ToolError(ToolErrorCode.DOMAIN_REFUSED, 'refused'),
            ),
            5,
        )

        with pytest.raises(RuntimeError, match='boom'):
            with t:
                raise RuntimeError('boom')
    finally:
        t.close()

    assert hash_calls == 0
    assert snapshot_calls == 0


def test_step_and_finalize_redact_unknown_tool_names_matching_tool_hash(trace_writer):
    """step() and finalize() redact unknown tool names to <unknown:<12hex>> matching Trace.tool() tool_name_hash."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    hallucinated = 'SECRET-HALLUCINATED-TOOL-PII'
    expected_hash = stable_hash(hallucinated)
    reply = Reply(
        tool_calls=[
            {'id': 'c1', 'name': 'echo', 'arguments': {}},
            {'id': 'c2', 'name': hallucinated, 'arguments': {}},
            {'id': 'c3', 'name': 'get_datetime', 'arguments': {}},
        ],
        model='gpt-4o-mini',
        in_tokens=10,
        out_tokens=5,
        cost=0.001,
    )
    unknown_err = ToolResult(
        status=ToolStatus.ERROR,
        error=ToolError(
            error_code=ToolErrorCode.UNKNOWN_TOOL,
            message=f"Tool '{hallucinated}' is not registered.",
            hint='Choose a registered tool.',
            retryable=True,
        ),
    )

    with Trace(trace_writer) as t:
        t.step(
            1,
            [{'role': 'user', 'content': 'hi'}],
            reply,
            budget,
            20,
            system_prompt='sys',
            known_tools={'echo', 'get_datetime'},
        )
        t.tool(1, {'name': hallucinated, 'arguments': {}}, unknown_err, 0)
        t.finalize(
            1,
            [{'role': 'user', 'content': 'hi'}],
            reply,
            budget,
            15,
            system_prompt='sys',
            known_tools=(),
        )

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    assert hallucinated not in raw

    records = t.records()
    step_rec, tool_rec, fin_rec = records

    assert step_rec['t'] == 'step'
    assert step_rec['tools'] == ['echo', f'<unknown:{expected_hash}>', 'get_datetime']
    assert step_rec['visible_tools'] == ['echo', 'get_datetime']
    assert step_rec['dropped_msgs'] == 0
    assert re.fullmatch(r'<unknown:[0-9a-f]{12}>', step_rec['tools'][1])

    assert tool_rec['t'] == 'tool'
    assert tool_rec['tool'] == '<unknown>'
    assert tool_rec['tool_name_hash'] == expected_hash
    assert step_rec['tools'][1] == f"<unknown:{tool_rec['tool_name_hash']}>"

    assert fin_rec['t'] == 'finalize'
    assert fin_rec['visible_tools'] == []
    assert fin_rec['dropped_msgs'] == 0
    assert fin_rec['tools'] == [
        f"<unknown:{stable_hash('echo')}>",
        f'<unknown:{expected_hash}>',
        f"<unknown:{stable_hash('get_datetime')}>",
    ]

    # Backwards compatibility: known_tools=None preserves raw tool names and writes visible_tools=None
    with Trace(trace_writer) as t_legacy:
        t_legacy.step(1, [{'role': 'user', 'content': 'hi'}], reply, budget, 10, system_prompt='sys')
    legacy_rec = t_legacy.records()[0]
    assert legacy_rec['tools'] == ['echo', hallucinated, 'get_datetime']
    assert legacy_rec['visible_tools'] is None
    assert legacy_rec['dropped_msgs'] == 0


# ---------------------------------------------------------------------------
# Postcondition verification events (schema & Zero-PII)
# ---------------------------------------------------------------------------

def test_postcondition_and_postcondition_error_schema_and_zero_pii(trace_writer, monkeypatch):
    """postcondition() and postcondition_error() record full metadata and diag_hash/diag_chars without raw text."""
    monkeypatch.setattr(Budget, 'elapsed', lambda self: 1.5)
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))
    budget.steps = 2
    budget.tokens = 120
    budget.cost = 0.0025

    failed_note = 'SECRET-POSTCOND-FAILED-NOTE-444'
    passed_note = 'SECRET-POSTCOND-PASSED-NOTE-555'
    exc_text = 'SECRET-POSTCOND-EXCEPTION-666'

    with Trace(trace_writer, agent_name='verifier_agent') as t:
        t.postcondition(
            1,
            rule='valid_json_report',
            status='failed',
            attempt=1,
            retries=0,
            remaining_retries=4,
            note=failed_note,
            latency_ms=3,
            budget=budget,
        )
        t.postcondition(
            2,
            rule='valid_json_report',
            status='passed',
            attempt=2,
            retries=1,
            remaining_retries=3,
            note=passed_note,
            latency_ms=4,
            budget=budget,
        )
        t.postcondition_error(
            2,
            rule='broken_verifier',
            attempt=1,
            retries=0,
            remaining_retries=3,
            exc=ValueError(exc_text),
            latency_ms=7,
            budget=budget,
        )

    assert trace_writer.flush()
    raw = t.path.read_text(encoding='utf-8')
    for secret in (failed_note, passed_note, exc_text):
        assert secret not in raw

    records = t.records()
    assert [r['t'] for r in records] == ['postcondition', 'postcondition', 'error']
    assert [r['kind'] for r in records] == [
        'postcondition_failed',
        'postcondition_passed',
        'postcondition_error',
    ]

    expected_snapshot = budget.snapshot()

    rec_failed, rec_passed, rec_error = records

    assert rec_failed['agent'] == 'verifier_agent'
    assert rec_failed['step'] == 1
    assert rec_failed['rule'] == 'valid_json_report'
    assert rec_failed['status'] == 'failed'
    assert rec_failed['attempt'] == 1
    assert rec_failed['retries'] == 0
    assert rec_failed['remaining_retries'] == 4
    assert rec_failed['diag_hash'] == stable_hash(failed_note)
    assert len(rec_failed['diag_hash']) == 12
    assert rec_failed['diag_chars'] == len(failed_note)
    assert rec_failed['latency_ms'] == 3
    assert rec_failed['budget'] == expected_snapshot
    assert 'note' not in rec_failed
    assert 'message' not in rec_failed

    assert rec_passed['agent'] == 'verifier_agent'
    assert rec_passed['step'] == 2
    assert rec_passed['rule'] == 'valid_json_report'
    assert rec_passed['status'] == 'passed'
    assert rec_passed['attempt'] == 2
    assert rec_passed['retries'] == 1
    assert rec_passed['remaining_retries'] == 3
    assert rec_passed['diag_hash'] == stable_hash(passed_note)
    assert len(rec_passed['diag_hash']) == 12
    assert rec_passed['diag_chars'] == len(passed_note)
    assert rec_passed['latency_ms'] == 4
    assert rec_passed['budget'] == expected_snapshot
    assert 'note' not in rec_passed
    assert 'message' not in rec_passed

    assert rec_error['agent'] == 'verifier_agent'
    assert rec_error['step'] == 2
    assert rec_error['message'] == 'ValueError'
    assert rec_error['rule'] == 'broken_verifier'
    assert rec_error['status'] == 'error'
    assert rec_error['attempt'] == 1
    assert rec_error['retries'] == 0
    assert rec_error['remaining_retries'] == 3
    assert rec_error['diag_hash'] == stable_hash(exc_text)
    assert len(rec_error['diag_hash']) == 12
    assert rec_error['diag_chars'] == len(exc_text)
    assert rec_error['latency_ms'] == 7
    assert rec_error['budget'] == expected_snapshot
    assert 'note' not in rec_error


def test_postcondition_empty_diagnostics_and_invalid_status(trace_writer):
    """Empty note/exception messages record diag_chars=0 with stable hash; invalid status raises ValueError."""
    budget = Budget(limits=BudgetLimits(max_steps=5, max_seconds=60.0, max_tokens=1000, max_cost=1.0))

    with Trace(trace_writer) as t:
        with pytest.raises(ValueError, match='status'):
            t.postcondition(
                1,
                rule='rule_a',
                status='error',  # type: ignore[arg-type]
                attempt=1,
                retries=0,
                remaining_retries=4,
                note='',
                latency_ms=0,
                budget=budget,
            )

        t.postcondition(
            1,
            rule='rule_a',
            status='passed',
            attempt=1,
            retries=0,
            remaining_retries=4,
            note='',
            latency_ms=0,
            budget=budget,
        )
        t.postcondition_error(
            1,
            rule='rule_a',
            attempt=1,
            retries=0,
            remaining_retries=4,
            exc=RuntimeError(),
            latency_ms=0,
            budget=budget,
        )

    records = t.records()
    assert len(records) == 2
    for rec in records:
        assert rec['diag_hash'] == stable_hash('')
        assert len(rec['diag_hash']) == 12
        assert rec['diag_chars'] == 0
