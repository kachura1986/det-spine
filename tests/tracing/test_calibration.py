"""Unit and integration tests for offline token density calibration in det_spine.tracing.calibration."""
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from _testing import BAD_BLANK_STRS, make_budget_limits

import det_spine
import det_spine.tracing as tracing_mod
from det_spine import TRACE_SCHEMA_VERSION, UNSET, Budget, Reply, Trace, TraceWriter
from det_spine.tracing import AgentTokenCalibration, calibrate_chars_per_token


def _step_rec(
        *,
        run_id: str = 'run_1',
        agent: str | None = 'agent_a',
        decision: str = 'answer',
        in_tokens: int = 100,
        out_tokens: int = 20,
        system_chars: int = 100,
        window_chars: int = 200,
        tool_schema_chars: int = 100,
        multimodal_parts: int | None = 0,
        schema_version: Any = TRACE_SCHEMA_VERSION,
        record_type: str = 'step',
) -> dict[str, Any]:
    """Build a synthetic JSONL step record; pass ``multimodal_parts=None`` to simulate a 0.11.x legacy record."""
    rec: dict[str, Any] = {
        'schema_version': schema_version,
        'run_id': run_id,
        'agent': agent,
        'ts': '2026-12-28T12:00:00Z',
        't': record_type,
        'decision': decision,
        'in_tokens': in_tokens,
        'out_tokens': out_tokens,
        'system_chars': system_chars,
        'window_chars': window_chars,
        'tool_schema_chars': tool_schema_chars,
    }
    if multimodal_parts is not None:
        rec['multimodal_parts'] = multimodal_parts
    return rec


def _postcondition_rec(*, run_id: str, status: str, agent: str | None = 'agent_a') -> dict[str, Any]:
    """Build a synthetic JSONL postcondition record."""
    return {
        'schema_version': TRACE_SCHEMA_VERSION,
        'run_id': run_id,
        'agent': agent,
        'ts': '2026-12-28T12:00:00Z',
        't': 'postcondition',
        'status': status,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]], *, include_blank_lines: bool = False) -> Path:
    """Serialize ``records`` into a JSONL file at ``path``."""
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    if include_blank_lines:
        lines = ['', *lines, '   ']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


# ---------------------------------------------------------------------------
# Export facade boundary & dataclass contract
# ---------------------------------------------------------------------------

def test_calibration_exports_only_in_tracing_facade() -> None:
    """AgentTokenCalibration and calibrate_chars_per_token live in det_spine.tracing.__all__, not root det_spine.__all__."""
    assert 'AgentTokenCalibration' in tracing_mod.__all__
    assert 'calibrate_chars_per_token' in tracing_mod.__all__
    assert tracing_mod.AgentTokenCalibration is AgentTokenCalibration
    assert tracing_mod.calibrate_chars_per_token is calibrate_chars_per_token

    assert 'AgentTokenCalibration' not in det_spine.__all__
    assert 'calibrate_chars_per_token' not in det_spine.__all__
    assert not hasattr(det_spine, 'AgentTokenCalibration')
    assert not hasattr(det_spine, 'calibrate_chars_per_token')


def test_agent_token_calibration_is_frozen_and_slotted() -> None:
    """AgentTokenCalibration is frozen and uses __slots__ without __dict__."""
    cal = calibrate_chars_per_token([_step_rec()])['agent_a']
    assert hasattr(AgentTokenCalibration, '__slots__')
    assert not hasattr(cal, '__dict__')
    with pytest.raises(FrozenInstanceError):
        cal.sample_steps = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Sources & fail-fast argument validation
# ---------------------------------------------------------------------------

def test_calibrate_accepts_directory_single_file_and_memory_iterables(tmp_path: Path) -> None:
    """calibrate_chars_per_token yields identical results for a directory Path, single file Path, list, and generator."""
    rec_1 = _step_rec(run_id='r1', in_tokens=100, out_tokens=10, system_chars=100, window_chars=100,
                      tool_schema_chars=0)
    rec_2 = _step_rec(run_id='r2', in_tokens=100, out_tokens=30, system_chars=100, window_chars=300,
                      tool_schema_chars=0)

    # Single file with blank lines
    single_file = _write_jsonl(tmp_path / 'single.jsonl', [rec_1, rec_2], include_blank_lines=True)

    # Directory with two .jsonl files and an unrelated .txt file
    runs_dir = tmp_path / 'runs'
    runs_dir.mkdir()
    _write_jsonl(runs_dir / '01.jsonl', [rec_1])
    _write_jsonl(runs_dir / '02.jsonl', [rec_2])
    (runs_dir / 'README.txt').write_text('not jsonl\n', encoding='utf-8')

    from_dir = calibrate_chars_per_token(runs_dir)
    from_file = calibrate_chars_per_token(single_file)
    from_list = calibrate_chars_per_token([rec_1, rec_2])
    from_gen = calibrate_chars_per_token(r for r in (rec_1, rec_2))

    assert from_dir == from_file == from_list == from_gen
    assert from_dir['agent_a'].sample_steps == 2


def test_calibrate_input_validation_errors(tmp_path: Path) -> None:
    """Invalid source, non-Mapping records, non-bool flag, or invalid agent_name fail fast with expected exceptions."""
    with pytest.raises(FileNotFoundError):
        calibrate_chars_per_token(tmp_path / 'does_not_exist.jsonl')

    for bad_source in ('/tmp/runs', b'jsonl', bytearray(b'jsonl'), memoryview(b'jsonl'), {'t': 'step'}, 123, None):
        with pytest.raises(TypeError, match='source'):
            calibrate_chars_per_token(bad_source)  # type: ignore[arg-type]

    for bad_item in (['not-a-mapping'], [123], [None]):
        with pytest.raises(TypeError, match='Mapping'):
            calibrate_chars_per_token(bad_item)  # type: ignore[arg-type]

    bad_jsonl = tmp_path / 'bad_line.jsonl'
    bad_jsonl.write_text('[1, 2, 3]\n', encoding='utf-8')
    with pytest.raises(TypeError, match='JSON object mapping'):
        calibrate_chars_per_token(bad_jsonl)

    for bad_flag in (1, 0, 'true', None):
        with pytest.raises(TypeError, match='exclude_legacy_without_multimodal_field'):
            calibrate_chars_per_token([], exclude_legacy_without_multimodal_field=bad_flag)  # type: ignore[arg-type]

    for bad_agent_type in (123, ['agent'], True):
        with pytest.raises(TypeError, match='agent_name'):
            calibrate_chars_per_token([], agent_name=bad_agent_type)  # type: ignore[arg-type]

    for blank_agent in BAD_BLANK_STRS:
        with pytest.raises(ValueError, match='agent_name'):
            calibrate_chars_per_token([], agent_name=blank_agent)


# ---------------------------------------------------------------------------
# Filtering: multimodal, failed postconditions, decisions, record types, zero tokens
# ---------------------------------------------------------------------------

def test_calibrate_filters_multimodal_postcondition_failures_and_non_qualifying_records() -> None:
    """Excludes multimodal steps, post-failure steps in the same run_id, non-answer/tool_call decisions, finalize, markers, and zero/invalid counts."""
    records: list[dict[str, Any]] = [
        # System markers and non-step records
        {'schema_version': TRACE_SCHEMA_VERSION, 'run_id': 'r1', 't': 'start', 'agent': 'agent_a'},
        {'schema_version': TRACE_SCHEMA_VERSION, 'run_id': 'r1', 't': 'records_dropped', 'dropped_count': 2},
        {'schema_version': TRACE_SCHEMA_VERSION, 'run_id': 'r1', 't': 'truncated_at_bytes', 'limit_bytes': 1024},
        # Wrong schema_version (including bool True) and blank run_id
        _step_rec(run_id='r_v2', schema_version=TRACE_SCHEMA_VERSION + 1, system_chars=9999),
        _step_rec(run_id='r_bool_v', schema_version=True, system_chars=9999),
        _step_rec(run_id='   ', system_chars=9999),
        # Finalize record and non-qualifying decisions
        _step_rec(run_id='r_fin', record_type='finalize', system_chars=9999),
        _step_rec(run_id='r_empty', decision='empty', system_chars=9999),
        _step_rec(run_id='r_inc', decision='incomplete', system_chars=9999),
        # Zero in_tokens, zero step_chars, bool/negative values
        _step_rec(run_id='r_zero_in', in_tokens=0, system_chars=400),
        _step_rec(run_id='r_zero_chars', in_tokens=100, system_chars=0, window_chars=0, tool_schema_chars=0),
        _step_rec(run_id='r_bool_in', in_tokens=True, system_chars=400),  # type: ignore[arg-type]
        _step_rec(run_id='r_neg_schema', tool_schema_chars=-5),
        # Multimodal steps (positive or invalid multimodal_parts)
        _step_rec(run_id='r_mm', multimodal_parts=1, system_chars=9999),
        _step_rec(run_id='r_mm_bad', multimodal_parts=-1, system_chars=9999),
        _step_rec(run_id='r_mm_bool', multimodal_parts=True, system_chars=9999),  # type: ignore[arg-type]
        # Run r1: step BEFORE failed postcondition is kept; step AFTER failed postcondition is skipped
        _step_rec(
            run_id='r1',
            decision='tool_call',
            in_tokens=100,
            out_tokens=15,
            system_chars=100,
            window_chars=150,
            tool_schema_chars=50,
            multimodal_parts=0,
        ),
        _postcondition_rec(run_id='r1', status='failed'),
        _step_rec(
            run_id='r1',
            decision='answer',
            in_tokens=100,
            out_tokens=99,
            system_chars=9999,
            window_chars=9999,
            tool_schema_chars=0,
            multimodal_parts=0,
        ),
        # Run r2: passed postcondition does NOT poison subsequent steps, and r1 failure does NOT affect r2
        _postcondition_rec(run_id='r2', status='passed'),
        _step_rec(
            run_id='r2',
            decision='answer',
            in_tokens=100,
            out_tokens=25,
            system_chars=200,
            window_chars=200,
            tool_schema_chars=100,
            multimodal_parts=0,
        ),
    ]

    result = calibrate_chars_per_token(records)
    assert list(result) == ['agent_a']
    cal = result['agent_a']
    assert cal.sample_steps == 2
    assert cal.legacy_steps_without_multimodal_field == 0
    assert cal.total_chars == 300 + 500
    assert cal.total_in_tokens == 200
    assert cal.total_out_tokens == 40
    assert cal.weighted_chars_per_token == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Legacy 0.11.x traces without 'multimodal_parts'
# ---------------------------------------------------------------------------

def test_calibrate_legacy_without_multimodal_field_toggle() -> None:
    """Legacy 0.11.x steps without 'multimodal_parts' are counted when included and dropped when excluded."""
    legacy_only = _step_rec(
        run_id='r_leg',
        agent='legacy_agent',
        in_tokens=100,
        out_tokens=10,
        system_chars=100,
        window_chars=100,
        tool_schema_chars=0,
        multimodal_parts=None,
    )
    mixed_legacy = _step_rec(
        run_id='r_mix_1',
        agent='mixed_agent',
        in_tokens=100,
        out_tokens=10,
        system_chars=100,
        window_chars=100,
        tool_schema_chars=0,
        multimodal_parts=None,
    )
    mixed_modern = _step_rec(
        run_id='r_mix_2',
        agent='mixed_agent',
        in_tokens=100,
        out_tokens=20,
        system_chars=200,
        window_chars=200,
        tool_schema_chars=0,
        multimodal_parts=0,
    )
    records = [legacy_only, mixed_legacy, mixed_modern]

    # Default (exclude_legacy_without_multimodal_field=False): includes both legacy and modern steps
    included = calibrate_chars_per_token(records)
    assert set(included) == {'legacy_agent', 'mixed_agent'}
    assert included['legacy_agent'].sample_steps == 1
    assert included['legacy_agent'].legacy_steps_without_multimodal_field == 1
    assert included['mixed_agent'].sample_steps == 2
    assert included['mixed_agent'].legacy_steps_without_multimodal_field == 1
    assert included['mixed_agent'].total_chars == 600

    # Strict (exclude_legacy_without_multimodal_field=True): omits legacy_agent and keeps only modern step of mixed_agent
    excluded = calibrate_chars_per_token(records, exclude_legacy_without_multimodal_field=True)
    assert list(excluded) == ['mixed_agent']
    assert excluded['mixed_agent'].sample_steps == 1
    assert excluded['mixed_agent'].legacy_steps_without_multimodal_field == 0
    assert excluded['mixed_agent'].total_chars == 400
    assert excluded['mixed_agent'].weighted_chars_per_token == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Grouping and agent_name filtering (UNSET, str, None, empty)
# ---------------------------------------------------------------------------

def test_calibrate_groups_and_filters_by_agent_name() -> None:
    """UNSET includes all agents (including None); str selects one agent; None selects only ad-hoc traces."""
    records = [
        _step_rec(run_id='r_a', agent='alpha', in_tokens=100, system_chars=200, window_chars=0, tool_schema_chars=0),
        _step_rec(run_id='r_b', agent='beta', in_tokens=100, system_chars=300, window_chars=0, tool_schema_chars=0),
        _step_rec(run_id='r_n', agent=None, in_tokens=100, system_chars=400, window_chars=0, tool_schema_chars=0),
        # Blank string agent in malformed record is ignored
        _step_rec(run_id='r_bad', agent='   ', in_tokens=100, system_chars=500, window_chars=0, tool_schema_chars=0),
    ]

    all_agents = calibrate_chars_per_token(records, agent_name=UNSET)
    assert set(all_agents) == {'alpha', 'beta', None}
    assert all_agents['alpha'].agent_name == 'alpha'
    assert all_agents['beta'].agent_name == 'beta'
    assert all_agents[None].agent_name is None

    only_alpha = calibrate_chars_per_token(records, agent_name='alpha')
    assert list(only_alpha) == ['alpha']
    assert only_alpha['alpha'].weighted_chars_per_token == pytest.approx(2.0)

    only_adhoc = calibrate_chars_per_token(records, agent_name=None)
    assert list(only_adhoc) == [None]
    assert only_adhoc[None].weighted_chars_per_token == pytest.approx(4.0)

    assert calibrate_chars_per_token(records, agent_name='missing_agent') == {}
    assert calibrate_chars_per_token([]) == {}


# ---------------------------------------------------------------------------
# Linear percentile interpolation, >= 1.0 clamp & tool_schema_chars percentiles
# ---------------------------------------------------------------------------

def test_calibrate_linear_interpolation_1_2_and_n_steps_plus_clamp() -> None:
    """Percentiles use exact linear interpolation on 1, 2, and N samples, and recommended_chars_per_token clamps >= 1.0."""
    # (A) 1-step sample with density 0.5 < 1.0 -> recommended_chars_per_token clamped to 1.0
    one_step = calibrate_chars_per_token([
        _step_rec(
            run_id='r1',
            in_tokens=100,
            out_tokens=10,
            system_chars=20,
            window_chars=30,
            tool_schema_chars=0,
        ),
    ])['agent_a']
    assert one_step.sample_steps == 1
    assert one_step.weighted_chars_per_token == pytest.approx(0.5)
    assert one_step.p10_chars_per_token == pytest.approx(0.5)
    assert one_step.p20_chars_per_token == pytest.approx(0.5)
    assert one_step.p50_chars_per_token == pytest.approx(0.5)
    assert one_step.p95_chars_per_token == pytest.approx(0.5)
    assert one_step.recommended_chars_per_token == 1.0
    assert one_step.p50_tool_schema_chars == 0
    assert one_step.p95_tool_schema_chars == 0

    # (B) 2-step sample: ratios [2.0, 4.0], schemas [100, 300]
    two_steps = calibrate_chars_per_token([
        _step_rec(run_id='r1', in_tokens=100, system_chars=100, window_chars=0, tool_schema_chars=100),
        _step_rec(run_id='r2', in_tokens=100, system_chars=100, window_chars=0, tool_schema_chars=300),
    ])['agent_a']
    assert two_steps.p10_chars_per_token == pytest.approx(2.2)
    assert two_steps.p20_chars_per_token == pytest.approx(2.4)
    assert two_steps.p50_chars_per_token == pytest.approx(3.0)
    assert two_steps.p95_chars_per_token == pytest.approx(3.9)
    assert two_steps.recommended_chars_per_token == 2.4
    assert two_steps.p50_tool_schema_chars == 200
    assert two_steps.p95_tool_schema_chars == 290

    # (C) 5-step sample: ratios [1.5, 2.5, 3.0, 4.0, 5.5] (unsorted input), schemas [0, 100, 200, 400, 1000]
    # Note: weights differ because in_tokens differs (100 vs 200), exercising weighted != unweighted mean
    five_records = [
        _step_rec(run_id='r4', in_tokens=100, out_tokens=40, system_chars=200, window_chars=0, tool_schema_chars=200),
        # 4.0
        _step_rec(run_id='r1', in_tokens=200, out_tokens=10, system_chars=200, window_chars=100, tool_schema_chars=0),
        # 1.5
        _step_rec(run_id='r5', in_tokens=100, out_tokens=50, system_chars=0, window_chars=0, tool_schema_chars=550),
        # 5.5
        _step_rec(run_id='r2', in_tokens=100, out_tokens=20, system_chars=150, window_chars=0, tool_schema_chars=100),
        # 2.5
        _step_rec(run_id='r3', in_tokens=100, out_tokens=30, system_chars=0, window_chars=0, tool_schema_chars=300),
        # 3.0
    ]
    five = calibrate_chars_per_token(five_records)['agent_a']
    # Sorted ratios: [1.5, 2.5, 3.0, 4.0, 5.5] -> pos = 4 * q:
    # q=0.10 -> pos=0.4 -> 1.5 + 0.4*(2.5-1.5) = 1.9
    # q=0.20 -> pos=0.8 -> 1.5 + 0.8*(2.5-1.5) = 2.3
    # q=0.50 -> pos=2.0 -> 3.0
    # q=0.95 -> pos=3.8 -> 4.0 + 0.8*(5.5-4.0) = 5.2
    # Sorted schemas: [0, 100, 200, 300, 550] -> p50=200, p95=300 + 0.8*250 = 500
    assert five.sample_steps == 5
    assert five.total_chars == 400 + 300 + 550 + 250 + 300
    assert five.total_in_tokens == 600
    assert five.total_out_tokens == 150
    assert five.weighted_chars_per_token == pytest.approx(1800 / 600)
    assert five.p10_chars_per_token == pytest.approx(1.9)
    assert five.p20_chars_per_token == pytest.approx(2.3)
    assert five.p50_chars_per_token == pytest.approx(3.0)
    assert five.p95_chars_per_token == pytest.approx(5.2)
    assert five.recommended_chars_per_token == 2.3
    assert five.p50_tool_schema_chars == 200
    assert five.p95_tool_schema_chars == 500


# ---------------------------------------------------------------------------
# End-to-end calibration over real TraceWriter + Trace JSONL output
# ---------------------------------------------------------------------------

def test_calibrate_e2e_over_real_trace_writer(tmp_path: Path) -> None:
    """End-to-end calibration reads real TraceWriter JSONL files, excludes multimodal/post-failure/finalize records, and computes exact stats."""
    runs_dir = tmp_path / 'runs'
    limits = make_budget_limits(max_steps=5, max_seconds=60.0, max_tokens=10_000, max_cost=1.0)
    budget = Budget(limits=limits)
    sys_prompt = 'S' * 100
    window = [{'role': 'user', 'content': 'hi'}]

    with TraceWriter(runs_dir) as writer:
        # Trace 1 (agent_a): 1 clean step (ratio 4.0), 1 multimodal step (skipped), 1 finalize (skipped)
        with Trace(writer, agent_name='agent_a', model='gpt-4o-mini', budget_limits=limits) as t1:
            t1.step(
                1,
                window,
                Reply(text='ok', model='gpt-4o-mini', in_tokens=100, out_tokens=20, cost=0.001),
                budget,
                15,
                system_prompt=sys_prompt,
                window_chars=200,
                tool_schema_chars=100,
                multimodal_parts=0,
            )
            t1.step(
                2,
                window,
                Reply(text='saw image', model='gpt-4o-mini', in_tokens=100, out_tokens=20, cost=0.001),
                budget,
                20,
                system_prompt=sys_prompt,
                window_chars=1200,
                tool_schema_chars=100,
                multimodal_parts=2,
            )
            t1.finalize(
                2,
                window,
                Reply(text='fin', model='gpt-4o-mini', in_tokens=100, out_tokens=10, cost=0.001),
                budget,
                10,
                system_prompt=sys_prompt,
                window_chars=200,
                tool_schema_chars=0,
                multimodal_parts=0,
            )

        # Trace 2 (agent_a): 1 clean step (ratio 2.0), then failed postcondition, then retry step (skipped)
        with Trace(writer, agent_name='agent_a', model='gpt-4o-mini', budget_limits=limits) as t2:
            t2.step(
                1,
                window,
                Reply(text='draft', model='gpt-4o-mini', in_tokens=100, out_tokens=30, cost=0.001),
                budget,
                12,
                system_prompt=sys_prompt,
                window_chars=50,
                tool_schema_chars=50,
                multimodal_parts=0,
            )
            t2.postcondition(
                1,
                rule='strict_json',
                status='failed',
                attempt=1,
                retries=0,
                remaining_retries=3,
                note='bad json',
                latency_ms=1,
                budget=budget,
            )
            t2.step(
                2,
                window,
                Reply(text='{"ok": true}', model='gpt-4o-mini', in_tokens=150, out_tokens=15, cost=0.001),
                budget,
                14,
                system_prompt=sys_prompt,
                window_chars=50,
                tool_schema_chars=50,
                multimodal_parts=0,
            )

        # Trace 3 (ad-hoc agent=None): 1 clean step (ratio 3.0)
        with Trace(writer, agent_name=None, model='gpt-4o-mini', budget_limits=limits) as t3:
            t3.step(
                1,
                window,
                Reply(text='adhoc', model='gpt-4o-mini', in_tokens=100, out_tokens=10, cost=0.001),
                budget,
                10,
                system_prompt=sys_prompt,
                window_chars=200,
                tool_schema_chars=0,
                multimodal_parts=0,
            )

        assert writer.flush()

    calibrations = calibrate_chars_per_token(runs_dir, exclude_legacy_without_multimodal_field=True)
    assert set(calibrations) == {'agent_a', None}

    cal_a = calibrations['agent_a']
    assert cal_a.agent_name == 'agent_a'
    assert cal_a.sample_steps == 2
    assert cal_a.legacy_steps_without_multimodal_field == 0
    assert cal_a.total_chars == 400 + 200
    assert cal_a.total_in_tokens == 200
    assert cal_a.total_out_tokens == 50
    assert cal_a.weighted_chars_per_token == pytest.approx(3.0)
    assert cal_a.p20_chars_per_token == pytest.approx(2.4)
    assert cal_a.recommended_chars_per_token == 2.4
    assert cal_a.p50_tool_schema_chars == 75
    assert cal_a.p95_tool_schema_chars == 98

    cal_none = calibrations[None]
    assert cal_none.agent_name is None
    assert cal_none.sample_steps == 1
    assert cal_none.legacy_steps_without_multimodal_field == 0
    assert cal_none.weighted_chars_per_token == pytest.approx(3.0)
    assert cal_none.recommended_chars_per_token == 3.0
