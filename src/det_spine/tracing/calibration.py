import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._utils import is_non_empty_str, is_non_negative_int, is_positive_int
from .._version import TRACE_SCHEMA_VERSION
from ..domain.types import UNSET, Unset


@dataclass(frozen=True, slots=True)
class AgentTokenCalibration:
    """
    Aggregated empirical character-per-token density metrics for a single agent (`None` = ad-hoc traces).
    Computed from clean `t='step'` records matching `TRACE_SCHEMA_VERSION` (see `calibrate_chars_per_token`).
    """

    agent_name: str | None
    sample_steps: int
    legacy_steps_without_multimodal_field: int
    total_chars: int
    total_in_tokens: int
    total_out_tokens: int
    weighted_chars_per_token: float
    p10_chars_per_token: float
    p20_chars_per_token: float
    p50_chars_per_token: float
    p95_chars_per_token: float
    recommended_chars_per_token: float
    p50_tool_schema_chars: int
    p95_tool_schema_chars: int


@dataclass(slots=True)
class _AgentAccumulator:
    """Mutable per-agent sample accumulator used during offline calibration."""

    step_ratios: list[float] = field(default_factory=list)
    tool_schema_chars: list[int] = field(default_factory=list)
    legacy_steps: int = 0
    total_chars: int = 0
    total_in_tokens: int = 0
    total_out_tokens: int = 0


def _linear_percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Compute a linearly interpolated percentile from a non-empty sorted sequence."""
    pos = (len(sorted_values) - 1) * quantile
    lo_idx = int(pos)
    hi_idx = min(lo_idx + 1, len(sorted_values) - 1)
    frac = pos - lo_idx
    return sorted_values[lo_idx] * (1.0 - frac) + sorted_values[hi_idx] * frac


def _iter_trace_records(source: Path | Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    """Yield validated JSONL record mappings from a file, directory of `*.jsonl` files, or record iterable."""
    if isinstance(source, Path):
        if source.is_dir():
            files = sorted(source.glob('*.jsonl'))
        elif source.is_file():
            files = [source]
        else:
            raise FileNotFoundError(f'Trace source path does not exist: {source}')

        for trace_file in files:
            with trace_file.open(encoding='utf-8') as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, Mapping):
                        raise TypeError(
                            f'{trace_file}: trace record must be a JSON object mapping; '
                            f'got {type(rec).__name__}.'
                        )
                    yield rec
        return

    if isinstance(source, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(source, Iterable):
        raise TypeError(
            'source must be a pathlib.Path or an Iterable of record mappings '
            f'(not str, bytes-like, or Mapping); got {type(source).__name__}.'
        )

    for rec in source:
        if not isinstance(rec, Mapping):
            raise TypeError(f'Each trace record must be a Mapping; got {type(rec).__name__}.')
        yield rec


def calibrate_chars_per_token(
        source: Path | Iterable[Mapping[str, Any]],
        *,
        agent_name: str | None | Unset = UNSET,
        exclude_legacy_without_multimodal_field: bool = False,
) -> dict[str | None, AgentTokenCalibration]:
    """
    Calibrate `ContextLimits.chars_per_token` per agent from Zero-PII JSONL trace records.

    CONTRACT: uses `(system_chars + window_chars + tool_schema_chars) / in_tokens` on clean
    `t='step'` records (`decision in ('answer', 'tool_call')`, `in_tokens > 0`,
    `step_chars > 0`), with full billed `in_tokens` (never subtracting `cached_tokens` /
    `cache_write_tokens`); steps after a failed `t='postcondition'` in the same `run_id` are
    skipped. `recommended_chars_per_token = max(1.0, round(p20_chars_per_token, 2))` cushions
    provider framing overhead; `agent_name` semantics: `UNSET` = all agents, `None` = ad-hoc
    only, string = that agent. See `docs/manual.md#calibrating-chars_per_token-from-jsonl-traces`
    for bias sources and legacy trace handling.
    """
    if not isinstance(exclude_legacy_without_multimodal_field, bool):
        raise TypeError(
            'exclude_legacy_without_multimodal_field must be a bool; '
            f'got {type(exclude_legacy_without_multimodal_field).__name__}.'
        )

    if agent_name is not UNSET and agent_name is not None:
        if not isinstance(agent_name, str):
            raise TypeError(
                'agent_name must be a non-empty string, None, or UNSET; '
                f'got {type(agent_name).__name__}.'
            )
        if not is_non_empty_str(agent_name):
            raise ValueError('agent_name must be a non-empty string when provided.')

    failed_postcondition_runs: set[str] = set()
    accumulators: dict[str | None, _AgentAccumulator] = {}

    for rec in _iter_trace_records(source):
        schema_version = rec.get('schema_version')
        if type(schema_version) is not int or schema_version != TRACE_SCHEMA_VERSION:
            continue

        run_id = rec.get('run_id')
        if not is_non_empty_str(run_id):
            continue

        record_type = rec.get('t')
        if record_type == 'postcondition':
            if rec.get('status') == 'failed':
                failed_postcondition_runs.add(run_id)
            continue

        if record_type != 'step' or run_id in failed_postcondition_runs:
            continue

        if rec.get('decision') not in ('answer', 'tool_call'):
            continue

        rec_agent = rec.get('agent')
        if rec_agent is not None and not is_non_empty_str(rec_agent):
            continue

        if agent_name is not UNSET and rec_agent != agent_name:
            continue

        has_multimodal_field = 'multimodal_parts' in rec
        if has_multimodal_field:
            mm_parts = rec['multimodal_parts']
            if not is_non_negative_int(mm_parts) or mm_parts > 0:
                continue
        elif exclude_legacy_without_multimodal_field:
            continue

        raw_in_tokens = rec.get('in_tokens')
        raw_out_tokens = rec.get('out_tokens', 0)
        raw_system_chars = rec.get('system_chars', 0)
        raw_window_chars = rec.get('window_chars', 0)
        raw_tool_schema_chars = rec.get('tool_schema_chars', 0)
        if not (
                is_positive_int(raw_in_tokens)
                and is_non_negative_int(raw_out_tokens)
                and is_non_negative_int(raw_system_chars)
                and is_non_negative_int(raw_window_chars)
                and is_non_negative_int(raw_tool_schema_chars)
        ):
            continue

        step_chars = raw_system_chars + raw_window_chars + raw_tool_schema_chars
        if step_chars <= 0:
            continue

        acc = accumulators.get(rec_agent)
        if acc is None:
            acc = _AgentAccumulator()
            accumulators[rec_agent] = acc

        acc.step_ratios.append(step_chars / raw_in_tokens)
        acc.tool_schema_chars.append(raw_tool_schema_chars)
        acc.total_chars += step_chars
        acc.total_in_tokens += raw_in_tokens
        acc.total_out_tokens += raw_out_tokens
        if not has_multimodal_field:
            acc.legacy_steps += 1

    results: dict[str | None, AgentTokenCalibration] = {}
    for key, acc in accumulators.items():
        sorted_ratios = sorted(acc.step_ratios)
        sorted_tool_schemas = sorted(acc.tool_schema_chars)
        p10 = _linear_percentile(sorted_ratios, 0.10)
        p20 = _linear_percentile(sorted_ratios, 0.20)
        p50 = _linear_percentile(sorted_ratios, 0.50)
        p95 = _linear_percentile(sorted_ratios, 0.95)
        results[key] = AgentTokenCalibration(
            agent_name=key,
            sample_steps=len(sorted_ratios),
            legacy_steps_without_multimodal_field=acc.legacy_steps,
            total_chars=acc.total_chars,
            total_in_tokens=acc.total_in_tokens,
            total_out_tokens=acc.total_out_tokens,
            weighted_chars_per_token=acc.total_chars / acc.total_in_tokens,
            p10_chars_per_token=p10,
            p20_chars_per_token=p20,
            p50_chars_per_token=p50,
            p95_chars_per_token=p95,
            recommended_chars_per_token=max(1.0, round(p20, 2)),
            p50_tool_schema_chars=round(_linear_percentile(sorted_tool_schemas, 0.50)),
            p95_tool_schema_chars=round(_linear_percentile(sorted_tool_schemas, 0.95)),
        )

    return results
