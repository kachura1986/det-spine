"""CI concurrent stress test for AgentService + PydanticAgentRunner + TraceWriter."""
import asyncio
import contextlib
import json
import re
import time
from pathlib import Path

import pytest
from _testing import (
    EchoArgs,
    assert_free_slots,
    assert_no_resource_warnings,
    make_agent_config,
    percentile,
    user_msg,
)
from contract._driver import assert_zero_pii, extract_user_prompts
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentQueueTimeoutError,
    AgentResult,
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
    create_base_tools,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine.runtime.finalizer import FINALIZE_ANCHOR

_RUN_ID_RE = re.compile(r'^\d{8}_\d{6}_[0-9a-f]{8}$')
_REQ_TAG_RE = re.compile(r'\[req:([^|\]]+)\|profile:([^\]]+)\]')
_EXPECTED_ATTEMPTS: dict[str, int] = {
    'batch_pc': 3,
    'llm_429': 3,
    'tool_retry': 3,
    'finalize': 2,
    'parallel_abort': 1,
}


def _extract_req_meta(messages: list[ModelMessage]) -> tuple[str, str]:
    for prompt in extract_user_prompts(messages):
        match = _REQ_TAG_RE.search(prompt)
        if match:
            return match.group(1), match.group(2)
    raise AssertionError('Missing [req:...|profile:...] tag in ModelRequest')


@pytest.mark.stress
async def test_concurrent_stress_storm_preserves_invariants(
        tmp_path: Path,
) -> None:
    """200 wave-scheduled concurrent runs across PydanticAgentRunner and TraceWriter preserve all invariants."""
    waves = 10
    tasks_per_wave = 20
    total_tasks = waves * tasks_per_wave
    max_concurrent = 8
    max_files = 6
    min_queue_timeouts = max_concurrent * 4

    observed_run_ids: dict[str, list[str]] = {}
    tool_flaky_seen: set[str] = set()
    model_attempts: dict[str, int] = {}
    parallel_completed_tools: dict[str, int] = {}
    held_first_wave: set[str] = set()
    release_first_wave = asyncio.Event()
    timed_out_seen = 0

    def _record_context_run_id(req_id: str) -> None:
        bound = get_current_run_id()
        assert isinstance(bound, str) and _RUN_ID_RE.match(bound), f'Invalid bound run_id={bound!r}'
        observed_run_ids.setdefault(req_id, []).append(bound)

    async def _echo_fn(value: str = 'ok') -> str:
        # Format: "<req_id>:<mode>:<payload>"
        req_id, mode, _ = value.split(':', 2)
        _record_context_run_id(req_id)
        await asyncio.sleep(0)
        _record_context_run_id(req_id)

        if mode == 'flaky' and req_id not in tool_flaky_seen:
            tool_flaky_seen.add(req_id)
            raise TimeoutError('transient tool timeout')

        return f'SECRET-TOOL-OUT:{req_id}:{mode}'

    async def _safe_echo_fn(value: str = 'ok') -> str:
        # Format: "<req_id>:<mode>:<payload>"
        req_id, mode, _ = value.split(':', 2)
        _record_context_run_id(req_id)
        if mode == 'slow':
            await asyncio.sleep(0.005)
        else:
            await asyncio.sleep(0)
        _record_context_run_id(req_id)
        parallel_completed_tools[req_id] = parallel_completed_tools.get(req_id, 0) + 1
        return f'SECRET-SAFE-TOOL-OUT:{req_id}:{mode}'

    echo_tool = Tool(name='echo', description='Concurrent stress echo tool', fn=_echo_fn, args_model=EchoArgs)
    safe_echo_tool = Tool(
        name='safe_echo',
        description='Concurrent stress concurrency-safe echo tool',
        fn=_safe_echo_fn,
        args_model=EchoArgs,
        concurrency_safe=True,
    )
    catalog = [echo_tool, safe_echo_tool, *create_base_tools()]

    def _stress_postcondition(answer: str) -> tuple[bool, str]:
        if answer.startswith('VERIFIED:'):
            return True, 'SECRET-PC-PASS-NOTE'
        return False, 'SECRET-PC-FAIL-NOTE: must start with VERIFIED:'

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            req_id, profile = _extract_req_meta(messages)
            _record_context_run_id(req_id)
            attempt = model_attempts.get(req_id, 0) + 1
            model_attempts[req_id] = attempt
            if (
                    attempt == 1
                    and not release_first_wave.is_set()
                    and req_id not in held_first_wave
                    and len(held_first_wave) < max_concurrent
            ):
                held_first_wave.add(req_id)
                # Hold initial slots past queue_timeout_seconds until queue saturation is observed,
                # making timeout coverage independent of host CPU speed.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(release_first_wave.wait(), timeout=2.0)
            await asyncio.sleep(0)
            _record_context_run_id(req_id)

            is_finalizer = not info.function_tools and any(
                isinstance(m, ModelRequest)
                and m.instructions
                and FINALIZE_ANCHOR in m.instructions
                for m in messages
            )
            if is_finalizer:
                return ModelResponse(
                    parts=[TextPart(content=f'FINALIZED:{req_id}:SECRET-ANSWER')],
                    usage=RequestUsage(input_tokens=25, output_tokens=10),
                )

            # Profile 1: multi-tool batch -> postcondition fail -> self-corrected answer
            if profile == 'batch_pc':
                if attempt == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name='echo',
                                args={'value': f'{req_id}:ok:SECRET-ARG-1'},
                                tool_call_id=f'{req_id}_c1',
                            ),
                            ToolCallPart(
                                tool_name='get_datetime',
                                args={'timezone': 'UTC'},
                                tool_call_id=f'{req_id}_c2',
                            ),
                        ],
                        usage=RequestUsage(input_tokens=30, output_tokens=15),
                    )
                if attempt == 2:
                    return ModelResponse(
                        parts=[TextPart(content=f'UNVERIFIED-DRAFT:{req_id}:SECRET-DRAFT')],
                        usage=RequestUsage(input_tokens=30, output_tokens=10),
                    )
                return ModelResponse(
                    parts=[TextPart(content=f'VERIFIED:{req_id}:SECRET-FINAL')],
                    usage=RequestUsage(input_tokens=35, output_tokens=12),
                )

            # Profile 2: transient HTTP 429 retry -> tool call -> verified answer
            if profile == 'llm_429':
                if attempt == 1:
                    raise ModelHTTPError(status_code=429, model_name=settings.model_name, body='rate limited')
                if attempt == 2:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name='echo',
                                args={'value': f'{req_id}:ok:SECRET-ARG-2'},
                                tool_call_id=f'{req_id}_c1',
                            ),
                        ],
                        usage=RequestUsage(input_tokens=20, output_tokens=10),
                    )
                return ModelResponse(
                    parts=[TextPart(content=f'VERIFIED:{req_id}:SECRET-429-OK')],
                    usage=RequestUsage(input_tokens=25, output_tokens=10),
                )

            # Profile 3: transient tool error -> retry tool -> verified answer
            if profile == 'tool_retry':
                if attempt in (1, 2):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name='echo',
                                args={'value': f'{req_id}:flaky:SECRET-ARG-3'},
                                tool_call_id=f'{req_id}_c{attempt}',
                            ),
                        ],
                        usage=RequestUsage(input_tokens=20, output_tokens=10),
                    )
                return ModelResponse(
                    parts=[TextPart(content=f'VERIFIED:{req_id}:SECRET-TOOL-RETRY-OK')],
                    usage=RequestUsage(input_tokens=25, output_tokens=10),
                )

            # Profile 5: parallel concurrency_safe=True batch with concurrent REPEATED_ACTION abort
            if profile == 'parallel_abort':
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='safe_echo',
                            args={'value': f'{req_id}:slow:SECRET-ARG-5'},
                            tool_call_id=f'{req_id}_p1',
                        ),
                        ToolCallPart(
                            tool_name='safe_echo',
                            args={'value': f'{req_id}:dup:SECRET-ARG-5'},
                            tool_call_id=f'{req_id}_p2',
                        ),
                        ToolCallPart(
                            tool_name='safe_echo',
                            args={'value': f'{req_id}:dup:SECRET-ARG-5'},
                            tool_call_id=f'{req_id}_p3',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )

            # Profile 4: max_steps=1 agent -> tool call -> finalize_after_max_steps
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='echo',
                        args={'value': f'{req_id}:ok:SECRET-ARG-4'},
                        tool_call_id=f'{req_id}_c1',
                    ),
                ],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    fast_retry = {'backoff_seconds': 0.0, 'min_timeout_seconds': 0.01}
    verified_cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 15.0, 'max_tokens': 20_000, 'max_cost': 1.0},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=fast_retry,
        tools=['echo', 'get_datetime'],
        postcondition='verified_rule',
    )
    finalize_cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 15.0, 'max_tokens': 20_000, 'max_cost': 1.0},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=fast_retry,
        tools=['echo'],
        postcondition=None,
    )
    parallel_cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 15.0, 'max_tokens': 20_000, 'max_cost': 1.0},
        policy={'empty_limit': 2, 'repeat_limit': 1, 'finalize_on_max_steps': True, 'max_concurrent_tools': 4},
        retry=fast_retry,
        tools=['safe_echo'],
        postcondition=None,
    )

    runs_dir = tmp_path / 'stress_runs'
    semaphore = asyncio.Semaphore(max_concurrent)

    assert get_current_run_id() is None
    with bind_run_id('outer-sentinel-run-id'):
        try:
            with assert_no_resource_warnings():
                with TraceWriter(runs_dir, max_queue_size=32, max_files=max_files) as writer:
                    services = build_agent_services(
                        {
                            'verified_agent': verified_cfg,
                            'finalize_agent': finalize_cfg,
                            'parallel_agent': parallel_cfg,
                        },
                        model_factory=_model_factory,
                        provider='openai',
                        trace_writer=writer,
                        tools=catalog,
                        postconditions={'verified_rule': _stress_postcondition},
                        semaphore=semaphore,
                        queue_timeout_seconds=0.05,
                    )

                    profiles = tuple(_EXPECTED_ATTEMPTS)

                    async def _launch(idx: int) -> tuple[str, str, AgentResult, float]:
                        nonlocal timed_out_seen
                        req_id = f'r{idx:03d}'
                        profile = profiles[idx % len(profiles)]
                        if profile == 'finalize':
                            svc = services['finalize_agent']
                        elif profile == 'parallel_abort':
                            svc = services['parallel_agent']
                        else:
                            svc = services['verified_agent']
                        prompt = f'[req:{req_id}|profile:{profile}] SECRET-USER-PROMPT-{req_id}'
                        started_at = time.perf_counter()
                        try:
                            res = await svc.run([user_msg(prompt)])
                        except AgentQueueTimeoutError:
                            timed_out_seen += 1
                            if timed_out_seen >= min_queue_timeouts:
                                release_first_wave.set()
                            raise
                        elapsed = time.perf_counter() - started_at
                        return req_id, profile, res, elapsed

                    tasks: list[asyncio.Task[tuple[str, str, AgentResult, float]]] = []
                    idx = 0
                    for wave in range(waves):
                        for _ in range(tasks_per_wave):
                            tasks.append(asyncio.create_task(_launch(idx)))
                            idx += 1
                        if wave < waves - 1:
                            await asyncio.sleep(0.01)

                    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                    assert writer.flush(timeout=10.0)
        finally:
            # 1. ContextVar must be restored cleanly after all tasks exit
            assert get_current_run_id() == 'outer-sentinel-run-id'
    assert get_current_run_id() is None

    # 2. Semaphore balance: zero leaked or over-released slots
    await assert_free_slots(semaphore, max_concurrent)

    # 3. Partition outcomes: only AgentResult or AgentQueueTimeoutError allowed
    completed: list[tuple[str, str, AgentResult, float]] = []
    timed_out = 0
    for item in outcomes:
        if isinstance(item, AgentQueueTimeoutError):
            timed_out += 1
        elif isinstance(item, BaseException):
            raise item
        else:
            completed.append(item)

    assert len(completed) > max_files, (
        f'Expected more completed tasks than max_files ({len(completed)} <= {max_files})'
    )
    assert timed_out >= min_queue_timeouts, (
        f'Too few queue timeouts ({timed_out}/{total_tasks}): queue never saturated'
    )
    assert len(completed) + timed_out == total_tasks

    completed_profiles = {profile for _, profile, _, _ in completed}
    assert completed_profiles == set(_EXPECTED_ATTEMPTS), (
        f'Not all workload profiles completed: {completed_profiles}'
    )

    # 4. Per-run result consistency, retry/finalizer paths, and ContextVar isolation
    seen_result_run_ids: set[str] = set()
    run_id_to_meta: dict[str, tuple[str, str]] = {}
    for req_id, profile, res, _ in completed:
        assert res.run_id not in seen_result_run_ids
        seen_result_run_ids.add(res.run_id)
        run_id_to_meta[res.run_id] = (req_id, profile)

        assert model_attempts.get(req_id) == _EXPECTED_ATTEMPTS[profile], (
            f'Unexpected model call count for {req_id} ({profile}): '
            f'{model_attempts.get(req_id)} != {_EXPECTED_ATTEMPTS[profile]}'
        )

        bound_ids = observed_run_ids.get(req_id, [])
        assert bound_ids, f'No ContextVar run_id recorded for {req_id}'
        assert set(bound_ids) == {res.run_id}, f'ContextVar leak for {req_id}: {bound_ids} vs {res.run_id}'

        if profile == 'finalize':
            assert res.reason is TerminationReason.BUDGET_STEPS
            assert res.finalization is Finalization.LLM
            assert res.answer == f'FINALIZED:{req_id}:SECRET-ANSWER'
        elif profile == 'parallel_abort':
            assert res.reason is TerminationReason.REPEATED_ACTION
            assert res.answer is None
        else:
            assert res.reason is TerminationReason.DONE
            assert res.answer is not None and res.answer.startswith(f'VERIFIED:{req_id}:')

    # 5. TraceWriter retention (max_files=6) and JSONL structural + zero-PII + parallel trace completeness
    trace_paths = [Path(res.trace_path) for _, _, res, _ in completed if res.trace_path is not None]
    existing_paths = [path for path in trace_paths if path.exists()]
    missing_paths = [path for path in trace_paths if not path.exists()]
    jsonl_files = sorted(runs_dir.glob('*.jsonl'))

    assert len(trace_paths) > max_files, (
        f'Expected traced runs ({len(trace_paths)}) > max_files ({max_files}) to prove retention eviction'
    )
    assert len(existing_paths) == max_files
    assert len(missing_paths) == len(trace_paths) - max_files
    assert set(jsonl_files) == set(existing_paths)

    pii_secrets = [
        'SECRET-USER-PROMPT',
        'SECRET-ARG-',
        'SECRET-TOOL-OUT',
        'SECRET-SAFE-TOOL-OUT',
        'SECRET-DRAFT',
        'SECRET-FINAL',
        'SECRET-ANSWER',
        'SECRET-429-OK',
        'SECRET-TOOL-RETRY-OK',
        'SECRET-PC-PASS-NOTE',
        'SECRET-PC-FAIL-NOTE',
    ]

    dropped_markers = 0
    for trace_file in jsonl_files:
        raw_text = trace_file.read_text(encoding='utf-8')
        assert_zero_pii(raw_text, pii_secrets)

        lines = [line for line in raw_text.splitlines() if line.strip()]
        assert lines, f'Empty JSONL file left on disk: {trace_file}'
        parsed_records: list[dict] = []
        file_dropped = 0
        for line in lines:
            rec = json.loads(line)
            assert isinstance(rec, dict)
            assert rec['run_id'] == trace_file.stem
            assert 't' in rec and 'ts' in rec
            parsed_records.append(rec)
            if rec['t'] == 'records_dropped':
                assert 'agent' not in rec
                assert rec['dropped_count'] > 0
                dropped_markers += rec['dropped_count']
                file_dropped += rec['dropped_count']

        req_id, profile = run_id_to_meta[trace_file.stem]
        if profile == 'parallel_abort' and file_dropped == 0:
            tool_count = sum(1 for rec in parsed_records if rec['t'] == 'tool')
            assert tool_count == parallel_completed_tools.get(req_id, 0)

    in_slot_durations = sorted(res.seconds for _, _, res, _ in completed)
    e2e_durations = sorted(elapsed for _, _, _, elapsed in completed)
    in_slot_p50 = percentile(in_slot_durations, 0.50)
    in_slot_p95 = percentile(in_slot_durations, 0.95)
    e2e_p50 = percentile(e2e_durations, 0.50)
    e2e_p95 = percentile(e2e_durations, 0.95)
    print(
        f'\n[stress] completed={len(completed)} traced={len(trace_paths)} '
        f'evicted={len(missing_paths)} timed_out={timed_out} '
        f'files={len(jsonl_files)}/{max_files} dropped_records={dropped_markers} '
        f'in_slot_p50={in_slot_p50:.3f}s in_slot_p95={in_slot_p95:.3f}s '
        f'e2e_p50={e2e_p50:.3f}s e2e_p95={e2e_p95:.3f}s'
    )
