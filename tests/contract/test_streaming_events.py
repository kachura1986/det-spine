"""Contract tests for push-based lifecycle streaming in PydanticAgentRunner, AgentService.stream(), and ASGI SSE disconnect cleanup."""
import asyncio
import contextlib
import json
import logging
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    RecordingEventSink,
    SyncEventSink,
    SyncReturningCoroEventSink,
    assert_free_slots,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    read_jsonl,
    user_msg,
)
from contract._driver import (
    EngineSpy,
    ScriptStep,
    _make_scripted_pydantic_model,
    extract_user_prompts,
    parse_sse_frames,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentEvent,
    AgentService,
    BudgetLimits,
    Finalization,
    FinalizingEvent,
    FinishedEvent,
    ModelSettings,
    PostconditionCheckedEvent,
    PostconditionSpec,
    PydanticAgentRunner,
    RetrySettings,
    StepStartedEvent,
    Task,
    TerminationReason,
    Tool,
    ToolFinishedEvent,
    ToolRegistry,
    ToolStartedEvent,
    Trace,
    TraceWriter,
    build_agent_services,
    build_pydantic_runner,
    get_current_run_id,
)

_FAST_RETRY = RetrySettings(backoff_seconds=0.01, min_timeout_seconds=0.01)


def _assert_tool_pairing(events: list[AgentEvent]) -> None:
    """Assert that every ToolStartedEvent has a matching ToolFinishedEvent by tool_call_id in causal order."""
    started_ids: list[str] = []
    finished_ids: list[str] = []
    open_counts: Counter[str] = Counter()

    for ev in events:
        if isinstance(ev, ToolStartedEvent):
            started_ids.append(ev.tool_call_id)
            open_counts[ev.tool_call_id] += 1
        elif isinstance(ev, ToolFinishedEvent):
            assert open_counts[ev.tool_call_id] > 0, f'Unmatched ToolFinishedEvent: {ev}'
            open_counts[ev.tool_call_id] -= 1
            finished_ids.append(ev.tool_call_id)

    assert Counter(started_ids) == Counter(finished_ids)
    assert all(cnt == 0 for cnt in open_counts.values())


# ---------------------------------------------------------------------------
# Full lifecycle event ordering, postcondition outcomes & Zero-PII
# ---------------------------------------------------------------------------

async def test_streaming_full_lifecycle_events_order_and_zero_pii(tmp_path: Path) -> None:
    """AgentService.stream() and run(event_sink=...) emit exact ordered lifecycle events without leaking PII."""

    async def _secret_echo(value: str = 'ok') -> str:
        return f'SECRET-TOOL-OUT:{value}'

    secret_tool = Tool(name='echo', description='Echo', fn=_secret_echo, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry=_FAST_RETRY.model_dump(),
        tools=['echo'],
    )

    def _verifier(answer: str) -> tuple[bool, str]:
        if answer.startswith('OK:'):
            return True, 'SECRET-PC-PASS-NOTE'
        return False, 'SECRET-PC-FAIL-NOTE'

    steps = [
        ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'SECRET-ARG-1'}}]),
        ScriptStep(text='SECRET-DRAFT-ANSWER'),
        ScriptStep(text='OK:SECRET-FINAL-ANSWER'),
    ]

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_stream_full') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=lambda s: _make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
                provider='openai',
                trace_writer=writer,
                tools=[secret_tool],
                max_concurrent_runs=1,
            )
            svc = services['agent']

            streamed: list[AgentEvent] = []
            async with svc.stream(
                    [user_msg('SECRET-USER-PROMPT')],
                    postcondition=_verifier,
                    postcondition_name='ok_prefix_rule',
            ) as stream:
                async for ev in stream:
                    streamed.append(ev)

            assert writer.flush()

    assert stream.closed is True
    assert stream.result is not None
    res = stream.result
    assert res.reason is TerminationReason.DONE
    assert res.verified is True
    assert res.answer == 'OK:SECRET-FINAL-ANSWER'

    assert [ev.kind for ev in streamed] == [
        'run_started',
        'step_started',
        'tool_started',
        'tool_finished',
        'step_started',
        'postcondition_checked',
        'step_started',
        'postcondition_checked',
        'finished',
    ]
    assert all(ev.run_id == res.run_id and ev.agent_name == 'agent' for ev in streamed)

    assert [ev.step for ev in streamed if isinstance(ev, StepStartedEvent)] == [1, 2, 3]

    tool_start = next(ev for ev in streamed if isinstance(ev, ToolStartedEvent))
    tool_end = next(ev for ev in streamed if isinstance(ev, ToolFinishedEvent))
    assert tool_start.step == 1 and tool_start.tool_call_id == 'c1' and tool_start.tool_name == 'echo'
    assert tool_end.step == 1 and tool_end.tool_call_id == 'c1' and tool_end.tool_name == 'echo'
    assert tool_end.status == 'ok'
    assert tool_end.duration_ms >= 0
    assert tool_end.error_code is None
    assert tool_end.retryable is None
    assert tool_end.truncated is False

    pc_events = [ev for ev in streamed if isinstance(ev, PostconditionCheckedEvent)]
    assert [(e.step, e.rule, e.status, e.attempt, e.retries, e.remaining_retries) for e in pc_events] == [
        (2, 'ok_prefix_rule', 'failed', 1, 0, 3),
        (3, 'ok_prefix_rule', 'passed', 2, 1, 2),
    ]
    assert all(e.duration_ms >= 0 for e in pc_events)

    finished = streamed[-1]
    assert isinstance(finished, FinishedEvent)
    assert finished.status == 'completed'
    assert finished.result == res
    assert finished.error_code is None

    # Non-Finished lifecycle events must never carry raw prompts, tool args/outputs, or postcondition notes.
    non_finished_dump = repr(streamed[:-1])
    for secret in (
            'SECRET-USER-PROMPT',
            'SECRET-ARG-1',
            'SECRET-TOOL-OUT',
            'SECRET-DRAFT-ANSWER',
            'SECRET-FINAL-ANSWER',
            'SECRET-PC-PASS-NOTE',
            'SECRET-PC-FAIL-NOTE',
    ):
        assert secret not in non_finished_dump


async def test_streaming_step_started_tracks_transient_llm_retries() -> None:
    """StepStartedEvent uses 1-based budget.steps indexing including transient HTTP 429 retries."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry=_FAST_RETRY.model_dump(),
        tools=[],
    )
    steps = [
        ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
        ScriptStep(text='recovered'),
    ]
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
        provider='openai',
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('hi')], event_sink=sink)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.steps == 2
    assert [ev.kind for ev in sink.events] == ['run_started', 'step_started', 'step_started', 'finished']
    assert [ev.step for ev in sink.events if isinstance(ev, StepStartedEvent)] == [1, 2]


async def test_streaming_postcondition_error_spec_timeout_and_budget_time() -> None:
    """PostconditionCheckedEvent emits status='error' on verifier exception/spec timeout, and skips on BUDGET_TIME."""
    cfg_long = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    async def _slow_verifier(_answer: str) -> tuple[bool, str]:
        await asyncio.sleep(1.0)
        return True, 'unreachable'

    def _exploding_verifier(_answer: str) -> tuple[bool, str]:
        raise RuntimeError('SECRET-PC-CRASH')

    # (A) Sync verifier exception -> PostconditionCheckedEvent(status='error')
    services_exc = build_agent_services(
        {'agent': cfg_long},
        model_factory=lambda s: _make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )
    sink_exc = RecordingEventSink()
    res_exc = await services_exc['agent'].run(
        [user_msg('hi')],
        postcondition=_exploding_verifier,
        postcondition_name='broken_rule',
        event_sink=sink_exc,
    )
    assert res_exc.reason is TerminationReason.POSTCONDITION_ERROR
    pc_exc = [ev for ev in sink_exc.events if isinstance(ev, PostconditionCheckedEvent)]
    assert len(pc_exc) == 1
    assert pc_exc[0].status == 'error'
    assert pc_exc[0].rule == 'broken_rule'
    assert 'SECRET-PC-CRASH' not in repr(sink_exc.events)

    # (B) Async PostconditionSpec.timeout_seconds expires -> PostconditionCheckedEvent(status='error')
    services_spec = build_agent_services(
        {'agent': cfg_long},
        model_factory=lambda s: _make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )
    sink_spec = RecordingEventSink()
    res_spec = await services_spec['agent'].run(
        [user_msg('hi')],
        postcondition=PostconditionSpec(fn=_slow_verifier, name='tight_rule', timeout_seconds=0.04),
        event_sink=sink_spec,
    )
    assert res_spec.reason is TerminationReason.POSTCONDITION_ERROR
    pc_spec = [ev for ev in sink_spec.events if isinstance(ev, PostconditionCheckedEvent)]
    assert len(pc_spec) == 1
    assert pc_spec[0].status == 'error'
    assert pc_spec[0].rule == 'tight_rule'

    # (C) Overall BUDGET_TIME expires during async postcondition -> no PostconditionCheckedEvent
    cfg_short = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 0.06, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    services_budget = build_agent_services(
        {'agent': cfg_short},
        model_factory=lambda s: _make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )
    sink_budget = RecordingEventSink()
    res_budget = await services_budget['agent'].run(
        [user_msg('hi')],
        postcondition=PostconditionSpec(fn=_slow_verifier, name='budget_rule', timeout_seconds=5.0),
        event_sink=sink_budget,
    )
    assert res_budget.reason is TerminationReason.BUDGET_TIME
    assert not any(isinstance(ev, PostconditionCheckedEvent) for ev in sink_budget.events)
    assert isinstance(sink_budget.events[-1], FinishedEvent)
    assert sink_budget.events[-1].status == 'completed'


# ---------------------------------------------------------------------------
# Tool pairing guarantees across parallel, failed_actions, unmanaged, and BUDGET_TIME
# ---------------------------------------------------------------------------

async def test_streaming_tool_pairing_across_parallel_failed_actions_and_unmanaged_calls() -> None:
    """ToolStartedEvent <-> ToolFinishedEvent pairing holds for parallel batches, failed_actions, and unmanaged calls."""

    async def _safe_echo(value: str = 'ok') -> str:
        await asyncio.sleep(0.01)
        return ('x' * 500) if value == 'huge' else f'ok:{value}'

    async def _always_fail(value: str = 'ok') -> str:
        del value
        raise RuntimeError('permanent failure')

    safe_tool = Tool(
        name='echo',
        description='Safe echo',
        fn=_safe_echo,
        args_model=EchoArgs,
        max_output_chars=100,
        concurrency_safe=True,
    )
    fail_tool = Tool(
        name='fail_once',
        description='Always fails',
        fn=_always_fail,
        args_model=EchoArgs,
    )
    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'max_concurrent_tools': 4},
        tools=['echo', 'fail_once'],
    )

    steps = [
        # Step 1: parallel ok + truncated + permanent failure
        ScriptStep(
            tool_calls=[
                {'id': 'p1', 'name': 'echo', 'arguments': {'value': 'small'}},
                {'id': 'p2', 'name': 'echo', 'arguments': {'value': 'huge'}},
                {'id': 'f1', 'name': 'fail_once', 'arguments': {'value': 'dup'}},
            ],
        ),
        # Step 2: failed_actions cache hit + unknown tool + malformed non-dict args
        ScriptStep(
            tool_calls=[
                {'id': 'f2', 'name': 'fail_once', 'arguments': {'value': 'dup'}},
                {'id': 'u1', 'name': 'SECRET_GHOST_TOOL', 'arguments': {}},
                {'id': 'm1', 'name': 'echo', 'arguments': '{not-valid-json'},
            ],
        ),
        ScriptStep(text='all paired'),
    ]

    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
        trace_writer=None,
        tools=[safe_tool, fail_tool],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('go')], event_sink=sink)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'all paired'
    _assert_tool_pairing(sink.events)

    finished_by_id = {
        ev.tool_call_id: ev for ev in sink.events if isinstance(ev, ToolFinishedEvent)
    }
    assert set(finished_by_id) == {'p1', 'p2', 'f1', 'f2', 'u1', 'm1'}

    assert finished_by_id['p1'].status == 'ok' and finished_by_id['p1'].truncated is False
    assert finished_by_id['p2'].status == 'ok' and finished_by_id['p2'].truncated is True
    assert finished_by_id['f1'].status == 'error' and finished_by_id['f1'].error_code == 'execution_failed'
    assert finished_by_id['f1'].retryable is False

    # Short-circuit failed_actions hit reports duration_ms=0
    assert finished_by_id['f2'].status == 'error'
    assert finished_by_id['f2'].duration_ms == 0
    assert finished_by_id['f2'].error_code == 'execution_failed'
    assert finished_by_id['f2'].retryable is False

    # Unmanaged unknown tool is redacted to '<unknown>' with duration_ms=0
    assert finished_by_id['u1'].tool_name == '<unknown>'
    assert finished_by_id['u1'].duration_ms == 0
    assert finished_by_id['u1'].error_code == 'unknown_tool'
    assert finished_by_id['u1'].retryable is True
    assert 'SECRET_GHOST_TOOL' not in repr(sink.events)

    # Unmanaged non-dict arguments report validation error with duration_ms=0
    assert finished_by_id['m1'].tool_name == 'echo'
    assert finished_by_id['m1'].duration_ms == 0
    assert finished_by_id['m1'].error_code == 'validation'
    assert finished_by_id['m1'].retryable is True


async def test_streaming_tool_pairing_on_mid_tool_budget_time() -> None:
    """When BUDGET_TIME interrupts a slow tool, its ToolStartedEvent is still closed by a paired ToolFinishedEvent."""

    async def _slow_tool(value: str = 'ok') -> str:
        del value
        await asyncio.sleep(0.5)
        return 'too-late'

    slow_tool = Tool(name='slow', description='Slow', fn=_slow_tool, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 3, 'max_seconds': 0.08, 'max_tokens': 10_000, 'max_cost': 0.5},
        tool_defaults={'timeout_seconds': 5.0, 'max_output_chars': 1000},
        tools=['slow'],
    )

    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(
            s,
            [ScriptStep(tool_calls=[{'id': 'slow_1', 'name': 'slow', 'arguments': {'value': 'x'}}])],
            spy=EngineSpy(),
        ),
        trace_writer=None,
        tools=[slow_tool],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('go')], event_sink=sink)

    assert res.reason is TerminationReason.BUDGET_TIME
    _assert_tool_pairing(sink.events)
    tool_finished = [ev for ev in sink.events if isinstance(ev, ToolFinishedEvent)]
    assert len(tool_finished) == 1
    assert tool_finished[0].tool_call_id == 'slow_1'
    assert tool_finished[0].status == 'error'
    assert isinstance(sink.events[-1], FinishedEvent)
    assert sink.events[-1].status == 'completed'


async def test_streaming_tool_pairing_on_parallel_batch_repeated_action_abort() -> None:
    """REPEATED_ACTION abort in a parallel concurrency_safe=True batch closes sleeping siblings with ToolFinishedEvent."""
    sleeping_entered = 0
    both_sleeping = asyncio.Event()
    cancelled_siblings: set[str] = set()

    async def _safe_tool(value: str = 'ok') -> str:
        nonlocal sleeping_entered
        if value.startswith('sleep_'):
            sleeping_entered += 1
            if sleeping_entered == 2:
                both_sleeping.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_siblings.add(value)
                raise
        await asyncio.wait_for(both_sleeping.wait(), timeout=2.0)
        return f'ok:{value}'

    safe_tool = Tool(
        name='safe_echo',
        description='Concurrency-safe tool',
        fn=_safe_tool,
        args_model=EchoArgs,
        concurrency_safe=True,
    )
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 1, 'max_concurrent_tools': 4},
        tools=['safe_echo'],
    )
    steps = [
        ScriptStep(
            tool_calls=[
                {'id': 's1', 'name': 'safe_echo', 'arguments': {'value': 'sleep_1'}},
                {'id': 's2', 'name': 'safe_echo', 'arguments': {'value': 'sleep_2'}},
                {'id': 'd1', 'name': 'safe_echo', 'arguments': {'value': 'dup'}},
                {'id': 'd2', 'name': 'safe_echo', 'arguments': {'value': 'dup'}},
            ],
        ),
    ]
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
        trace_writer=None,
        tools=[safe_tool],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('go')], event_sink=sink)

    assert res.reason is TerminationReason.REPEATED_ACTION
    assert res.answer is None
    assert both_sleeping.is_set() is True
    assert cancelled_siblings == {'sleep_1', 'sleep_2'}
    _assert_tool_pairing(sink.events)

    finished_by_id = {
        ev.tool_call_id: ev for ev in sink.events if isinstance(ev, ToolFinishedEvent)
    }
    assert {'s1', 's2'}.issubset(finished_by_id)
    for sleep_id in ('s1', 's2'):
        assert finished_by_id[sleep_id].status == 'error'
        assert finished_by_id[sleep_id].error_code == 'temporary_failure'
        assert finished_by_id[sleep_id].retryable is True
        assert finished_by_id[sleep_id].truncated is False
        assert finished_by_id[sleep_id].duration_ms >= 0

    dup_finished = [cid for cid in ('d1', 'd2') if cid in finished_by_id]
    assert len(dup_finished) == 1
    assert finished_by_id[dup_finished[0]].status == 'ok'

    assert isinstance(sink.events[-1], FinishedEvent)
    assert sink.events[-1].status == 'completed'
    assert sink.events[-1].result == res


# ---------------------------------------------------------------------------
# FinalizingEvent, pre-flight CONTEXT_OVERFLOW, and direct runner.run_streaming
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('finalize_step', 'expected_finalization'),
    [
        (ScriptStep(text='Synthesized answer'), Finalization.LLM),
        (ScriptStep(text='   '), Finalization.FALLBACK),
    ],
    ids=['finalization_llm', 'finalization_fallback'],
)
async def test_streaming_emits_finalizing_event_on_budget_steps(
        finalize_step: ScriptStep,
        expected_finalization: Finalization,
) -> None:
    """Exhausting max_steps with tool results emits FinalizingEvent before FinishedEvent for both LLM and FALLBACK."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=_FAST_RETRY.model_dump(),
        tools=['echo'],
    )
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(
            s,
            [ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
            finalize_steps=[finalize_step],
            spy=EngineSpy(),
        ),
        trace_writer=None,
        tools=[echo_tool()],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('go')], event_sink=sink)

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is expected_finalization
    assert [ev.kind for ev in sink.events] == [
        'run_started',
        'step_started',
        'tool_started',
        'tool_finished',
        'finalizing',
        'finished',
    ]
    finalizing = next(ev for ev in sink.events if isinstance(ev, FinalizingEvent))
    assert finalizing.step == 1


async def test_streaming_preflight_context_overflow_emits_started_and_finished_only() -> None:
    """Pre-flight CONTEXT_OVERFLOW emits RunStartedEvent -> FinishedEvent(completed) without StepStartedEvent."""
    cfg = make_agent_config(
        context={'max_estimated_chars': 100, 'reserved_output_chars': 90},
        tools=[],
    )
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: _make_scripted_pydantic_model(s, [ScriptStep(text='never')], spy=EngineSpy()),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('hi')], event_sink=sink)

    assert res.reason is TerminationReason.CONTEXT_OVERFLOW
    assert [ev.kind for ev in sink.events] == ['run_started', 'finished']
    assert isinstance(sink.events[-1], FinishedEvent)
    assert sink.events[-1].status == 'completed'
    assert sink.events[-1].result == res


async def test_direct_pydantic_runner_run_streaming_validation_failure_and_cancellation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct PydanticAgentRunner.run_streaming validates event_sink and emits failed/cancelled FinishedEvent."""
    cfg = make_agent_config(tools=[])
    started = asyncio.Event()

    def _blocking_model_factory(settings: ModelSettings) -> Any:
        async def _handler(messages: Any, info: Any) -> Any:
            del messages, info
            started.set()
            await asyncio.Event().wait()

        return FunctionModel(_handler, model_name=settings.model_name)

    services = build_agent_services(
        {'agent': cfg},
        model_factory=_blocking_model_factory,
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )
    runner = services['agent']._runner
    assert isinstance(runner, PydanticAgentRunner)

    task = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=BudgetLimits(max_steps=2, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
    )

    # (A) Invalid or synchronous event_sink raises TypeError fail-fast
    with Trace(None) as trace:
        for bad_sink in ('not-a-sink', SyncEventSink(), SyncReturningCoroEventSink()):
            with pytest.raises(TypeError, match='event_sink'):
                await runner.run_streaming(task, trace=trace, event_sink=bad_sink)  # type: ignore[arg-type]

    # (B) Direct cancellation emits RunStartedEvent -> StepStartedEvent -> FinishedEvent(status='cancelled')
    cancel_sink = RecordingEventSink()
    with Trace(None) as trace_cancel:
        run_task = asyncio.create_task(runner.run_streaming(task, trace=trace_cancel, event_sink=cancel_sink))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    assert [ev.kind for ev in cancel_sink.events] == ['run_started', 'step_started', 'finished']
    assert isinstance(cancel_sink.events[-1], FinishedEvent)
    assert cancel_sink.events[-1].status == 'cancelled'
    assert cancel_sink.events[-1].result is None
    assert cancel_sink.events[-1].error_code is None

    # (C) Unhandled runtime exception emits FinishedEvent(status='failed', error_code=type(exc).__name__) without raw message
    monkeypatch.setattr(
        PydanticAgentRunner,
        '_resolve_base_model',
        lambda _self: (_ for _ in ()).throw(RuntimeError('SECRET-INTERNAL-CRASH')),
    )
    fail_sink = RecordingEventSink()
    with Trace(None) as trace_fail:
        with pytest.raises(RuntimeError, match='SECRET-INTERNAL-CRASH'):
            await runner.run_streaming(task, trace=trace_fail, event_sink=fail_sink)

    assert [ev.kind for ev in fail_sink.events] == ['run_started', 'finished']
    assert isinstance(fail_sink.events[-1], FinishedEvent)
    assert fail_sink.events[-1].status == 'failed'
    assert fail_sink.events[-1].result is None
    assert fail_sink.events[-1].error_code == 'RuntimeError'
    assert 'SECRET-INTERNAL-CRASH' not in repr(fail_sink.events)


# ---------------------------------------------------------------------------
# Hanging EventSink protection under sink_timeout_seconds (boundary & in-loop events)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'hang_on_kind',
    ['run_started', 'step_started', 'tool_started', 'finalizing', 'finished'],
)
async def test_streaming_hanging_event_sink_on_boundary_and_in_loop_events_is_fail_open(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        hang_on_kind: str,
) -> None:
    """Hanging custom EventSink on boundary or in-loop events times out fail-open, returning AgentResult and releasing semaphores and Trace."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=_FAST_RETRY.model_dump(),
        tools=['echo'],
    )
    tool = echo_tool()
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    model = _make_scripted_pydantic_model(
        cfg.model,
        [ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_steps=[ScriptStep(text='Synthesized final answer')],
        spy=EngineSpy(),
    )
    runner = build_pydantic_runner(
        model=model,
        tools=[tool],
        registry=registry,
        policy=cfg.policy,
        max_steps=cfg.budget.max_steps,
        tariff=cfg.model.tariff,
        retry_settings=cfg.retry,
        sink_timeout_seconds=0.03,
    )

    delivered_kinds: list[str] = []

    class _SelectiveHangingSink:
        async def on_event(self, event: AgentEvent) -> None:
            if event.kind == hang_on_kind:
                await asyncio.Event().wait()
            delivered_kinds.append(event.kind)

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_hang_{hang_on_kind}') as writer:
            service = AgentService(
                runner=runner,
                system_prompt=cfg.system_prompt,
                trace_writer=writer,
                budget_limits=cfg.budget,
                semaphore=global_sem,
                agent_semaphore=agent_sem,
                agent_name='hang_boundary_agent',
            )
            with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
                res = await asyncio.wait_for(
                    service.run([user_msg('go')], event_sink=_SelectiveHangingSink()),
                    timeout=2.0,
                )

            assert writer.flush()
            assert not writer._active_runs
            assert res.trace_path is not None
            records = read_jsonl(res.trace_path)

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Synthesized final answer'
    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert [r['t'] for r in records] == ['start', 'step', 'tool', 'finalize', 'finish']

    expected_remaining = [
        kind
        for kind in ('run_started', 'step_started', 'tool_started', 'tool_finished', 'finalizing', 'finished')
        if kind != hang_on_kind
    ]
    assert delivered_kinds == expected_remaining

    sink_errors = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_error']
    suppressed = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_errors_suppressed']
    assert len(sink_errors) == 1
    assert sink_errors[0].event_kind == hang_on_kind
    assert sink_errors[0].exc_info is not None
    assert sink_errors[0].exc_info[0] is not None
    assert issubclass(sink_errors[0].exc_info[0], TimeoutError)
    assert suppressed == []


async def test_streaming_permanently_hanging_event_sink_completes_fail_open_with_antispam(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """An EventSink hanging on every event completes fail-open with one traceback, one summary warning, full Trace, and free semaphores."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=_FAST_RETRY.model_dump(),
        tools=['echo'],
    )
    tool = echo_tool()
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    model = _make_scripted_pydantic_model(
        cfg.model,
        [ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'saved'}}])],
        finalize_steps=[ScriptStep(text='Synthesized despite hanging sink')],
        spy=EngineSpy(),
    )
    runner = build_pydantic_runner(
        model=model,
        tools=[tool],
        registry=registry,
        policy=cfg.policy,
        max_steps=cfg.budget.max_steps,
        tariff=cfg.model.tariff,
        retry_settings=cfg.retry,
        sink_timeout_seconds=0.03,
    )

    class _AlwaysHangingSink:
        def __init__(self) -> None:
            self.calls = 0

        async def on_event(self, event: AgentEvent) -> None:
            del event
            self.calls += 1
            await asyncio.Event().wait()

    sink = _AlwaysHangingSink()
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_hang_all') as writer:
            service = AgentService(
                runner=runner,
                system_prompt=cfg.system_prompt,
                trace_writer=writer,
                budget_limits=cfg.budget,
                semaphore=global_sem,
                agent_semaphore=agent_sem,
                agent_name='hang_all_agent',
            )
            with caplog.at_level(logging.WARNING, logger='det_spine.domain.events'):
                res = await asyncio.wait_for(
                    service.run([user_msg('go')], event_sink=sink),
                    timeout=3.0,
                )

            assert writer.flush()
            assert not writer._active_runs
            assert res.trace_path is not None
            records = read_jsonl(res.trace_path)

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Synthesized despite hanging sink'
    assert sink.calls == 6  # run_started, step_started, tool_started, tool_finished, finalizing, finished
    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert [r['t'] for r in records] == ['start', 'step', 'tool', 'finalize', 'finish']

    sink_errors = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_error']
    suppressed = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_errors_suppressed']
    assert len(sink_errors) == 1
    assert sink_errors[0].event_kind == 'run_started'
    assert sink_errors[0].exc_info is not None
    assert sink_errors[0].exc_info[0] is not None
    assert issubclass(sink_errors[0].exc_info[0], TimeoutError)
    assert len(suppressed) == 1
    assert suppressed[0].exc_info is None
    assert suppressed[0].suppressed_count == 5
    assert suppressed[0].agent == 'hang_all_agent'


# ---------------------------------------------------------------------------
# Pure ASGI SSE client-disconnect cancellation
# ---------------------------------------------------------------------------

async def test_sse_stream_client_disconnect_cancels_runner_and_releases_semaphores_and_trace(
        tmp_path: Path,
) -> None:
    """Aborting an SSE stream mid-generation closes the SSE generator, cancels the runner, and frees both semaphores and Trace."""
    generation_started = asyncio.Event()
    runner_cancelled = asyncio.Event()
    generator_closed = asyncio.Event()
    active_run_ids: list[str | None] = []

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            prompts = extract_user_prompts(messages)
            prompt = prompts[-1] if prompts else ''

            if prompt == 'hang':
                active_run_ids.append(get_current_run_id())
                generation_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    runner_cancelled.set()
                    raise

            return ModelResponse(
                parts=[TextPart(content='healthy-after-disconnect')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_sse_disconnect') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            agent_service = services['assistant']

            async def _sse_generator(prompt: str) -> AsyncIterator[str]:
                try:
                    async with agent_service.stream([user_msg(prompt)]) as events:
                        async for event in events:
                            payload = {'kind': event.kind, 'run_id': event.run_id}
                            yield f'event: {event.kind}\ndata: {json.dumps(payload)}\n\n'
                finally:
                    generator_closed.set()

            receive_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            send_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            async def _asgi_sse_endpoint() -> None:
                await send_q.put({'type': 'http.response.start', 'status': 200})

                async def _stream_body() -> None:
                    async with contextlib.aclosing(_sse_generator('hang')) as body_iter:
                        async for chunk in body_iter:
                            await send_q.put({
                                'type': 'http.response.body',
                                'body': chunk.encode('utf-8'),
                                'more_body': True,
                            })

                async def _watch_disconnect() -> None:
                    while True:
                        msg = await receive_q.get()
                        if msg['type'] == 'http.disconnect':
                            return

                stream_task = asyncio.create_task(_stream_body())
                disconnect_task = asyncio.create_task(_watch_disconnect())
                done, pending = await asyncio.wait(
                    {stream_task, disconnect_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise exc

            endpoint_task = asyncio.create_task(_asgi_sse_endpoint())
            start_msg = await asyncio.wait_for(send_q.get(), timeout=2.0)
            assert start_msg['status'] == 200

            first_chunk = await asyncio.wait_for(send_q.get(), timeout=2.0)
            second_chunk = await asyncio.wait_for(send_q.get(), timeout=2.0)
            await asyncio.wait_for(generation_started.wait(), timeout=2.0)

            frames = parse_sse_frames([first_chunk['body'], second_chunk['body']])
            assert [name for name, _ in frames] == ['run_started', 'step_started']
            assert agent_sem.locked() is True
            assert global_sem.locked() is True
            assert len(writer._active_runs) == 1

            # Client aborts the SSE connection mid-generation
            await receive_q.put({'type': 'http.disconnect'})
            await asyncio.wait_for(endpoint_task, timeout=2.0)

            assert generator_closed.is_set() is True
            assert runner_cancelled.is_set() is True
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)

            assert writer.flush()
            assert not writer._active_runs
            assert len(active_run_ids) == 1 and active_run_ids[0] is not None
            aborted_trace_path = writer.runs_dir / f'{active_run_ids[0]}.jsonl'
            aborted_records = read_jsonl(aborted_trace_path)
            assert any(
                r.get('t') == 'unexpected_error' and r.get('kind') == 'CancelledError'
                for r in aborted_records
            )

            # Service remains healthy for subsequent runs after disconnect
            follow_up = await agent_service.run([user_msg('follow-up')])
            assert follow_up.reason is TerminationReason.DONE_UNVERIFIED
            assert follow_up.answer == 'healthy-after-disconnect'
            assert writer.flush()
