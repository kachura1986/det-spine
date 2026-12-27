"""Contract tests for push-based lifecycle streaming in PydanticAgentRunner and AgentService.stream()."""
import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    HangingEventSink,
    RecordingEventSink,
    SyncEventSink,
    SyncReturningCoroEventSink,
    assert_free_slots,
    assert_no_resource_warnings,
    assert_tool_events_paired,
    echo_tool,
    make_agent_config,
    read_jsonl,
    user_msg,
)
from contract._driver import EngineSpy, ScriptStep, make_scripted_pydantic_model
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import FunctionModel

from det_spine import (
    EVENT_SCHEMA_VERSION,
    AgentEvent,
    AgentResult,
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
        retry=_FAST_RETRY,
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

    def _assert_lifecycle(res: AgentResult, events: list[AgentEvent]) -> None:
        assert res.reason is TerminationReason.DONE
        assert res.verified is True
        assert res.answer == 'OK:SECRET-FINAL-ANSWER'

        assert [ev.kind for ev in events] == [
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
        assert all(ev.schema_version == EVENT_SCHEMA_VERSION for ev in events)
        assert all(ev.run_id == res.run_id and ev.agent_name == 'agent' for ev in events)
        assert [ev.step for ev in events if isinstance(ev, StepStartedEvent)] == [1, 2, 3]

        tool_start = next(ev for ev in events if isinstance(ev, ToolStartedEvent))
        tool_end = next(ev for ev in events if isinstance(ev, ToolFinishedEvent))
        assert tool_start.step == 1 and tool_start.tool_call_id == 'c1' and tool_start.tool_name == 'echo'
        assert tool_end.step == 1 and tool_end.tool_call_id == 'c1' and tool_end.tool_name == 'echo'
        assert tool_end.status == 'ok'
        assert tool_end.duration_ms >= 0
        assert tool_end.error_code is None
        assert tool_end.retryable is None
        assert tool_end.truncated is False

        pc_events = [ev for ev in events if isinstance(ev, PostconditionCheckedEvent)]
        assert [(e.step, e.rule, e.status, e.attempt, e.retries, e.remaining_retries) for e in pc_events] == [
            (2, 'ok_prefix_rule', 'failed', 1, 0, 3),
            (3, 'ok_prefix_rule', 'passed', 2, 1, 2),
        ]
        assert all(e.duration_ms >= 0 for e in pc_events)

        finished = events[-1]
        assert isinstance(finished, FinishedEvent)
        assert finished.status == 'completed'
        assert finished.result == res
        assert finished.error_code is None

        # Non-Finished lifecycle events must never carry raw prompts, tool args/outputs, or postcondition notes.
        non_finished_dump = repr(events[:-1])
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

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_stream_full') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=lambda s: make_scripted_pydantic_model(s, [*steps, *steps], spy=EngineSpy()),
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

            sink = RecordingEventSink()
            run_res = await svc.run(
                [user_msg('SECRET-USER-PROMPT')],
                postcondition=_verifier,
                postcondition_name='ok_prefix_rule',
                event_sink=sink,
            )

            assert writer.flush()

    assert stream.closed is True
    assert stream.result is not None
    assert run_res.run_id != stream.result.run_id
    _assert_lifecycle(stream.result, streamed)
    _assert_lifecycle(run_res, sink.events)


async def test_streaming_step_started_tracks_transient_llm_retries() -> None:
    """StepStartedEvent uses 1-based budget.steps indexing including transient HTTP 429 retries."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        retry=_FAST_RETRY,
        tools=[],
    )
    steps = [
        ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
        ScriptStep(text='recovered'),
    ]
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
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
        model_factory=lambda s: make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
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
        model_factory=lambda s: make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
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
        model_factory=lambda s: make_scripted_pydantic_model(s, [ScriptStep(text='cand')], spy=EngineSpy()),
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
        model_factory=lambda s: make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
        trace_writer=None,
        tools=[safe_tool, fail_tool],
        max_concurrent_runs=1,
    )

    sink = RecordingEventSink()
    res = await services['agent'].run([user_msg('go')], event_sink=sink)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'all paired'
    assert_tool_events_paired(sink.events)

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
        model_factory=lambda s: make_scripted_pydantic_model(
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
    assert_tool_events_paired(sink.events)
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
        model_factory=lambda s: make_scripted_pydantic_model(s, steps, spy=EngineSpy()),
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
    assert_tool_events_paired(sink.events)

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
        retry=_FAST_RETRY,
        tools=['echo'],
    )
    services = build_agent_services(
        {'agent': cfg},
        model_factory=lambda s: make_scripted_pydantic_model(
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
        model_factory=lambda s: make_scripted_pydantic_model(s, [ScriptStep(text='never')], spy=EngineSpy()),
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


async def test_direct_pydantic_runner_run_streaming_validation_failure_and_cancellation() -> None:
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
    modelless_runner = PydanticAgentRunner(Agent(model=None, output_type=str))
    fail_sink = RecordingEventSink()
    with Trace(None) as trace_fail:
        with pytest.raises(RuntimeError, match='requires an Agent configured with a model'):
            await modelless_runner.run_streaming(task, trace=trace_fail, event_sink=fail_sink)

    assert [ev.kind for ev in fail_sink.events] == ['run_started', 'finished']
    assert isinstance(fail_sink.events[-1], FinishedEvent)
    assert fail_sink.events[-1].status == 'failed'
    assert fail_sink.events[-1].result is None
    assert fail_sink.events[-1].error_code == 'RuntimeError'
    assert 'requires an Agent configured with a model' not in repr(fail_sink.events)


# ---------------------------------------------------------------------------
# Hanging EventSink protection under sink_timeout_seconds (boundary, in-loop, and all events)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'hang_on_kind',
    ['run_started', 'step_started', 'tool_started', 'finalizing', 'finished', 'all'],
)
async def test_streaming_hanging_event_sink_on_boundary_and_in_loop_events_is_fail_open(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        hang_on_kind: str,
) -> None:
    """Hanging custom EventSink on boundary, in-loop, or all events times out fail-open with anti-spam, full Trace, and free semaphores."""
    cfg = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        retry=_FAST_RETRY,
        tools=['echo'],
    )
    tool = echo_tool()
    registry = ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000)
    model = make_scripted_pydantic_model(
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

    sink = HangingEventSink(only_kinds=None if hang_on_kind == 'all' else {hang_on_kind})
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
                    service.run([user_msg('go')], event_sink=sink),
                    timeout=3.0,
                )

            assert writer.flush()
            assert not writer._active_runs
            assert res.trace_path is not None
            records = read_jsonl(res.trace_path)

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'Synthesized final answer'
    assert sink.calls == 6  # run_started, step_started, tool_started, tool_finished, finalizing, finished
    assert get_current_run_id() is None
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)
    assert [r['t'] for r in records] == ['start', 'step', 'tool', 'finalize', 'finish']

    all_kinds = ('run_started', 'step_started', 'tool_started', 'tool_finished', 'finalizing', 'finished')
    sink_errors = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_error']
    suppressed = [r for r in caplog.records if getattr(r, 'error_code', None) == 'event_sink_errors_suppressed']
    assert len(sink_errors) == 1
    assert sink_errors[0].exc_info is not None
    assert sink_errors[0].exc_info[0] is not None
    assert issubclass(sink_errors[0].exc_info[0], TimeoutError)

    if hang_on_kind == 'all':
        assert sink.delivered_kinds == []
        assert sink_errors[0].event_kind == 'run_started'
        assert len(suppressed) == 1
        assert suppressed[0].exc_info is None
        assert suppressed[0].suppressed_count == 5
        assert suppressed[0].agent == 'hang_boundary_agent'
    else:
        assert sink.delivered_kinds == [kind for kind in all_kinds if kind != hang_on_kind]
        assert sink_errors[0].event_kind == hang_on_kind
        assert suppressed == []
