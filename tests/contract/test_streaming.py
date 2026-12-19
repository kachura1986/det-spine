"""Contract tests for push-based lifecycle streaming in PydanticAgentRunner, AgentService.stream(), and SSE disconnect cleanup."""
import asyncio
import contextlib
import gc
import importlib.util
import json
import logging
import warnings
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    EchoArgs,
    assert_free_slots,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    read_jsonl,
    user_msg,
)
from contract._driver import EngineSpy, ScriptStep, _make_scripted_pydantic_model
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentEvent,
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
    ToolStartedEvent,
    Trace,
    TraceWriter,
    build_agent_services,
    get_current_run_id,
)

_FAST_RETRY = RetrySettings(backoff_seconds=0.01, min_timeout_seconds=0.01)


class _ListSink:
    """In-memory EventSink collecting emitted AgentEvent instances in order."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    async def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)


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

    sink = _ListSink()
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
    sink_exc = _ListSink()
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
    sink_spec = _ListSink()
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
    sink_budget = _ListSink()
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

    sink = _ListSink()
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

    sink = _ListSink()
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

    sink = _ListSink()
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

    sink = _ListSink()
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

    sink = _ListSink()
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

    class _SyncSink:
        def on_event(self, event: AgentEvent) -> None:
            del event

    async def _noop_coro() -> None:
        return None

    class _SyncReturningCoroSink:
        def on_event(self, event: AgentEvent):
            del event
            return _noop_coro()

    # (A) Invalid or synchronous event_sink raises TypeError fail-fast
    with Trace(None) as trace:
        for bad_sink in ('not-a-sink', _SyncSink(), _SyncReturningCoroSink()):
            with pytest.raises(TypeError, match='event_sink'):
                await runner.run_streaming(task, trace=trace, event_sink=bad_sink)  # type: ignore[arg-type]

    # (B) Direct cancellation emits RunStartedEvent -> StepStartedEvent -> FinishedEvent(status='cancelled')
    cancel_sink = _ListSink()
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
    fail_sink = _ListSink()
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
# SSE streaming & client-disconnect cancellation (ASGI + FastAPI example)
# ---------------------------------------------------------------------------

def _parse_sse_frames(chunks: list[bytes]) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw SSE byte chunks into ``(event_name, json_payload)`` pairs."""
    text = b''.join(chunks).decode('utf-8')
    frames: list[tuple[str, dict[str, Any]]] = []
    for raw_block in text.split('\n\n'):
        block = raw_block.strip()
        if not block:
            continue
        event_name = 'message'
        data_str = ''
        for line in block.splitlines():
            if line.startswith('event:'):
                event_name = line.removeprefix('event:').strip()
            elif line.startswith('data:'):
                data_str = line.removeprefix('data:').strip()
        frames.append((event_name, json.loads(data_str)))
    return frames


def _load_fastapi_example_module() -> Any:
    """Import examples/07_fastapi_integration.py dynamically without logging side effects."""
    example_path = Path(__file__).resolve().parents[2] / 'examples' / '07_fastapi_integration.py'
    assert example_path.is_file(), f'Expected example file not found: {example_path}'

    spec = importlib.util.spec_from_file_location('_example_07_fastapi_integration', example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_fastapi_stream_scope(body_bytes: bytes) -> dict[str, Any]:
    """Build a minimal ASGI HTTP POST /chat/stream scope for FastAPI integration tests."""
    return {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': 'POST',
        'scheme': 'http',
        'path': '/chat/stream',
        'raw_path': b'/chat/stream',
        'query_string': b'',
        'root_path': '',
        'headers': [
            (b'host', b'testserver'),
            (b'content-type', b'application/json'),
            (b'content-length', str(len(body_bytes)).encode('ascii')),
            (b'x-tenant-id', b'acme-corp'),
        ],
        'client': ('127.0.0.1', 50000),
        'server': ('testserver', 80),
        'state': {},
    }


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
            prompt = ''
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, UserPromptPart):
                            prompt = str(part.content)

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

            frames = _parse_sse_frames([first_chunk['body'], second_chunk['body']])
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


async def test_fastapi_example_chat_stream_sse_and_disconnect(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test for examples/07_fastapi_integration.py POST /chat/stream normal SSE flow, client disconnect, and zero warnings."""
    pytest.importorskip('fastapi')

    root_logger = logging.getLogger()
    handlers_before = list(root_logger.handlers)
    level_before = root_logger.level
    mod = _load_fastapi_example_module()
    assert list(root_logger.handlers) == handlers_before
    assert root_logger.level == level_before

    generation_started = asyncio.Event()
    runner_cancelled = asyncio.Event()
    generator_closed = asyncio.Event()

    real_stream_chat_sse = mod.stream_chat_sse

    async def _tracked_stream_chat_sse(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        try:
            async with contextlib.aclosing(real_stream_chat_sse(*args, **kwargs)) as inner:
                async for frame in inner:
                    yield frame
        finally:
            generator_closed.set()

    monkeypatch.setattr(mod, 'stream_chat_sse', _tracked_stream_chat_sse)

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            prompt = ''
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, UserPromptPart):
                            prompt = str(part.content)

            if prompt == 'hang-sse':
                generation_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    runner_cancelled.set()
                    raise

            return ModelResponse(
                parts=[TextPart(content='FastAPI SSE answer')],
                usage=RequestUsage(input_tokens=12, output_tokens=6),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
        postcondition='non_empty',
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with TraceWriter(tmp_path / 'runs_fastapi_sse') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                postconditions={'non_empty': mod.check_non_empty},
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            mod.app.state.agent_service = services['assistant']

            # (A) Normal POST /chat/stream completion
            ok_body = json.dumps({'messages': [{'role': 'user', 'content': 'hello'}]}).encode('utf-8')
            ok_reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            await ok_reqs.put({'type': 'http.request', 'body': ok_body, 'more_body': False})
            ok_sent: list[dict[str, Any]] = []

            async def _ok_receive() -> dict[str, Any]:
                if not ok_reqs.empty():
                    return await ok_reqs.get()
                await asyncio.Event().wait()
                return {'type': 'http.disconnect'}

            async def _ok_send(message: dict[str, Any]) -> None:
                ok_sent.append(message)

            await asyncio.wait_for(
                mod.app(_build_fastapi_stream_scope(ok_body), _ok_receive, _ok_send),
                timeout=3.0,
            )
            assert ok_sent[0]['type'] == 'http.response.start'
            assert ok_sent[0]['status'] == 200
            ok_frames = _parse_sse_frames([
                m['body'] for m in ok_sent if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert [name for name, _ in ok_frames] == [
                'run_started',
                'step_started',
                'postcondition_checked',
                'finished',
            ]
            assert ok_frames[-1][1]['status'] == 'completed'
            assert ok_frames[-1][1]['response']['content'] == 'FastAPI SSE answer'
            assert ok_frames[-1][1]['response']['verified'] is True

            # (B) Client disconnects mid-generation on POST /chat/stream
            generator_closed.clear()
            hang_body = json.dumps({'messages': [{'role': 'user', 'content': 'hang-sse'}]}).encode('utf-8')
            disc_reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            disc_sent: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            await disc_reqs.put({'type': 'http.request', 'body': hang_body, 'more_body': False})

            app_task = asyncio.create_task(
                mod.app(_build_fastapi_stream_scope(hang_body), disc_reqs.get, disc_sent.put)
            )
            resp_start = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            assert resp_start['status'] == 200

            body_1 = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            body_2 = await asyncio.wait_for(disc_sent.get(), timeout=2.0)
            await asyncio.wait_for(generation_started.wait(), timeout=2.0)

            in_flight_frames = _parse_sse_frames([body_1['body'], body_2['body']])
            assert [name for name, _ in in_flight_frames] == ['run_started', 'step_started']
            assert agent_sem.locked() is True
            assert global_sem.locked() is True
            assert len(writer._active_runs) == 1

            # Deliver ASGI client disconnect
            await disc_reqs.put({'type': 'http.disconnect'})
            await asyncio.wait_for(app_task, timeout=2.0)

            assert generator_closed.is_set() is True
            assert runner_cancelled.is_set() is True
            assert get_current_run_id() is None
            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush()
            assert not writer._active_runs

        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, (ResourceWarning, RuntimeWarning))]
    assert not leaked, f'Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in leaked]}'


async def test_fastapi_example_chat_stream_handles_unhandled_exceptions_after_start(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /chat/stream catches unhandled errors after response start without ASGI RuntimeError or duplicate error frames."""
    pytest.importorskip('fastapi')
    mod = _load_fastapi_example_module()

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        return FunctionModel(
            lambda _msgs, _info: ModelResponse(
                parts=[TextPart(content='unused')],
                usage=RequestUsage(input_tokens=5, output_tokens=2),
            ),
            model_name=settings.model_name,
        )

    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    cfg = make_agent_config(
        budget={'max_steps': 2, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    async def _run_post(body_bytes: bytes) -> list[dict[str, Any]]:
        reqs: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await reqs.put({'type': 'http.request', 'body': body_bytes, 'more_body': False})
        sent: list[dict[str, Any]] = []

        async def _receive() -> dict[str, Any]:
            if not reqs.empty():
                return await reqs.get()
            await asyncio.Event().wait()
            return {'type': 'http.disconnect'}

        async def _send(message: dict[str, Any]) -> None:
            sent.append(message)

        await asyncio.wait_for(
            mod.app(_build_fastapi_stream_scope(body_bytes), _receive, _send),
            timeout=3.0,
        )
        return sent

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with TraceWriter(tmp_path / 'runs_fastapi_sse_errors') as writer:
            services = build_agent_services(
                {'assistant': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                semaphore=global_sem,
                agent_semaphores={'assistant': agent_sem},
            )
            agent_service = services['assistant']
            mod.app.state.agent_service = agent_service
            req_body = json.dumps({'messages': [{'role': 'user', 'content': 'trigger-error'}]}).encode('utf-8')

            # (A) Unhandled exception re-raised after FinishedEvent(status='failed') closes cleanly without extra error frame
            with monkeypatch.context() as mp:
                mp.setattr(
                    PydanticAgentRunner,
                    '_resolve_base_model',
                    lambda _self: (_ for _ in ()).throw(RuntimeError('SECRET-SSE-CRASH')),
                )
                sent_after_finished = await _run_post(req_body)

            assert sent_after_finished[0]['type'] == 'http.response.start'
            assert sent_after_finished[0]['status'] == 200
            assert sent_after_finished[-1]['type'] == 'http.response.body'
            assert sent_after_finished[-1].get('more_body', False) is False
            frames_after = _parse_sse_frames([
                m['body'] for m in sent_after_finished if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert [name for name, _ in frames_after] == ['run_started', 'finished']
            assert frames_after[-1][1]['status'] == 'failed'
            assert frames_after[-1][1]['error_code'] == 'RuntimeError'
            assert frames_after[-1][1]['response'] is None
            assert 'SECRET-SSE-CRASH' not in repr(frames_after)

            await assert_free_slots(agent_sem, 1)
            await assert_free_slots(global_sem, 1)
            assert writer.flush()
            assert not writer._active_runs

            # (B) Unhandled exception before FinishedEvent emits a single sanitized internal_error SSE frame
            with monkeypatch.context() as mp:
                mp.setattr(
                    agent_service,
                    'stream',
                    lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError('SECRET-PRE-FINISHED-CRASH')),
                )
                sent_before_finished = await _run_post(req_body)

            assert sent_before_finished[0]['type'] == 'http.response.start'
            assert sent_before_finished[0]['status'] == 200
            assert sent_before_finished[-1]['type'] == 'http.response.body'
            assert sent_before_finished[-1].get('more_body', False) is False
            frames_before = _parse_sse_frames([
                m['body'] for m in sent_before_finished if m['type'] == 'http.response.body' and m.get('body')
            ])
            assert frames_before == [
                (
                    'error',
                    {
                        'kind': 'error',
                        'error_code': 'internal_error',
                        'detail': 'Internal server error.',
                    },
                ),
            ]
            assert 'SECRET-PRE-FINISHED-CRASH' not in repr(frames_before)

        gc.collect()
        gc.collect()

    leaked = [w for w in caught if issubclass(w.category, (ResourceWarning, RuntimeWarning))]
    assert not leaked, f'Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in leaked]}'
