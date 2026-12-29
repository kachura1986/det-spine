"""Unit tests for InstrumentedModel._prepare_step_context and _handle_no_progress in det_spine.runtime.instrumentation."""
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import make_budget_limits, make_run_deps, make_task, make_text_model, user_req
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentPolicy,
    Budget,
    IncompleteReason,
    Reply,
    TerminationReason,
    Trace,
    TraceWriter,
)
from det_spine.runtime._internal import _TerminationAbort
from det_spine.runtime.deps import LLMRunConfig
from det_spine.runtime.history import is_discarded_model_response
from det_spine.runtime.instrumentation import InstrumentedModel
from det_spine.runtime.output import validate_output

# ---------------------------------------------------------------------------
# _prepare_step_context: pre-flight cost exhaustion with tariff=None
# ---------------------------------------------------------------------------


def test_prepare_step_context_rejects_exhausted_cost_budget_with_none_tariff(
        trace_writer: TraceWriter,
) -> None:
    """_prepare_step_context aborts with BUDGET_COST and preflight_cost trace when remaining_cost <= 0 even with tariff=None."""
    limits = make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=10_000, max_cost=0.05)
    task = make_task(
        initial_messages=[{'role': 'user', 'content': 'ping'}],
        budget_limits=limits,
    )
    exhausted_budget = Budget(limits=limits, cost=0.05)
    base_model = make_text_model('never reached', model_name='fake-never')

    with Trace(trace_writer) as tr:
        deps, _ = make_run_deps(
            task=task,
            trace=tr,
            budget=exhausted_budget,
            policy=AgentPolicy(empty_limit=2, repeat_limit=2),
            llm=LLMRunConfig(tariff=None),
        )
        instrumented = InstrumentedModel(base_model, deps)
        with pytest.raises(_TerminationAbort) as exc_info:
            instrumented._prepare_step_context([user_req('ping')])

    assert trace_writer.flush()
    records = tr.records()
    assert exc_info.value.reason is TerminationReason.BUDGET_COST
    assert any(r.get('kind') == 'preflight_cost' and r.get('message') == 'budget_cost' for r in records)


# ---------------------------------------------------------------------------
# _handle_no_progress -> pending_retry_observation -> validate_output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('reply', 'tool_calls', 'expected_observation'),
    [
        (
                Reply(text='partial draft', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS, reasoning_tokens=0),
                [],
                (
                        '[observation] Previous response was truncated at max_output_tokens and discarded. '
                        'Rewrite the complete response much more concisely, or issue fewer/smaller tool calls.'
                ),
        ),
        (
                Reply(text='   ', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS, reasoning_tokens=128),
                [],
                (
                        '[observation] Previous response was truncated at max_output_tokens and discarded. '
                        'Rewrite the complete response much more concisely, or issue fewer/smaller tool calls. '
                        'Keep internal reasoning brief so tokens remain for the final response.'
                ),
        ),
        (
                Reply(text='partial', incomplete_reason=IncompleteReason.UNKNOWN),
                [],
                (
                        '[observation] Previous response was incomplete (unknown) and discarded. '
                        'Provide a complete, concise final answer or choose a tool.'
                ),
        ),
        (
                Reply(text='fragment', incomplete_reason=IncompleteReason.ERROR),
                [],
                (
                        '[observation] Previous response was incomplete (error) and discarded. '
                        'Provide a complete, concise final answer or choose a tool.'
                ),
        ),
        (
                Reply(text=''),
                [
                    {'id': 'c1', 'name': 'echo', 'arguments': {}},
                    {'id': 'c2', 'name': 'echo', 'arguments': {}},
                    {'id': 'c3', 'name': 'echo', 'arguments': {}},
                ],
                '[observation] Too many tool calls in one step (3 > 2). Issue at most 2 tool calls per step.',
        ),
        (
                Reply(text='   '),
                [],
                '[observation] Empty response. Choose a tool or provide a final answer.',
        ),
    ],
    ids=[
        'max_output_tokens_with_text',
        'max_output_tokens_reasoning_only',
        'incomplete_unknown',
        'incomplete_error',
        'tool_fanout_exceeded',
        'empty_reply',
    ],
)
async def test_handle_no_progress_handoff_via_pending_retry_observation_to_validate_output(
        reply: Reply,
        tool_calls: list[dict[str, Any]],
        expected_observation: str,
) -> None:
    """_handle_no_progress formats pending_retry_observation and validate_output raises ModelRetry then clears it."""
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, max_tool_calls_per_step=2)
    dummy_model = make_text_model('ok', model_name='dummy', repeat_last=True)
    deps, trace = make_run_deps(policy=policy, max_steps=4, max_tokens=5000, steps=1)

    with trace:
        instrumented = InstrumentedModel(dummy_model, deps)
        discarded = instrumented._handle_no_progress(
            ModelResponse(parts=[TextPart(content='raw')]),
            reply,
            tool_calls,  # type: ignore[arg-type]
        )

        assert discarded is not None
        assert is_discarded_model_response(discarded) is True
        if reply.incomplete_reason is IncompleteReason.MAX_OUTPUT_TOKENS:
            assert deps.progress.consecutive_no_progress_steps == 0
            assert deps.progress.truncation_steps_since_progress == 1
        else:
            assert deps.progress.consecutive_no_progress_steps == 1
            assert deps.progress.truncation_steps_since_progress == 0
        assert deps.progress.pending_retry_observation == expected_observation

        with pytest.raises(ModelRetry) as exc_info:
            await validate_output(SimpleNamespace(deps=deps), '__det_spine_discarded__')  # type: ignore[arg-type]

        assert exc_info.value.message == expected_observation
        assert deps.progress.pending_retry_observation is None

        # A subsequent valid reply resets no-progress tracking and clears any stale pending observation
        deps.progress.pending_retry_observation = 'stale'
        assert instrumented._handle_no_progress(
            ModelResponse(parts=[TextPart(content='valid answer')]),
            Reply(text='valid answer'),
            [],
        ) is None
        assert deps.progress.consecutive_no_progress_steps == 0
        assert deps.progress.truncation_steps_since_progress == 0
        assert deps.progress.pending_retry_observation is None


@pytest.mark.parametrize('empty_limit', [1, 2], ids=['empty_1', 'empty_2'])
@pytest.mark.parametrize('truncation_limit', [0, 1, 3], ids=['trunc_0', 'trunc_1', 'trunc_3'])
@pytest.mark.parametrize('order', ['empty_then_trunc', 'trunc_then_empty'])
def test_handle_no_progress_mixed_empty_and_truncation_series_use_independent_counters(
        empty_limit: int,
        truncation_limit: int,
        order: str,
) -> None:
    """Mixed empty*N + trunc*M and trunc*M + empty*N series keep empty_limit and truncation_limit counters independent."""
    policy = AgentPolicy(
        empty_limit=empty_limit,
        truncation_limit=truncation_limit,
        repeat_limit=3,
        finalize_on_max_steps=True,
    )
    dummy_model = make_text_model('ok', model_name='dummy', repeat_last=True)
    raw_response = ModelResponse(parts=[TextPart(content='raw')])
    empty_reply = Reply(text='   ')
    trunc_reply = Reply(text='partial draft', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS)

    if order == 'empty_then_trunc':
        replies = [empty_reply] * empty_limit + [trunc_reply] * (truncation_limit + 1)
        expected_reason = TerminationReason.OUTPUT_TRUNCATED
    else:
        replies = [trunc_reply] * truncation_limit + [empty_reply] * (empty_limit + 1)
        expected_reason = TerminationReason.NO_PROGRESS

    expected_steps = empty_limit + truncation_limit + 1
    deps, trace = make_run_deps(policy=policy, max_steps=10)
    budget = deps.budget

    with trace:
        instrumented = InstrumentedModel(dummy_model, deps)

        for idx, reply in enumerate(replies[:-1], start=1):
            budget.steps = idx
            discarded = instrumented._handle_no_progress(raw_response, reply, [])
            assert discarded is not None
            assert is_discarded_model_response(discarded) is True

        budget.steps = expected_steps
        with pytest.raises(_TerminationAbort) as exc_info:
            instrumented._handle_no_progress(raw_response, replies[-1], [])

    assert exc_info.value.reason is expected_reason
    assert budget.steps == expected_steps


# ---------------------------------------------------------------------------
# progress.last_parsed_data reset guards across instrumentation branches
# ---------------------------------------------------------------------------

_STALE_PARSED_DATA: dict[str, Any] = {'stale': 'value'}


@pytest.mark.parametrize(
    ('reply', 'tool_calls'),
    [
        (
                Reply(text='partial draft', incomplete_reason=IncompleteReason.MAX_OUTPUT_TOKENS),
                [],
        ),
        (
                Reply(text='partial', incomplete_reason=IncompleteReason.UNKNOWN),
                [],
        ),
        (
                Reply(text=''),
                [
                    {'id': 'c1', 'name': 'echo', 'arguments': {}},
                    {'id': 'c2', 'name': 'echo', 'arguments': {}},
                    {'id': 'c3', 'name': 'echo', 'arguments': {}},
                ],
        ),
        (
                Reply(text='   '),
                [],
        ),
    ],
    ids=['incomplete_truncated', 'incomplete_unknown', 'tool_fanout_exceeded', 'empty_reply'],
)
def test_handle_no_progress_clears_last_parsed_data(
        reply: Reply,
        tool_calls: list[dict[str, Any]],
) -> None:
    """Every discarded-reply branch of _handle_no_progress clears a stale progress.last_parsed_data."""
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, max_tool_calls_per_step=2)
    dummy_model = make_text_model('ok', model_name='dummy', repeat_last=True)
    deps, trace = make_run_deps(policy=policy, max_steps=4, max_tokens=5000, steps=1)
    deps.progress.last_parsed_data = dict(_STALE_PARSED_DATA)

    with trace:
        instrumented = InstrumentedModel(dummy_model, deps)
        discarded = instrumented._handle_no_progress(
            ModelResponse(parts=[TextPart(content='raw')]),
            reply,
            tool_calls,  # type: ignore[arg-type]
        )

    assert discarded is not None
    assert deps.progress.last_parsed_data is None


def _static_response_model(response: ModelResponse) -> FunctionModel:
    """Build a FunctionModel always returning the given response."""

    async def _handler(messages: list[Any], info: AgentInfo) -> ModelResponse:
        del messages, info
        return response

    return FunctionModel(_handler, model_name='static')


async def test_request_clears_last_parsed_data_on_text_and_tool_call_replies() -> None:
    """request() clears a stale progress.last_parsed_data on both plain-text and tool-call replies."""
    policy = AgentPolicy(empty_limit=2, repeat_limit=3)
    params = ModelRequestParameters(function_tools=[], allow_text_output=True)

    # (A) Plain text reply
    deps_text, trace_text = make_run_deps(policy=policy, max_steps=4, max_tokens=5000, steps=0)
    deps_text.progress.last_parsed_data = dict(_STALE_PARSED_DATA)
    instrumented_text = InstrumentedModel(
        _static_response_model(
            ModelResponse(
                parts=[TextPart(content='final answer')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        ),
        deps_text,
    )
    with trace_text:
        await instrumented_text.request([user_req('hi')], None, params)
    assert deps_text.progress.last_parsed_data is None

    # (B) Tool-call reply (unregistered tool name exercises the audit path without aborting)
    deps_tool, trace_tool = make_run_deps(policy=policy, max_steps=4, max_tokens=5000, steps=0)
    deps_tool.progress.last_parsed_data = dict(_STALE_PARSED_DATA)
    instrumented_tool = InstrumentedModel(
        _static_response_model(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='ghost_tool',
                        args={'value': 'x'},
                        tool_call_id='call_1',
                    )
                ],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        ),
        deps_tool,
    )
    with trace_tool:
        await instrumented_tool.request([user_req('hi')], None, params)
    assert deps_tool.progress.last_parsed_data is None


async def test_request_clears_last_parsed_data_on_malformed_envelope_and_budget_exceeded() -> None:
    """request() clears a stale progress.last_parsed_data on malformed tool envelopes and post-step budget overruns."""
    policy = AgentPolicy(empty_limit=2, repeat_limit=3)
    params = ModelRequestParameters(function_tools=[], allow_text_output=True)

    # (A) Malformed tool-call envelope -> LLM_ERROR abort after clearing last_parsed_data
    deps_bad, trace_bad = make_run_deps(policy=policy, max_steps=4, max_tokens=5000, steps=0)
    deps_bad.progress.last_parsed_data = dict(_STALE_PARSED_DATA)
    instrumented_bad = InstrumentedModel(
        _static_response_model(
            ModelResponse(
                parts=[ToolCallPart(tool_name='', args={}, tool_call_id='')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )
        ),
        deps_bad,
    )
    with trace_bad:
        with pytest.raises(_TerminationAbort) as exc_bad:
            await instrumented_bad.request([user_req('hi')], None, params)
    assert exc_bad.value.reason is TerminationReason.LLM_ERROR
    assert deps_bad.progress.last_parsed_data is None

    # (B) Post-step token budget overrun -> BUDGET_TOKENS abort after clearing last_parsed_data
    task_heavy = make_task(
        budget_limits=make_budget_limits(max_steps=3, max_seconds=30.0, max_tokens=500, max_cost=0.5),
    )
    deps_heavy, trace_heavy = make_run_deps(task=task_heavy, policy=policy, steps=0)
    deps_heavy.progress.last_parsed_data = dict(_STALE_PARSED_DATA)
    instrumented_heavy = InstrumentedModel(
        _static_response_model(
            ModelResponse(
                parts=[TextPart(content='heavy answer')],
                usage=RequestUsage(input_tokens=400, output_tokens=200),
            )
        ),
        deps_heavy,
    )
    with trace_heavy:
        with pytest.raises(_TerminationAbort) as exc_heavy:
            await instrumented_heavy.request([user_req('hi')], None, params)
    assert exc_heavy.value.reason is TerminationReason.BUDGET_TOKENS
    assert deps_heavy.progress.last_parsed_data is None
