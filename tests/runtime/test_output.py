"""Unit tests for response normalization, usage extraction, retry-observation handoff, and async postcondition timeouts in det_spine.runtime.output."""
import asyncio
import gc
import logging
import warnings
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import async_verifier
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models.function import FunctionModel

from det_spine import (
    AgentPolicy,
    Budget,
    BudgetLimits,
    IncompleteReason,
    Reply,
    TariffRates,
    Task,
    TerminationReason,
    Trace,
    TraceWriter,
)
from det_spine.domain import PostconditionSpec
from det_spine.runtime._internal import _PostconditionAbort, _TerminationAbort
from det_spine.runtime.deps import PydanticRunDeps
from det_spine.runtime.history import is_discarded_model_response, messages_to_canonical_history
from det_spine.runtime.instrumentation import InstrumentedModel
from det_spine.runtime.output import (
    ExtractedUsage,
    extract_response_usage,
    normalize_model_response,
    validate_output,
)

# ---------------------------------------------------------------------------
# normalize_model_response: finish_reason mapping and ThinkingPart ordering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('finish_reason', 'provider_details', 'expected_incomplete'),
    [
        ('length', None, IncompleteReason.MAX_OUTPUT_TOKENS),
        ('content_filter', None, IncompleteReason.CONTENT_FILTER),
        ('error', None, IncompleteReason.ERROR),
        (None, {'finish_reason': 'incomplete'}, IncompleteReason.UNKNOWN),
        ('stop', None, None),
        (None, None, None),
    ],
    ids=[
        'length',
        'content_filter',
        'error',
        'provider_incomplete',
        'stop',
        'none',
    ],
)
def test_normalize_model_response_maps_finish_reasons(
        finish_reason: Any,
        provider_details: dict[str, Any] | None,
        expected_incomplete: IncompleteReason | None,
) -> None:
    """normalize_model_response maps length, content_filter, error, and provider incomplete details consistently."""
    response = ModelResponse(
        parts=[TextPart(content='partial')],
        finish_reason=finish_reason,
        provider_details=provider_details,
    )

    _, cleaned_text, tool_calls, incomplete_reason = normalize_model_response(response)

    assert cleaned_text == 'partial'
    assert tool_calls == []
    assert incomplete_reason is expected_incomplete


def test_normalize_model_response_preserves_thinking_part_ordering() -> None:
    """TextPart is never inserted ahead of ThinkingPart, and relative part order is preserved."""
    thought = ThinkingPart(content='internal step')
    tool_call = ToolCallPart(tool_name='echo', args={'value': 'x'}, tool_call_id='c1')

    # (A) [ThinkingPart, TextPart, ToolCallPart] keeps ThinkingPart first
    resp_a = ModelResponse(parts=[thought, TextPart(content='<think>drop</think>hello'), tool_call])
    cleaned_a, text_a, _, _ = normalize_model_response(resp_a)
    assert text_a == 'hello'
    assert cleaned_a.parts == [thought, TextPart(content='hello'), tool_call]

    # (B) [ThinkingPart, ToolCallPart] does not inject an empty TextPart
    resp_b = ModelResponse(parts=[thought, tool_call])
    cleaned_b, text_b, _, _ = normalize_model_response(resp_b)
    assert text_b == ''
    assert cleaned_b.parts == [thought, tool_call]

    # (C) [ThinkingPart] appends empty TextPart after ThinkingPart
    resp_c = ModelResponse(parts=[thought])
    cleaned_c, text_c, _, _ = normalize_model_response(resp_c)
    assert text_c == ''
    assert cleaned_c.parts == [thought, TextPart(content='')]

    # (D) [TextPart, ThinkingPart, TextPart] merges text after ThinkingPart
    resp_d = ModelResponse(parts=[TextPart(content='part1 '), thought, TextPart(content='part2')])
    cleaned_d, text_d, _, _ = normalize_model_response(resp_d)
    assert text_d == 'part1 part2'
    assert cleaned_d.parts == [thought, TextPart(content='part1 part2')]

    # (E) [ToolCallPart, TextPart] preserves ToolCallPart before TextPart
    resp_e = ModelResponse(parts=[tool_call, TextPart(content='after tool')])
    cleaned_e, text_e, _, _ = normalize_model_response(resp_e)
    assert text_e == 'after tool'
    assert cleaned_e.parts == [tool_call, TextPart(content='after tool')]


def test_normalize_and_canonical_history_coerce_non_string_tool_call_fields() -> None:
    """Non-string tool_call_id and tool_name normalize to '' so Reply(...) constructs cleanly."""
    response = ModelResponse(
        parts=[
            ToolCallPart(tool_name=None, args={'value': 'a'}, tool_call_id=123),  # type: ignore[arg-type]
            ToolCallPart(tool_name=456, args={}, tool_call_id=None),  # type: ignore[arg-type]
        ],
    )

    _, _, tool_calls, _ = normalize_model_response(response)
    canonical = messages_to_canonical_history([response])

    expected = [
        {'id': '', 'name': '', 'arguments': {'value': 'a'}},
        {'id': '', 'name': '', 'arguments': {}},
    ]
    assert tool_calls == expected
    assert canonical == [{'role': 'assistant', 'content': None, 'tool_calls': expected}]

    reply = Reply(tool_calls=tool_calls)
    assert reply.tool_calls == expected


# ---------------------------------------------------------------------------
# extract_response_usage: details fallback, tariff delegation, strict_usage, and validation
# ---------------------------------------------------------------------------

def test_extract_response_usage_native_fields_and_details_fallback() -> None:
    """Native RequestUsage fields take precedence when non-zero; 0 or None falls back to usage.details, request/response tokens fall back, and cost delegates to TariffRates."""
    base_tariff = TariffRates(input_cost_per_million=1.0, output_cost_per_million=2.0)

    # (A) Native fields default to 0 while details carries real counts
    zero_native = ModelResponse(
        parts=[TextPart(content='ok')],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_read_tokens=0,
            cache_write_tokens=0,
            output_reasoning_tokens=0,
            details={
                'cached_tokens': 300,
                'cache_write_tokens': 150,
                'reasoning_tokens': 120,
            },
        ),  # type: ignore[arg-type]
    )
    extracted_zero = extract_response_usage(zero_native, tariff=base_tariff)
    assert extracted_zero.cached_tokens == 300
    assert extracted_zero.cache_write_tokens == 150
    assert extracted_zero.reasoning_tokens == 120

    # (B) Native fields are None and details uses Anthropic-style cache_creation_input_tokens
    none_native = ModelResponse(
        parts=[TextPart(content='ok')],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            details={
                'cached_tokens': 250,
                'cache_creation_input_tokens': 175,
                'reasoning_tokens': 90,
            },
        ),  # type: ignore[arg-type]
    )
    extracted_none = extract_response_usage(none_native, tariff=base_tariff)
    assert extracted_none.cached_tokens == 250
    assert extracted_none.cache_write_tokens == 175
    assert extracted_none.reasoning_tokens == 90

    # (C) Non-zero native fields win over conflicting details and cost delegates to tariff.calculate_cost
    tiered_tariff = TariffRates(
        input_cost_per_million=1.0,
        output_cost_per_million=4.0,
        cached_input_cost_per_million=0.1,
        cache_write_cost_per_million=1.25,
        reasoning_output_cost_per_million=8.0,
    )
    native_wins = ModelResponse(
        parts=[TextPart(content='ok')],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_read_tokens=400,
            cache_write_tokens=200,
            output_reasoning_tokens=100,
            details={
                'cached_tokens': 10,
                'cache_write_tokens': 20,
                'reasoning_tokens': 30,
            },
        ),  # type: ignore[arg-type]
    )
    extracted_native = extract_response_usage(native_wins, tariff=tiered_tariff)
    assert extracted_native == ExtractedUsage(
        in_tokens=1000,
        out_tokens=500,
        cached_tokens=400,
        cache_write_tokens=200,
        reasoning_tokens=100,
        cost=pytest.approx(
            tiered_tariff.calculate_cost(
                in_tokens=1000,
                out_tokens=500,
                cached_tokens=400,
                cache_write_tokens=200,
                reasoning_tokens=100,
            )
        ),
    )

    # (D) Legacy request_tokens / response_tokens attributes are used when input_tokens / output_tokens are absent
    legacy_resp = ModelResponse(
        parts=[TextPart(content='ok')],
        usage=SimpleNamespace(request_tokens=800, response_tokens=200, details={}),  # type: ignore[arg-type]
    )
    extracted_legacy = extract_response_usage(legacy_resp, tariff=base_tariff)
    assert extracted_legacy == ExtractedUsage(
        in_tokens=800,
        out_tokens=200,
        cached_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        cost=pytest.approx(base_tariff.calculate_cost(in_tokens=800, out_tokens=200)),
    )


@pytest.mark.parametrize(
    ('usage_obj', 'expected_in', 'expected_out'),
    [
        (None, 0, 0),
        (SimpleNamespace(input_tokens=None, output_tokens=None, details={}), 0, 0),
        (SimpleNamespace(input_tokens=10, output_tokens=None, details={}), 10, 0),
        (SimpleNamespace(input_tokens=None, output_tokens=5, details={}), 0, 5),
        (SimpleNamespace(input_tokens=0, output_tokens=0, details={}), 0, 0),
    ],
    ids=[
        'usage_none',
        'in_and_out_none',
        'out_none',
        'in_none',
        'in_and_out_zero',
    ],
)
def test_extract_response_usage_strict_usage_fails_closed_on_missing_or_zero_usage(
        usage_obj: Any,
        expected_in: int,
        expected_out: int,
) -> None:
    """strict_usage=True raises ValueError when usage is missing, partial, or (0, 0); strict_usage=False stays permissive."""
    tariff = TariffRates(input_cost_per_million=1.0, output_cost_per_million=2.0)
    response = SimpleNamespace(usage=usage_obj)

    permissive = extract_response_usage(response, tariff=tariff, strict_usage=False)  # type: ignore[arg-type]
    assert permissive.in_tokens == expected_in
    assert permissive.out_tokens == expected_out

    with pytest.raises(ValueError, match=r'strict_usage=True'):
        extract_response_usage(response, tariff=tariff, strict_usage=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ('in_tokens', 'out_tokens'),
    [
        (15, 0),
        (10, 5),
    ],
    ids=['empty_output_nonzero_input', 'normal_nonzero_usage'],
)
def test_extract_response_usage_strict_usage_accepts_valid_counts(in_tokens: int, out_tokens: int) -> None:
    """strict_usage=True accepts responses with valid integer counts including out_tokens=0 when in_tokens > 0."""
    tariff = TariffRates(input_cost_per_million=1.0, output_cost_per_million=2.0)
    response = ModelResponse(
        parts=[TextPart(content='')],
        usage=SimpleNamespace(input_tokens=in_tokens, output_tokens=out_tokens, details={}),  # type: ignore[arg-type]
    )

    extracted = extract_response_usage(response, tariff=tariff, strict_usage=True)
    assert extracted.in_tokens == in_tokens
    assert extracted.out_tokens == out_tokens


@pytest.mark.parametrize(
    'bad_usage',
    [
        SimpleNamespace(input_tokens=-1, output_tokens=0, details={}),
        SimpleNamespace(input_tokens=True, output_tokens=0, details={}),
        SimpleNamespace(input_tokens=False, output_tokens=0, details={}),
        SimpleNamespace(input_tokens=1.5, output_tokens=0, details={}),
        SimpleNamespace(input_tokens='10', output_tokens=0, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=-1, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=True, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_tokens=-1, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_tokens=True, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, cache_write_tokens=-1, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, cache_write_tokens=1.5, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, output_reasoning_tokens=-1, details={}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'cached_tokens': -1}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'cache_write_tokens': '5'}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'cache_creation_input_tokens': -2}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'reasoning_tokens': -1}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'reasoning_tokens': True}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'reasoning_tokens': False}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'reasoning_tokens': 2.5}),
        SimpleNamespace(input_tokens=0, output_tokens=0, details={'reasoning_tokens': '5'}),
    ],
    ids=[
        'in_neg',
        'in_true',
        'in_false',
        'in_float',
        'in_str',
        'out_neg',
        'out_true',
        'native_cache_read_neg',
        'native_cache_read_true',
        'native_cache_write_neg',
        'native_cache_write_float',
        'native_reasoning_neg',
        'details_cached_neg',
        'details_cache_write_str',
        'details_cache_creation_neg',
        'reasoning_neg',
        'reasoning_true',
        'reasoning_false',
        'reasoning_float',
        'reasoning_str',
    ],
)
def test_extract_response_usage_rejects_invalid_token_counts(bad_usage: Any) -> None:
    """extract_response_usage raises ValueError on negative, bool, or non-int token counts."""
    response = ModelResponse(parts=[TextPart(content='ok')], usage=bad_usage)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        extract_response_usage(
            response,
            tariff=TariffRates(
                input_cost_per_million=0.0,
                output_cost_per_million=0.0,
            ),
        )


@pytest.mark.parametrize(
    'bad_cost',
    [-0.01, float('nan'), float('inf'), float('-inf'), True, False, '0.1'],
    ids=['neg', 'nan', 'inf', 'neg_inf', 'bool_true', 'bool_false', 'str'],
)
def test_extract_response_usage_rejects_invalid_fallback_cost(bad_cost: Any) -> None:
    """Negative, non-finite, or non-numeric total_price from response.cost() raises ValueError instead of 0.0."""
    response = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, details={}),
        cost=lambda: SimpleNamespace(total_price=bad_cost),
    )

    with pytest.raises(ValueError, match='cost'):
        extract_response_usage(
            response,  # type: ignore[arg-type]
            tariff=None,
        )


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
    limits = BudgetLimits(max_steps=4, max_seconds=30.0, max_tokens=5000, max_cost=0.5)
    task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=limits,
    )
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, max_tool_calls_per_step=2)
    dummy_model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]),
        model_name='dummy',
    )

    with Trace(None) as trace:
        deps = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=Budget(limits=limits, steps=1),
            policy=policy,
        )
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
    limits = BudgetLimits(max_steps=10, max_seconds=30.0, max_tokens=10_000, max_cost=0.5)
    task = Task(
        system_prompt='You are a test agent.',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=limits,
    )
    policy = AgentPolicy(
        empty_limit=empty_limit,
        truncation_limit=truncation_limit,
        repeat_limit=3,
        finalize_on_max_steps=True,
    )
    dummy_model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content='ok')]),
        model_name='dummy',
    )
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

    with Trace(None) as trace:
        budget = Budget(limits=limits)
        deps = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
        )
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
# validate_output: async postcondition, nested timeouts, cancellation, stray coroutine
# ---------------------------------------------------------------------------

async def test_validate_output_async_preflight_budget_time_skips_verifier(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When budget.remaining_seconds() <= 0 before an async verifier runs, validate_output aborts with BUDGET_TIME without invoking it."""
    called = False

    async def _never_called(_answer: str) -> tuple[bool, str]:
        nonlocal called
        called = True
        return True, 'ok'

    monkeypatch.setattr(Budget, 'remaining_seconds', lambda self: 0.0)
    limits = BudgetLimits(max_steps=3, max_seconds=10.0, max_tokens=5000, max_cost=0.5)
    task = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=_never_called,
        budget_limits=limits,
    )

    with Trace(None) as trace:
        deps = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=Budget(limits=limits, steps=1),
            policy=AgentPolicy(empty_limit=2, repeat_limit=2),
        )
        with pytest.raises(_TerminationAbort) as exc_info:
            await validate_output(SimpleNamespace(deps=deps), 'candidate')  # type: ignore[arg-type]

    assert exc_info.value.reason is TerminationReason.BUDGET_TIME
    assert exc_info.value.answer is None
    assert called is False
    assert deps.progress.postcondition_attempts == 0


async def test_validate_output_async_three_way_timeout_classification(
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Nested asyncio.timeout scopes separate run budget expiry, spec.timeout_seconds expiry, and internal TimeoutError."""
    policy = AgentPolicy(empty_limit=2, repeat_limit=2)

    async def _hanging(_answer: str) -> tuple[bool, str]:
        await asyncio.sleep(5.0)
        return True, 'unreachable'

    async def _internal_timeout(_answer: str) -> tuple[bool, str]:
        raise TimeoutError('internal upstream timeout')

    # Path 1: overall run wall-clock budget expires (even with a larger spec.timeout_seconds)
    limits_short = BudgetLimits(max_steps=3, max_seconds=0.05, max_tokens=5000, max_cost=0.5)
    task_budget = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=PostconditionSpec(fn=_hanging, name='rule_budget', timeout_seconds=5.0),
        budget_limits=limits_short,
    )
    with Trace(trace_writer) as tr_budget:
        deps_budget = PydanticRunDeps.create(
            task=task_budget,
            trace=tr_budget,
            budget=Budget(limits=limits_short, steps=1),
            policy=policy,
        )
        with pytest.raises(_TerminationAbort) as exc_budget:
            await validate_output(SimpleNamespace(deps=deps_budget), 'candidate')  # type: ignore[arg-type]

    assert exc_budget.value.reason is TerminationReason.BUDGET_TIME
    assert exc_budget.value.answer is None
    assert deps_budget.progress.postcondition_attempts == 0
    recs_budget = tr_budget.records()
    assert any(r.get('kind') == 'budget_time' and r.get('message') == 'TimeoutError' for r in recs_budget)
    assert not any(r.get('kind') == 'postcondition_error' for r in recs_budget)

    # Path 2: individual spec.timeout_seconds expires while run budget remains alive
    limits_long = BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=5000, max_cost=0.5)
    task_spec = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=PostconditionSpec(fn=_hanging, name='rule_spec', timeout_seconds=0.04),
        budget_limits=limits_long,
    )
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as tr_spec:
            deps_spec = PydanticRunDeps.create(
                task=task_spec,
                trace=tr_spec,
                budget=Budget(limits=limits_long, steps=1),
                policy=policy,
            )
            with pytest.raises(_PostconditionAbort) as exc_spec:
                await validate_output(
                    SimpleNamespace(deps=deps_spec),  # type: ignore[arg-type]
                    '<think>hidden</think>candidate-spec',
                )

    assert exc_spec.value.answer == 'candidate-spec'
    assert deps_spec.progress.postcondition_attempts == 1
    assert any('Postcondition verification timed out.' in r.message for r in caplog.records)
    recs_spec = tr_spec.records()
    pc_spec_err = [r for r in recs_spec if r.get('kind') == 'postcondition_error']
    assert len(pc_spec_err) == 1
    assert pc_spec_err[0]['rule'] == 'rule_spec'
    assert pc_spec_err[0]['message'] == 'TimeoutError'
    assert not any(r.get('kind') == 'budget_time' for r in recs_spec)

    # Path 3: verifier raises its own internal TimeoutError before either timeout expires
    task_internal = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=PostconditionSpec(fn=_internal_timeout, name='rule_internal', timeout_seconds=5.0),
        budget_limits=limits_long,
    )
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as tr_internal:
            deps_internal = PydanticRunDeps.create(
                task=task_internal,
                trace=tr_internal,
                budget=Budget(limits=limits_long, steps=1),
                policy=policy,
            )
            with pytest.raises(_PostconditionAbort) as exc_internal:
                await validate_output(
                    SimpleNamespace(deps=deps_internal),  # type: ignore[arg-type]
                    'candidate-internal',
                )

    assert exc_internal.value.answer == 'candidate-internal'
    assert deps_internal.progress.postcondition_attempts == 1
    assert any('Postcondition verification failed.' in r.message for r in caplog.records)
    recs_internal = tr_internal.records()
    pc_internal_err = [r for r in recs_internal if r.get('kind') == 'postcondition_error']
    assert len(pc_internal_err) == 1
    assert pc_internal_err[0]['rule'] == 'rule_internal'
    assert pc_internal_err[0]['message'] == 'TimeoutError'
    assert not any(r.get('kind') == 'budget_time' for r in recs_internal)


async def test_validate_output_propagates_cancelled_error_and_closes_unexpected_sync_coroutine(
        trace_writer: TraceWriter,
) -> None:
    """External task cancellation propagates untouched, while a sync verifier returning a coroutine closes it cleanly."""
    limits = BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=5000, max_cost=0.5)
    policy = AgentPolicy(empty_limit=2, repeat_limit=2)

    entered = asyncio.Event()

    async def _blocking(_answer: str) -> tuple[bool, str]:
        entered.set()
        await asyncio.Event().wait()
        return True, 'unreachable'

    task_cancel = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=PostconditionSpec(fn=_blocking, name='rule_cancel', timeout_seconds=5.0),
        budget_limits=limits,
    )
    with Trace(None) as tr_cancel:
        deps_cancel = PydanticRunDeps.create(
            task=task_cancel,
            trace=tr_cancel,
            budget=Budget(limits=limits, steps=1),
            policy=policy,
        )
        run_task = asyncio.create_task(
            validate_output(SimpleNamespace(deps=deps_cancel), 'candidate')  # type: ignore[arg-type]
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    def _sneaky_sync(answer: str):
        return async_verifier(answer)

    task_sneaky = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=_sneaky_sync,  # type: ignore[arg-type]
        postcondition_name='sneaky_rule',
        budget_limits=limits,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with Trace(trace_writer) as tr_sneaky:
            deps_sneaky = PydanticRunDeps.create(
                task=task_sneaky,
                trace=tr_sneaky,
                budget=Budget(limits=limits, steps=1),
                policy=policy,
            )
            with pytest.raises(_PostconditionAbort) as exc_sneaky:
                await validate_output(SimpleNamespace(deps=deps_sneaky), 'candidate-sneaky')  # type: ignore[arg-type]
        gc.collect()
        gc.collect()

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert exc_sneaky.value.answer == 'candidate-sneaky'
    recs = tr_sneaky.records()
    pc_err = [r for r in recs if r.get('kind') == 'postcondition_error']
    assert len(pc_err) == 1
    assert pc_err[0]['rule'] == 'sneaky_rule'
    assert pc_err[0]['message'] == 'TypeError'
