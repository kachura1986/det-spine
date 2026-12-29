"""Unit tests for response normalization, usage extraction, and output validation in det_spine.runtime.output."""
import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from _testing import (
    RecordingEventSink,
    assert_no_resource_warnings,
    async_verifier,
    make_budget_limits,
    make_run_deps,
    make_task,
)
from pydantic import BaseModel, field_validator, model_serializer
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)

from det_spine import (
    Budget,
    IncompleteReason,
    Reply,
    TariffRates,
    TerminationReason,
    Trace,
    TraceWriter,
)
from det_spine._context import bind_run_id
from det_spine.domain import PostconditionSpec
from det_spine.runtime._internal import _PostconditionAbort, _TerminationAbort
from det_spine.runtime.history import messages_to_canonical_history
from det_spine.runtime.instrumentation import (
    _DISCARDED_RESPONSE_SENTINEL,
    _discarded_model_response,
)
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

_BASE_TARIFF = TariffRates(input_cost_per_million=1.0, output_cost_per_million=2.0)
_TIERED_TARIFF = TariffRates(
    input_cost_per_million=1.0,
    output_cost_per_million=4.0,
    cached_input_cost_per_million=0.1,
    cache_write_cost_per_million=1.25,
    reasoning_output_cost_per_million=8.0,
)


@pytest.mark.parametrize(
    ('usage_obj', 'tariff', 'expected_counts'),
    [
        (
                SimpleNamespace(
                    input_tokens=1000,
                    output_tokens=500,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    output_reasoning_tokens=0,
                    details={'cached_tokens': 300, 'cache_write_tokens': 150, 'reasoning_tokens': 120},
                ),
                _BASE_TARIFF,
                (1000, 500, 300, 150, 120),
        ),
        (
                SimpleNamespace(
                    input_tokens=1000,
                    output_tokens=500,
                    details={'cached_tokens': 250, 'cache_creation_input_tokens': 175, 'reasoning_tokens': 90},
                ),
                _BASE_TARIFF,
                (1000, 500, 250, 175, 90),
        ),
        (
                SimpleNamespace(
                    input_tokens=1000,
                    output_tokens=500,
                    cache_read_tokens=400,
                    cache_write_tokens=200,
                    output_reasoning_tokens=100,
                    details={'cached_tokens': 10, 'cache_write_tokens': 20, 'reasoning_tokens': 30},
                ),
                _TIERED_TARIFF,
                (1000, 500, 400, 200, 100),
        ),
        (
                SimpleNamespace(request_tokens=800, response_tokens=200, details={}),
                _BASE_TARIFF,
                (800, 200, 0, 0, 0),
        ),
    ],
    ids=[
        'zero_native_falls_back_to_details',
        'none_native_anthropic_cache_creation',
        'native_nonzero_wins_over_details',
        'legacy_request_response_tokens',
    ],
)
def test_extract_response_usage_native_fields_and_details_fallback(
        usage_obj: SimpleNamespace,
        tariff: TariffRates,
        expected_counts: tuple[int, int, int, int, int],
) -> None:
    """Native RequestUsage fields win when non-zero; 0/None fall back to usage.details, legacy request/response tokens work, and cost delegates to TariffRates."""
    response = ModelResponse(parts=[TextPart(content='ok')], usage=usage_obj)  # type: ignore[arg-type]
    in_tok, out_tok, cached_tok, cache_write_tok, reasoning_tok = expected_counts

    extracted = extract_response_usage(response, tariff=tariff)

    assert extracted == ExtractedUsage(
        in_tokens=in_tok,
        out_tokens=out_tok,
        cached_tokens=cached_tok,
        cache_write_tokens=cache_write_tok,
        reasoning_tokens=reasoning_tok,
        cost=pytest.approx(
            tariff.calculate_cost(
                in_tokens=in_tok,
                out_tokens=out_tok,
                cached_tokens=cached_tok,
                cache_write_tokens=cache_write_tok,
                reasoning_tokens=reasoning_tok,
            )
        ),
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


def test_extract_response_usage_fallback_cost_exception_logs_debug_and_lookup_error_stays_silent(
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Unexpected response.cost() exception logs at DEBUG with exc_info and run_id, while LookupError stays silent."""
    usage_obj = SimpleNamespace(input_tokens=10, output_tokens=5, details={})

    # (A) LookupError (unknown model in genai-prices) silently falls back to cost=0.0
    lookup_response = SimpleNamespace(
        usage=usage_obj,
        cost=lambda: (_ for _ in ()).throw(LookupError('unknown model')),
    )
    with bind_run_id('run-cost-lookup'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.runtime.output'):
            lookup_extracted = extract_response_usage(lookup_response, tariff=None)  # type: ignore[arg-type]

    assert lookup_extracted.cost == 0.0
    assert caplog.records == []

    # (B) Unexpected exception from response.cost() falls back to cost=0.0 and logs DEBUG with exc_info
    unexpected_response = SimpleNamespace(
        usage=usage_obj,
        cost=lambda: (_ for _ in ()).throw(RuntimeError('pricing table broken')),
    )
    with bind_run_id('run-cost-unexpected'):
        with caplog.at_level(logging.DEBUG, logger='det_spine.runtime.output'):
            unexpected_extracted = extract_response_usage(unexpected_response, tariff=None)  # type: ignore[arg-type]

    assert unexpected_extracted.cost == 0.0
    assert len(caplog.records) == 1
    rec = caplog.records[0]
    assert rec.levelno == logging.DEBUG
    assert 'Failed to compute fallback model cost via response.cost().' in rec.message
    assert rec.run_id == 'run-cost-unexpected'
    assert rec.exc_info is not None
    assert rec.exc_info[0] is RuntimeError
    assert str(rec.exc_info[1]) == 'pricing table broken'


# ---------------------------------------------------------------------------
# validate_output: discarded-placeholder guard, async postcondition, nested timeouts, cancellation
# ---------------------------------------------------------------------------


async def test_validate_output_blocks_leaked_discarded_placeholder_but_allows_literal_sentinel_text(
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """validate_output fails closed on a discarded placeholder without pending_retry_observation, while accepting literal sentinel text from a normal response."""
    # (A) Synthetic discarded placeholder without pending_retry_observation -> LLM_ERROR + trace + ERROR log
    discarded_msg = _discarded_model_response(ModelResponse(parts=[TextPart(content='raw')]))
    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as trace_leak:
            deps_leak, _ = make_run_deps(trace=trace_leak, steps=1)
            assert deps_leak.progress.pending_retry_observation is None
            with pytest.raises(_TerminationAbort) as exc_info:
                await validate_output(
                    SimpleNamespace(deps=deps_leak, messages=[discarded_msg]),  # type: ignore[arg-type]
                    _DISCARDED_RESPONSE_SENTINEL,
                )

    assert exc_info.value.reason is TerminationReason.LLM_ERROR
    assert exc_info.value.answer is None
    assert any(
        getattr(r, 'error_code', None) == 'discarded_response_leak' and r.levelno == logging.ERROR
        for r in caplog.records
    )
    assert any(
        r.get('t') == 'error' and r.get('kind') == 'llm_error' and r.get('message') == 'discarded_response_leak'
        for r in trace_leak.records()
    )

    # (B) Legitimate / adversarial model response containing literal '__det_spine_discarded__' without discarded metadata passes through
    caplog.clear()
    normal_msg = ModelResponse(parts=[TextPart(content=_DISCARDED_RESPONSE_SENTINEL)])
    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as trace_ok:
            deps_ok, _ = make_run_deps(trace=trace_ok, steps=1)
            result = await validate_output(
                SimpleNamespace(deps=deps_ok, messages=[normal_msg]),  # type: ignore[arg-type]
                _DISCARDED_RESPONSE_SENTINEL,
            )

    assert result == _DISCARDED_RESPONSE_SENTINEL
    assert [r for r in caplog.records if getattr(r, 'error_code', None) == 'discarded_response_leak'] == []
    assert not any(r.get('message') == 'discarded_response_leak' for r in trace_ok.records())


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
    task = make_task(
        system_prompt='sys',
        postcondition=_never_called,
        budget_limits=make_budget_limits(max_steps=3, max_seconds=10.0, max_tokens=5000),
    )
    deps, trace = make_run_deps(task=task, steps=1, empty_limit=2, repeat_limit=2)

    with trace:
        with pytest.raises(_TerminationAbort) as exc_info:
            await validate_output(SimpleNamespace(deps=deps), 'candidate')  # type: ignore[arg-type]

    assert exc_info.value.reason is TerminationReason.BUDGET_TIME
    assert exc_info.value.answer is None
    assert called is False
    assert deps.progress.postcondition_attempts == 0


async def _hanging_verifier(_answer: str) -> tuple[bool, str]:
    await asyncio.sleep(5.0)
    return True, 'unreachable'


async def _internal_timeout_verifier(_answer: str) -> tuple[bool, str]:
    raise TimeoutError('internal upstream timeout')


@pytest.mark.parametrize(
    ('case', 'verifier_fn', 'max_seconds', 'rule_name', 'spec_timeout', 'candidate', 'expected_answer', 'expected_log'),
    [
        ('budget_time', _hanging_verifier, 0.05, 'rule_budget', 5.0, 'candidate', None, None),
        (
                'spec_timeout',
                _hanging_verifier,
                30.0,
                'rule_spec',
                0.04,
                '<think>hidden</think>candidate-spec',
                'candidate-spec',
                'Postcondition verification timed out.',
        ),
        (
                'internal_timeout',
                _internal_timeout_verifier,
                30.0,
                'rule_internal',
                5.0,
                'candidate-internal',
                'candidate-internal',
                'Postcondition verification failed.',
        ),
    ],
    ids=['budget_time', 'spec_timeout', 'internal_timeout'],
)
async def test_validate_output_async_three_way_timeout_classification(
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
        case: str,
        verifier_fn: Any,
        max_seconds: float,
        rule_name: str,
        spec_timeout: float,
        candidate: str,
        expected_answer: str | None,
        expected_log: str | None,
) -> None:
    """Nested asyncio.timeout scopes separate run budget expiry, spec.timeout_seconds expiry, and internal TimeoutError."""
    task = make_task(
        system_prompt='sys',
        postcondition=PostconditionSpec(fn=verifier_fn, name=rule_name, timeout_seconds=spec_timeout),
        budget_limits=make_budget_limits(max_steps=3, max_seconds=max_seconds, max_tokens=5000),
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as trace:
            deps, _ = make_run_deps(task=task, trace=trace, steps=1, empty_limit=2, repeat_limit=2)
            if case == 'budget_time':
                with pytest.raises(_TerminationAbort) as exc_budget:
                    await validate_output(SimpleNamespace(deps=deps), candidate)  # type: ignore[arg-type]
                assert exc_budget.value.reason is TerminationReason.BUDGET_TIME
                assert exc_budget.value.answer is None
            else:
                with pytest.raises(_PostconditionAbort) as exc_pc:
                    await validate_output(SimpleNamespace(deps=deps), candidate)  # type: ignore[arg-type]
                assert exc_pc.value.answer == expected_answer

    records = trace.records()
    if case == 'budget_time':
        assert deps.progress.postcondition_attempts == 0
        assert any(r.get('kind') == 'budget_time' and r.get('message') == 'TimeoutError' for r in records)
        assert not any(r.get('kind') == 'postcondition_error' for r in records)
    else:
        assert deps.progress.postcondition_attempts == 1
        assert expected_log is not None and any(expected_log in r.message for r in caplog.records)
        pc_errors = [r for r in records if r.get('kind') == 'postcondition_error']
        assert len(pc_errors) == 1
        assert pc_errors[0]['rule'] == rule_name
        assert pc_errors[0]['message'] == 'TimeoutError'
        assert not any(r.get('kind') == 'budget_time' for r in records)


async def test_validate_output_propagates_cancelled_error_and_closes_unexpected_sync_coroutine(
        trace_writer: TraceWriter,
) -> None:
    """External task cancellation propagates untouched, while a sync verifier returning a coroutine closes it cleanly."""
    limits = make_budget_limits(max_steps=3, max_tokens=5000)
    entered = asyncio.Event()

    async def _blocking(_answer: str) -> tuple[bool, str]:
        entered.set()
        await asyncio.Event().wait()
        return True, 'unreachable'

    task_cancel = make_task(
        system_prompt='sys',
        postcondition=PostconditionSpec(fn=_blocking, name='rule_cancel', timeout_seconds=5.0),
        budget_limits=limits,
    )
    deps_cancel, tr_cancel = make_run_deps(task=task_cancel, steps=1, empty_limit=2, repeat_limit=2)
    with tr_cancel:
        run_task = asyncio.create_task(
            validate_output(SimpleNamespace(deps=deps_cancel), 'candidate')  # type: ignore[arg-type]
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    def _sneaky_sync(answer: str):
        return async_verifier(answer)

    task_sneaky = make_task(
        system_prompt='sys',
        postcondition=_sneaky_sync,  # type: ignore[arg-type]
        postcondition_name='sneaky_rule',
        budget_limits=limits,
    )
    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with Trace(trace_writer) as tr_sneaky:
            deps_sneaky, _ = make_run_deps(task=task_sneaky, trace=tr_sneaky, steps=1, empty_limit=2, repeat_limit=2)
            with pytest.raises(_PostconditionAbort) as exc_sneaky:
                await validate_output(SimpleNamespace(deps=deps_sneaky), 'candidate-sneaky')  # type: ignore[arg-type]

    assert exc_sneaky.value.answer == 'candidate-sneaky'
    recs = tr_sneaky.records()
    pc_err = [r for r in recs if r.get('kind') == 'postcondition_error']
    assert len(pc_err) == 1
    assert pc_err[0]['rule'] == 'sneaky_rule'
    assert pc_err[0]['message'] == 'TypeError'


# ---------------------------------------------------------------------------
# validate_output: output_schema stage (structured output)
# ---------------------------------------------------------------------------

class _OutputProbeSchema(BaseModel):
    intent: str
    priority: str = 'medium'
    reason: str = 'ok'


async def test_validate_output_schema_success_canonicalizes_and_stores_last_parsed_data(
        trace_writer: TraceWriter,
) -> None:
    """A valid JSON answer is canonicalized (sorted keys), returned as candidate, stored in last_parsed_data, and traced under 'output_schema:<name>'."""
    task = make_task(
        output_schema=_OutputProbeSchema,
        output_schema_name='classification',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(task=task, trace=trace, steps=1, empty_limit=2, repeat_limit=2)
        deps.progress.last_parsed_data = {'stale': 'value'}
        result = await validate_output(
            SimpleNamespace(deps=deps),  # type: ignore[arg-type]
            '{"reason": "ok", "intent": "support", "priority": "high"}',
        )

    assert result == '{"intent": "support", "priority": "high", "reason": "ok"}'
    assert deps.progress.last_parsed_data == {
        'intent': 'support',
        'priority': 'high',
        'reason': 'ok',
    }
    assert deps.progress.postcondition_attempts == 1

    pc_recs = [r for r in trace.records() if r.get('t') == 'postcondition']
    assert len(pc_recs) == 1
    assert pc_recs[0]['rule'] == 'output_schema:classification'
    assert pc_recs[0]['status'] == 'passed'
    assert pc_recs[0]['attempt'] == 1


async def test_validate_output_schema_failure_raises_model_retry_and_keeps_last_parsed_data_none(
        trace_writer: TraceWriter,
) -> None:
    """An answer violating output_schema raises ModelRetry with 'Output schema not satisfied' and never populates last_parsed_data."""
    task = make_task(
        output_schema=_OutputProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(task=task, trace=trace, steps=1, empty_limit=2, repeat_limit=2)
        with pytest.raises(ModelRetry) as exc_info:
            await validate_output(SimpleNamespace(deps=deps), 'plain prose answer')  # type: ignore[arg-type]

    assert 'Output schema not satisfied' in exc_info.value.message
    assert deps.progress.last_parsed_data is None
    assert deps.progress.postcondition_attempts == 1

    pc_recs = [r for r in trace.records() if r.get('t') == 'postcondition']
    assert len(pc_recs) == 1
    # Without output_schema_name the rule falls back to the schema class name.
    assert pc_recs[0]['rule'] == 'output_schema:_OutputProbeSchema'
    assert pc_recs[0]['status'] == 'failed'


async def test_validate_output_schema_and_postcondition_share_single_attempt(
        trace_writer: TraceWriter,
) -> None:
    """output_schema + postcondition run in one step attempt: postcondition receives canonical JSON and postcondition_attempts increments once."""
    seen_answers: list[str] = []

    def _verifier(answer: str) -> tuple[bool, str]:
        seen_answers.append(answer)
        return '"intent": "support"' in answer, 'must contain intent'

    task = make_task(
        output_schema=_OutputProbeSchema,
        output_schema_name='classification',
        postcondition=_verifier,
        postcondition_name='json_rule',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(task=task, trace=trace, steps=1, empty_limit=2, repeat_limit=2)
        result = await validate_output(
            SimpleNamespace(deps=deps),  # type: ignore[arg-type]
            '{"intent": "support", "priority": "low"}',
        )

    assert result == '{"intent": "support", "priority": "low", "reason": "ok"}'
    assert seen_answers == ['{"intent": "support", "priority": "low", "reason": "ok"}']
    assert deps.progress.postcondition_attempts == 1
    assert deps.progress.last_parsed_data == {
        'intent': 'support',
        'priority': 'low',
        'reason': 'ok',
    }

    pc_recs = [r for r in trace.records() if r.get('t') == 'postcondition']
    assert [(r['rule'], r['status']) for r in pc_recs] == [
        ('output_schema:classification', 'passed'),
        ('json_rule', 'passed'),
    ]


async def test_validate_output_schema_passes_but_postcondition_fails_keeps_data_none(
        trace_writer: TraceWriter,
) -> None:
    """When output_schema passes but postcondition returns (False, ...), ModelRetry is raised, last_parsed_data stays None, attempts == 1, and trace records schema 'passed' + rule 'failed'."""

    def _verifier(_answer: str) -> tuple[bool, str]:
        return False, 'business rule failed'

    task = make_task(
        output_schema=_OutputProbeSchema,
        output_schema_name='classification',
        postcondition=_verifier,
        postcondition_name='business_rule',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    with Trace(trace_writer) as trace:
        deps, _ = make_run_deps(task=task, trace=trace, steps=1, empty_limit=2, repeat_limit=2)
        with pytest.raises(ModelRetry) as exc_info:
            await validate_output(
                SimpleNamespace(deps=deps),  # type: ignore[arg-type]
                '{"intent": "support", "priority": "low"}',
            )

    assert 'Postcondition not satisfied' in exc_info.value.message
    assert 'business rule failed' in exc_info.value.message
    assert deps.progress.last_parsed_data is None
    assert deps.progress.postcondition_attempts == 1

    pc_recs = [r for r in trace.records() if r.get('t') == 'postcondition']
    assert [(r['rule'], r['status'], r['attempt'], r['retries']) for r in pc_recs] == [
        ('output_schema:classification', 'passed', 1, 0),
        ('business_rule', 'failed', 1, 0),
    ]


async def test_validate_output_schema_failure_skips_postcondition_and_resets_last_parsed_data() -> None:
    """When output_schema fails, the postcondition is not invoked and a stale last_parsed_data is cleared."""
    called = False

    def _verifier(_answer: str) -> tuple[bool, str]:
        nonlocal called
        called = True
        return True, 'ok'

    task = make_task(
        output_schema=_OutputProbeSchema,
        postcondition=_verifier,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    deps, trace = make_run_deps(task=task, steps=1, empty_limit=2, repeat_limit=2)
    deps.progress.last_parsed_data = {'stale': True}

    with trace:
        with pytest.raises(ModelRetry):
            await validate_output(SimpleNamespace(deps=deps), 'not json')  # type: ignore[arg-type]

    assert called is False
    assert deps.progress.last_parsed_data is None


async def test_validate_output_reasoning_tags_inside_json_string_preserve_canonical_integrity() -> None:
    """Closed <think>...</think> inside a JSON string value is stripped before parsing; the canonical JSON stays valid."""
    task = make_task(
        output_schema=_OutputProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    deps, trace = make_run_deps(task=task, steps=1, empty_limit=2, repeat_limit=2)

    raw = '{"intent": "support", "priority": "high", "reason": "ok <think>SECRET</think> tail"}'
    with trace:
        result = await validate_output(SimpleNamespace(deps=deps), raw)  # type: ignore[arg-type]

    assert result == '{"intent": "support", "priority": "high", "reason": "ok  tail"}'
    assert deps.progress.last_parsed_data == {
        'intent': 'support',
        'priority': 'high',
        'reason': 'ok  tail',
    }


async def test_validate_output_unclosed_think_inside_json_string_fails_closed() -> None:
    """An unclosed <think> inside a JSON string value truncates the text, breaking JSON; the run retries instead of emitting corrupt data."""
    task = make_task(
        output_schema=_OutputProbeSchema,
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )
    deps, trace = make_run_deps(task=task, steps=1, empty_limit=2, repeat_limit=2)

    raw = '{"intent": "support", "priority": "high", "reason": "partial <think>SECRET-PII'
    with trace:
        with pytest.raises(ModelRetry) as exc_info:
            await validate_output(SimpleNamespace(deps=deps), raw)  # type: ignore[arg-type]

    assert 'Output schema not satisfied' in exc_info.value.message
    assert deps.progress.last_parsed_data is None


async def test_validate_output_resets_last_parsed_data_when_no_rules_configured() -> None:
    """last_parsed_data is cleared at the start of every validate_output call, even without output_schema/postcondition."""
    task = make_task(budget_limits=make_budget_limits(max_steps=3, max_tokens=5000))
    deps, trace = make_run_deps(task=task, steps=1, empty_limit=2, repeat_limit=2)
    deps.progress.last_parsed_data = {'stale': True}

    with trace:
        result = await validate_output(SimpleNamespace(deps=deps), '  plain answer  ')  # type: ignore[arg-type]

    assert result == 'plain answer'
    assert deps.progress.last_parsed_data is None


class _ExplodingSchema(BaseModel):
    intent: str

    @field_validator('intent')
    @classmethod
    def _boom(cls, value: str) -> str:
        raise RuntimeError('SECRET-SCHEMA-BOOM')


async def test_validate_output_schema_validator_runtime_error_maps_to_postcondition_error(
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """A RuntimeError raised inside a schema field validator is not a ValidationError: it aborts as POSTCONDITION_ERROR with cleaned answer preserved, last_parsed_data cleared, error event emitted, and no raw exception text in JSONL."""
    sink = RecordingEventSink()
    task = make_task(
        output_schema=_ExplodingSchema,
        output_schema_name='exploding',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as trace:
            deps, _ = make_run_deps(
                task=task,
                trace=trace,
                steps=1,
                empty_limit=2,
                repeat_limit=2,
                event_sink=sink,
            )
            deps.progress.last_parsed_data = {'stale': True}
            with pytest.raises(_PostconditionAbort) as exc_info:
                await validate_output(SimpleNamespace(deps=deps), '{"intent": "support"}')  # type: ignore[arg-type]

    assert exc_info.value.answer == '{"intent": "support"}'
    assert deps.progress.last_parsed_data is None
    assert deps.progress.postcondition_attempts == 1
    assert any('Output schema verification failed.' in r.message for r in caplog.records)

    recs = trace.records()
    pc_err = [r for r in recs if r.get('kind') == 'postcondition_error']
    assert len(pc_err) == 1
    assert pc_err[0]['rule'] == 'output_schema:exploding'
    assert pc_err[0]['message'] == 'RuntimeError'
    assert pc_err[0]['attempt'] == 1

    pc_events = [e for e in sink.events if getattr(e, 'kind', None) == 'postcondition_checked']
    assert len(pc_events) == 1
    assert pc_events[0].status == 'error'
    assert pc_events[0].rule == 'output_schema:exploding'

    assert trace.path is not None
    raw_trace = trace.path.read_text(encoding='utf-8')
    assert 'SECRET-SCHEMA-BOOM' not in raw_trace


class _SecretUnserializableValue:
    pass


class _UnserializableSerializerSchema(BaseModel):
    intent: str

    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        return {'intent': self.intent, 'bad': _SecretUnserializableValue()}


class _UnserializableModelDumpSchema(BaseModel):
    intent: str

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        return {'intent': self.intent, 'bad': _SecretUnserializableValue()}


@pytest.mark.parametrize(
    ('schema_cls', 'expected_exc_name'),
    [
        (_UnserializableSerializerSchema, 'PydanticSerializationError'),
        (_UnserializableModelDumpSchema, 'TypeError'),
    ],
    ids=['model_serializer_pydantic_error', 'model_dump_json_dumps_type_error'],
)
async def test_validate_output_schema_serialization_errors_map_to_postcondition_error(
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
        schema_cls: type[BaseModel],
        expected_exc_name: str,
) -> None:
    """Serialization failures in model_dump(mode='json') or json.dumps() abort as POSTCONDITION_ERROR instead of ModelRetry."""
    sink = RecordingEventSink()
    task = make_task(
        output_schema=schema_cls,
        output_schema_name='unserializable',
        budget_limits=make_budget_limits(max_steps=3, max_tokens=5000),
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        with Trace(trace_writer) as trace:
            deps, _ = make_run_deps(
                task=task,
                trace=trace,
                steps=1,
                empty_limit=2,
                repeat_limit=2,
                event_sink=sink,
            )
            deps.progress.last_parsed_data = {'stale': True}
            with pytest.raises(_PostconditionAbort) as exc_info:
                await validate_output(
                    SimpleNamespace(deps=deps),  # type: ignore[arg-type]
                    '<think>hidden</think>{"intent": "support"}',
                )

    assert exc_info.value.answer == '{"intent": "support"}'
    assert deps.progress.last_parsed_data is None
    assert deps.progress.postcondition_attempts == 1
    assert any('Output schema verification failed.' in r.message for r in caplog.records)

    recs = trace.records()
    pc_err = [r for r in recs if r.get('kind') == 'postcondition_error']
    assert len(pc_err) == 1
    assert pc_err[0]['rule'] == 'output_schema:unserializable'
    assert pc_err[0]['message'] == expected_exc_name
    assert pc_err[0]['attempt'] == 1

    pc_events = [e for e in sink.events if getattr(e, 'kind', None) == 'postcondition_checked']
    assert len(pc_events) == 1
    assert pc_events[0].status == 'error'
    assert pc_events[0].rule == 'output_schema:unserializable'

    assert trace.path is not None
    raw_trace = trace.path.read_text(encoding='utf-8')
    assert '_SecretUnserializableValue' not in raw_trace
