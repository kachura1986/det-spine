"""Contract tests for LLM error classification, transient retries, accounting failures, and malformed tool call envelopes."""
import logging
from pathlib import Path
from typing import Any

import httpx2
import pytest
from _testing import EchoArgs, assert_no_resource_warnings, make_agent_config, read_jsonl, user_msg
from contract._driver import ScriptStep, run_contract_scenario
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    Budget,
    ModelSettings,
    RetrySettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
)

# ---------------------------------------------------------------------------
# Transient retries, non-retryable timeouts & permanent LLM errors
# ---------------------------------------------------------------------------

async def test_transient_llm_errors_retry_once_and_recover(
        tmp_path: Path,
) -> None:
    """Transient HTTP 429 retries once on a new step and recovers cleanly."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
            ScriptStep(text='recovered answer'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered answer'
    assert res.steps == 2
    assert spy.call_count == 2
    assert any(r.get('kind') == 'llm_transient' for r in records)
    assert any(r.get('kind') == 'llm_retry' for r in records)


async def test_transient_retry_capped_at_one_even_with_remaining_steps(
        tmp_path: Path,
) -> None:
    """Two consecutive transient failures stop with LLM_ERROR after 1 retry even when max_steps allows more."""
    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limited')),
            ScriptStep(text='must not be reached'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert res.steps == 2
    assert spy.call_count == 2
    assert sum(1 for r in records if r.get('kind') == 'llm_transient') == 2
    assert sum(1 for r in records if r.get('kind') == 'llm_retry') == 1


async def test_non_retryable_llm_timeouts_return_llm_timeout_without_retry(
        tmp_path: Path,
) -> None:
    """Non-connect request/transport timeouts fail immediately on step 1 with LLM_TIMEOUT and kind='llm_timeout'."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(error=TimeoutError('local socket timeout with budget remaining')),
            ScriptStep(text='must not be reached'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.LLM_TIMEOUT
    assert res.answer is None
    assert res.steps == 1
    assert spy.call_count == 1
    assert any(r.get('kind') == 'llm_timeout' for r in records)
    assert not any(r.get('kind') == 'llm_error' for r in records)
    assert not any(r.get('kind') == 'llm_retry' for r in records)


async def test_permanent_llm_errors_do_not_retry(
        tmp_path: Path,
) -> None:
    """Permanent HTTP 400 fails immediately on step 1 without retry."""
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=400, model_name='fake', body='bad request')),
            ScriptStep(text='must not be reached'),
        ],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert res.steps == 1
    assert spy.call_count == 1
    assert not any(r.get('kind') == 'llm_retry' for r in records)
    assert any(r.get('kind') == 'llm_error' for r in records)


async def test_transient_retry_suppressed_on_max_steps_1_and_low_retry_budget(
        tmp_path: Path,
) -> None:
    """Transient errors are not retried when max_steps=1 or when remaining time is below retry min_timeout_seconds."""
    # (A) max_steps=1 leaves no step for retry
    cfg_one_step = make_agent_config(
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    res_one, rec_one, _, spy_one = await run_contract_scenario(
        tmp_path=tmp_path / 'max_steps_1',
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(text='never reached'),
        ],
        config=cfg_one_step,
        tools=[],
    )
    assert res_one.reason is TerminationReason.LLM_ERROR
    assert res_one.steps == 1
    assert spy_one.call_count == 1
    assert any(r.get('kind') == 'llm_transient' for r in rec_one)
    assert not any(r.get('kind') == 'llm_retry' for r in rec_one)

    # (B) Insufficient wall-clock budget for RetrySettings.min_timeout_seconds suppresses retry even when max_steps > 1
    cfg_multi = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 1.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )
    res_low, rec_low, _, spy_low = await run_contract_scenario(
        tmp_path=tmp_path / 'low_retry_budget',
        steps=[
            ScriptStep(error=ModelHTTPError(status_code=429, model_name='fake', body='rate limit')),
            ScriptStep(text='never reached'),
        ],
        config=cfg_multi,
        retry=RetrySettings(backoff_seconds=0.5, min_timeout_seconds=5.0),
        tools=[],
    )
    assert res_low.reason is TerminationReason.LLM_ERROR
    assert res_low.steps == 1
    assert spy_low.call_count == 1
    assert not any(r.get('kind') == 'llm_retry' for r in rec_low)


# ---------------------------------------------------------------------------
# Accounting & normalization failures, plus malformed tool call envelopes
# ---------------------------------------------------------------------------

async def test_record_llm_failure_hard_fails_without_retry_and_drops_answer(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Budget.record_llm failure terminates with LLM_ERROR, logs 'Failed to record LLM usage.', and never emits an unbilled answer."""

    def _fail_record(self: Budget, in_tokens: int, out_tokens: int, cost: float, **kwargs: Any) -> None:
        del kwargs
        raise httpx2.ConnectError('usage store unavailable')

    monkeypatch.setattr(Budget, 'record_llm', _fail_record)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        res, records, _, spy = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[ScriptStep(text='must be dropped', in_tokens=50, out_tokens=20)],
            config=cfg,
            tools=[],
        )

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert res.tokens == 0
    assert res.steps == 1
    assert spy.call_count == 1
    assert not any(r.get('kind') == 'llm_retry' for r in records)
    assert any(r.get('kind') == 'llm_error' and r.get('message') == 'ConnectError' for r in records)

    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
    assert 'Failed to record LLM usage.' in error_logs[0].message
    assert 'Failed to normalize LLM response.' not in error_logs[0].message
    assert error_logs[0].step == 1
    assert error_logs[0].run_id == res.run_id
    assert error_logs[0].exc_info is not None
    assert error_logs[0].exc_info[0] is httpx2.ConnectError


async def test_normalize_model_response_failure_hard_fails_without_retry_and_logs_distinct_error(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """normalize_model_response failure terminates with LLM_ERROR and logs 'Failed to normalize LLM response.' after recording usage."""

    def _fail_normalize(_response: Any) -> Any:
        raise RuntimeError('normalization exploded')

    monkeypatch.setattr('det_spine.runtime.instrumentation.normalize_model_response', _fail_normalize)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
    )

    with caplog.at_level(logging.ERROR, logger='det_spine.runtime.output'):
        res, records, _, spy = await run_contract_scenario(
            tmp_path=tmp_path,
            steps=[ScriptStep(text='unnormalized answer', in_tokens=50, out_tokens=20)],
            config=cfg,
            tools=[],
        )

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert res.tokens == 70
    assert res.steps == 1
    assert spy.call_count == 1
    assert not any(r.get('kind') == 'llm_retry' for r in records)
    assert any(r.get('kind') == 'llm_error' and r.get('message') == 'RuntimeError' for r in records)

    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
    assert 'Failed to normalize LLM response.' in error_logs[0].message
    assert 'Failed to record LLM usage.' not in error_logs[0].message
    assert error_logs[0].step == 1
    assert error_logs[0].run_id == res.run_id
    assert error_logs[0].exc_info is not None
    assert error_logs[0].exc_info[0] is RuntimeError


@pytest.mark.parametrize(
    'bad_call',
    [
        {'id': '', 'name': 'echo', 'arguments': {}},
        {'id': 'c1', 'name': '   ', 'arguments': {}},
        {'id': 'c1', 'name': None, 'arguments': {}},
        {'id': 'c1', 'name': 123, 'arguments': {}},
        {'id': None, 'name': 'echo', 'arguments': {}},
        {'id': 456, 'name': 'echo', 'arguments': {}},
    ],
    ids=['blank_id', 'blank_name', 'none_name', 'int_name', 'none_id', 'int_id'],
)
async def test_malformed_tool_call_envelope_returns_llm_error(
        tmp_path: Path, bad_call: dict[str, Any],
) -> None:
    """Tool calls with blank, None, or non-string id/name terminate immediately with LLM_ERROR and malformed_tool_call trace."""
    invoked = False

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked = True
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=['echo'],
    )

    res, records, _, _ = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(tool_calls=[bad_call])],
        config=cfg,
        tools=[echo_tool],
    )

    assert res.reason is TerminationReason.LLM_ERROR
    assert res.answer is None
    assert invoked is False
    assert any(r['t'] == 'step' and r['decision'] == 'tool_call' for r in records)
    assert any(r.get('kind') == 'llm_error' and r.get('message') == 'malformed_tool_call' for r in records)


@pytest.mark.parametrize('bad_name', [None, ''], ids=['none_name', 'empty_name'])
async def test_truncated_malformed_tool_call_on_length_discards_and_recovers(
        tmp_path: Path, bad_name: Any,
) -> None:
    """ToolCallPart with empty/None name under finish_reason='length' is discarded by _handle_no_progress and recovers."""
    invoked = False

    async def _echo_fn(value: str = 'ok') -> str:
        nonlocal invoked
        invoked = True
        return value

    echo_tool = Tool(name='echo', description='Echo value', fn=_echo_fn, args_model=EchoArgs)
    cfg = make_agent_config(
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    calls = 0

    def _truncated_tool_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            del messages, info
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=bad_name, args='{partial', tool_call_id='c1')],
                    finish_reason='length',
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                )
            return ModelResponse(
                parts=[TextPart(content='recovered after truncated tool')],
                usage=RequestUsage(input_tokens=15, output_tokens=8),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_trunc_malformed') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=_truncated_tool_factory,
                trace_writer=writer,
                tools=[echo_tool],
                max_concurrent_runs=1,
            )
            res = await services['agent'].run([user_msg('ping')])
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'recovered after truncated tool'
    assert res.steps == 2
    assert invoked is False
    assert res.trace_path is not None
    records = read_jsonl(res.trace_path)
    assert [r['decision'] for r in records if r['t'] == 'step'] == ['incomplete', 'answer']
    assert not any(r.get('message') == 'malformed_tool_call' for r in records)
