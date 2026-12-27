"""Integration and wiring tests for det_spine.builder: tools, toolsets, postconditions, semaphores, provider, and retries."""
import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    agent_dict,
    assert_free_slots,
    echo_tool,
    make_agent_config,
    make_text_model,
    make_tool,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.builder as builder_mod
import det_spine.runtime.instrumentation as instrumentation_mod
from det_spine import (
    AgentQueueTimeoutError,
    Finalization,
    TerminationReason,
    Toolset,
    TraceWriter,
)
from det_spine.builder import build_agent_services, build_agent_services_from_yaml
from det_spine.domain import PostconditionSpec
from det_spine.tools import create_base_tools


def _make_tool_capturing_model(bucket: list[list[str]], reply_text: str) -> FunctionModel:
    """Build a FunctionModel recording visible tool names per call and replying with ``reply_text``."""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        bucket.append([t.name for t in info.function_tools])
        return ModelResponse(
            parts=[TextPart(content=reply_text)],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name='fake')


def _make_flaky_429_model(reply_text: str, counter: list[int]) -> FunctionModel:
    """Build a FunctionModel failing once with HTTP 429 before returning ``reply_text``."""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        counter.append(1)
        if len(counter) == 1:
            raise ModelHTTPError(status_code=429, model_name='fake', body='rate limited')
        return ModelResponse(
            parts=[TextPart(content=reply_text)],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    return FunctionModel(_handler, model_name='fake')


# ---------------------------------------------------------------------------
# Basic assembly, tools, toolsets & ToolRegistry wiring
# ---------------------------------------------------------------------------

def test_build_agent_services_empty_configs_allowed() -> None:
    """Empty configs dictionary is valid and returns an empty service mapping."""
    services = build_agent_services(
        {},
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[make_tool('alpha'), make_tool('beta')],
        max_concurrent_runs=1,
    )
    assert services == {}


def test_build_agent_services_from_yaml_loads_arbitrary_agent_names(tmp_path: Path) -> None:
    """build_agent_services_from_yaml builds services for arbitrary agent names without a default_agent key."""
    yaml_path = write_agents_yaml(
        tmp_path,
        agents={'zeta_agent': agent_dict(), 'alpha_agent': agent_dict()},
    )

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[make_tool('alpha'), make_tool('beta')],
        max_concurrent_runs=1,
    )
    assert set(services) == {'alpha_agent', 'zeta_agent'}


async def test_system_prompt_exact_whitespace_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """AgentConfig.system_prompt preserves exact whitespace into Task/prepare_model_history before downstream normalization."""
    cfg = make_agent_config(system_prompt=' override ')
    assert cfg.system_prompt == ' override '

    seen_task_prompts: list[str] = []
    real_prepare_model_history = instrumentation_mod.prepare_model_history

    def _spy_prepare_model_history(messages: Any, *, system_prompt: str, **kwargs: Any) -> Any:
        seen_task_prompts.append(system_prompt)
        return real_prepare_model_history(messages, system_prompt=system_prompt, **kwargs)

    monkeypatch.setattr(instrumentation_mod, 'prepare_model_history', _spy_prepare_model_history)

    seen_instructions: list[str] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        for msg in messages:
            if isinstance(msg, ModelRequest) and msg.instructions:
                seen_instructions.append(msg.instructions)
        return ModelResponse(
            parts=[TextPart(content='ok')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    services = build_agent_services(
        {'custom_agent': cfg},
        model_factory=lambda _m: FunctionModel(_handler, model_name='fake'),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    await services['custom_agent'].run([user_msg('hi')])
    assert seen_task_prompts[0] == ' override '
    assert seen_instructions[0] == 'override'


async def test_build_agent_services_defaults_to_base_tools_when_tools_none() -> None:
    """When tools=None, build_agent_services populates the catalog with create_base_tools()."""
    seen_tools: list[list[str]] = []

    services = build_agent_services(
        {'default_agent': make_agent_config()},
        model_factory=lambda _m: _make_tool_capturing_model(seen_tools, 'ok'),
        trace_writer=None,
        tools=None,
        max_concurrent_runs=1,
    )

    result = await services['default_agent'].run([user_msg('hi')])
    assert result.reason == TerminationReason.DONE_UNVERIFIED
    assert seen_tools == [[tool.name for tool in create_base_tools()]]


async def test_build_agent_services_without_tools_omits_tool_defaults(tmp_path: Path) -> None:
    """Agents configured with tools: [] and omitted tool_defaults build and run without tools."""
    yaml_path = write_agents_yaml(tmp_path, agent_name='toolless_agent', tools=[])

    yaml_seen_tools: list[list[str]] = []
    yaml_services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: _make_tool_capturing_model(yaml_seen_tools, 'yaml-ok'),
        trace_writer=None,
        tools=[make_tool('alpha')],
        max_concurrent_runs=1,
    )

    yaml_result = await yaml_services['toolless_agent'].run([user_msg('hi')])
    assert yaml_result.reason == TerminationReason.DONE_UNVERIFIED
    assert yaml_result.answer == 'yaml-ok'
    assert yaml_seen_tools == [[]]

    direct_seen_tools: list[list[str]] = []
    direct_services = build_agent_services(
        {'toolless_agent': make_agent_config(tools=())},
        model_factory=lambda _m: _make_tool_capturing_model(direct_seen_tools, 'direct-ok'),
        trace_writer=None,
        tools=None,
        max_concurrent_runs=1,
    )

    direct_result = await direct_services['toolless_agent'].run([user_msg('hi')])
    assert direct_result.reason == TerminationReason.DONE_UNVERIFIED
    assert direct_result.answer == 'direct-ok'
    assert direct_seen_tools == [[]]


async def test_build_agent_services_from_yaml_wires_static_toolset_with_empty_native_tools(
        tmp_path: Path,
) -> None:
    """YAML agents with tools: [] and a static toolset expose only the toolset's tools."""
    ts_a = Toolset.static('ts_a', [make_tool('a1')])
    yaml_path = write_agents_yaml(tmp_path, tools=[], toolsets=['ts_a'])
    seen_tools: list[list[str]] = []

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: _make_tool_capturing_model(seen_tools, 'yaml-ts-ok'),
        trace_writer=None,
        tools=[],
        toolsets=[ts_a],
        max_concurrent_runs=1,
    )
    res = await services['default_agent'].run([user_msg('hi')])
    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'yaml-ts-ok'
    assert seen_tools == [['a1']]


def test_build_agent_services_wires_tool_defaults_and_temporary_failure_log_level_to_registry(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML tool_defaults (including temporary_failure_log_level) flow into ToolRegistry, defaulting to 'warning' when omitted."""
    captured: list[dict[str, Any]] = []
    real_registry_cls = builder_mod.ToolRegistry

    def _spy_registry(tools: Any, **kwargs: Any) -> Any:
        captured.append({'tools': [t.name for t in tools], **kwargs})
        return real_registry_cls(tools, **kwargs)

    monkeypatch.setattr(builder_mod, 'ToolRegistry', _spy_registry)

    yaml_path = write_agents_yaml(
        tmp_path,
        filename='tool_defaults_wiring.yaml',
        agents={
            'debug_agent': agent_dict(
                tools=['alpha'],
                tool_defaults={
                    'timeout_seconds': 7.5,
                    'max_output_chars': 2048,
                    'temporary_failure_log_level': 'debug',
                },
            ),
            'info_agent': agent_dict(
                tools=['alpha'],
                tool_defaults={'temporary_failure_log_level': 'info'},
            ),
            'default_agent': agent_dict(tools=['alpha']),
            'toolless_agent': agent_dict(tools=[]),
        },
    )

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[make_tool('alpha')],
        max_concurrent_runs=1,
    )

    assert list(services) == ['debug_agent', 'info_agent', 'default_agent', 'toolless_agent']
    assert captured == [
        {
            'tools': ['alpha'],
            'default_timeout_seconds': 7.5,
            'max_output_chars': 2048,
            'temporary_failure_log_level': 'debug',
        },
        {
            'tools': ['alpha'],
            'default_timeout_seconds': 10.0,
            'max_output_chars': 5000,
            'temporary_failure_log_level': 'info',
        },
        {
            'tools': ['alpha'],
            'default_timeout_seconds': 10.0,
            'max_output_chars': 5000,
            'temporary_failure_log_level': 'warning',
        },
        {
            'tools': [],
            'default_timeout_seconds': None,
            'max_output_chars': None,
            'temporary_failure_log_level': 'warning',
        },
    ]


# ---------------------------------------------------------------------------
# Postconditions YAML wiring & Zero-PII tracing
# ---------------------------------------------------------------------------

async def test_build_agent_services_from_yaml_wires_and_traces_postconditions(
        tmp_path: Path,
        trace_writer: TraceWriter,
) -> None:
    """YAML postcondition names wire sync, async, and PostconditionSpec rules against the catalog and reach JSONL trace records."""
    yaml_path = write_agents_yaml(
        tmp_path,
        agents={
            'verified_agent': agent_dict(postcondition='must_be_ok'),
            'verified_reuse_agent': agent_dict(postcondition='must_be_ok'),
            'async_agent': agent_dict(postcondition='async_rule'),
            'spec_agent': agent_dict(postcondition='spec_rule'),
            'exploding_agent': agent_dict(postcondition='broken_rule'),
            'plain_agent': agent_dict(),
        },
    )

    models = {
        'verified': make_text_model('bad', 'ok'),
        'verified_reuse': make_text_model('ok'),
        'async': make_text_model('ok'),
        'spec': make_text_model('ok'),
        'exploding': make_text_model('candidate'),
        'plain': make_text_model('ok'),
    }
    order = iter(['verified', 'verified_reuse', 'async', 'spec', 'exploding', 'plain'])

    async def _async_ok(answer: str) -> tuple[bool, str]:
        return answer == 'ok', 'ok'

    spec_rule = PostconditionSpec(fn=_async_ok, name='spec_rule', timeout_seconds=2.0)

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: models[next(order)],
        trace_writer=trace_writer,
        tools=[],
        postconditions={
            'must_be_ok': lambda answer: (answer == 'ok', 'SECRET-RULE-NOTE'),
            'async_rule': _async_ok,
            'spec_rule': spec_rule,
            'broken_rule': lambda _answer: (_ for _ in ()).throw(RuntimeError('SECRET-RULE-EXC')),
            'unused_rule': lambda _answer: (True, 'unused'),
        },
        max_concurrent_runs=1,
    )

    assert services['async_agent']._postcondition is _async_ok
    assert services['spec_agent']._postcondition is spec_rule

    msg = [user_msg('hi')]
    r_verified = await services['verified_agent'].run(msg)
    r_verified_reuse = await services['verified_reuse_agent'].run(msg)
    r_async = await services['async_agent'].run(msg)
    r_spec = await services['spec_agent'].run(msg)
    r_exploding = await services['exploding_agent'].run(msg)
    r_plain = await services['plain_agent'].run(msg)
    assert trace_writer.flush()

    assert r_verified.reason == TerminationReason.DONE
    assert r_verified_reuse.reason == TerminationReason.DONE
    assert r_async.reason == TerminationReason.DONE
    assert r_spec.reason == TerminationReason.DONE
    assert r_exploding.reason == TerminationReason.POSTCONDITION_ERROR
    assert r_plain.reason == TerminationReason.DONE_UNVERIFIED

    assert r_verified.trace_path is not None
    assert 'SECRET-RULE-NOTE' not in Path(r_verified.trace_path).read_text(encoding='utf-8')
    verified_pc = [r for r in read_jsonl(r_verified.trace_path) if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule'], r['attempt'], r['retries']) for r in verified_pc] == [
        ('postcondition_failed', 'must_be_ok', 1, 0),
        ('postcondition_passed', 'must_be_ok', 2, 1),
    ]

    assert r_async.trace_path is not None
    async_pc = [r for r in read_jsonl(r_async.trace_path) if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule']) for r in async_pc] == [('postcondition_passed', 'async_rule')]

    assert r_spec.trace_path is not None
    spec_pc = [r for r in read_jsonl(r_spec.trace_path) if r['t'] == 'postcondition']
    assert [(r['kind'], r['rule']) for r in spec_pc] == [('postcondition_passed', 'spec_rule')]

    assert r_exploding.trace_path is not None
    assert 'SECRET-RULE-EXC' not in Path(r_exploding.trace_path).read_text(encoding='utf-8')
    exploding_err = [r for r in read_jsonl(r_exploding.trace_path) if r.get('kind') == 'postcondition_error']
    assert len(exploding_err) == 1
    assert exploding_err[0]['rule'] == 'broken_rule'
    assert exploding_err[0]['status'] == 'error'
    assert exploding_err[0]['attempt'] == 1
    assert exploding_err[0]['retries'] == 0

    assert r_plain.trace_path is not None
    plain_recs = read_jsonl(r_plain.trace_path)
    assert not [r for r in plain_recs if r['t'] == 'postcondition' or r.get('kind') == 'postcondition_error']


# ---------------------------------------------------------------------------
# Global, per-agent & grouped semaphore wiring
# ---------------------------------------------------------------------------

async def test_build_agent_services_accepts_external_semaphore_without_max_concurrent_runs() -> None:
    """An explicit semaphore is wired directly into built services without requiring max_concurrent_runs."""
    external_semaphore = asyncio.Semaphore(1)
    services = build_agent_services(
        {'default_agent': make_agent_config()},
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[],
        semaphore=external_semaphore,
        queue_timeout_seconds=0.02,
    )

    await external_semaphore.acquire()
    try:
        with pytest.raises(AgentQueueTimeoutError):
            await services['default_agent'].run([user_msg('blocked')])
    finally:
        external_semaphore.release()

    result = await services['default_agent'].run([user_msg('allowed')])
    assert result.reason == TerminationReason.DONE_UNVERIFIED
    assert result.answer == 'ok'


async def test_shared_semaphore_serializes_runs_across_services() -> None:
    """With max_concurrent_runs=1, distinct AgentService instances share one global semaphore."""
    services = build_agent_services(
        {
            'default_agent': make_agent_config(),
            'secondary_agent': make_agent_config(),
        },
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
        queue_timeout_seconds=0.03,
    )

    shared_sem = services['default_agent']._semaphore
    assert services['secondary_agent']._semaphore is shared_sem

    await shared_sem.acquire()
    try:
        with pytest.raises(AgentQueueTimeoutError):
            await services['default_agent'].run([user_msg('blocked-1')])
        with pytest.raises(AgentQueueTimeoutError):
            await services['secondary_agent'].run([user_msg('blocked-2')])
    finally:
        shared_sem.release()

    await assert_free_slots(shared_sem, 1)

    r1 = await services['default_agent'].run([user_msg('first')])
    r2 = await services['secondary_agent'].run([user_msg('second')])
    assert r1.reason == TerminationReason.DONE_UNVERIFIED and r1.answer == 'ok'
    assert r2.reason == TerminationReason.DONE_UNVERIFIED and r2.answer == 'ok'


async def test_build_agent_services_per_agent_max_concurrent_runs_and_shared_agent_semaphores_e2e(
        tmp_path: Path,
        trace_writer: TraceWriter,
) -> None:
    """YAML max_concurrent_runs wires an isolated per-agent semaphore; shared agent_semaphores bind a subgroup."""
    # (A) YAML per-agent max_concurrent_runs=1 on heavy_agent under global max_concurrent_runs=2
    yaml_path = write_agents_yaml(
        tmp_path,
        filename='per_agent_concurrency.yaml',
        agents={
            'heavy_agent': agent_dict(tools=[], max_concurrent_runs=1),
            'fast_agent': agent_dict(tools=[]),
        },
    )

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=trace_writer,
        tools=[],
        max_concurrent_runs=2,
        queue_timeout_seconds=0.03,
    )

    heavy_sem = services['heavy_agent']._agent_semaphore
    assert heavy_sem is not None
    assert services['fast_agent']._agent_semaphore is None
    assert services['heavy_agent']._semaphore is services['fast_agent']._semaphore
    assert heavy_sem is not services['heavy_agent']._semaphore

    await heavy_sem.acquire()
    try:
        with pytest.raises(AgentQueueTimeoutError):
            await services['heavy_agent'].run([user_msg('blocked-heavy')])

        fast_res = await services['fast_agent'].run([user_msg('allowed-fast')])
        assert fast_res.reason is TerminationReason.DONE_UNVERIFIED
        assert fast_res.answer == 'ok'
    finally:
        heavy_sem.release()

    await assert_free_slots(heavy_sem, 1)

    # (B) Shared agent_semaphores across a subgroup (group_a, group_b) while other_agent stays independent
    group_sem = asyncio.Semaphore(1)
    grouped_services = build_agent_services(
        {
            'group_a': make_agent_config(tools=()),
            'group_b': make_agent_config(tools=()),
            'other_agent': make_agent_config(tools=()),
        },
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=trace_writer,
        tools=[],
        max_concurrent_runs=2,
        agent_semaphores={'group_a': group_sem, 'group_b': group_sem},
        queue_timeout_seconds=0.03,
    )

    assert grouped_services['group_a']._agent_semaphore is group_sem
    assert grouped_services['group_b']._agent_semaphore is group_sem
    assert grouped_services['other_agent']._agent_semaphore is None

    await group_sem.acquire()
    try:
        with pytest.raises(AgentQueueTimeoutError):
            await grouped_services['group_a'].run([user_msg('blocked-a')])
        with pytest.raises(AgentQueueTimeoutError):
            await grouped_services['group_b'].run([user_msg('blocked-b')])

        other_res = await grouped_services['other_agent'].run([user_msg('allowed-other')])
        assert other_res.answer == 'ok'
    finally:
        group_sem.release()

    await assert_free_slots(group_sem, 1)


# ---------------------------------------------------------------------------
# Provider precedence, unrecognized-provider warning & RetrySettings wiring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('provider', 'expected_reason', 'expected_answer', 'expected_calls'),
    [
        ('openai', TerminationReason.DONE_UNVERIFIED, 'recovered', 2),
        (None, TerminationReason.LLM_ERROR, None, 1),
    ],
    ids=['explicit_openai_retries_429', 'default_none_does_not_retry_429'],
)
async def test_build_agent_services_forwards_provider_for_retry_classification(
        provider: str | None,
        expected_reason: TerminationReason,
        expected_answer: str | None,
        expected_calls: int,
) -> None:
    """build_agent_services forwards explicit provider to the runner while keeping default None conservative."""
    calls: list[int] = []

    services = build_agent_services(
        {
            'default_agent': make_agent_config(
                tools=(),
                retry={'backoff_seconds': 0.01, 'min_timeout_seconds': 0.01},
            ),
        },
        model_factory=lambda _m: _make_flaky_429_model('recovered', calls),
        provider=provider,
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    result = await services['default_agent'].run([user_msg('hi')])

    assert result.reason is expected_reason
    assert result.answer == expected_answer
    assert result.steps == expected_calls
    assert len(calls) == expected_calls


async def test_model_settings_provider_overrides_global_provider_per_agent(
        tmp_path: Path,
) -> None:
    """ModelSettings.provider overrides global provider while None falls back to global provider."""
    fast_retry = {'backoff_seconds': 0.01, 'min_timeout_seconds': 0.01}
    yaml_path = write_agents_yaml(
        tmp_path,
        agents={
            'custom_agent': agent_dict(model={'provider': 'custom'}, retry=fast_retry, tools=[]),
            'inherited_agent': agent_dict(retry=fast_retry, tools=[]),
        },
    )

    custom_calls: list[int] = []
    inherited_calls: list[int] = []
    factory_iter = iter([
        _make_flaky_429_model('custom_agent-ok', custom_calls),
        _make_flaky_429_model('inherited_agent-ok', inherited_calls),
    ])
    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: next(factory_iter),
        provider='openai',
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    # custom_agent overrides global 'openai' with 'custom' -> 429 is not retried
    res_custom = await services['custom_agent'].run([user_msg('hi')])
    assert res_custom.reason is TerminationReason.LLM_ERROR
    assert res_custom.answer is None
    assert len(custom_calls) == 1

    # inherited_agent has provider=None -> falls back to global 'openai' and retries 429
    res_inherited = await services['inherited_agent'].run([user_msg('hi')])
    assert res_inherited.reason is TerminationReason.DONE_UNVERIFIED
    assert res_inherited.answer == 'inherited_agent-ok'
    assert res_inherited.steps == 2
    assert len(inherited_calls) == 2


async def test_yaml_retry_max_retries_zero_disables_429_retry_in_step_and_finalizer(
        tmp_path: Path,
) -> None:
    """retry: {max_retries: 0} in agents.yaml disables HTTP 429 retries both on regular steps and in finalization."""
    yaml_path = write_agents_yaml(
        tmp_path,
        agents={
            'step_agent': agent_dict(
                retry={'max_retries': 0},
                tools=[],
            ),
            'finalize_agent': agent_dict(
                budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
                policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
                retry={'max_retries': 0},
                tools=['echo'],
            ),
        },
    )

    step_calls: list[int] = []
    finalize_calls = 0

    def _finalize_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal finalize_calls
        del messages, info
        finalize_calls += 1
        if finalize_calls == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'saved'}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        if finalize_calls == 2:
            raise ModelHTTPError(status_code=429, model_name='fake', body='rate limited')
        return ModelResponse(
            parts=[TextPart(content='must not retry finalizer')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    models = iter([
        _make_flaky_429_model('must not retry', step_calls),
        FunctionModel(_finalize_handler, model_name='fake-finalize'),
    ])
    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: next(models),
        provider='openai',
        trace_writer=None,
        tools=[echo_tool()],
        max_concurrent_runs=1,
    )

    step_res = await services['step_agent'].run([user_msg('hi')])
    assert step_res.reason is TerminationReason.LLM_ERROR
    assert step_res.answer is None
    assert step_res.steps == 1
    assert len(step_calls) == 1

    fin_res = await services['finalize_agent'].run([user_msg('hi')])
    assert fin_res.reason is TerminationReason.BUDGET_STEPS
    assert fin_res.finalization is Finalization.FALLBACK
    assert fin_res.answer is not None and 'PAYLOAD:saved' in fin_res.answer
    assert fin_res.steps == 1
    assert finalize_calls == 2


def test_build_agent_services_warns_once_on_unrecognized_provider(
        caplog: pytest.LogCaptureFixture,
        trace_writer: TraceWriter,
) -> None:
    """Unrecognized explicit providers log a single WARNING per distinct provider; 'openai' and None stay silent."""
    source_path = Path('/cfg/agents.yaml')

    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        build_agent_services(
            {
                'typo_agent_1': make_agent_config(model={'provider': 'OpenAI'}, tools=()),
                'typo_agent_2': make_agent_config(model={'provider': 'OpenAI'}, tools=()),
                'inherited_agent': make_agent_config(tools=()),
            },
            model_factory=lambda _m: make_text_model('ok'),
            provider='CustomGW',
            trace_writer=trace_writer,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 2
    assert f'{source_path}: ' in warnings_logged[0].message
    assert "'OpenAI'" in warnings_logged[0].message
    assert getattr(warnings_logged[0], 'provider', None) == 'OpenAI'
    assert getattr(warnings_logged[0], 'agent', None) == 'typo_agent_1'

    assert f'{source_path}: ' in warnings_logged[1].message
    assert "'CustomGW'" in warnings_logged[1].message
    assert getattr(warnings_logged[1], 'provider', None) == 'CustomGW'
    assert getattr(warnings_logged[1], 'agent', None) == 'inherited_agent'

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        build_agent_services(
            {
                'explicit_openai': make_agent_config(model={'provider': 'openai'}, tools=()),
                'inherited_none': make_agent_config(tools=()),
            },
            model_factory=lambda _m: make_text_model('ok'),
            provider=None,
            trace_writer=trace_writer,
            tools=[],
            max_concurrent_runs=1,
        )
        build_agent_services(
            {'global_openai': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            provider='openai',
            trace_writer=trace_writer,
            tools=[],
            max_concurrent_runs=1,
        )

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
