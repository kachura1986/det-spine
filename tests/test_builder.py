"""Tests for det_spine.builder: fail-fast validation, trace_writer guard, agent_semaphores, select_tools/select_toolsets/select_postcondition, postconditions catalog, provider forwarding, YAML errors, and shared semaphore."""
import asyncio
import json
import logging
from pathlib import Path

import pytest
from _testing import (
    EchoArgs,
    agent_dict,
    assert_free_slots,
    async_verifier,
    echo_tool,
    make_agent_config,
    make_text_model,
    make_tool,
    user_msg,
    write_agents_yaml,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.builder as builder_mod
from det_spine import (
    AgentQueueTimeoutError,
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    ToolError,
    ToolErrorCode,
    Toolset,
    TraceWriter,
)
from det_spine.builder import (
    build_agent_services,
    build_agent_services_from_yaml,
    select_postcondition,
    select_tools,
    select_toolsets,
)
from det_spine.domain import PostconditionSpec
from det_spine.tools import create_base_tools


def _base_builder_kwargs() -> dict:
    return dict(
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[make_tool('alpha'), make_tool('beta')],
    )


# ---------------------------------------------------------------------------
# Fail-fast matrix (numeric limits and logic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('overrides', 'expected_param'),
    [
        ({'max_concurrent_runs': 0}, 'max_concurrent_runs'),
        ({'max_concurrent_runs': True}, 'max_concurrent_runs'),
        ({'max_concurrent_runs': 1.5}, 'max_concurrent_runs'),
        ({'queue_timeout_seconds': 0, 'max_concurrent_runs': 1}, 'queue_timeout_seconds'),
        ({'queue_timeout_seconds': True, 'max_concurrent_runs': 1}, 'queue_timeout_seconds'),
        ({'queue_timeout_seconds': float('nan'), 'max_concurrent_runs': 1}, 'queue_timeout_seconds'),
        ({'queue_timeout_seconds': float('inf'), 'max_concurrent_runs': 1}, 'queue_timeout_seconds'),
        ({'semaphore': asyncio.Semaphore(1), 'max_concurrent_runs': 1}, 'semaphore'),
        ({}, 'max_concurrent_runs'),
    ],
    ids=[
        'max_concurrent_0',
        'max_concurrent_bool_true',
        'max_concurrent_float',
        'queue_timeout_0',
        'queue_timeout_bool_true',
        'queue_timeout_nan',
        'queue_timeout_inf',
        'both_semaphore_and_max',
        'neither_semaphore_nor_max',
    ],
)
def test_build_agent_services_fail_fast_validation(overrides: dict, expected_param: str) -> None:
    """Invalid numeric limits and XOR semaphore contract fail immediately with parameter name."""
    kwargs = {**_base_builder_kwargs(), **overrides}

    with pytest.raises(ValueError, match=expected_param):
        build_agent_services({'default_agent': make_agent_config()}, **kwargs)


# ---------------------------------------------------------------------------
# Model factory and trace_writer guard fail-fast validation
# ---------------------------------------------------------------------------

def test_build_agent_services_requires_model_factory() -> None:
    """Omitting model_factory fails fast with ValueError including optional config_source."""
    source_path = Path('/cfg/agents.yaml')

    with pytest.raises(ValueError, match=r"'model_factory' is required\.") as exc_info:
        build_agent_services(
            {'default_agent': make_agent_config()},
            model_factory=None,  # type: ignore[call-overload]
            trace_writer=None,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )

    assert f"{source_path}: " in str(exc_info.value)


def test_build_agent_services_trace_writer_required_validated_and_warns_when_none(
        tmp_path: Path,
        trace_writer: TraceWriter,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """trace_writer is mandatory, rejects wrong types or closed writers, and logs WARNING when explicitly None."""
    yaml_path = write_agents_yaml(tmp_path, tools=[])

    # Omitting trace_writer raises TypeError on both entrypoints
    with pytest.raises(TypeError, match='trace_writer'):
        build_agent_services(  # type: ignore[call-overload]
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            tools=[],
            max_concurrent_runs=1,
        )

    with pytest.raises(TypeError, match='trace_writer'):
        build_agent_services_from_yaml(  # type: ignore[call-overload]
            yaml_path,
            model_factory=lambda _m: make_text_model('ok'),
            tools=[],
            max_concurrent_runs=1,
        )

    # Non-TraceWriter value fails fast with TypeError
    with pytest.raises(TypeError, match='trace_writer must be a TraceWriter instance or None'):
        build_agent_services(
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer='not-a-writer',  # type: ignore[call-overload]
            tools=[],
            max_concurrent_runs=1,
        )

    # Closed TraceWriter fails fast with ValueError
    closed_writer = TraceWriter(tmp_path / 'closed_runs')
    assert closed_writer.close() is True
    source_path = Path('/cfg/agents.yaml')
    with pytest.raises(ValueError, match='trace_writer is already closed') as exc_closed:
        build_agent_services(
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=closed_writer,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )
    assert f"{source_path}: " in str(exc_closed.value)

    # Explicit trace_writer=None logs a startup WARNING with error_code='tracing_disabled'
    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        build_agent_services(
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    assert f"{source_path}: " in warnings_logged[0].message
    assert getattr(warnings_logged[0], 'error_code', None) == 'tracing_disabled'

    # Active TraceWriter stays silent
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        build_agent_services(
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            max_concurrent_runs=1,
        )
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


# ---------------------------------------------------------------------------
# Per-agent concurrency: AgentConfig.max_concurrent_runs & agent_semaphores
# ---------------------------------------------------------------------------

def test_build_agent_services_agent_semaphores_fail_fast_validation(trace_writer: TraceWriter) -> None:
    """agent_semaphores rejects non-mappings, unknown agents, non-Semaphores, global reuse, and config XOR conflicts."""
    source_path = Path('/cfg/agents.yaml')
    global_sem = asyncio.Semaphore(2)
    configs = {
        'agent_a': make_agent_config(tools=(), max_concurrent_runs=1),
        'agent_b': make_agent_config(tools=()),
    }

    with pytest.raises(TypeError, match='agent_semaphores must be a Mapping'):
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores=[('agent_b', asyncio.Semaphore(1))],  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="unknown agents \\['ghost_agent'\\]") as exc_unknown:
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores={'ghost_agent': asyncio.Semaphore(1)},
            config_source=source_path,
        )
    assert f"{source_path}: " in str(exc_unknown.value)

    with pytest.raises(TypeError, match=r"agent_semaphores\['agent_b'\] must be an asyncio\.Semaphore"):
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores={'agent_b': 1},  # type: ignore[dict-item]
        )

    with pytest.raises(ValueError, match="same Semaphore instance as global 'semaphore'"):
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores={'agent_b': global_sem},
        )

    with pytest.raises(ValueError, match="both 'max_concurrent_runs' and 'agent_semaphores'"):
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores={'agent_a': asyncio.Semaphore(1)},
        )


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
# select_tools & select_toolsets contracts
# ---------------------------------------------------------------------------

def test_select_tools_none_empty_and_whitelist_order() -> None:
    """None returns catalog by identity, empty whitelists return [], and non-empty whitelists preserve exact order."""
    ta, tb, tc = make_tool('alpha'), make_tool('beta'), make_tool('gamma')
    catalog = [ta, tb, tc]
    available = {'alpha': ta, 'beta': tb, 'gamma': tc}

    selected_all = select_tools(
        agent_name='default_agent',
        requested_tools=None,
        catalog=catalog,
        available=available,
    )
    assert selected_all is catalog

    for empty_whitelist in ((), []):
        assert select_tools(
            agent_name='default_agent',
            requested_tools=empty_whitelist,  # type: ignore[arg-type]
            catalog=catalog,
            available=available,
        ) == []

    selected_ordered = select_tools(
        agent_name='default_agent',
        requested_tools=('gamma', 'alpha'),
        catalog=catalog,
        available=available,
    )
    assert selected_ordered == [tc, ta]


def test_select_tools_unknown_tool_error_details_and_source() -> None:
    """Unknown tools raise ValueError naming agent, sorted missing & available tools, and optional source."""
    ta, tb = make_tool('alpha'), make_tool('beta')
    catalog = [ta, tb]
    available = {'alpha': ta, 'beta': tb}
    source_path = Path('/cfg/agents.yaml')

    with pytest.raises(ValueError) as exc_with_source:
        select_tools(
            agent_name='router_agent',
            requested_tools=('zeta_tool', 'alpha', 'aardvark_tool'),
            catalog=catalog,
            available=available,
            source=source_path,
        )

    msg = str(exc_with_source.value)
    assert f"{source_path}: " in msg
    assert "agent 'router_agent'" in msg
    assert "['aardvark_tool', 'zeta_tool']" in msg
    assert "['alpha', 'beta']" in msg

    with pytest.raises(ValueError) as exc_no_source:
        select_tools(
            agent_name='router_agent',
            requested_tools=('missing_tool',),
            catalog=catalog,
            available=available,
            source=None,
        )

    assert str(exc_no_source.value).startswith("agent 'router_agent'")


async def test_builder_select_toolsets_duplicates_collisions_and_yaml_e2e(tmp_path: Path) -> None:
    """select_toolsets and build_agent_services validate unknown names, catalog duplicates, and tool name collisions."""
    ts_a = Toolset.static('ts_a', [make_tool('a1')])
    ts_b = Toolset.static('ts_b', [make_tool('b1')])

    assert select_toolsets(agent_name='ag', requested_toolsets=(), available={'ts_a': ts_a}) == []
    assert select_toolsets(
        agent_name='ag',
        requested_toolsets=('ts_b', 'ts_a'),
        available={'ts_a': ts_a, 'ts_b': ts_b},
    ) == [ts_b, ts_a]

    source_path = Path('/cfg.yaml')
    with pytest.raises(ValueError) as exc_info:
        select_toolsets(
            agent_name='ag',
            requested_toolsets=('missing',),
            available={'ts_a': ts_a},
            source=source_path,
        )
    assert f"{source_path}: agent 'ag' requests unknown toolsets ['missing']" in str(exc_info.value)

    # Duplicate toolset name in catalog
    with pytest.raises(ValueError, match="Duplicate toolset name in catalog: 'ts_a'"):
        build_agent_services(
            {'ag': make_agent_config(tools=[], toolsets=['ts_a'])},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[],
            toolsets=[ts_a, Toolset.static('ts_a', [make_tool('a2')])],
            max_concurrent_runs=1,
        )

    # Tool name collision between native tools and toolset.tools
    with pytest.raises(ValueError, match="duplicate tool name 'a1' across tools and toolset 'ts_a'"):
        build_agent_services(
            {'ag': make_agent_config(tools=['a1'], toolsets=['ts_a'])},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[make_tool('a1')],
            toolsets=[ts_a],
            max_concurrent_runs=1,
        )

    # YAML E2E with tools: [] and static toolset
    yaml_path = write_agents_yaml(
        tmp_path,
        tools=[],
        toolsets=['ts_a'],
    )
    seen_tools: list[list[str]] = []

    def _capturing_model(_m: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            seen_tools.append([t.name for t in info.function_tools])
            return ModelResponse(
                parts=[TextPart(content='yaml-ts-ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name='fake')

    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=_capturing_model,
        trace_writer=None,
        tools=[],
        toolsets=[ts_a],
        max_concurrent_runs=1,
    )
    res = await services['default_agent'].run([user_msg('hi')])
    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'yaml-ts-ok'
    assert seen_tools == [['a1']]


# ---------------------------------------------------------------------------
# select_postcondition & postconditions catalog contracts
# ---------------------------------------------------------------------------

def test_select_postcondition_none_and_resolution() -> None:
    """requested_postcondition=None returns None; sync, async, and PostconditionSpec rules resolve by identity."""
    rule = lambda answer: (bool(answer), 'ok')  # noqa: E731
    spec = PostconditionSpec(fn=async_verifier, name='async_spec', timeout_seconds=1.0)
    available = {
        'valid_json': rule,
        'async_raw': async_verifier,
        'async_spec': spec,
    }

    assert select_postcondition(
        agent_name='default_agent',
        requested_postcondition=None,
        available=available,
    ) is None

    assert select_postcondition(
        agent_name='default_agent',
        requested_postcondition='valid_json',
        available=available,
    ) is rule

    assert select_postcondition(
        agent_name='default_agent',
        requested_postcondition='async_raw',
        available=available,
    ) is async_verifier

    assert select_postcondition(
        agent_name='default_agent',
        requested_postcondition='async_spec',
        available=available,
    ) is spec


def test_select_postcondition_unknown_error_details_and_source() -> None:
    """Unknown postcondition raises ValueError with source, agent name, requested rule, and sorted catalog."""
    ok_rule = lambda _a: (True, 'ok')  # noqa: E731
    source_path = Path('/cfg/agents.yaml')

    with pytest.raises(ValueError) as exc_with_source:
        select_postcondition(
            agent_name='etl_agent',
            requested_postcondition='missing_rule',
            available={'zeta_rule': ok_rule, 'alpha_rule': ok_rule},
            source=source_path,
        )

    msg = str(exc_with_source.value)
    assert f"{source_path}: " in msg
    assert "agent 'etl_agent'" in msg
    assert "'missing_rule'" in msg
    assert "['alpha_rule', 'zeta_rule']" in msg

    with pytest.raises(ValueError) as exc_empty_catalog:
        select_postcondition(
            agent_name='etl_agent',
            requested_postcondition='missing_rule',
            available={},
            source=None,
        )

    empty_msg = str(exc_empty_catalog.value)
    assert empty_msg.startswith("agent 'etl_agent'")
    assert "'missing_rule'" in empty_msg
    assert "available: []" in empty_msg


async def test_build_agent_services_from_yaml_wires_and_traces_postconditions(
        tmp_path: Path, trace_writer,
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

    verified_raw = Path(r_verified.trace_path).read_text(encoding='utf-8')
    assert 'SECRET-RULE-NOTE' not in verified_raw
    verified_pc = [json.loads(line) for line in verified_raw.splitlines() if '"t": "postcondition"' in line]
    assert [(r['kind'], r['rule'], r['attempt'], r['retries']) for r in verified_pc] == [
        ('postcondition_failed', 'must_be_ok', 1, 0),
        ('postcondition_passed', 'must_be_ok', 2, 1),
    ]

    async_pc = [
        json.loads(line)
        for line in Path(r_async.trace_path).read_text(encoding='utf-8').splitlines()
        if '"t": "postcondition"' in line
    ]
    assert [(r['kind'], r['rule']) for r in async_pc] == [('postcondition_passed', 'async_rule')]

    spec_pc = [
        json.loads(line)
        for line in Path(r_spec.trace_path).read_text(encoding='utf-8').splitlines()
        if '"t": "postcondition"' in line
    ]
    assert [(r['kind'], r['rule']) for r in spec_pc] == [('postcondition_passed', 'spec_rule')]

    exploding_raw = Path(r_exploding.trace_path).read_text(encoding='utf-8')
    assert 'SECRET-RULE-EXC' not in exploding_raw
    exploding_err = [
        json.loads(line)
        for line in exploding_raw.splitlines()
        if '"kind": "postcondition_error"' in line
    ]
    assert len(exploding_err) == 1
    assert exploding_err[0]['rule'] == 'broken_rule'
    assert exploding_err[0]['status'] == 'error'
    assert exploding_err[0]['attempt'] == 1
    assert exploding_err[0]['retries'] == 0

    plain_recs = [json.loads(line) for line in Path(r_plain.trace_path).read_text(encoding='utf-8').splitlines()]
    assert not [r for r in plain_recs if r['t'] == 'postcondition' or r.get('kind') == 'postcondition_error']


def test_build_agent_services_unknown_postcondition_fails_fast(tmp_path: Path) -> None:
    """Missing postcondition names fail fast in both build_agent_services and YAML loading with config_source."""
    source_path = Path('/cfg/agents.yaml')

    with pytest.raises(ValueError) as exc_none_catalog:
        build_agent_services(
            {'etl_agent': make_agent_config(postcondition='missing_rule')},
            **_base_builder_kwargs(),
            postconditions=None,
            max_concurrent_runs=1,
            config_source=source_path,
        )

    msg_none = str(exc_none_catalog.value)
    assert f"{source_path}: " in msg_none
    assert "agent 'etl_agent'" in msg_none
    assert "'missing_rule'" in msg_none
    assert "available: []" in msg_none

    yaml_path = write_agents_yaml(tmp_path, agent_name='etl_agent', postcondition='missing_rule')

    with pytest.raises(ValueError) as exc_yaml:
        build_agent_services_from_yaml(
            yaml_path,
            **_base_builder_kwargs(),
            postconditions={'other_rule': lambda _a: (True, 'ok')},
            max_concurrent_runs=1,
        )

    msg_yaml = str(exc_yaml.value)
    assert f"{yaml_path}: " in msg_yaml
    assert "agent 'etl_agent'" in msg_yaml
    assert "'missing_rule'" in msg_yaml
    assert "['other_rule']" in msg_yaml


@pytest.mark.parametrize(
    'bad_verifier',
    ['not-callable', 123],
    ids=['str', 'int'],
)
def test_build_agent_services_rejects_invalid_postcondition_in_catalog(bad_verifier) -> None:
    """Non-callable postconditions in the catalog fail fast with TypeError even when unused by any agent."""
    with pytest.raises(TypeError, match="postcondition 'unused_bad'"):
        build_agent_services(
            {'default_agent': make_agent_config(postcondition=None)},
            **_base_builder_kwargs(),
            postconditions={'unused_bad': bad_verifier},  # type: ignore[dict-item]
            max_concurrent_runs=1,
        )


def test_build_agent_services_rejects_postcondition_spec_name_conflict_in_catalog() -> None:
    """A PostconditionSpec whose name differs from its catalog key fails fast with ValueError even when unused."""
    conflicting = PostconditionSpec(fn=async_verifier, name='internal_name')
    with pytest.raises(ValueError, match="conflicts with external name 'catalog_key'"):
        build_agent_services(
            {'default_agent': make_agent_config(postcondition=None)},
            **_base_builder_kwargs(),
            postconditions={'catalog_key': conflicting},
            max_concurrent_runs=1,
        )


@pytest.mark.parametrize('bad_key', ['', '   ', '\n\t '])
def test_build_agent_services_rejects_blank_postcondition_key(bad_key: str) -> None:
    """Empty or whitespace-only keys in the postconditions catalog fail fast with ValueError."""
    with pytest.raises(ValueError, match='postconditions keys'):
        build_agent_services(
            {'default_agent': make_agent_config(postcondition=None)},
            **_base_builder_kwargs(),
            postconditions={bad_key: lambda _a: (True, 'ok')},
            max_concurrent_runs=1,
        )


# ---------------------------------------------------------------------------
# YAML loading and arbitrary agent names
# ---------------------------------------------------------------------------

def test_build_agent_services_from_yaml_loads_arbitrary_agent_names(tmp_path: Path) -> None:
    """build_agent_services_from_yaml builds services for arbitrary agent names without a default_agent key."""
    yaml_path = write_agents_yaml(
        tmp_path,
        agents={'zeta_agent': agent_dict(), 'alpha_agent': agent_dict()},
    )

    services = build_agent_services_from_yaml(
        yaml_path,
        **_base_builder_kwargs(),
        max_concurrent_runs=1,
    )
    assert set(services) == {'alpha_agent', 'zeta_agent'}


def test_build_agent_services_from_yaml_not_found() -> None:
    """Missing YAML file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        build_agent_services_from_yaml(
            Path("does_not_exist.yaml"),
            **_base_builder_kwargs(),
            max_concurrent_runs=1,
        )


def test_build_agent_services_empty_configs_allowed() -> None:
    """Empty configs dictionary is valid and returns an empty service mapping."""
    services = build_agent_services(
        {},
        **_base_builder_kwargs(),
        max_concurrent_runs=1,
    )
    assert services == {}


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


async def test_build_agent_services_defaults_to_base_tools_when_tools_none() -> None:
    """When tools=None, build_agent_services populates the catalog with create_base_tools()."""
    seen_tool_names: list[str] = []

    def _capturing_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        seen_tool_names.extend(t.name for t in info.function_tools)
        return ModelResponse(
            parts=[TextPart(content='ok')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    services = build_agent_services(
        {'default_agent': make_agent_config()},
        model_factory=lambda _m: FunctionModel(_capturing_handler, model_name='fake-capturing'),
        trace_writer=None,
        tools=None,
        max_concurrent_runs=1,
    )

    result = await services['default_agent'].run([user_msg('hi')])
    assert result.reason == TerminationReason.DONE_UNVERIFIED
    assert seen_tool_names == [tool.name for tool in create_base_tools()]


async def test_build_agent_services_without_tools_omits_tool_defaults(tmp_path: Path) -> None:
    """Agents configured with tools: [] and omitted tool_defaults build and run without tools."""
    yaml_path = write_agents_yaml(tmp_path, agent_name='toolless_agent', tools=[])

    def _make_capturing_model(bucket: list[list[str]], reply_text: str) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages
            bucket.append([t.name for t in info.function_tools])
            return ModelResponse(
                parts=[TextPart(content=reply_text)],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name='fake')

    yaml_seen_tools: list[list[str]] = []
    yaml_services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: _make_capturing_model(yaml_seen_tools, 'yaml-ok'),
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
        model_factory=lambda _m: _make_capturing_model(direct_seen_tools, 'direct-ok'),
        trace_writer=None,
        tools=None,
        max_concurrent_runs=1,
    )

    direct_result = await direct_services['toolless_agent'].run([user_msg('hi')])
    assert direct_result.reason == TerminationReason.DONE_UNVERIFIED
    assert direct_result.answer == 'direct-ok'
    assert direct_seen_tools == [[]]


async def test_build_agent_services_wires_temporary_failure_log_level_e2e(
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML tool_defaults.temporary_failure_log_level flows into ToolRegistry, defaulting to 'warning' when tool_defaults is None."""
    seen_levels: list[str] = []
    real_registry_cls = builder_mod.ToolRegistry

    def _spy_registry(*args, **kwargs):
        seen_levels.append(kwargs.get('temporary_failure_log_level'))
        return real_registry_cls(*args, **kwargs)

    monkeypatch.setattr(builder_mod, 'ToolRegistry', _spy_registry)

    async def _flapping_fn(value: str = 'ok'):
        del value
        return ToolError(ToolErrorCode.TEMPORARY_FAILURE, 'upstream flap', retryable=True)

    flapping_tool = Tool(name='flapping', description='Returns temporary failure', fn=_flapping_fn, args_model=EchoArgs)

    yaml_path = write_agents_yaml(
        tmp_path,
        filename='temp_log_level_wiring.yaml',
        agents={
            'debug_agent': agent_dict(
                tools=['flapping'],
                tool_defaults={'temporary_failure_log_level': 'debug'},
            ),
            'default_agent': agent_dict(tools=['flapping']),
            'toolless_agent': agent_dict(tools=[]),
        },
    )

    def _make_one_tool_call_model() -> FunctionModel:
        called = False

        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal called
            del messages, info
            if not called:
                called = True
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='flapping', args={'value': 'x'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                )
            return ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name='fake')

    models = iter([
        _make_one_tool_call_model(),
        _make_one_tool_call_model(),
        make_text_model('toolless-ok'),
    ])
    services = build_agent_services_from_yaml(
        yaml_path,
        model_factory=lambda _m: next(models),
        trace_writer=None,
        tools=[flapping_tool],
        max_concurrent_runs=1,
    )

    assert seen_levels == ['debug', 'warning', 'warning']

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
        res_debug = await services['debug_agent'].run([user_msg('hi')])
    assert res_debug.reason is TerminationReason.DONE_UNVERIFIED
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger='det_spine.tools.errors'):
        res_default = await services['default_agent'].run([user_msg('hi')])
    assert res_default.reason is TerminationReason.DONE_UNVERIFIED
    assert [r.levelno for r in caplog.records] == [logging.WARNING]

    res_toolless = await services['toolless_agent'].run([user_msg('hi')])
    assert res_toolless.answer == 'toolless-ok'


# ---------------------------------------------------------------------------
# Resource sharing (shared global semaphore wiring)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Catalog duplicate protection
# ---------------------------------------------------------------------------

def test_build_agent_services_rejects_duplicate_tools_in_catalog() -> None:
    """Duplicate tool names in the provided catalog fail fast during available lookup creation."""
    dup_a = make_tool('same_tool')
    dup_b = make_tool('same_tool')

    with pytest.raises(ValueError, match="Duplicate tool name in catalog: 'same_tool'"):
        build_agent_services(
            {'default_agent': make_agent_config()},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[dup_a, dup_b],
            max_concurrent_runs=1,
        )


# ---------------------------------------------------------------------------
# Provider forwarding and RetrySettings wiring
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
    calls = 0

    def _flaky_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        del messages, info
        calls += 1
        if calls == 1:
            raise ModelHTTPError(status_code=429, model_name='fake', body='rate limited')
        return ModelResponse(
            parts=[TextPart(content='recovered')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    services = build_agent_services(
        {
            'default_agent': make_agent_config(
                tools=(),
                retry={'backoff_seconds': 0.01, 'min_timeout_seconds': 0.01},
            ),
        },
        model_factory=lambda _m: FunctionModel(_flaky_handler, model_name='fake'),
        provider=provider,
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    result = await services['default_agent'].run([user_msg('hi')])

    assert result.reason is expected_reason
    assert result.answer == expected_answer
    assert result.steps == expected_calls
    assert calls == expected_calls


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

    per_agent_calls: dict[str, int] = {'custom_agent': 0, 'inherited_agent': 0}

    def _make_agent_model(agent_key: str) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            per_agent_calls[agent_key] += 1
            if per_agent_calls[agent_key] == 1:
                raise ModelHTTPError(status_code=429, model_name='fake', body='rate limited')
            return ModelResponse(
                parts=[TextPart(content=f'{agent_key}-ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name='fake')

    factory_iter = iter([_make_agent_model('custom_agent'), _make_agent_model('inherited_agent')])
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
    assert per_agent_calls['custom_agent'] == 1

    # inherited_agent has provider=None -> falls back to global 'openai' and retries 429
    res_inherited = await services['inherited_agent'].run([user_msg('hi')])
    assert res_inherited.reason is TerminationReason.DONE_UNVERIFIED
    assert res_inherited.answer == 'inherited_agent-ok'
    assert res_inherited.steps == 2
    assert per_agent_calls['inherited_agent'] == 2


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

    step_calls = 0
    finalize_calls = 0

    def _step_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step_calls
        del messages, info
        step_calls += 1
        if step_calls == 1:
            raise ModelHTTPError(status_code=429, model_name='fake', body='rate limited')
        return ModelResponse(
            parts=[TextPart(content='must not retry')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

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
        FunctionModel(_step_handler, model_name='fake-step'),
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
    assert step_calls == 1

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
    assert f"{source_path}: " in warnings_logged[0].message
    assert "'OpenAI'" in warnings_logged[0].message
    assert getattr(warnings_logged[0], 'provider', None) == 'OpenAI'
    assert getattr(warnings_logged[0], 'agent', None) == 'typo_agent_1'

    assert f"{source_path}: " in warnings_logged[1].message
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
