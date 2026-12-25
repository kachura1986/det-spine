"""Unit tests for det_spine.builder catalog resolution, duplicate checks, and tool name collisions."""
import logging
from pathlib import Path
from typing import Any

import pytest
from _testing import async_verifier, make_agent_config, make_text_model, make_tool, write_agents_yaml

from det_spine import Toolset
from det_spine.builder import (
    build_agent_services,
    build_agent_services_from_yaml,
    select_postcondition,
    select_tools,
    select_toolsets,
)
from det_spine.domain import PostconditionSpec


def _ok_rule(_answer: str) -> tuple[bool, str]:
    return True, 'ok'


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


def test_select_toolsets_empty_and_preserves_requested_order() -> None:
    """Empty requested_toolsets returns [], and non-empty tuples resolve in exact requested order."""
    ts_a = Toolset.static('ts_a', [make_tool('a1')])
    ts_b = Toolset.static('ts_b', [make_tool('b1')])

    assert select_toolsets(agent_name='ag', requested_toolsets=(), available={'ts_a': ts_a}) == []
    assert select_toolsets(
        agent_name='ag',
        requested_toolsets=('ts_b', 'ts_a'),
        available={'ts_a': ts_a, 'ts_b': ts_b},
    ) == [ts_b, ts_a]


def test_select_postcondition_none_and_resolution() -> None:
    """requested_postcondition=None returns None; sync, async, and PostconditionSpec rules resolve by identity."""
    spec = PostconditionSpec(fn=async_verifier, name='async_spec', timeout_seconds=1.0)
    available = {
        'valid_json': _ok_rule,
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
    ) is _ok_rule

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


@pytest.mark.parametrize('source', [Path('/cfg/05_agents.yaml'), None], ids=['with_source', 'without_source'])
@pytest.mark.parametrize(
    ('kind', 'agent_name', 'expected_unknown', 'expected_available'),
    [
        ('tools', 'router_agent', "['aardvark_tool', 'zeta_tool']", "['alpha', 'beta']"),
        ('toolsets', 'ag', "['missing_a', 'missing_z']", "['ts_a']"),
        ('postcondition', 'etl_agent', "'missing_rule'", "['alpha_rule', 'zeta_rule']"),
        ('postcondition_empty', 'etl_agent', "'missing_rule'", '[]'),
    ],
    ids=['tools', 'toolsets', 'postcondition', 'postcondition_empty_catalog'],
)
def test_unknown_catalog_error_formatting_with_and_without_source(
        source: Path | None,
        kind: str,
        agent_name: str,
        expected_unknown: str,
        expected_available: str,
) -> None:
    """Unknown catalog names raise ValueError naming optional source, agent, sorted missing names, and sorted catalog."""
    with pytest.raises(ValueError) as exc_info:
        if kind == 'tools':
            ta, tb = make_tool('alpha'), make_tool('beta')
            select_tools(
                agent_name=agent_name,
                requested_tools=('zeta_tool', 'alpha', 'aardvark_tool'),
                catalog=[ta, tb],
                available={'alpha': ta, 'beta': tb},
                source=source,
            )
        elif kind == 'toolsets':
            ts_a = Toolset.static('ts_a', [make_tool('a1')])
            select_toolsets(
                agent_name=agent_name,
                requested_toolsets=('missing_z', 'missing_a'),
                available={'ts_a': ts_a},
                source=source,
            )
        elif kind == 'postcondition':
            select_postcondition(
                agent_name=agent_name,
                requested_postcondition='missing_rule',
                available={'zeta_rule': _ok_rule, 'alpha_rule': _ok_rule},
                source=source,
            )
        else:
            select_postcondition(
                agent_name=agent_name,
                requested_postcondition='missing_rule',
                available={},
                source=source,
            )

    expected_kind = 'postcondition' if kind == 'postcondition_empty' else kind
    expected_prefix = f'{source}: ' if source is not None else ''
    assert str(exc_info.value) == (
        f"{expected_prefix}agent '{agent_name}' requests unknown {expected_kind} "
        f'{expected_unknown}; available: {expected_available}'
    )


@pytest.mark.parametrize(
    ('kind', 'config_overrides', 'empty_builder_kwargs', 'yaml_builder_kwargs', 'expected_unknown',
     'expected_yaml_avail'),
    [
        (
                'tools',
                {'tools': ('missing_tool',)},
                {'tools': []},
                {'tools': [make_tool('alpha')]},
                "['missing_tool']",
                "['alpha']",
        ),
        (
                'toolsets',
                {'tools': (), 'toolsets': ('missing_ts',)},
                {'tools': [], 'toolsets': None},
                {'tools': [], 'toolsets': [Toolset.static('other_ts', [make_tool('t1')])]},
                "['missing_ts']",
                "['other_ts']",
        ),
        (
                'postcondition',
                {'tools': (), 'postcondition': 'missing_rule'},
                {'tools': [], 'postconditions': None},
                {'tools': [], 'postconditions': {'other_rule': _ok_rule}},
                "'missing_rule'",
                "['other_rule']",
        ),
    ],
    ids=['unknown_tool', 'unknown_toolset', 'unknown_postcondition'],
)
def test_build_agent_services_unknown_catalog_reference_fails_fast_before_model_factory(
        tmp_path: Path,
        kind: str,
        config_overrides: dict[str, Any],
        empty_builder_kwargs: dict[str, Any],
        yaml_builder_kwargs: dict[str, Any],
        expected_unknown: str,
        expected_yaml_avail: str,
) -> None:
    """Unknown tools, toolsets, and postconditions fail fast in both entrypoints with config_source before model_factory."""
    source_path = Path('/cfg/05_agents.yaml')
    factory_calls = 0

    def _forbidden_factory(_m: Any) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return make_text_model('ok')

    with pytest.raises(ValueError) as exc_direct:
        build_agent_services(
            {'etl_agent': make_agent_config(**config_overrides)},
            model_factory=_forbidden_factory,
            trace_writer=None,
            max_concurrent_runs=1,
            config_source=source_path,
            **empty_builder_kwargs,
        )

    assert str(exc_direct.value) == (
        f"{source_path}: agent 'etl_agent' requests unknown {kind} {expected_unknown}; available: []"
    )
    assert factory_calls == 0

    yaml_path = write_agents_yaml(tmp_path, agent_name='etl_agent', **config_overrides)
    with pytest.raises(ValueError) as exc_yaml:
        build_agent_services_from_yaml(
            yaml_path,
            model_factory=_forbidden_factory,
            trace_writer=None,
            max_concurrent_runs=1,
            **yaml_builder_kwargs,
        )

    assert str(exc_yaml.value) == (
        f"{yaml_path}: agent 'etl_agent' requests unknown {kind} {expected_unknown}; "
        f'available: {expected_yaml_avail}'
    )
    assert factory_calls == 0


def test_build_agent_services_rejects_duplicate_names_in_tools_and_toolsets_catalogs() -> None:
    """Duplicate tool or toolset names in provided catalogs fail fast during catalog indexing."""
    with pytest.raises(ValueError, match="Duplicate tool name in catalog: 'same_tool'"):
        build_agent_services(
            {'default_agent': make_agent_config()},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[make_tool('same_tool'), make_tool('same_tool')],
            max_concurrent_runs=1,
        )

    ts_a = Toolset.static('ts_a', [make_tool('a1')])
    with pytest.raises(ValueError, match="Duplicate toolset name in catalog: 'ts_a'"):
        build_agent_services(
            {'ag': make_agent_config(tools=[], toolsets=['ts_a'])},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=None,
            tools=[],
            toolsets=[ts_a, Toolset.static('ts_a', [make_tool('a2')])],
            max_concurrent_runs=1,
        )


def test_build_agent_services_rejects_tool_name_collisions_across_native_and_toolsets() -> None:
    """Duplicate tool names across native tools and toolsets (or across two selected toolsets) fail fast with config_source."""
    source_path = Path('/cfg/05_agents.yaml')
    factory_calls = 0

    def _counting_factory(_m: Any) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return make_text_model('ok')

    ts_a = Toolset.static('ts_a', [make_tool('a1')])
    with pytest.raises(ValueError) as exc_native:
        build_agent_services(
            {'ag': make_agent_config(tools=['a1'], toolsets=['ts_a'])},
            model_factory=_counting_factory,
            trace_writer=None,
            tools=[make_tool('a1')],
            toolsets=[ts_a],
            max_concurrent_runs=1,
            config_source=source_path,
        )
    assert str(exc_native.value) == (
        f"{source_path}: agent 'ag' has duplicate tool name 'a1' across tools and toolset 'ts_a'."
    )

    ts_first = Toolset.static('ts_first', [make_tool('shared')])
    ts_second = Toolset.static('ts_second', [make_tool('shared')])
    with pytest.raises(ValueError) as exc_between_toolsets:
        build_agent_services(
            {'ag': make_agent_config(tools=[], toolsets=['ts_first', 'ts_second'])},
            model_factory=_counting_factory,
            trace_writer=None,
            tools=[],
            toolsets=[ts_first, ts_second],
            max_concurrent_runs=1,
        )
    assert str(exc_between_toolsets.value) == (
        "agent 'ag' has duplicate tool name 'shared' across tools and toolset 'ts_second'."
    )
    assert factory_calls == 0


@pytest.mark.parametrize(
    ('second_overrides', 'expected_exc', 'expected_match'),
    [
        ({'tools': ('missing_tool',)}, ValueError, "unknown tools \\['missing_tool'\\]"),
        ({'tools': (), 'toolsets': ('missing_ts',)}, ValueError, "unknown toolsets \\['missing_ts'\\]"),
        ({'tools': (), 'postcondition': 'missing_rule'}, ValueError, "unknown postcondition 'missing_rule'"),
        ({'tools': ('alpha',), 'toolsets': ('ts_collision',)}, ValueError, "duplicate tool name 'alpha'"),
        ({'tools': ('sync_tool',)}, TypeError, 'must be an async callable'),
    ],
    ids=[
        'unknown_tool',
        'unknown_toolset',
        'unknown_postcondition',
        'tool_name_collision',
        'sync_tool_fn',
    ],
)
def test_build_agent_services_two_phase_validation_skips_model_factory_and_warnings_when_later_agent_invalid(
        caplog: pytest.LogCaptureFixture,
        second_overrides: dict[str, Any],
        expected_exc: type[Exception],
        expected_match: str,
) -> None:
    """When a later agent fails validation or ToolRegistry setup, model_factory and startup warnings are not triggered for earlier agents."""
    factory_calls = 0

    def _forbidden_factory(_m: Any) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return make_text_model('ok')

    def _sync_fn(value: str = 'ok') -> str:
        return value

    configs = {
        'valid_first': make_agent_config(tools=('alpha',), postcondition='ok_rule'),
        'broken_second': make_agent_config(**second_overrides),
    }

    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        with pytest.raises(expected_exc, match=expected_match):
            build_agent_services(
                configs,
                model_factory=_forbidden_factory,
                provider='UnrecognizedGW',
                trace_writer=None,
                tools=[
                    make_tool('alpha'),
                    make_tool('sync_tool', fn=_sync_fn),
                ],
                toolsets=[Toolset.static('ts_collision', [make_tool('alpha')])],
                postconditions={'ok_rule': _ok_rule},
                max_concurrent_runs=1,
            )

    assert factory_calls == 0
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
