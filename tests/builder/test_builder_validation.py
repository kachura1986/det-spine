"""Fail-fast argument, semaphore, postcondition-catalog, and YAML error tests for det_spine.builder."""
import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from _testing import (
    async_verifier,
    make_agent_config,
    make_text_model,
    make_tool,
    write_agents_yaml,
)
from pydantic import ValidationError

from det_spine import TraceWriter
from det_spine.builder import build_agent_services, build_agent_services_from_yaml
from det_spine.domain import PostconditionSpec


def _base_builder_kwargs() -> dict[str, Any]:
    return dict(
        model_factory=lambda _m: make_text_model('ok'),
        trace_writer=None,
        tools=[make_tool('alpha'), make_tool('beta')],
    )


# ---------------------------------------------------------------------------
# Numeric limits, XOR semaphore contract, model_factory & trace_writer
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
def test_build_agent_services_fail_fast_validation(overrides: dict[str, Any], expected_param: str) -> None:
    """Invalid numeric limits and XOR semaphore contract fail immediately with parameter name."""
    kwargs = {**_base_builder_kwargs(), **overrides}

    with pytest.raises(ValueError, match=expected_param):
        build_agent_services({'default_agent': make_agent_config()}, **kwargs)


def test_build_agent_services_requires_model_factory() -> None:
    """Omitting model_factory fails fast with ValueError including optional config_source."""
    source_path = Path('/cfg/05_agents.yaml')

    with pytest.raises(ValueError, match=r"'model_factory' is required\.") as exc_info:
        build_agent_services(
            {'default_agent': make_agent_config()},
            model_factory=None,  # type: ignore[call-overload]
            trace_writer=None,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )

    assert f'{source_path}: ' in str(exc_info.value)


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
    source_path = Path('/cfg/05_agents.yaml')
    with pytest.raises(ValueError, match='trace_writer is already closed') as exc_closed:
        build_agent_services(
            {'default_agent': make_agent_config(tools=())},
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=closed_writer,
            tools=[],
            max_concurrent_runs=1,
            config_source=source_path,
        )
    assert f'{source_path}: ' in str(exc_closed.value)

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
    assert f'{source_path}: ' in warnings_logged[0].message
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
# agent_semaphores, postconditions catalog & YAML read errors
# ---------------------------------------------------------------------------

def test_build_agent_services_agent_semaphores_fail_fast_validation(trace_writer: TraceWriter) -> None:
    """agent_semaphores rejects non-mappings, unknown agents, non-Semaphores, global reuse, and config XOR conflicts."""
    source_path = Path('/cfg/05_agents.yaml')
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

    with pytest.raises(ValueError, match=r"unknown agents \['ghost_agent'\]") as exc_unknown:
        build_agent_services(
            configs,
            model_factory=lambda _m: make_text_model('ok'),
            trace_writer=trace_writer,
            tools=[],
            semaphore=global_sem,
            agent_semaphores={'ghost_agent': asyncio.Semaphore(1)},
            config_source=source_path,
        )
    assert f'{source_path}: ' in str(exc_unknown.value)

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


@pytest.mark.parametrize(
    'bad_verifier',
    ['not-callable', 123],
    ids=['str', 'int'],
)
def test_build_agent_services_rejects_invalid_postcondition_in_catalog(bad_verifier: Any) -> None:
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


@pytest.mark.parametrize('bad_agent_name', ['', '   ', '\n\t ', 123], ids=['empty', 'spaces', 'whitespace', 'int'])
def test_build_agent_services_rejects_blank_agent_name_before_model_factory_and_warnings(
        caplog: pytest.LogCaptureFixture,
        bad_agent_name: Any,
) -> None:
    """Blank or non-string agent names fail fast in Phase 1 before invoking model_factory or logging startup warnings."""
    source_path = Path('/cfg/05_agents.yaml')
    factory_calls = 0

    def _forbidden_factory(_m: Any) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return make_text_model('ok')

    with caplog.at_level(logging.WARNING, logger='det_spine.builder'):
        with pytest.raises(ValueError, match='agent name must be a non-empty string') as exc_info:
            build_agent_services(
                {
                    'valid_first': make_agent_config(tools=()),
                    bad_agent_name: make_agent_config(tools=()),
                },
                model_factory=_forbidden_factory,
                trace_writer=None,
                tools=[],
                max_concurrent_runs=1,
                config_source=source_path,
            )

    assert f'{source_path}: ' in str(exc_info.value)
    assert factory_calls == 0
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_build_agent_services_from_yaml_not_found() -> None:
    """Missing YAML file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        build_agent_services_from_yaml(
            Path('does_not_exist.yaml'),
            **_base_builder_kwargs(),
            max_concurrent_runs=1,
        )


def test_build_agent_services_from_yaml_propagates_yaml_structure_and_schema_errors(tmp_path: Path) -> None:
    """build_agent_services_from_yaml propagates load_agent_configs ValueError on bad root and ValidationError with source note."""
    bad_root_path = tmp_path / 'bad_root.yaml'
    bad_root_path.write_text('- not-a-mapping\n', encoding='utf-8')
    with pytest.raises(ValueError, match=r'expected a YAML mapping at root') as exc_root:
        build_agent_services_from_yaml(
            bad_root_path,
            **_base_builder_kwargs(),
            max_concurrent_runs=1,
        )
    assert f'{bad_root_path}: ' in str(exc_root.value)

    bad_schema_path = write_agents_yaml(tmp_path, filename='bad_schema.yaml', tool=[])
    with pytest.raises(ValidationError) as exc_schema:
        build_agent_services_from_yaml(
            bad_schema_path,
            **_base_builder_kwargs(),
            max_concurrent_runs=1,
        )
    assert f"{bad_schema_path}: agent 'default_agent'" in exc_schema.value.__notes__
