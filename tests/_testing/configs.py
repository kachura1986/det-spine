from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from det_spine import AgentConfig

OMIT: Any = object()
_UNSET: Any = object()


def _merge_section(defaults: dict[str, Any], overrides: Any) -> Any:
    """Merge ``overrides`` (mapping or ``BaseModel``) into ``defaults``, stripping keys set to ``OMIT``."""
    if isinstance(overrides, BaseModel):
        overrides = overrides.model_dump()
    if not isinstance(overrides, Mapping):
        return overrides
    merged = {**defaults, **overrides}
    return {k: v for k, v in merged.items() if v is not OMIT}


def model_dict(**overrides: Any) -> dict[str, Any]:
    """Build a valid ``ModelSettings`` mapping with field overrides or ``OMIT`` removals."""
    default_tariff: dict[str, Any] = {
        'input_cost_per_million': 0.15,
        'output_cost_per_million': 0.60,
    }
    defaults: dict[str, Any] = {
        'model_name': 'gpt-4o-mini',
        'temperature': 0,
        'reasoning_effort': None,
        'max_tokens': 8192,
        'tariff': default_tariff,
    }
    if 'tariff' in overrides and isinstance(overrides['tariff'], (Mapping, BaseModel)):
        overrides = {**overrides, 'tariff': _merge_section(default_tariff, overrides['tariff'])}
    return _merge_section(defaults, overrides)


def agent_dict(
        *,
        model: Any = _UNSET,
        policy: Any = _UNSET,
        budget: Any = _UNSET,
        retry: Any = OMIT,
        tool_defaults: Any = _UNSET,
        system_prompt: Any = 'You are a test agent.',
        tools: Any = OMIT,
        toolsets: Any = OMIT,
        postcondition: Any = OMIT,
        output_schema: Any = OMIT,
        **extra: Any,
) -> dict[str, Any]:
    """Build a raw agent configuration mapping for Pydantic or YAML serialization.

    Use ``OMIT`` to remove a top-level or nested key, and ``None`` to emit an explicit ``null``.
    Nested ``BaseModel`` instances (e.g. ``RetrySettings``, ``ContextLimits``) are converted via
    ``model_dump()`` automatically. When ``tool_defaults`` is not specified and both ``tools``
    and ``toolsets`` are empty, ``tool_defaults`` is omitted automatically.
    """
    default_policy: dict[str, Any] = {'empty_limit': 2, 'repeat_limit': 3}
    default_budget: dict[str, Any] = {
        'max_steps': 5,
        'max_seconds': 30,
        'max_tokens': 10_000,
        'max_cost': 0.5,
    }
    default_tool_defaults: dict[str, Any] = {
        'timeout_seconds': 10,
        'max_output_chars': 5000,
    }

    tools_empty = isinstance(tools, (list, tuple)) and len(tools) == 0
    toolsets_empty = (
            toolsets is OMIT
            or toolsets is None
            or (isinstance(toolsets, (list, tuple)) and len(toolsets) == 0)
    )
    if tool_defaults is _UNSET:
        resolved_tool_defaults: Any = OMIT if (tools_empty and toolsets_empty) else default_tool_defaults
    else:
        resolved_tool_defaults = _merge_section(default_tool_defaults, tool_defaults)

    normalized_extra = {
        k: (v.model_dump() if isinstance(v, BaseModel) else v)
        for k, v in extra.items()
    }

    raw: dict[str, Any] = {
        'model': (
            model_dict()
            if model is _UNSET
            else (
                model.model_dump()
                if isinstance(model, BaseModel)
                else (model_dict(**model) if isinstance(model, Mapping) else model)
            )
        ),
        'policy': default_policy if policy is _UNSET else _merge_section(default_policy, policy),
        'budget': default_budget if budget is _UNSET else _merge_section(default_budget, budget),
        'retry': retry.model_dump() if isinstance(retry, BaseModel) else retry,
        'tool_defaults': resolved_tool_defaults,
        'system_prompt': system_prompt,
        'tools': list(tools) if isinstance(tools, tuple) else tools,
        'toolsets': list(toolsets) if isinstance(toolsets, tuple) else toolsets,
        'postcondition': postcondition,
        'output_schema': output_schema,
        **normalized_extra,
    }
    return {k: v for k, v in raw.items() if v is not OMIT}


def make_agent_config(**overrides: Any) -> AgentConfig:
    """Build a validated ``AgentConfig`` using the same defaults as ``agent_dict()``."""
    return AgentConfig.model_validate(agent_dict(**overrides))


def _agents_yaml(
        agents: Mapping[str, Any] | None = None,
        *,
        agent_name: str = 'default_agent',
        **single_agent_overrides: Any,
) -> str:
    """Serialize one or more agent configs to a YAML string."""
    if agents is not None and single_agent_overrides:
        raise ValueError("Pass either 'agents' or single-agent overrides, not both.")
    doc = dict(agents) if agents is not None else {agent_name: agent_dict(**single_agent_overrides)}
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def write_agents_yaml(
        tmp_path: Path,
        agents: Mapping[str, Any] | None = None,
        *,
        filename: str = 'agents.yaml',
        agent_name: str = 'default_agent',
        **single_agent_overrides: Any,
) -> Path:
    """Write an agents YAML config into ``tmp_path`` and return its path."""
    path = tmp_path / filename
    path.write_text(
        _agents_yaml(agents, agent_name=agent_name, **single_agent_overrides),
        encoding='utf-8',
    )
    return path
