"""Contract tests for Pydantic models: extra='forbid', frozen=True, and Reply usage validation."""
from collections.abc import Iterator
from typing import Any

import pytest
from _testing import agent_dict, make_budget_limits, model_dict
from pydantic import BaseModel, ValidationError
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentResult,
    Budget,
    BudgetLimits,
    ContextLimits,
    IncompleteReason,
    ModelSettings,
    Reply,
    RetrySettings,
    TariffRates,
    Task,
    TerminationReason,
    ToolSettings,
)
from det_spine.tools.base_tools import GetDatetimeArgs

_BUDGET_LIMITS = make_budget_limits(max_tokens=1000)


@pytest.mark.parametrize(
    'model_cls,valid_data,frozen_mutation',
    [
        (ModelSettings, model_dict(), ('model_name', 'mutated')),
        (
                TariffRates,
                {'input_cost_per_million': 0.15, 'output_cost_per_million': 0.60},
                ('input_cost_per_million', 1.0),
        ),
        (ToolSettings, {'timeout_seconds': 10.0, 'max_output_chars': 5000}, ('timeout_seconds', 1.0)),
        (AgentPolicy, {'empty_limit': 3, 'repeat_limit': 3}, ('empty_limit', 1)),
        (RetrySettings, {}, ('backoff_seconds', 2.0)),
        (
                BudgetLimits,
                {'max_steps': 5, 'max_seconds': 30.0, 'max_tokens': 1000, 'max_cost': 0.5},
                ('max_steps', 99),
        ),
        (ContextLimits, {}, ('max_messages', 99)),
        (AgentConfig, agent_dict(), ('system_prompt', 'mutated')),
        (Reply, {}, ('text', 'mutated')),
        (
                Task,
                {
                    'system_prompt': 'sys',
                    'initial_messages': [{'role': 'user', 'content': 'hi'}],
                    'budget_limits': _BUDGET_LIMITS,
                },
                ('system_prompt', 'mutated'),
        ),
        (
                AgentResult,
                {
                    'run_id': 'r1',
                    'reason': TerminationReason.DONE,
                    'verified': True,
                    'answer': 'ok',
                    'steps': 1,
                    'tokens': 1,
                    'cost': 0.0,
                    'seconds': 0.1,
                    'history_len': 1,
                    'trace_path': None,
                },
                ('answer', 'mutated'),
        ),
        (GetDatetimeArgs, {'timezone': 'UTC'}, None),
        (Budget, {'limits': _BUDGET_LIMITS}, None),
    ],
    ids=[
        'ModelSettings',
        'TariffRates',
        'ToolSettings',
        'AgentPolicy',
        'RetrySettings',
        'BudgetLimits',
        'ContextLimits',
        'AgentConfig',
        'Reply',
        'Task',
        'AgentResult',
        'GetDatetimeArgs',
        'Budget',
    ],
)
def test_pydantic_models_forbid_extra_fields_and_respect_frozen(
        model_cls: type[BaseModel],
        valid_data: dict[str, Any],
        frozen_mutation: tuple[str, Any] | None,
) -> None:
    """All Pydantic models reject unknown keys (extra='forbid'), and frozen models forbid field mutation."""
    bad_data = {**valid_data, '__unexpected_extra__': 1}

    with pytest.raises(ValidationError) as kw_exc:
        model_cls(**bad_data)
    assert kw_exc.value.errors()[0]['type'] == 'extra_forbidden'

    with pytest.raises(ValidationError) as dict_exc:
        model_cls.model_validate(bad_data)
    assert dict_exc.value.errors()[0]['type'] == 'extra_forbidden'

    if frozen_mutation is not None:
        field_name, mutated_value = frozen_mutation
        instance = model_cls.model_validate(valid_data)
        with pytest.raises(ValidationError):
            setattr(instance, field_name, mutated_value)


def test_reply_defaults_and_strict_usage_validation() -> None:
    """Reply enforces non-negative strict int token counts and non-negative finite cost."""
    default_reply = Reply()
    assert default_reply.text == ''
    assert default_reply.tool_calls == []
    assert default_reply.model == ''
    assert default_reply.in_tokens == 0
    assert default_reply.out_tokens == 0
    assert default_reply.cached_tokens == 0
    assert default_reply.cache_write_tokens == 0
    assert default_reply.reasoning_tokens == 0
    assert default_reply.cost == 0.0
    assert default_reply.incomplete_reason is None

    valid_reply = Reply(
        in_tokens=10,
        out_tokens=5,
        cached_tokens=4,
        cache_write_tokens=3,
        reasoning_tokens=2,
        cost=0.001,
    )
    assert valid_reply.in_tokens == 10
    assert valid_reply.out_tokens == 5
    assert valid_reply.cached_tokens == 4
    assert valid_reply.cache_write_tokens == 3
    assert valid_reply.reasoning_tokens == 2
    assert valid_reply.cost == pytest.approx(0.001)

    for field_name in ('in_tokens', 'out_tokens', 'cached_tokens', 'cache_write_tokens', 'reasoning_tokens'):
        for bad_token in (-1, True, False, 1.0, '10'):
            with pytest.raises(ValidationError, match=field_name):
                Reply(**{field_name: bad_token})  # type: ignore[arg-type]

    for bad_cost in (-0.01, float('inf'), float('-inf'), float('nan')):
        with pytest.raises(ValidationError, match='cost'):
            Reply(cost=bad_cost)


@pytest.mark.parametrize('reason', list(IncompleteReason))
def test_reply_accepts_incomplete_reason_enum_and_rejects_arbitrary_strings(reason: IncompleteReason) -> None:
    """Reply accepts IncompleteReason enum members (and matching string values) and rejects unknown strings."""
    assert Reply(incomplete_reason=reason).incomplete_reason is reason
    assert Reply(incomplete_reason=reason.value).incomplete_reason is reason  # type: ignore[arg-type]

    for bad_reason in ('', 'length', 'invalid_reason', 'MAX_OUTPUT_TOKENS'):
        with pytest.raises(ValidationError, match='incomplete_reason'):
            Reply(incomplete_reason=bad_reason)  # type: ignore[arg-type]


_FORBIDDEN_SCHEMA_RST_TOKENS: tuple[str, ...] = (
    '``',
    ':class:',
    ':func:',
    ':mod:',
    ':meth:',
    ':attr:',
    ':data:',
)

_PUBLIC_SCHEMA_MODELS: tuple[type[BaseModel], ...] = (
    AgentConfig,
    ModelSettings,
    ToolSettings,
    AgentPolicy,
    RetrySettings,
    BudgetLimits,
    TariffRates,
    ContextLimits,
    AgentResult,
    Task,
    Reply,
    GetDatetimeArgs,
)


class _CallableTolerantJsonSchemaGenerator(GenerateJsonSchema):
    """Allow JSON Schema generation for in-process models (Task) carrying Python Callable fields."""

    def handle_invalid_for_json_schema(self, schema: Any, error_info: str) -> JsonSchemaValue:
        if error_info in ('core_schema.CallableSchema', 'core_schema.IsSubclassSchema'):
            return {}
        return super().handle_invalid_for_json_schema(schema, error_info)


def _iter_schema_field_descriptions(node: Any, *, path: str = '$') -> Iterator[tuple[str, str]]:
    """Yield ``(json_path, description)`` for field properties in ``model_json_schema()``, skipping model docstrings."""
    if not isinstance(node, dict):
        return

    props = node.get('properties')
    if isinstance(props, dict):
        for field_name, prop_schema in props.items():
            prop_path = f'{path}.properties.{field_name}'
            if isinstance(prop_schema, dict):
                desc = prop_schema.get('description')
                if isinstance(desc, str):
                    yield prop_path, desc
                yield from _iter_schema_field_descriptions(prop_schema, path=prop_path)

    for defs_key in ('$defs', 'definitions'):
        defs = node.get(defs_key)
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                yield from _iter_schema_field_descriptions(def_schema, path=f'{path}.{defs_key}.{def_name}')

    for combinator in ('anyOf', 'oneOf', 'allOf'):
        branches = node.get(combinator)
        if isinstance(branches, list):
            for idx, branch in enumerate(branches):
                yield from _iter_schema_field_descriptions(branch, path=f'{path}.{combinator}[{idx}]')

    if 'items' in node:
        yield from _iter_schema_field_descriptions(node['items'], path=f'{path}.items')


@pytest.mark.parametrize('model_cls', _PUBLIC_SCHEMA_MODELS, ids=lambda cls: cls.__name__)
def test_public_model_json_schema_field_descriptions_contain_no_rst_markup(
        model_cls: type[BaseModel],
) -> None:
    """Public Pydantic field descriptions in model_fields and model_json_schema() stay free of Sphinx/RST markup."""
    schema = (
        model_cls.model_json_schema(schema_generator=_CallableTolerantJsonSchemaGenerator)
        if model_cls is Task
        else model_cls.model_json_schema()
    )
    assert isinstance(schema.get('properties'), dict)

    violations: list[str] = []

    for field_name, field_info in model_cls.model_fields.items():
        desc = field_info.description
        if isinstance(desc, str):
            for token in _FORBIDDEN_SCHEMA_RST_TOKENS:
                if token in desc:
                    violations.append(f'{model_cls.__name__}.model_fields[{field_name!r}] contains {token!r}: {desc!r}')

    for json_path, desc in _iter_schema_field_descriptions(schema):
        for token in _FORBIDDEN_SCHEMA_RST_TOKENS:
            if token in desc:
                violations.append(f'{model_cls.__name__} {json_path} contains {token!r}: {desc!r}')

    assert not violations, 'RST/Sphinx markup leaked into field descriptions:\n' + '\n'.join(violations)
