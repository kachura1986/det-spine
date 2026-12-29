import sys
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_args

import pytest
from _testing import (
    BAD_BLANK_STRS,
    BAD_POSITIVE_INTS,
    BAD_TEMP_LOG_LEVELS,
    OMIT,
    agent_dict,
    make_agent_config,
    model_dict,
    write_agents_yaml,
)
from pydantic import ValidationError

from det_spine import (
    DEFAULT_CONTEXT_LIMITS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_RETRY_SETTINGS,
    MIN_EXPECTED_TOKENS,
    ContextLimits,
    ReasoningEffort,
    RetrySettings,
    parse_agent_configs,
)
from det_spine.config import AgentConfig, ModelSettings, ToolSettings, load_agent_configs

# ---------------------------------------------------------------------------
# AgentConfig: mandatory per-agent blocks, defaults, and in-memory validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('missing_field', ['model', 'tool_defaults', 'system_prompt'])
def test_agent_config_requires_mandatory_fields(missing_field: str):
    """model, tool_defaults, and system_prompt are mandatory: a forgotten field fails at startup, not at first request."""
    with pytest.raises(ValidationError, match=missing_field):
        AgentConfig.model_validate(agent_dict(**{missing_field: OMIT}))


def test_agent_config_optional_fields_default_to_none():
    """Omitted optional fields default to None (or default settings/empty tuple) so minimal YAML configs stay valid."""
    cfg = make_agent_config()

    assert cfg.model.provider is None
    assert cfg.model.tariff.cached_input_cost_per_million is None
    assert cfg.model.tariff.cache_write_cost_per_million is None
    assert cfg.model.tariff.reasoning_output_cost_per_million is None
    assert cfg.model.strict_usage is False
    assert cfg.model.request_timeout_seconds == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert cfg.model.parallel_tool_calls is None
    assert cfg.model.seed is None
    assert cfg.model.extra_body is None
    assert cfg.retry == DEFAULT_RETRY_SETTINGS
    assert cfg.context == DEFAULT_CONTEXT_LIMITS
    assert cfg.tools is None
    assert cfg.toolsets == ()
    assert cfg.postcondition is None
    assert cfg.output_schema is None
    assert cfg.max_concurrent_runs is None


def test_agent_config_max_concurrent_runs_accepts_none_and_positive_int():
    assert make_agent_config(max_concurrent_runs=None).max_concurrent_runs is None
    assert make_agent_config(max_concurrent_runs=3).max_concurrent_runs == 3


@pytest.mark.parametrize('bad_value', (*BAD_POSITIVE_INTS, 1.0, '2'))
def test_agent_config_max_concurrent_runs_validation(bad_value: Any):
    with pytest.raises(ValidationError, match='max_concurrent_runs'):
        AgentConfig.model_validate(agent_dict(max_concurrent_runs=bad_value))


# ---------------------------------------------------------------------------
# AgentConfig._check_budget_tokens: pre-flight token floor
# ---------------------------------------------------------------------------

def test_agent_config_budget_tokens_below_min_rejected_and_boundary_allowed():
    """budget.max_tokens below MIN_EXPECTED_TOKENS fails fast; exact equality is accepted."""
    with pytest.raises(ValidationError, match='MIN_EXPECTED_TOKENS'):
        make_agent_config(budget={'max_tokens': MIN_EXPECTED_TOKENS - 1})

    cfg = make_agent_config(budget={'max_tokens': MIN_EXPECTED_TOKENS})
    assert cfg.budget.max_tokens == MIN_EXPECTED_TOKENS


# ---------------------------------------------------------------------------
# ModelSettings & ToolSettings: bounds, ReasoningEffort, required & nullable fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('field,value', [
    ('temperature', 3),  # > le=2
    ('temperature', -0.1),  # < ge=0
    ('temperature', float('inf')),
    ('temperature', float('-inf')),
    ('temperature', float('nan')),
    ('reasoning_effort', 'ultra'),  # not in ReasoningEffort Literal
    ('max_tokens', 0),  # > gt=0
    ('tariff', OMIT),
    ('tariff', None),
    ('tariff', {'input_cost_per_million': -1}),  # TariffRates schema delegation (full matrix in domain/test_budget.py)
    ('strict_usage', None),
    ('request_timeout_seconds', 0),
    ('request_timeout_seconds', -1.0),
    ('request_timeout_seconds', float('inf')),
    ('request_timeout_seconds', float('-inf')),
    ('request_timeout_seconds', float('nan')),
])
def test_model_settings_bounds(field: str, value: Any):
    """Out-of-range, non-finite, or invalid values are rejected at validation time (fail-fast on startup)."""
    with pytest.raises(ValidationError):
        ModelSettings.model_validate(model_dict(**{field: value}))


@pytest.mark.parametrize('effort', [None, *get_args(ReasoningEffort)])
def test_model_settings_accepts_all_reasoning_effort_values(effort: ReasoningEffort | None):
    """ModelSettings accepts None and every ReasoningEffort Literal value independently of temperature."""
    cfg = ModelSettings.model_validate(model_dict(temperature=None, reasoning_effort=effort))
    assert cfg.temperature is None
    assert cfg.reasoning_effort == effort


@pytest.mark.parametrize('field_name', ['model_name', 'provider'])
@pytest.mark.parametrize('blank_value', BAD_BLANK_STRS)
def test_model_settings_rejects_blank_string_fields(field_name: str, blank_value: str):
    """Empty or whitespace-only model_name or provider fails validation at startup."""
    with pytest.raises(ValidationError, match=field_name):
        ModelSettings.model_validate(model_dict(**{field_name: blank_value}))


# ---------------------------------------------------------------------------
# ModelSettings: gateway parameters (parallel_tool_calls, seed, extra_body)
# ---------------------------------------------------------------------------

class _SubStrKey(str):
    pass


class _KeyEnum(StrEnum):
    PROVIDER = 'provider'


@pytest.mark.parametrize('valid_value', [None, True, False], ids=['none', 'true', 'false'])
def test_model_settings_parallel_tool_calls_accepts_strict_bool_or_none(valid_value: bool | None):
    cfg = ModelSettings.model_validate(model_dict(parallel_tool_calls=valid_value))
    assert cfg.parallel_tool_calls is valid_value


@pytest.mark.parametrize(
    'bad_value',
    [1, 0, 'true', 'false', 'yes', 1.0, []],
    ids=['int_1', 'int_0', 'str_true', 'str_false', 'str_yes', 'float_1', 'list'],
)
def test_model_settings_parallel_tool_calls_rejects_non_bool(bad_value: Any):
    with pytest.raises(ValidationError, match='parallel_tool_calls'):
        ModelSettings.model_validate(model_dict(parallel_tool_calls=bad_value))


@pytest.mark.parametrize('valid_seed', [None, 0, 42, -1], ids=['none', 'zero', 'positive', 'negative'])
def test_model_settings_seed_accepts_strict_int_or_none(valid_seed: int | None):
    cfg = ModelSettings.model_validate(model_dict(seed=valid_seed))
    assert cfg.seed == valid_seed
    if valid_seed is not None:
        assert type(cfg.seed) is int


@pytest.mark.parametrize(
    'bad_seed',
    [True, False, 0.0, 1.0, 42.5, float('nan'), float('inf'), float('-inf'), '42'],
    ids=['bool_true', 'bool_false', 'float_0', 'float_1', 'float_frac', 'nan', 'inf', 'neg_inf', 'str'],
)
def test_model_settings_seed_rejects_bool_float_and_non_int(bad_seed: Any):
    with pytest.raises(ValidationError, match='seed'):
        ModelSettings.model_validate(model_dict(seed=bad_seed))


def test_model_settings_extra_body_accepts_json_structures_dag_and_stores_deep_copy():
    """extra_body accepts None, empty/nested JSON dicts, and acyclic shared references while isolating mutations."""
    assert ModelSettings.model_validate(model_dict(extra_body=None)).extra_body is None
    assert ModelSettings.model_validate(model_dict(extra_body={})).extra_body == {}

    shared_order = ['vllm', 'tgi']
    raw_body: dict[str, Any] = {
        'provider': {
            'order': shared_order,
            'fallback_order': shared_order,
            'allow_fallbacks': False,
        },
        'top_k': 40,
        'repetition_penalty': 1.05,
        'nullable': None,
        'nested_list': [{'k': [1, True, 'ok']}],
    }

    cfg = ModelSettings.model_validate(model_dict(extra_body=raw_body))
    assert cfg.extra_body == raw_body
    assert cfg.extra_body is not raw_body
    assert cfg.extra_body is not None
    assert cfg.extra_body['provider'] is not raw_body['provider']
    assert cfg.extra_body['provider']['order'] is not shared_order

    # Mutating caller-owned containers after construction must not affect ModelSettings.extra_body
    raw_body['injected'] = True
    raw_body['provider']['allow_fallbacks'] = True
    shared_order.append('mutated')
    raw_body['nested_list'][0]['k'].append('mutated')

    assert 'injected' not in cfg.extra_body
    assert cfg.extra_body['provider']['allow_fallbacks'] is False
    assert cfg.extra_body['provider']['order'] == ['vllm', 'tgi']
    assert cfg.extra_body['nested_list'] == [{'k': [1, True, 'ok']}]


@pytest.mark.parametrize(
    'bad_extra_body',
    [
        ['not', 'a', 'dict'],
        '{"k": 1}',
        123,
        MappingProxyType({'k': 1}),
        {'nested': MappingProxyType({'k': 1})},
        {1: 'int_key'},
        {True: 'bool_key'},
        {None: 'none_key'},
        {_SubStrKey('k'): 'subclass_key'},
        {_KeyEnum.PROVIDER: 'enum_key'},
        {'nested': {1: 'nested_int_key'}},
        {'nested_list': [{_SubStrKey('k'): 'in_list'}]},
        {'nan': float('nan')},
        {'inf': float('inf')},
        {'neg_inf': float('-inf')},
        {'nested': {'items': [1, float('nan')]}},
        {'bad_set': {1, 2}},
        {'bad_bytes': b'raw'},
        {'bad_path': Path('a.txt')},
        {'bad_obj': object()},
    ],
    ids=[
        'top_list',
        'top_str',
        'top_int',
        'top_mapping_proxy',
        'nested_mapping_proxy',
        'int_key',
        'bool_key',
        'none_key',
        'str_subclass_key',
        'strenum_key',
        'nested_int_key',
        'list_dict_str_subclass_key',
        'nan_value',
        'inf_value',
        'neg_inf_value',
        'nested_nan_value',
        'set_value',
        'bytes_value',
        'path_value',
        'object_value',
    ],
)
def test_model_settings_extra_body_rejects_invalid_keys_types_and_non_json_values(bad_extra_body: Any):
    with pytest.raises(ValidationError, match='extra_body'):
        ModelSettings.model_validate(model_dict(extra_body=bad_extra_body))


def test_model_settings_extra_body_rejects_cyclic_structures():
    """Direct dict cycles, list cycles, and mutual dict cycles fail fast with ValidationError."""
    cyclic_dict: dict[str, Any] = {}
    cyclic_dict['self'] = cyclic_dict

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)

    mutual_a: dict[str, Any] = {}
    mutual_b: dict[str, Any] = {'a': mutual_a}
    mutual_a['b'] = mutual_b

    for payload in (cyclic_dict, {'items': cyclic_list}, mutual_a):
        with pytest.raises(ValidationError, match='cyclic'):
            ModelSettings.model_validate(model_dict(extra_body=payload))


def test_model_settings_extra_body_rejects_deeply_nested_acyclic_structures():
    """Deeply nested acyclic structures hitting RecursionError in copy.deepcopy convert to ValidationError."""
    depth = max(450, sys.getrecursionlimit() // 2)
    deep_body: dict[str, Any] = {'leaf': 1}
    for _ in range(depth):
        deep_body = {'nested': deep_body}

    with pytest.raises(ValidationError, match='extra_body'):
        ModelSettings.model_validate(model_dict(extra_body=deep_body))

    with pytest.raises(ValidationError, match='extra_body') as exc_parse:
        parse_agent_configs(
            {'deep_gw': agent_dict(model={'extra_body': deep_body})},
            source='inline',
        )
    assert "inline: agent 'deep_gw'" in exc_parse.value.__notes__


def test_model_settings_gateway_params_yaml_round_trip_anchors_and_error_notes(tmp_path: Path):
    """Gateway params survive YAML round-trip (including YAML anchors) and enrich ValidationError.__notes__."""
    anchors_yaml = tmp_path / 'gateway_anchors.yaml'
    anchors_yaml.write_text(
        """
gateway_agent:
  model:
    model_name: gpt-4o-mini
    temperature: 0.0
    reasoning_effort: null
    max_tokens: 1024
    parallel_tool_calls: false
    seed: 0
    extra_body:
      shared_order: &route_order
        - primary
        - fallback
      provider:
        order: *route_order
        allow_fallbacks: true
      top_k: 40
    tariff:
      input_cost_per_million: 0.15
      output_cost_per_million: 0.60
  policy:
    empty_limit: 2
    repeat_limit: 3
  budget:
    max_steps: 5
    max_seconds: 30
    max_tokens: 10000
    max_cost: 0.5
  system_prompt: You are a test agent.
  tools: []
""",
        encoding='utf-8',
    )

    configs = load_agent_configs(anchors_yaml)
    model_cfg = configs['gateway_agent'].model
    assert model_cfg.parallel_tool_calls is False
    assert model_cfg.seed == 0
    assert model_cfg.extra_body == {
        'shared_order': ['primary', 'fallback'],
        'provider': {'order': ['primary', 'fallback'], 'allow_fallbacks': True},
        'top_k': 40,
    }

    # Invalid extra_body / seed through parse_agent_configs still surfaces ValidationError with agent note
    with pytest.raises(ValidationError) as exc_parse:
        parse_agent_configs(
            {'bad_gw': agent_dict(model={'extra_body': {'bad': object()}})},
            source='inline',
        )
    assert "inline: agent 'bad_gw'" in exc_parse.value.__notes__

    bad_yaml = write_agents_yaml(tmp_path, filename='bad_seed.yaml', model={'seed': 1.5})
    with pytest.raises(ValidationError) as exc_yaml:
        load_agent_configs(bad_yaml)
    assert f"{bad_yaml}: agent 'default_agent'" in exc_yaml.value.__notes__


@pytest.mark.parametrize('field,value', [
    ('timeout_seconds', 0),
    ('timeout_seconds', -1.0),
    ('timeout_seconds', float('inf')),
    ('timeout_seconds', float('nan')),
    ('max_output_chars', 0),
    ('max_output_chars', -10),
])
def test_tool_settings_bounds(field: str, value: float | int):
    """Non-positive or non-finite tool default limits are rejected at validation time."""
    bad = {
        'timeout_seconds': 10.0,
        'max_output_chars': 5000,
    }
    bad[field] = value

    with pytest.raises(ValidationError):
        ToolSettings.model_validate(bad)


def test_tool_settings_temporary_failure_log_level_validation_and_yaml(tmp_path: Path):
    """ToolSettings defaults temporary_failure_log_level to 'warning', parses YAML values, and rejects invalid levels."""
    default_ts = ToolSettings(timeout_seconds=10.0, max_output_chars=5000)
    assert default_ts.temporary_failure_log_level == 'warning'

    for valid_level in ('warning', 'info', 'debug'):
        ts = ToolSettings.model_validate({
            'timeout_seconds': 10.0,
            'max_output_chars': 5000,
            'temporary_failure_log_level': valid_level,
        })
        assert ts.temporary_failure_log_level == valid_level

    for bad_level in BAD_TEMP_LOG_LEVELS:
        with pytest.raises(ValidationError, match='temporary_failure_log_level'):
            ToolSettings.model_validate({
                'timeout_seconds': 10.0,
                'max_output_chars': 5000,
                'temporary_failure_log_level': bad_level,
            })

    path = write_agents_yaml(
        tmp_path,
        filename='tool_log_levels.yaml',
        agents={
            'default_agent': agent_dict(),
            'info_agent': agent_dict(tool_defaults={'temporary_failure_log_level': 'info'}),
            'debug_agent': agent_dict(tool_defaults={'temporary_failure_log_level': 'debug'}),
        },
    )
    configs = load_agent_configs(path)
    assert configs['default_agent'].tool_defaults is not None
    assert configs['default_agent'].tool_defaults.temporary_failure_log_level == 'warning'
    assert configs['info_agent'].tool_defaults is not None
    assert configs['info_agent'].tool_defaults.temporary_failure_log_level == 'info'
    assert configs['debug_agent'].tool_defaults is not None
    assert configs['debug_agent'].tool_defaults.temporary_failure_log_level == 'debug'


@pytest.mark.parametrize('missing_field', ['temperature', 'reasoning_effort'])
def test_model_settings_requires_explicit_temperature_and_reasoning_effort(missing_field: str):
    """Omitting temperature or reasoning_effort fails validation so null must be specified explicitly."""
    with pytest.raises(ValidationError, match=missing_field):
        ModelSettings.model_validate(model_dict(**{missing_field: OMIT}))


# ---------------------------------------------------------------------------
# load_agent_configs: comprehensive YAML round-trip & root-level validation
# ---------------------------------------------------------------------------

def test_load_agent_configs_comprehensive_yaml_round_trip(tmp_path: Path):
    """Multi-agent YAML round-trip preserves explicit fields, null/defaults, tools: [], toolsets, and reasoning_effort null vs 'none'."""
    path = write_agents_yaml(
        tmp_path,
        filename='agents_config.yaml',
        agents={
            'full_explicit': agent_dict(
                model={
                    'model_name': 'gpt-5-mini',
                    'provider': 'openai',
                    'temperature': 0.2,
                    'reasoning_effort': 'none',
                    'max_tokens': 8192,
                    'strict_usage': True,
                    'request_timeout_seconds': 45.5,
                    'tariff': {
                        'input_cost_per_million': 0.15,
                        'output_cost_per_million': 0.60,
                        'cached_input_cost_per_million': 0.05,
                        'cache_write_cost_per_million': 0.20,
                        'reasoning_output_cost_per_million': 1.20,
                    },
                },
                policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
                budget={'max_steps': 12, 'max_seconds': 120, 'max_tokens': 100_000, 'max_cost': 0.5},
                retry={'max_retries': 2, 'backoff_seconds': 0.25, 'min_timeout_seconds': 2.5},
                context={
                    'max_messages': 20,
                    'max_estimated_chars': 20_000,
                    'reserved_output_chars': 2_000,
                    'per_tool_msg_limit': 1_000,
                    'multimodal_part_weight': 500,
                    'chars_per_token': 2,
                },
                tool_defaults={'timeout_seconds': 15.5, 'max_output_chars': 12_000},
                system_prompt='You are a helpful agent.',
                tools=['get_datetime', 'search_products'],
                postcondition='valid_json_report',
                max_concurrent_runs=3,
            ),
            'defaults_and_nulls': agent_dict(
                model={
                    'provider': None,
                    'temperature': None,
                    'reasoning_effort': None,
                    'strict_usage': OMIT,
                    'request_timeout_seconds': OMIT,
                    'tariff': {
                        'cached_input_cost_per_million': None,
                        'cache_write_cost_per_million': 0.0,
                        'reasoning_output_cost_per_million': OMIT,
                    },
                },
                postcondition=None,
                max_concurrent_runs=None,
            ),
            'toolless_omitted_defaults': agent_dict(
                tools=[],
                tool_defaults=OMIT,
                retry={'max_retries': 0, 'backoff_seconds': 0.0},
                context={'max_messages': 15, 'per_tool_msg_limit': 1_500, 'chars_per_token': 2.5},
            ),
            'toolless_null_defaults': agent_dict(
                tools=[],
                tool_defaults=None,
            ),
            'toolsets_only': agent_dict(
                tools=[],
                toolsets=['entities'],
                tool_defaults={'timeout_seconds': 5.0, 'max_output_chars': 2000},
            ),
        },
    )

    configs = load_agent_configs(path)
    assert list(configs) == [
        'full_explicit',
        'defaults_and_nulls',
        'toolless_omitted_defaults',
        'toolless_null_defaults',
        'toolsets_only',
    ]

    full = configs['full_explicit']
    assert full.model.model_name == 'gpt-5-mini'
    assert full.model.provider == 'openai'
    assert full.model.temperature == 0.2
    assert full.model.reasoning_effort == 'none'
    assert full.model.max_tokens == 8192  # per-call max_output_tokens
    assert full.budget.max_tokens == 100_000  # run-wide token budget
    assert full.model.max_tokens != full.budget.max_tokens
    assert full.model.strict_usage is True
    assert full.model.request_timeout_seconds == 45.5
    assert full.model.tariff.cached_input_cost_per_million == 0.05
    assert full.model.tariff.cache_write_cost_per_million == 0.20
    assert full.model.tariff.reasoning_output_cost_per_million == 1.20
    assert full.retry == RetrySettings(max_retries=2, backoff_seconds=0.25, min_timeout_seconds=2.5)
    assert full.context == ContextLimits(
        max_messages=20,
        max_estimated_chars=20_000,
        reserved_output_chars=2_000,
        per_tool_msg_limit=1_000,
        multimodal_part_weight=500,
        chars_per_token=2,
    )
    assert full.tool_defaults is not None
    assert full.tool_defaults.timeout_seconds == 15.5
    assert full.tool_defaults.max_output_chars == 12_000
    assert full.system_prompt == 'You are a helpful agent.'
    assert full.tools == ('get_datetime', 'search_products')
    assert full.postcondition == 'valid_json_report'
    assert full.max_concurrent_runs == 3

    nulls = configs['defaults_and_nulls']
    assert nulls.model.provider is None
    assert nulls.model.temperature is None
    assert nulls.model.reasoning_effort is None
    assert nulls.model.strict_usage is False
    assert nulls.model.request_timeout_seconds == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert nulls.model.tariff.cached_input_cost_per_million is None
    assert nulls.model.tariff.cache_write_cost_per_million == 0.0
    assert nulls.model.tariff.reasoning_output_cost_per_million is None
    assert nulls.retry == DEFAULT_RETRY_SETTINGS
    assert nulls.context == DEFAULT_CONTEXT_LIMITS
    assert nulls.postcondition is None
    assert nulls.max_concurrent_runs is None

    toolless_omit = configs['toolless_omitted_defaults']
    assert toolless_omit.tools == ()
    assert toolless_omit.tool_defaults is None
    assert toolless_omit.retry == RetrySettings(max_retries=0, backoff_seconds=0.0)
    assert toolless_omit.context == ContextLimits(
        max_messages=15,
        per_tool_msg_limit=1_500,
        chars_per_token=2.5,
    )

    toolless_null = configs['toolless_null_defaults']
    assert toolless_null.tools == ()
    assert toolless_null.tool_defaults is None

    ts_only = configs['toolsets_only']
    assert ts_only.tools == ()
    assert ts_only.toolsets == ('entities',)
    assert ts_only.tool_defaults is not None


@pytest.mark.parametrize(
    'yaml_text',
    ['', '# comment-only file\n', 'null\n'],
    ids=['empty', 'comments_only', 'explicit_null'],
)
def test_load_agent_configs_empty_yaml_returns_empty_dict(tmp_path: Path, yaml_text: str):
    """Empty, comment-only, or explicit-null YAML files parse as {} rather than failing on None."""
    path = tmp_path / 'empty.yaml'
    path.write_text(yaml_text, encoding='utf-8')

    assert load_agent_configs(path) == {}


@pytest.mark.parametrize(
    'yaml_text',
    ['- a\n', '[]\n', '"str"\n', '""\n', '42\n', '0\n', 'false\n'],
    ids=['list', 'empty_list', 'str', 'empty_str', 'int', 'zero', 'false'],
)
def test_load_agent_configs_rejects_non_mapping_root(tmp_path: Path, yaml_text: str):
    """Non-mapping YAML roots (including falsy [], '', 0, false) raise ValueError naming the file."""
    path = tmp_path / 'invalid_root.yaml'
    path.write_text(yaml_text, encoding='utf-8')

    with pytest.raises(ValueError) as exc_info:
        load_agent_configs(path)

    assert f"{path}: expected a YAML mapping at root" in str(exc_info.value)


@pytest.mark.parametrize(
    'agent_key',
    ['123', '""', '"   "'],
    ids=['int_key', 'empty_key', 'whitespace_key'],
)
def test_load_agent_configs_rejects_invalid_agent_names(tmp_path: Path, agent_key: str):
    """Non-string or blank agent keys at the YAML root fail fast with ValueError naming the file."""
    path = tmp_path / 'agents.yaml'
    path.write_text(f"{agent_key}:\n  system_prompt: hi\n", encoding='utf-8')

    with pytest.raises(ValueError) as exc_info:
        load_agent_configs(path)

    assert f"{path}: agent name must be a non-empty string" in str(exc_info.value)


# ---------------------------------------------------------------------------
# parse_agent_configs: in-memory validation without file I/O
# ---------------------------------------------------------------------------

def test_parse_agent_configs_none_and_empty_mapping_return_empty_dict():
    """None and {} both parse to an empty agent catalog without touching the filesystem."""
    assert parse_agent_configs(None) == {}
    assert parse_agent_configs({}) == {}


def test_parse_agent_configs_valid_mapping_preserves_order():
    """A valid multi-agent mapping returns AgentConfig instances keyed in insertion order."""
    raw = {
        'alpha': agent_dict(),
        'beta': agent_dict(system_prompt='Second agent.'),
    }

    configs = parse_agent_configs(raw)

    assert list(configs) == ['alpha', 'beta']
    assert all(isinstance(cfg, AgentConfig) for cfg in configs.values())
    assert configs['beta'].system_prompt == 'Second agent.'


@pytest.mark.parametrize('raw', [['a'], 42, 'str', False], ids=['list', 'int', 'str', 'false'])
@pytest.mark.parametrize('source', [None, 'inline'], ids=['no_source', 'inline_source'])
def test_parse_agent_configs_rejects_non_mapping_root(raw: Any, source: str | None):
    """Non-mapping roots raise ValueError with optional source prefix."""
    with pytest.raises(ValueError, match='expected a YAML mapping at root') as exc_info:
        parse_agent_configs(raw, source=source)

    message = str(exc_info.value)
    if source is None:
        assert not message.startswith('None: ')
    else:
        assert message.startswith(f'{source}: ')


@pytest.mark.parametrize('bad_name', ['', ' ', 123], ids=['empty', 'whitespace', 'int'])
@pytest.mark.parametrize('source', [None, 'inline'], ids=['no_source', 'inline_source'])
def test_parse_agent_configs_rejects_invalid_agent_names(bad_name: Any, source: str | None):
    """Blank or non-string agent names raise ValueError with optional source prefix."""
    with pytest.raises(ValueError, match='agent name must be a non-empty string') as exc_info:
        parse_agent_configs({bad_name: agent_dict()}, source=source)

    message = str(exc_info.value)
    if source is None:
        assert not message.startswith('None: ')
    else:
        assert message.startswith(f'{source}: ')


@pytest.mark.parametrize('source', [None, 'inline'], ids=['no_source', 'inline_source'])
def test_parse_agent_configs_enriches_validation_error_notes(source: str | None):
    """Schema ValidationError gains an agent-name note with optional source prefix."""
    with pytest.raises(ValidationError) as exc_info:
        parse_agent_configs({'default_agent': agent_dict(tool=[])}, source=source)

    expected_note = (
        f"{source}: agent 'default_agent'" if source is not None else "agent 'default_agent'"
    )
    assert expected_note in exc_info.value.__notes__


# ---------------------------------------------------------------------------
# AgentConfig.tools, toolsets & tool_defaults: conditional per-agent tool configuration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'overrides,expected_match',
    [
        ({'tools': [], 'tool_defaults': {}}, 'tool_defaults cannot be set when tools is empty'),
        ({'tools': ['get_datetime'], 'tool_defaults': OMIT}, 'tool_defaults is required'),
        ({'tools': OMIT, 'tool_defaults': None}, 'tool_defaults is required'),
        ({'tools': [], 'toolsets': ['entities'], 'tool_defaults': OMIT}, 'tool_defaults is required'),
    ],
    ids=[
        'empty_tools_with_tool_defaults',
        'non_empty_tools_without_tool_defaults',
        'omitted_tools_with_null_tool_defaults',
        'empty_tools_with_toolsets_without_tool_defaults',
    ],
)
def test_agent_config_rejects_mismatched_tools_toolsets_and_tool_defaults(
        overrides: dict[str, Any],
        expected_match: str,
):
    """Mismatched tools, toolsets, and tool_defaults fail fast at validation time."""
    with pytest.raises(ValidationError, match=expected_match):
        AgentConfig.model_validate(agent_dict(**overrides))


@pytest.mark.parametrize('field_name', ['tools', 'toolsets'])
@pytest.mark.parametrize('names', [
    ['dup', 'dup'],
    [''],
    ['   '],
], ids=['duplicate', 'empty', 'whitespace'])
def test_agent_config_tools_and_toolsets_reject_invalid_names(field_name: str, names: list[str]):
    """Duplicate or blank tool/toolset names fail at parse time (fail-fast on startup)."""
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(agent_dict(**{field_name: names}))


# ---------------------------------------------------------------------------
# Blank string fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('field_name', ['system_prompt', 'postcondition', 'output_schema'])
@pytest.mark.parametrize('blank_value', BAD_BLANK_STRS)
def test_agent_config_rejects_blank_string_fields(field_name: str, blank_value: str):
    """Empty or whitespace-only string fields are rejected with ValidationError."""
    with pytest.raises(ValidationError, match=field_name):
        AgentConfig.model_validate(agent_dict(**{field_name: blank_value}))


def test_agent_config_output_schema_yaml_round_trip(tmp_path: Path):
    """output_schema survives an agents.yaml write/load round-trip as a plain string reference."""
    path = write_agents_yaml(tmp_path, output_schema='classification')

    configs = load_agent_configs(path)

    assert configs['default_agent'].output_schema == 'classification'

    cfg = make_agent_config(output_schema='classification')
    assert cfg.output_schema == 'classification'


# ---------------------------------------------------------------------------
# load_agent_configs: ValidationError.__notes__ enrichment (including typos)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('overrides', 'expected_error_type', 'expected_loc'),
    [
        ({'tool': []}, 'extra_forbidden', ('tool',)),
        ({'model': {'tariff': {'input_cost_per_milion': 0.15}}}, 'extra_forbidden',
         ('model', 'tariff', 'input_cost_per_milion')),
        ({'context': {'max_estimated_chars': 500, 'reserved_output_chars': 500}}, 'value_error', ('context',)),
        ({'retry': {'max_retries': 3}}, 'less_than_equal', ('retry', 'max_retries')),
        ({'max_concurrent_runs': 0}, 'greater_than', ('max_concurrent_runs',)),
        ({'model': {'temperature': float('nan')}}, 'finite_number', ('model', 'temperature')),
    ],
    ids=[
        'agent_tool_typo',
        'model_tariff_typo',
        'context_headroom',
        'retry_over_max',
        'max_concurrent_runs_zero',
        'non_finite_temperature',
    ],
)
def test_load_agent_configs_attaches_source_note_on_validation_error(
        tmp_path: Path,
        overrides: dict[str, Any],
        expected_error_type: str,
        expected_loc: tuple[str, ...],
):
    """Validation errors in agents.yaml (including typos like 'tool: []') attach file path and agent name to __notes__."""
    path = write_agents_yaml(tmp_path, **overrides)

    with pytest.raises(ValidationError) as exc_info:
        load_agent_configs(path)

    errors = exc_info.value.errors()
    assert errors[0]['type'] == expected_error_type
    assert errors[0]['loc'] == expected_loc
    assert f"{path}: agent 'default_agent'" in exc_info.value.__notes__
