import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ._utils import is_non_empty_str
from .context import ContextLimits
from .domain import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    MIN_EXPECTED_TOKENS,
    AgentPolicy,
    BudgetLimits,
    ReasoningEffort,
    RetrySettings,
    TariffRates,
)
from .tools import TemporaryFailureLogLevel


def _validate_non_empty_str(value: str, *, field_name: str, suffix: str = '') -> str:
    """Ensure ``value`` is not empty or whitespace-only, returning it verbatim."""
    if not value.strip():
        raise ValueError(f'{field_name} must not be empty or whitespace-only{suffix}')

    return value


def _validate_unique_names(values: tuple[str, ...], *, field_name: str) -> tuple[str, ...]:
    """Ensure every name in ``values`` is non-empty and unique."""
    if any(not name.strip() for name in values):
        raise ValueError(f'{field_name} must contain non-empty names')

    if len(set(values)) != len(values):
        raise ValueError(f'{field_name} must not contain duplicate names')

    return values


def _validate_extra_body(value: Any) -> dict[str, Any]:
    """Validate that ``extra_body`` is an acyclic, strictly JSON-serializable dict with ``str`` keys."""
    if not isinstance(value, dict):
        raise ValueError(f'extra_body must be a dict or None; got {type(value).__name__}.')

    active: set[int] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if not isinstance(node, dict):
                raise ValueError(
                    f'extra_body nested mappings must be dict instances; got {type(node).__name__}.'
                )
            node_id = id(node)
            if node_id in active:
                raise ValueError('extra_body must not contain cyclic references.')
            active.add(node_id)
            try:
                for key, item in node.items():
                    if type(key) is not str:
                        raise ValueError(
                            f'extra_body dict keys must be strict str; got {type(key).__name__}.'
                        )
                    _walk(item)
            finally:
                active.remove(node_id)
        elif isinstance(node, (list, tuple)):
            node_id = id(node)
            if node_id in active:
                raise ValueError('extra_body must not contain cyclic references.')
            active.add(node_id)
            try:
                for item in node:
                    _walk(item)
            finally:
                active.remove(node_id)

    try:
        _walk(value)
    except RecursionError as exc:
        raise ValueError('extra_body exceeds maximum nesting depth or contains cyclic references.') from exc

    try:
        json.dumps(value, allow_nan=False)
        return copy.deepcopy(value)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f'extra_body must be strictly JSON-serializable: {exc}') from exc


class ModelSettings(BaseModel):
    """
    Per-agent LLM model settings.

    CONTRACT: ``provider`` is not normalized (``.strip()`` / ``.lower()`` are not applied) and is not validated
    against supported providers — per-agent ``provider`` takes precedence over the global ``provider`` passed to
    :func:`~det_spine.builder.build_agent_services`, and any explicit non-``None`` value other than ``'openai'``
    disables HTTP 429 retries (when ``provider=None``, the agent inherits the global ``provider`` or falls back to
    :func:`~det_spine.runtime.models.infer_provider`; see :func:`~det_spine.builder.build_agent_services` for startup
    warning behavior and :func:`~det_spine.runtime.output.extract_response_usage` for ``strict_usage`` fail-closed
    semantics). ``parallel_tool_calls`` requires a strict ``bool | None``; ``seed`` requires a strict ``int | None``
    (rejecting ``bool`` and ``float``) and is supported only on Chat Completions (rejected fail-fast by
    :func:`~det_spine.runtime.models.create_openai_responses_model`); ``extra_body`` requires an acyclic, strictly
    JSON-serializable ``dict`` with strict ``str`` keys (no ``NaN``/``Infinity``) and is stored as a deep copy.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    model_name: str = Field(description="Model name used by this agent.")
    provider: str | None = Field(
        default=None,
        description=(
            "Optional explicit provider identifier (e.g. 'openai') for retry classification on this agent; "
            "takes precedence over the global provider passed to build_agent_services when set."
        ),
    )
    temperature: float | None = Field(
        ge=0,
        le=2,
        allow_inf_nan=False,
        description=(
            "Sampling temperature for this agent's model. Required explicitly: pass a float in [0, 2] for "
            "standard models or null when omitted from the API request (e.g. reasoning models)."
        ),
    )
    reasoning_effort: ReasoningEffort | None = Field(
        description=(
            "Reasoning effort level (sent as reasoning={'effort': ...} in Responses API or "
            "reasoning_effort in Chat Completions). Required explicitly: pass null to omit the parameter "
            "completely (for standard models), or a level string ('none' explicitly sends the 'none' effort level)."
        ),
    )
    max_tokens: int = Field(
        gt=0,
        description=(
            "Per-call output token limit (including reasoning tokens) for a single LLM request across Responses "
            "and Chat Completions APIs. NOT the run-wide BudgetLimits.max_tokens — that one caps the whole run."
        ),
    )
    tariff: TariffRates = Field(
        description="Per-million token billing tariff schedule for this agent's model.",
    )
    strict_usage: bool = Field(
        default=False,
        description="When True, fail closed if the model or gateway omits valid token usage statistics.",
    )
    request_timeout_seconds: float = Field(
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        gt=0,
        allow_inf_nan=False,
        description="Per-call LLM request timeout in seconds (bounded by BudgetLimits.max_seconds).",
    )
    parallel_tool_calls: bool | None = Field(
        default=None,
        description=(
            "Optional flag controlling whether the model may emit multiple tool calls in parallel within one step; "
            "None omits the parameter and uses the provider default."
        ),
    )
    seed: int | None = Field(
        default=None,
        description=(
            "Optional integer sampling seed for best-effort deterministic generation on Chat Completions gateways; "
            "not supported by OpenAI Responses API (/v1/responses)."
        ),
    )
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional strictly JSON-serializable object merged into the outgoing request body for OpenAI-compatible "
            "multi-model gateways (deep-copied to preserve immutability)."
        ),
    )

    @field_validator('model_name')
    @classmethod
    def _check_model_name(cls, value: str) -> str:
        # Return verbatim without .strip() so model_factory receives the exact configured ID
        return _validate_non_empty_str(value, field_name='model_name')

    @field_validator('provider')
    @classmethod
    def _check_provider(cls, value: str | None) -> str | None:
        if value is None:
            return None

        return _validate_non_empty_str(
            value,
            field_name='provider',
            suffix='; omit it to inherit global provider',
        )

    @field_validator('parallel_tool_calls', mode='before')
    @classmethod
    def _check_parallel_tool_calls(cls, value: Any) -> bool | None:
        if value is None:
            return None
        if not isinstance(value, bool):
            raise ValueError('parallel_tool_calls must be a bool or None.')
        return value

    @field_validator('seed', mode='before')
    @classmethod
    def _check_seed(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('seed must be an int or None.')
        return value

    @field_validator('extra_body', mode='before')
    @classmethod
    def _check_extra_body(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        return _validate_extra_body(value)


class ToolSettings(BaseModel):
    """Per-agent default tool execution limits."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    timeout_seconds: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Fallback timeout in seconds for tools that do not declare timeout_seconds.",
    )
    max_output_chars: int = Field(
        gt=0,
        description="Fallback output length cap in characters for tools that do not declare max_output_chars.",
    )
    temporary_failure_log_level: TemporaryFailureLogLevel = Field(
        default='warning',
        description=(
            "Standard logging level ('warning', 'info', or 'debug') for controlled ToolErrorCode.TEMPORARY_FAILURE "
            "tool errors (raised/returned ToolDomainError or returned ToolError). Does not affect uncaught exceptions."
        ),
    )


class AgentConfig(BaseModel):
    """
    Immutable per-agent configuration for :func:`~det_spine.builder.build_agent_services` (constructed directly in
    Python or loaded from YAML via :func:`load_agent_configs` / :func:`~det_spine.builder.build_agent_services_from_yaml`).

    Name existence for ``tools``, ``toolsets``, ``postcondition``, and ``output_schema`` is validated by the
    composition root, which owns the catalogs. YAML trap for ``tools``: ``tools:`` with an empty value or
    ``tools: null`` yields the full catalog (``None``), while disabling native tools requires a strict empty
    list ``tools: []``.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    model: ModelSettings
    policy: AgentPolicy
    budget: BudgetLimits
    retry: RetrySettings = Field(
        default_factory=RetrySettings,
        description="Per-agent transient LLM retry policy.",
    )
    context: ContextLimits = Field(
        default_factory=ContextLimits,
        description="Per-agent context window and history trimming limits.",
    )
    tool_defaults: ToolSettings | None = Field(
        default=None,
        description=(
            "Per-agent default tool execution limits. Required when the agent has tools (tools omitted or non-empty) "
            "or toolsets (non-empty); must be omitted or null when both tools and toolsets are empty ([])."
        ),
    )
    system_prompt: str = Field(
        description="System prompt for this agent.",
    )
    tools: tuple[str, ...] | None = Field(
        default=None,
        description="Whitelist of native tool names (None = full catalog, [] = no native tools).",
    )
    toolsets: tuple[str, ...] = Field(
        default=(),
        description="Ordered names of toolsets from the catalog available to this agent (default: none).",
    )
    postcondition: str | None = Field(
        default=None,
        description=(
            "Optional name of the final-answer postcondition verifier for this agent; "
            "None runs without verification (done_unverified)."
        ),
    )
    output_schema: str | None = Field(
        default=None,
        description=(
            "Optional name of the final-answer structured output schema from the output_schemas catalog; "
            "None runs without schema verification."
        ),
    )
    max_concurrent_runs: int | None = Field(
        default=None,
        gt=0,
        description="Optional per-agent concurrency cap (positive int); None applies no per-agent cap.",
    )

    @field_validator('system_prompt')
    @classmethod
    def _check_system_prompt(cls, value: str) -> str:
        # Return verbatim without .strip(); whitespace normalization happens in prepare_context
        return _validate_non_empty_str(value, field_name='system_prompt')

    @field_validator('tools')
    @classmethod
    def _check_tool_names(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None

        return _validate_unique_names(value, field_name='tools')

    @field_validator('toolsets')
    @classmethod
    def _check_toolset_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_unique_names(value, field_name='toolsets')

    @field_validator('postcondition')
    @classmethod
    def _check_postcondition(cls, value: str | None) -> str | None:
        if value is None:
            return None

        return _validate_non_empty_str(
            value,
            field_name='postcondition',
            suffix='; omit it to disable verification',
        )

    @field_validator('output_schema')
    @classmethod
    def _check_output_schema(cls, value: str | None) -> str | None:
        if value is None:
            return None

        return _validate_non_empty_str(
            value,
            field_name='output_schema',
            suffix='; omit it to disable schema verification',
        )

    @field_validator('max_concurrent_runs', mode='before')
    @classmethod
    def _check_max_concurrent_runs(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('max_concurrent_runs must be a positive int.')
        return value

    @model_validator(mode='after')
    def _check_budget_tokens(self) -> Self:
        if self.budget.max_tokens < MIN_EXPECTED_TOKENS:
            raise ValueError(
                f"budget.max_tokens={self.budget.max_tokens} is below MIN_EXPECTED_TOKENS={MIN_EXPECTED_TOKENS}; "
                f"every LLM step would be rejected by the pre-flight token check."
            )

        return self

    @model_validator(mode='after')
    def _check_tool_defaults(self) -> Self:
        if self.tools == () and self.toolsets == ():
            if self.tool_defaults is not None:
                raise ValueError(
                    'tool_defaults cannot be set when tools is empty and no toolsets are configured; '
                    'omit it for agents without tools.'
                )
        elif self.tool_defaults is None:
            raise ValueError(
                'tool_defaults is required unless tools is explicitly empty (tools: []) and no toolsets are configured.'
            )

        return self


def parse_agent_configs(
        raw: Any,
        *,
        source: str | Path | None = None,
) -> dict[str, AgentConfig]:
    """
    Validate an already-loaded raw configuration mapping into AgentConfig instances.

    Raises:
        ValueError: If raw is not a mapping (and not None) or an agent name is not a non-empty string.
        pydantic.ValidationError: If any agent configuration does not match the schema.
    """
    if raw is None:
        return {}

    prefix = f"{source}: " if source is not None else ""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}expected a YAML mapping at root, got {type(raw).__name__}")

    configs: dict[str, AgentConfig] = {}
    for name, config in raw.items():
        if not is_non_empty_str(name):
            raise ValueError(f"{prefix}agent name must be a non-empty string, got {name!r}")

        try:
            configs[name] = AgentConfig.model_validate(config)
        except ValidationError as exc:
            exc.add_note(f"{source}: agent '{name}'" if source is not None else f"agent '{name}'")
            raise

    return configs


def load_agent_configs(path: Path) -> dict[str, AgentConfig]:
    """
    Load and validate agent configurations from a YAML file.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML root is not a mapping or an agent name is not a non-empty string.
        pydantic.ValidationError: If the file contents do not match the schema.
    """
    with path.open(encoding='utf-8') as fh:
        raw = yaml.safe_load(fh)

    return parse_agent_configs(raw, source=path)
