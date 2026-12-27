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


class ModelSettings(BaseModel):
    """
    Per-agent LLM model settings.

    CONTRACT: ``provider`` is not normalized (``.strip()`` / ``.lower()`` are not applied) and is not validated
    against supported providers — per-agent ``provider`` takes precedence over the global ``provider`` passed to
    :func:`~det_spine.builder.build_agent_services`, and any explicit non-``None`` value other than ``'openai'``
    disables HTTP 429 retries (when ``provider=None``, the agent inherits the global ``provider`` or falls back to
    :func:`~det_spine.runtime.models.infer_provider`; see :func:`~det_spine.builder.build_agent_services` for startup
    warning behavior and :func:`~det_spine.runtime.output.extract_response_usage` for ``strict_usage`` fail-closed
    semantics).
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

    Name existence for ``tools``, ``toolsets``, and ``postcondition`` is validated by the composition root, which owns
    the catalogs. YAML trap for ``tools``: ``tools:`` with an empty value or ``tools: null`` yields the full catalog
    (``None``), while disabling native tools requires a strict empty list ``tools: []``.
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

    if raw is None:
        return {}

    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a YAML mapping at root, got {type(raw).__name__}")

    configs: dict[str, AgentConfig] = {}
    for name, config in raw.items():
        if not is_non_empty_str(name):
            raise ValueError(f"{path}: agent name must be a non-empty string, got {name!r}")

        try:
            configs[name] = AgentConfig.model_validate(config)
        except ValidationError as exc:
            exc.add_note(f"{path}: agent '{name}'")
            raise

    return configs
