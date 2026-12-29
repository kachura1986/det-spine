import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, overload

from pydantic import BaseModel

from ._utils import is_non_empty_str, validate_positive_finite_number, validate_positive_int
from .config import AgentConfig, ModelSettings, load_agent_configs
from .domain import PostconditionInput, validate_output_schema, validate_postcondition_input
from .runner import AgentRunner
from .service import AgentService
from .tools import Tool, ToolRegistry, Toolset, create_base_tools
from .tracing import TraceWriter

if TYPE_CHECKING:
    from .runtime.models import Model as PydanticAIModel

logger = logging.getLogger(__name__)


class _Named(Protocol):
    @property
    def name(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _PreparedAgentSpec:
    """Validated per-agent catalogs and ``ToolRegistry`` prepared before calling ``model_factory``."""

    name: str
    config: AgentConfig
    selected_tools: list[Tool]
    selected_toolsets: list[Toolset]
    selected_postcondition: PostconditionInput | None
    selected_output_schema: type[BaseModel] | None
    registry: ToolRegistry


def _index_catalog[T: _Named](items: Sequence[T], *, kind: str) -> dict[str, T]:
    """Index named catalog items by ``name``, rejecting duplicates fail-fast."""
    indexed: dict[str, T] = {}
    for item in items:
        if item.name in indexed:
            raise ValueError(f"Duplicate {kind} name in catalog: '{item.name}'.")
        indexed[item.name] = item

    return indexed


def _unknown_catalog_error(
        *,
        agent_name: str,
        kind: str,
        unknown: str | list[str],
        available: Mapping[str, object],
        source: str | Path | None = None,
) -> ValueError:
    """Build a consistent ValueError for unknown tool, toolset, postcondition, or output_schema names."""
    prefix = f"{source}: " if source is not None else ""
    return ValueError(
        f"{prefix}agent '{agent_name}' requests unknown {kind} {unknown!r}; available: {sorted(available)}"
    )


def select_tools(
        *,
        agent_name: str,
        requested_tools: tuple[str, ...] | None,
        catalog: list[Tool],
        available: dict[str, Tool],
        source: str | Path | None = None,
) -> list[Tool]:
    """Resolve an agent's tool selection against the available catalog.

    CONTRACT: ``None`` returns ``catalog`` by identity. A whitelist must reference only names in ``available``
    (fail-fast; the error names the agent and optional config source). Order is preserved for a deterministic order of
    tool schemas in the model request; an empty whitelist yields an empty list.

    Args:
        agent_name: Agent name, used in the error message.
        requested_tools: Agent's tool whitelist, or ``None`` for the full catalog.
        catalog: The full catalog, in creation order.
        available: Name → Tool lookup over ``catalog``.
        source: Optional source of the config for better error messages.

    Returns:
        The selected tools, in whitelist order (or catalog order for ``None``).

    Raises:
        ValueError: If ``requested_tools`` contains a name not present in ``available``.
    """
    if requested_tools is None:
        return catalog

    unknown = sorted(set(requested_tools) - set(available))
    if unknown:
        raise _unknown_catalog_error(
            agent_name=agent_name,
            kind='tools',
            unknown=unknown,
            available=available,
            source=source,
        )

    return [available[tool_name] for tool_name in requested_tools]


def select_toolsets(
        *,
        agent_name: str,
        requested_toolsets: tuple[str, ...],
        available: Mapping[str, Toolset],
        source: str | Path | None = None,
) -> list[Toolset]:
    """Resolve an agent's toolset selection against the available catalog.

    CONTRACT: every requested name must exist in ``available`` (fail-fast; the error names the agent,
    sorted unknown names, available names, and optional config source). Order is preserved for
    deterministic tool registration; an empty tuple yields an empty list.

    Args:
        agent_name: Agent name, used in the error message.
        requested_toolsets: Agent's requested toolset names.
        available: Name → Toolset lookup catalog.
        source: Optional source of the config for better error messages.

    Returns:
        The selected toolsets, in requested order.

    Raises:
        ValueError: If ``requested_toolsets`` contains a name not present in ``available``.
    """
    if not requested_toolsets:
        return []

    unknown = sorted(set(requested_toolsets) - set(available))
    if unknown:
        raise _unknown_catalog_error(
            agent_name=agent_name,
            kind='toolsets',
            unknown=unknown,
            available=available,
            source=source,
        )

    return [available[ts_name] for ts_name in requested_toolsets]


def select_postcondition(
        *,
        agent_name: str,
        requested_postcondition: str | None,
        available: Mapping[str, PostconditionInput],
        source: str | Path | None = None,
) -> PostconditionInput | None:
    """Resolve an agent's postcondition selection against the available catalog.

    CONTRACT: ``None`` returns ``None`` (unverified runs). A configured name must reference an entry in
    ``available`` (fail-fast; the error names the agent, requested rule, and optional config source).

    Args:
        agent_name: Agent name, used in the error message.
        requested_postcondition: Agent's postcondition rule name, or ``None`` when unverified.
        available: Name → PostconditionInput lookup catalog.
        source: Optional source of the config for better error messages.

    Returns:
        The selected postcondition callable or :class:`~det_spine.domain.PostconditionSpec`, or ``None``.

    Raises:
        ValueError: If ``requested_postcondition`` is not present in ``available``.
    """
    if requested_postcondition is None:
        return None

    if requested_postcondition not in available:
        raise _unknown_catalog_error(
            agent_name=agent_name,
            kind='postcondition',
            unknown=requested_postcondition,
            available=available,
            source=source,
        )

    return available[requested_postcondition]


def _select_output_schema(
        *,
        agent_name: str,
        requested_output_schema: str | None,
        available: Mapping[str, type[BaseModel]],
        source: str | Path | None = None,
) -> type[BaseModel] | None:
    """Resolve an agent's output schema selection against the available catalog.

    CONTRACT: ``None`` returns ``None`` (no structured output verification). A configured name must
    reference an entry in ``available`` (fail-fast; the error names the agent, requested schema,
    and optional config source).
    """
    if requested_output_schema is None:
        return None

    if requested_output_schema not in available:
        raise _unknown_catalog_error(
            agent_name=agent_name,
            kind='output_schema',
            unknown=requested_output_schema,
            available=available,
            source=source,
        )

    return available[requested_output_schema]


def _build_agent_services(
        configs: Mapping[str, AgentConfig],
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'] | None = None,
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: int | None = None,
        semaphore: asyncio.Semaphore | None = None,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
        config_source: str | Path | None = None,
) -> dict[str, AgentService]:
    """Build AgentService instances from already-loaded configurations."""
    prefix = f"{config_source}: " if config_source is not None else ""

    if model_factory is None:
        raise ValueError(f"{prefix}'model_factory' is required.")

    if trace_writer is not None:
        if not isinstance(trace_writer, TraceWriter):
            raise TypeError(
                f"{prefix}trace_writer must be a TraceWriter instance or None; "
                f"got {type(trace_writer).__name__}."
            )
        if trace_writer.closed:
            raise ValueError(f"{prefix}trace_writer is already closed.")

    if queue_timeout_seconds is not None:
        validate_positive_finite_number(queue_timeout_seconds, label='queue_timeout_seconds')

    if semaphore is not None and max_concurrent_runs is not None:
        raise ValueError("Pass either 'semaphore' or 'max_concurrent_runs', not both.")

    if semaphore is None:
        if max_concurrent_runs is None:
            raise ValueError("Must provide either 'semaphore' or 'max_concurrent_runs'.")
        validate_positive_int(max_concurrent_runs, label='max_concurrent_runs')
        semaphore = asyncio.Semaphore(max_concurrent_runs)

    resolved_agent_semaphores: dict[str, asyncio.Semaphore] = {}
    if agent_semaphores is not None:
        if not isinstance(agent_semaphores, Mapping):
            raise TypeError(
                f"{prefix}agent_semaphores must be a Mapping or None; "
                f"got {type(agent_semaphores).__name__}."
            )
        unknown_agents = sorted(set(agent_semaphores) - set(configs))
        if unknown_agents:
            raise ValueError(
                f"{prefix}agent_semaphores references unknown agents {unknown_agents!r}; "
                f"available: {sorted(configs)}"
            )
        for agent_key, agent_sem in agent_semaphores.items():
            if not isinstance(agent_sem, asyncio.Semaphore):
                raise TypeError(
                    f"{prefix}agent_semaphores[{agent_key!r}] must be an asyncio.Semaphore; "
                    f"got {type(agent_sem).__name__}."
                )
            if agent_sem is semaphore:
                raise ValueError(
                    f"{prefix}agent_semaphores[{agent_key!r}] must not be the same "
                    "Semaphore instance as global 'semaphore'."
                )
            if configs[agent_key].max_concurrent_runs is not None:
                raise ValueError(
                    f"{prefix}agent '{agent_key}' configures both 'max_concurrent_runs' and "
                    "'agent_semaphores'; specify only one per agent."
                )
            resolved_agent_semaphores[agent_key] = agent_sem

    catalog = list(tools) if tools is not None else create_base_tools()
    available = _index_catalog(catalog, kind='tool')
    available_toolsets = _index_catalog(toolsets, kind='toolset') if toolsets is not None else {}

    available_postconditions: dict[str, PostconditionInput] = {}

    if postconditions is not None:
        for rule_name, verifier in postconditions.items():
            if not is_non_empty_str(rule_name):
                raise ValueError("postconditions keys must be non-empty strings.")
            available_postconditions[rule_name] = validate_postcondition_input(verifier, name=rule_name)

    available_output_schemas: dict[str, type[BaseModel]] = {}

    if output_schemas is not None:
        if not isinstance(output_schemas, Mapping):
            raise TypeError(
                f"{prefix}output_schemas must be a Mapping or None; "
                f"got {type(output_schemas).__name__}."
            )
        for schema_name, schema_cls in output_schemas.items():
            if not is_non_empty_str(schema_name):
                raise ValueError("output_schemas keys must be non-empty strings.")
            available_output_schemas[schema_name] = validate_output_schema(schema_cls, name=schema_name)

    # Phase 1 (fail-fast invariant): validate all agents, catalogs, and ToolRegistry instances before emitting
    # startup WARNING logs, importing det_spine.runtime, or invoking model_factory()
    prepared_agents: list[_PreparedAgentSpec] = []
    for name, cfg in configs.items():
        if not is_non_empty_str(name):
            raise ValueError(f"{prefix}agent name must be a non-empty string, got {name!r}")

        selected = select_tools(
            agent_name=name,
            requested_tools=cfg.tools,
            catalog=catalog,
            available=available,
            source=config_source,
        )
        selected_toolsets = select_toolsets(
            agent_name=name,
            requested_toolsets=cfg.toolsets,
            available=available_toolsets,
            source=config_source,
        )
        selected_postcondition = select_postcondition(
            agent_name=name,
            requested_postcondition=cfg.postcondition,
            available=available_postconditions,
            source=config_source,
        )
        selected_output_schema = _select_output_schema(
            agent_name=name,
            requested_output_schema=cfg.output_schema,
            available=available_output_schemas,
            source=config_source,
        )

        all_tools: list[Tool] = list(selected)
        seen_tool_names: set[str] = {tool.name for tool in selected}
        for ts in selected_toolsets:
            for tool in ts.tools:
                if tool.name in seen_tool_names:
                    raise ValueError(
                        f"{prefix}agent '{name}' has duplicate tool name '{tool.name}' "
                        f"across tools and toolset '{ts.name}'."
                    )
                all_tools.append(tool)
                seen_tool_names.add(tool.name)

        registry = ToolRegistry(
            all_tools,
            default_timeout_seconds=(
                cfg.tool_defaults.timeout_seconds if cfg.tool_defaults is not None else None
            ),
            max_output_chars=(
                cfg.tool_defaults.max_output_chars if cfg.tool_defaults is not None else None
            ),
            temporary_failure_log_level=(
                cfg.tool_defaults.temporary_failure_log_level
                if cfg.tool_defaults is not None
                else 'warning'
            ),
        )

        prepared_agents.append(
            _PreparedAgentSpec(
                name=name,
                config=cfg,
                selected_tools=selected,
                selected_toolsets=selected_toolsets,
                selected_postcondition=selected_postcondition,
                selected_output_schema=selected_output_schema,
                registry=registry,
            )
        )

    # Phase 2: all agent specs are valid; now safe to emit warnings, load det_spine.runtime, and call model_factory()
    if trace_writer is None:
        logger.warning(
            "%sTracing is disabled (trace_writer=None); JSONL audit traces will not be written.",
            prefix,
            extra={'error_code': 'tracing_disabled'},
        )

    if not prepared_agents:
        return {}

    from .providers.errors import has_provider_rule as _has_provider_rule
    from .runtime.runner import build_pydantic_runner as _build_pydantic_runner

    services: dict[str, AgentService] = {}
    warned_providers: set[str] = set()

    for spec in prepared_agents:
        name = spec.name
        cfg = spec.config
        pydantic_model = model_factory(cfg.model)
        effective_provider = cfg.model.provider if cfg.model.provider is not None else provider
        if (
                effective_provider is not None
                and effective_provider not in warned_providers
                and not _has_provider_rule(effective_provider)
        ):
            warned_providers.add(effective_provider)
            logger.warning(
                "%sUnrecognized provider %r (first seen on agent %r); HTTP 429 retries are disabled.",
                prefix,
                effective_provider,
                name,
                extra={'provider': effective_provider, 'agent': name},
            )
        runner: AgentRunner = _build_pydantic_runner(
            model=pydantic_model,
            tools=spec.selected_tools,
            toolsets=spec.selected_toolsets,
            registry=spec.registry,
            policy=cfg.policy,
            max_steps=cfg.budget.max_steps,
            tariff=cfg.model.tariff,
            strict_usage=cfg.model.strict_usage,
            provider=effective_provider,
            context_limits=cfg.context,
            request_timeout_seconds=cfg.model.request_timeout_seconds,
            retry_settings=cfg.retry,
        )

        agent_semaphore = resolved_agent_semaphores.get(name)
        if agent_semaphore is None and cfg.max_concurrent_runs is not None:
            agent_semaphore = asyncio.Semaphore(cfg.max_concurrent_runs)

        services[name] = AgentService(
            runner=runner,
            system_prompt=cfg.system_prompt,
            trace_writer=trace_writer,
            budget_limits=cfg.budget,
            semaphore=semaphore,
            agent_name=name,
            queue_timeout_seconds=queue_timeout_seconds,
            postcondition=spec.selected_postcondition,
            postcondition_name=cfg.postcondition,
            output_schema=spec.selected_output_schema,
            output_schema_name=cfg.output_schema,
            agent_semaphore=agent_semaphore,
            max_attachment_bytes=cfg.context.max_attachment_bytes,
        )

    return services


@overload
def build_agent_services(
        configs: Mapping[str, AgentConfig],
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'],
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: int,
        semaphore: None = None,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
        config_source: str | Path | None = None,
) -> dict[str, AgentService]: ...


@overload
def build_agent_services(
        configs: Mapping[str, AgentConfig],
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'],
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: None = None,
        semaphore: asyncio.Semaphore,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
        config_source: str | Path | None = None,
) -> dict[str, AgentService]: ...


def build_agent_services(
        configs: Mapping[str, AgentConfig],
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'] | None = None,
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: int | None = None,
        semaphore: asyncio.Semaphore | None = None,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
        config_source: str | Path | None = None,
) -> dict[str, AgentService]:
    """
    Build AgentService instances from configurations.

    CONTRACT:
    - Requires ``model_factory``, explicit ``trace_writer`` (a live :class:`TraceWriter` or explicit ``None``,
      which logs a ``WARNING`` with ``error_code='tracing_disabled'``), and exactly one of ``semaphore`` or
      ``max_concurrent_runs`` (validated fail-fast before constructing models or services). Optional per-agent
      limits may be configured via ``AgentConfig.max_concurrent_runs`` or injected via ``agent_semaphores`` (XOR
      per agent; distinct from the global ``semaphore``).
    - Logs a one-shot startup ``WARNING`` per distinct unrecognized explicit ``provider`` (where HTTP 429 retries
      are disabled; see :class:`~det_spine.config.ModelSettings` and :func:`~det_spine.runtime.models.infer_provider`).
    - Indexes all supplied ``tools`` and ``toolsets`` by ``item.name`` up front (accessing ``.name`` on every
      catalog entry, even if unselected, to enforce catalog-wide uniqueness; intra-toolset uniqueness is enforced by
      :class:`Toolset`), while ``isinstance(..., Tool)`` and ``is_async_callable(tool.fn)`` are enforced in
      :class:`ToolRegistry` only for tools and toolsets actually selected by at least one configured agent.

    Args:
        configs: Mapping of agent names to their configurations.
        model_factory: Factory function to create PydanticAI ``Model`` instances for configured agents.
        provider: Optional explicit provider identifier (e.g. ``'openai'``) for retry classification; when
            ``None``, inferred via :func:`~det_spine.runtime.models.infer_provider`. Overridden per agent by
            :class:`~det_spine.config.ModelSettings` (see its docstring for sensitivity and normalization rules).
        trace_writer: Required explicit background writer for trace files. Pass ``None`` explicitly to disable
            tracing (logs a startup ``WARNING``).
        tools: Optional sequence of available native tools. Defaults to base tools.
        toolsets: Optional catalog of named :class:`Toolset` instances selectable via ``AgentConfig.toolsets``.
        postconditions: Optional catalog of named postcondition verifiers (sync/async callables or
            :class:`~det_spine.domain.PostconditionSpec` instances).
        output_schemas: Optional catalog of named ``BaseModel`` subclasses selectable via
            ``AgentConfig.output_schema``; every entry is validated fail-fast per
            :func:`~det_spine.domain.validate_output_schema` before ``model_factory`` is invoked.
        max_concurrent_runs: Global limit on concurrent runs across all built services. Creates a shared
            ``Semaphore`` if specified.
        semaphore: Explicit global semaphore to limit concurrency across all built services.
        agent_semaphores: Optional mapping of agent names to explicit per-agent (or shared agent-group)
            ``asyncio.Semaphore`` instances; must not overlap with ``AgentConfig.max_concurrent_runs`` for the
            same agent or reuse the global ``semaphore``.
        queue_timeout_seconds: Maximum time a request waits for free concurrency slots.
        config_source: Source of configs used for error messages.

    Returns:
        Built agent services, keyed by agent name.

    Raises:
        ValueError: If concurrency, timeout, ``trace_writer`` (closed), ``agent_semaphores`` (unknown agent, same
            instance as global ``semaphore``, or conflicting with ``AgentConfig.max_concurrent_runs``), or factory
            arguments are invalid, an agent name in ``configs`` is not a non-empty string, tool or toolset names are
            duplicated, an agent's tool names collide between native tools and a toolset or across different toolsets
            configured for the same agent, ``postconditions`` contains a blank key or
            a :class:`~det_spine.domain.PostconditionSpec` whose ``name`` conflicts with its catalog key,
            ``output_schemas`` contains a blank key or an invalid schema, or an agent
            references an unknown tool, toolset, postcondition, or output schema.
        TypeError: If ``trace_writer`` is not a :class:`TraceWriter` or ``None``, ``agent_semaphores`` is not a
            mapping of ``asyncio.Semaphore`` values, ``output_schemas`` is not a mapping or contains a
            non-``BaseModel`` entry, any selected tool is not a :class:`Tool` instance or its
            ``fn`` is not an async callable, or any postcondition is neither callable nor a
            :class:`~det_spine.domain.PostconditionSpec`.
    """
    return _build_agent_services(
        configs,
        model_factory=model_factory,
        provider=provider,
        trace_writer=trace_writer,
        tools=tools,
        toolsets=toolsets,
        postconditions=postconditions,
        output_schemas=output_schemas,
        max_concurrent_runs=max_concurrent_runs,
        semaphore=semaphore,
        agent_semaphores=agent_semaphores,
        queue_timeout_seconds=queue_timeout_seconds,
        config_source=config_source,
    )


@overload
def build_agent_services_from_yaml(
        config_path: Path,
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'],
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: int,
        semaphore: None = None,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
) -> dict[str, AgentService]: ...


@overload
def build_agent_services_from_yaml(
        config_path: Path,
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'],
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: None = None,
        semaphore: asyncio.Semaphore,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
) -> dict[str, AgentService]: ...


def build_agent_services_from_yaml(
        config_path: Path,
        *,
        model_factory: Callable[[ModelSettings], 'PydanticAIModel'] | None = None,
        provider: str | None = None,
        trace_writer: TraceWriter | None,
        tools: Sequence[Tool] | None = None,
        toolsets: Sequence[Toolset] | None = None,
        postconditions: Mapping[str, PostconditionInput] | None = None,
        output_schemas: Mapping[str, type[BaseModel]] | None = None,
        max_concurrent_runs: int | None = None,
        semaphore: asyncio.Semaphore | None = None,
        agent_semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        queue_timeout_seconds: float | None = None,
) -> dict[str, AgentService]:
    """
    Load agent configurations from a YAML file and build AgentService instances.

    Convenience wrapper over :func:`load_agent_configs` and :func:`build_agent_services` (passes
    ``config_source=config_path`` automatically). All keyword arguments (``model_factory``, ``provider``,
    ``trace_writer``, ``tools``, ``toolsets``, ``postconditions``, ``output_schemas``,
    ``max_concurrent_runs``, ``semaphore``, ``agent_semaphores``, ``queue_timeout_seconds``) are forwarded
    verbatim to :func:`build_agent_services`; see its docstring for parameter semantics and contracts.

    Args:
        config_path: Path to the agents YAML file.

    Returns:
        Built agent services, keyed by agent name.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        pydantic.ValidationError: If the YAML contents do not match :class:`AgentConfig`.
        ValueError: On invalid YAML structure or any validation error from :func:`build_agent_services`.
        TypeError: On invalid ``trace_writer``, ``agent_semaphores``, ``output_schemas``, tool, or
            postcondition arguments (see :func:`build_agent_services`).
    """
    configs = load_agent_configs(config_path)
    return _build_agent_services(
        configs,
        model_factory=model_factory,
        provider=provider,
        trace_writer=trace_writer,
        tools=tools,
        toolsets=toolsets,
        postconditions=postconditions,
        output_schemas=output_schemas,
        max_concurrent_runs=max_concurrent_runs,
        semaphore=semaphore,
        agent_semaphores=agent_semaphores,
        queue_timeout_seconds=queue_timeout_seconds,
        config_source=config_path,
    )
