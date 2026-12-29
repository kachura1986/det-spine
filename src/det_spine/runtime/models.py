"""OpenAI model factories and model-inspection helpers for ``det_spine.runtime``.

Public symbols in this module are limited to those re-exported in ``det_spine.runtime.__all__``
(:func:`create_openai_chat_model` and :func:`create_openai_responses_model`). All other helpers in
this module are INTERNAL and excluded from backward-compatibility guarantees
(see ``docs/deprecation-policy.md``).
"""

import copy
from collections.abc import Iterator, Mapping
from typing import Any, cast

from openai import AsyncOpenAI
from pydantic_ai.models import Model as Model
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIChatModelSettings,
    OpenAIResponsesModel,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from .._utils import is_non_empty_str, is_positive_int
from ..config import ModelSettings
from ..domain import Budget
from ..providers import validate_openai_client


def iter_model_chain(model: Model) -> Iterator[Model]:
    """Yield ``model`` and each wrapped ``Model`` layer while guarding against ``WrapperModel`` cycles."""
    visited: set[int] = set()
    current: Model | None = model
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        yield current
        current = current.wrapped if isinstance(current, WrapperModel) else None


def infer_provider(model: Model) -> str | None:
    """
    Infer the provider identifier for a PydanticAI ``Model``, unwrapping ``WrapperModel`` layers cycle-safely.

    CONTRACT: recognizes ``OpenAIResponsesModel`` and ``OpenAIChatModel`` (returns ``'openai'``), including instances
    pointed at a third-party gateway via a custom ``base_url``; all other models return ``None``, which disables
    HTTP 429 retries unless ``provider`` is set explicitly (see :class:`~det_spine.config.ModelSettings`).
    """
    for current in iter_model_chain(model):
        if isinstance(current, (OpenAIResponsesModel, OpenAIChatModel)):
            return 'openai'

    return None


def resolve_model_name(model: Model) -> str | None:
    """
    Extract ``model_name`` from the innermost non-wrapper ``Model`` layer cycle-safely.

    CONTRACT: skips ``WrapperModel`` layers rather than reading ``current.model_name`` on them because
    ``WrapperModel.model_name`` delegates recursively to ``self.wrapped.model_name`` without cycle detection,
    which would raise ``RecursionError`` on cyclic wrapper chains.
    """
    for current in iter_model_chain(model):
        if isinstance(current, WrapperModel):
            continue
        raw = getattr(current, 'model_name', None)
        return raw if is_non_empty_str(raw) else None

    return None


def resolve_model_settings(model: Model) -> PydanticModelSettings | None:
    """
    Extract ``settings`` from ``model`` while unwrapping ``WrapperModel`` layers cycle-safely.

    CONTRACT: reads ``getattr(current, '_settings', None)`` on ``WrapperModel`` layers rather than
    ``current.settings`` because ``WrapperModel.settings`` delegates recursively to ``self.wrapped.settings``
    without cycle detection (slot-safe; guarded by
    ``tests/runtime/test_models.py::test_private_wrapper_model_settings_contract``).
    """
    for current in iter_model_chain(model):
        if isinstance(current, WrapperModel):
            raw = getattr(current, '_settings', None)
            if isinstance(raw, Mapping):
                return cast(PydanticModelSettings, raw)
            continue

        settings = getattr(current, 'settings', None)
        return cast(PydanticModelSettings, settings) if isinstance(settings, Mapping) else None

    return None


def resolve_configured_max_tokens(model: Model, request_settings: PydanticModelSettings | None = None) -> int | None:
    """Extract positive integer ``max_tokens`` from ``request_settings`` or ``model`` wrapper layers."""
    if isinstance(request_settings, Mapping):
        req_max = request_settings.get('max_tokens')
        if is_positive_int(req_max):
            return req_max

    model_settings = resolve_model_settings(model)
    if isinstance(model_settings, Mapping):
        configured = model_settings.get('max_tokens')
        if is_positive_int(configured):
            return configured

    return None


def build_effective_model_settings(
        *,
        model: Model,
        budget: Budget,
        timeout: float,
        base_settings: PydanticModelSettings | None = None,
) -> PydanticModelSettings:
    """
    Copy ``base_settings``, set per-call ``'timeout'``, and bound ``'max_tokens'`` by remaining token budget.

    When ``budget.remaining_tokens() > 0``, sets ``'max_tokens'`` to ``min(configured_max, remaining_tokens)``
    if a positive integer ``max_tokens`` is configured on ``base_settings`` / ``model``, or to
    ``remaining_tokens`` when none is configured.
    """
    raw_settings: dict[str, Any] = dict(base_settings) if base_settings else {}
    raw_settings['timeout'] = timeout

    remaining_tokens = budget.remaining_tokens()
    if remaining_tokens > 0:
        configured_max = resolve_configured_max_tokens(model, base_settings)
        raw_settings['max_tokens'] = (
            min(configured_max, remaining_tokens)
            if configured_max is not None
            else remaining_tokens
        )

    return cast(PydanticModelSettings, raw_settings)


def _prepare_openai_provider_and_settings(
        settings: ModelSettings,
        *,
        client: AsyncOpenAI,
) -> tuple[OpenAIProvider, dict[str, Any]]:
    """Validate ``client`` and build shared OpenAI request settings from ``ModelSettings``."""
    if isinstance(client, AsyncOpenAI):
        validate_openai_client(client)

    raw_settings: dict[str, Any] = {
        'max_tokens': settings.max_tokens,
    }
    if settings.temperature is not None:
        raw_settings['temperature'] = settings.temperature
    if settings.reasoning_effort is not None:
        raw_settings['openai_reasoning_effort'] = settings.reasoning_effort
    if settings.parallel_tool_calls is not None:
        raw_settings['parallel_tool_calls'] = settings.parallel_tool_calls
    if settings.extra_body is not None:
        raw_settings['extra_body'] = copy.deepcopy(settings.extra_body)

    return OpenAIProvider(openai_client=client), raw_settings


def create_openai_responses_model(settings: ModelSettings, *, client: AsyncOpenAI) -> OpenAIResponsesModel:
    """
    Build a PydanticAI ``OpenAIResponsesModel`` from ``det_spine`` :class:`ModelSettings`.

    CONTRACT: validates ``AsyncOpenAI`` clients via :func:`~det_spine.providers.validate_openai_client`,
    forwards ``parallel_tool_calls`` and a deep copy of ``extra_body`` when set, enforces ``openai_store=False``
    so conversation payloads are not persisted upstream, and rejects ``settings.seed is not None`` fail-fast
    because the OpenAI Responses API (``/v1/responses``) does not support ``seed``.

    Args:
        settings: Per-agent model configuration.
        client: Pre-initialized asynchronous OpenAI-compatible client; ``AsyncOpenAI`` instances must satisfy
            :func:`~det_spine.providers.validate_openai_client`.

    Returns:
        Configured ``OpenAIResponsesModel`` instance.

    Raises:
        ValueError: If ``settings.seed`` is not ``None``, or ``client`` is an ``AsyncOpenAI`` instance with
            invalid retry or timeout settings.
    """
    if settings.seed is not None:
        raise ValueError(
            'ModelSettings.seed is not supported by OpenAI Responses API (/v1/responses); '
            'use create_openai_chat_model() or set seed=None.'
        )
    provider, raw_settings = _prepare_openai_provider_and_settings(settings, client=client)
    raw_settings['openai_store'] = False
    return OpenAIResponsesModel(
        settings.model_name,
        provider=provider,
        settings=cast(OpenAIResponsesModelSettings, raw_settings),
    )


def create_openai_chat_model(
        settings: ModelSettings,
        *,
        client: AsyncOpenAI,
        profile: ModelProfileSpec | None = None,
) -> OpenAIChatModel:
    """
    Build a PydanticAI ``OpenAIChatModel`` (``/v1/chat/completions``) from ``det_spine`` :class:`ModelSettings`.

    CONTRACT: validates ``AsyncOpenAI`` clients via :func:`~det_spine.providers.validate_openai_client` and
    forwards ``parallel_tool_calls``, ``seed``, and a deep copy of ``extra_body`` when set. Unlike
    :func:`create_openai_responses_model`, does NOT inject ``openai_store=False`` because Chat Completions storage
    defaults to disabled on OpenAI and strict third-party OpenAI-compatible gateways (vLLM, Ollama, TGI, Mistral)
    reject an unknown ``store`` field with HTTP 400. Pass
    ``profile=OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False)`` for gateways that require
    legacy ``max_tokens`` instead of ``max_completion_tokens``.

    Args:
        settings: Per-agent model configuration.
        client: Pre-initialized asynchronous OpenAI-compatible client; ``AsyncOpenAI`` instances must satisfy
            :func:`~det_spine.providers.validate_openai_client`.
        profile: Optional PydanticAI model profile spec (e.g. ``OpenAIModelProfile``) forwarded to
            ``OpenAIChatModel`` to control gateway compatibility flags.

    Returns:
        Configured ``OpenAIChatModel`` instance.

    Raises:
        ValueError: If ``client`` is an ``AsyncOpenAI`` instance with invalid retry or timeout settings.
    """
    provider, raw_settings = _prepare_openai_provider_and_settings(settings, client=client)
    if settings.seed is not None:
        raw_settings['seed'] = settings.seed
    return OpenAIChatModel(
        settings.model_name,
        provider=provider,
        profile=profile,
        settings=cast(OpenAIChatModelSettings, raw_settings),
    )
