"""Unit tests for provider inference, OpenAI model construction, and adaptive model settings in det_spine.runtime.models."""
from collections.abc import Callable, Mapping
from typing import Any

import openai
import pytest
from _testing import make_budget_limits, make_text_model, model_dict
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

import det_spine.runtime.models as runtime_models_mod
from det_spine import (
    Budget,
    ModelSettings,
    create_openai_chat_model,
    create_openai_responses_model,
)
from det_spine.runtime.models import (
    build_effective_model_settings,
    infer_provider,
    resolve_configured_max_tokens,
    resolve_model_name,
    resolve_model_settings,
)

# ---------------------------------------------------------------------------
# infer_provider & resolve_model_name: direct models, WrapperModel unwrapping, and cycle safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'model_factory',
    [create_openai_responses_model, create_openai_chat_model],
    ids=['responses', 'chat'],
)
async def test_infer_provider_recognizes_direct_and_wrapped_openai_models(
        model_factory: Callable[..., Model],
) -> None:
    """OpenAIResponsesModel and OpenAIChatModel return 'openai' directly and through nested WrapperModel layers."""
    settings = ModelSettings.model_validate(model_dict(model_name='gpt-4o-mini'))
    async with openai.AsyncOpenAI(api_key='test-key', timeout=None, max_retries=0) as client:
        base_model = model_factory(settings, client=client)
        single_wrapped = WrapperModel(base_model)
        nested_wrapped = WrapperModel(WrapperModel(single_wrapped))

        assert infer_provider(base_model) == 'openai'
        assert infer_provider(single_wrapped) == 'openai'
        assert infer_provider(nested_wrapped) == 'openai'


def test_infer_provider_returns_none_for_unknown_and_wrapped_unknown_models() -> None:
    """Non-OpenAI models return None both directly and when wrapped in WrapperModel."""
    fn_model = make_text_model('ok', model_name='fake-fn', repeat_last=True)

    assert infer_provider(fn_model) is None
    assert infer_provider(WrapperModel(fn_model)) is None
    assert infer_provider(WrapperModel(WrapperModel(fn_model))) is None


def test_infer_provider_terminates_cleanly_on_cyclic_wrapper_models() -> None:
    """Self-referential and mutual WrapperModel cycles terminate without infinite loops and return None."""
    fn_model = make_text_model('ok', model_name='fake-fn', repeat_last=True)

    self_cycle = WrapperModel(fn_model)
    self_cycle.wrapped = self_cycle
    assert infer_provider(self_cycle) is None

    wrapper_a = WrapperModel(fn_model)
    wrapper_b = WrapperModel(wrapper_a)
    wrapper_a.wrapped = wrapper_b
    assert infer_provider(wrapper_a) is None


def test_resolve_model_name_unwraps_wrappers_and_terminates_cleanly_on_cyclic_wrapper_models() -> None:
    """resolve_model_name unwraps healthy WrapperModel chains and returns None on blank names and cyclic wrappers."""
    fn_model = make_text_model('ok', model_name='fake-fn', repeat_last=True)
    assert resolve_model_name(fn_model) == 'fake-fn'
    assert resolve_model_name(WrapperModel(fn_model)) == 'fake-fn'
    assert resolve_model_name(WrapperModel(WrapperModel(fn_model))) == 'fake-fn'

    blank_model = make_text_model('ok', model_name='   ', repeat_last=True)
    assert resolve_model_name(blank_model) is None
    assert resolve_model_name(WrapperModel(blank_model)) is None

    self_cycle = WrapperModel(fn_model)
    self_cycle.wrapped = self_cycle
    assert resolve_model_name(self_cycle) is None

    wrapper_a = WrapperModel(fn_model)
    wrapper_b = WrapperModel(wrapper_a)
    wrapper_a.wrapped = wrapper_b
    assert resolve_model_name(wrapper_a) is None


def test_private_wrapper_model_settings_contract() -> None:
    """Canary: verify WrapperModel exposes _settings and wrapped as relied on by resolve_model_settings."""
    base = make_text_model('ok', model_name='canary-base', repeat_last=True, settings={'max_tokens': 654})
    wrapper = WrapperModel(base)

    assert hasattr(wrapper, '_settings'), (
        'pydantic_ai.models.wrapper.WrapperModel is missing private attribute _settings relied on by '
        'resolve_model_settings in det_spine/runtime/models.py.'
    )
    assert hasattr(wrapper, 'wrapped'), (
        'pydantic_ai.models.wrapper.WrapperModel is missing wrapped attribute relied on by '
        'resolve_model_settings in det_spine/runtime/models.py.'
    )
    assert wrapper._settings is None
    assert resolve_model_settings(wrapper) == {'max_tokens': 654}

    class _OverrideWrapperModel(WrapperModel):
        def __init__(self, wrapped_model: Model, override_settings: PydanticModelSettings) -> None:
            super().__init__(wrapped_model)
            self._settings = override_settings

    overridden = _OverrideWrapperModel(base, {'max_tokens': 321})
    assert resolve_model_settings(overridden) == {'max_tokens': 321}


# ---------------------------------------------------------------------------
# create_openai_responses_model & create_openai_chat_model: client validation and settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'model_factory',
    [create_openai_responses_model, create_openai_chat_model],
    ids=['responses', 'chat'],
)
@pytest.mark.parametrize(
    ('client_kwargs', 'expected_match'),
    [
        ({'timeout': None, 'max_retries': 1}, 'max_retries'),
        ({'max_retries': 0}, 'timeout'),
    ],
    ids=['max_retries_1', 'default_timeout'],
)
async def test_create_openai_models_delegate_to_validate_openai_client(
        model_factory: Callable[..., Model],
        client_kwargs: dict[str, Any],
        expected_match: str,
) -> None:
    """OpenAI model factories reject misconfigured AsyncOpenAI clients via validate_openai_client."""
    settings = ModelSettings.model_validate(model_dict(model_name='gpt-6-luna'))
    async with openai.AsyncOpenAI(api_key='test-key', **client_kwargs) as client:
        with pytest.raises(ValueError, match=expected_match):
            model_factory(settings, client=client)


async def test_create_openai_chat_model_maps_settings_profile_and_lazy_export() -> None:
    """create_openai_chat_model maps ModelSettings without openai_store, forwards profile, and matches lazy export."""
    assert create_openai_chat_model is runtime_models_mod.create_openai_chat_model

    async with openai.AsyncOpenAI(api_key='test-key', timeout=None, max_retries=0) as client:
        full_settings = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=0.25,
                reasoning_effort='low',
                max_tokens=512,
            )
        )
        legacy_profile = OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False)
        chat_model = create_openai_chat_model(full_settings, client=client, profile=legacy_profile)

        assert isinstance(chat_model, OpenAIChatModel)
        assert chat_model.model_name == 'gpt-6-luna'
        assert infer_provider(chat_model) == 'openai'
        assert resolve_configured_max_tokens(chat_model) == 512
        assert chat_model.settings == {
            'max_tokens': 512,
            'temperature': 0.25,
            'openai_reasoning_effort': 'low',
        }
        assert 'openai_store' not in chat_model.settings
        profile = chat_model.profile
        supports_max_completion_tokens = (
            profile.get('openai_chat_supports_max_completion_tokens')
            if isinstance(profile, Mapping)
            else getattr(profile, 'openai_chat_supports_max_completion_tokens', None)
        )
        assert supports_max_completion_tokens is False

        minimal_settings = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=None,
                reasoning_effort=None,
                max_tokens=256,
            )
        )
        minimal_model = create_openai_chat_model(minimal_settings, client=client)
        assert minimal_model.settings == {'max_tokens': 256}
        assert 'temperature' not in minimal_model.settings
        assert 'openai_reasoning_effort' not in minimal_model.settings
        assert 'openai_store' not in minimal_model.settings
        assert 'parallel_tool_calls' not in minimal_model.settings
        assert 'seed' not in minimal_model.settings
        assert 'extra_body' not in minimal_model.settings


async def test_create_openai_chat_model_forwards_gateway_settings_and_deep_copies_extra_body() -> None:
    """create_openai_chat_model forwards parallel_tool_calls, seed (including 0), and an isolated deep copy of extra_body."""
    async with openai.AsyncOpenAI(api_key='test-key', timeout=None, max_retries=0) as client:
        settings = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=None,
                reasoning_effort=None,
                max_tokens=512,
                parallel_tool_calls=False,
                seed=0,
                extra_body={'provider': {'order': ['vllm']}, 'top_k': 40},
            )
        )
        model_a = create_openai_chat_model(settings, client=client)
        model_b = create_openai_chat_model(settings, client=client)

        assert model_a.settings == {
            'max_tokens': 512,
            'parallel_tool_calls': False,
            'seed': 0,
            'extra_body': {'provider': {'order': ['vllm']}, 'top_k': 40},
        }
        assert model_a.settings is not None and model_b.settings is not None
        assert settings.extra_body is not None
        body_a = model_a.settings['extra_body']
        body_b = model_b.settings['extra_body']
        assert isinstance(body_a, dict) and isinstance(body_b, dict)
        assert body_a is not settings.extra_body
        assert body_a is not body_b
        assert body_a['provider'] is not settings.extra_body['provider']
        assert body_a['provider']['order'] is not body_b['provider']['order']

        # Mutating one model's settings must not leak into ModelSettings or sibling models
        body_a['provider']['order'].append('mutated')
        assert settings.extra_body['provider']['order'] == ['vllm']
        assert body_b['provider']['order'] == ['vllm']

        # Empty extra_body={} and parallel_tool_calls=True are forwarded verbatim (not dropped as falsy)
        empty_body_settings = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=None,
                reasoning_effort=None,
                max_tokens=256,
                parallel_tool_calls=True,
                seed=42,
                extra_body={},
            )
        )
        empty_body_model = create_openai_chat_model(empty_body_settings, client=client)
        assert empty_body_model.settings == {
            'max_tokens': 256,
            'parallel_tool_calls': True,
            'seed': 42,
            'extra_body': {},
        }


async def test_create_openai_responses_model_forwards_gateway_settings_and_deep_copies_extra_body() -> None:
    """create_openai_responses_model forwards parallel_tool_calls and a deep copy of extra_body alongside openai_store=False."""
    async with openai.AsyncOpenAI(api_key='test-key', timeout=None, max_retries=0) as client:
        minimal = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=None,
                reasoning_effort=None,
                max_tokens=256,
            )
        )
        minimal_model = create_openai_responses_model(minimal, client=client)
        assert isinstance(minimal_model, OpenAIResponsesModel)
        assert minimal_model.settings == {'max_tokens': 256, 'openai_store': False}

        settings = ModelSettings.model_validate(
            model_dict(
                model_name='gpt-6-luna',
                temperature=None,
                reasoning_effort=None,
                max_tokens=512,
                parallel_tool_calls=False,
                extra_body={'provider': {'order': ['primary']}, 'top_k': 30},
            )
        )
        model_a = create_openai_responses_model(settings, client=client)
        model_b = create_openai_responses_model(settings, client=client)

        assert model_a.settings == {
            'max_tokens': 512,
            'parallel_tool_calls': False,
            'extra_body': {'provider': {'order': ['primary']}, 'top_k': 30},
            'openai_store': False,
        }
        assert model_a.settings is not None and model_b.settings is not None
        assert settings.extra_body is not None
        body_a = model_a.settings['extra_body']
        body_b = model_b.settings['extra_body']
        assert isinstance(body_a, dict) and isinstance(body_b, dict)
        assert body_a is not settings.extra_body
        assert body_a is not body_b
        body_a['provider']['order'].append('mutated')
        assert settings.extra_body['provider']['order'] == ['primary']
        assert body_b['provider']['order'] == ['primary']


@pytest.mark.parametrize('seed_value', [0, 42, -1], ids=['zero', 'positive', 'negative'])
async def test_create_openai_responses_model_rejects_seed_fail_fast(seed_value: int) -> None:
    """create_openai_responses_model raises fail-fast ValueError whenever settings.seed is not None (including 0)."""
    settings = ModelSettings.model_validate(model_dict(model_name='gpt-6-luna', seed=seed_value))
    async with openai.AsyncOpenAI(api_key='test-key', timeout=None, max_retries=0) as client:
        with pytest.raises(ValueError, match=r'seed.*/v1/responses'):
            create_openai_responses_model(settings, client=client)


# ---------------------------------------------------------------------------
# Adaptive per-call max_tokens clamping
# ---------------------------------------------------------------------------


def test_resolve_configured_max_tokens_unwraps_wrappers_and_stays_cycle_safe() -> None:
    """resolve_configured_max_tokens prefers request_settings, unwraps WrapperModel, and terminates on cycles."""
    base = make_text_model('ok', model_name='fake-fn', repeat_last=True, settings={'max_tokens': 2048})
    wrapped = WrapperModel(WrapperModel(base))

    assert resolve_configured_max_tokens(wrapped, None) == 2048
    assert resolve_configured_max_tokens(wrapped, {'max_tokens': 512}) == 512  # type: ignore[arg-type]
    assert resolve_configured_max_tokens(wrapped, {'max_tokens': 0}) == 2048  # type: ignore[arg-type]
    assert resolve_configured_max_tokens(wrapped, {'max_tokens': True}) == 2048  # type: ignore[arg-type]

    no_max = make_text_model('ok', model_name='fake-fn', repeat_last=True, settings={'temperature': 0.2})
    cyclic = WrapperModel(no_max)
    cyclic.wrapped = cyclic
    assert resolve_configured_max_tokens(cyclic, None) is None


def test_build_effective_model_settings_clamps_max_tokens_and_preserves_other_keys() -> None:
    """build_effective_model_settings clamps max_tokens to remaining_tokens while preserving base settings."""
    budget = Budget(limits=make_budget_limits(max_steps=3, max_tokens=1000))
    model = make_text_model('ok', model_name='fake-fn', repeat_last=True,
                            settings={'max_tokens': 800, 'temperature': 0.1})

    # (A) remaining_tokens (1000) > configured max_tokens (800) -> keeps 800
    s_under = build_effective_model_settings(
        model=model,
        budget=budget,
        timeout=12.5,
        base_settings=model.settings,
    )
    assert s_under['timeout'] == 12.5
    assert s_under['max_tokens'] == 800
    assert s_under['temperature'] == 0.1  # type: ignore[typeddict-item]

    # (B) remaining_tokens (350) < configured max_tokens (800) -> clamps to 350
    budget.tokens = 650
    s_clamped = build_effective_model_settings(
        model=model,
        budget=budget,
        timeout=8.0,
        base_settings=model.settings,
    )
    assert s_clamped['timeout'] == 8.0
    assert s_clamped['max_tokens'] == 350
    assert s_clamped['temperature'] == 0.1  # type: ignore[typeddict-item]

    # (C) External model with no configured max_tokens -> bounds by remaining_tokens (350)
    unbounded_model = make_text_model('ok', model_name='fake-fn', repeat_last=True)
    s_unbounded = build_effective_model_settings(
        model=unbounded_model,
        budget=budget,
        timeout=5.0,
        base_settings=None,
    )
    assert s_unbounded['timeout'] == 5.0
    assert s_unbounded['max_tokens'] == 350
