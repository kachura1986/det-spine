"""Unit tests for Task contracts: initial_messages, _PREVALIDATED_TOKEN, postconditions, create_async, and _from_validated."""
from typing import Any

import pytest
from _testing import async_verifier, make_budget_limits, make_mutable_binary_content, spy_to_thread
from pydantic import ValidationError
from pydantic_ai.messages import BinaryContent, ImageUrl

import det_spine.domain._snapshot as snapshot_mod
from det_spine import PostconditionSpec, Task
from det_spine.domain.task import validate_initial_messages

_BUDGET_LIMITS = make_budget_limits(max_tokens=1000)


def _sync_verifier(answer: str) -> tuple[bool, str]:
    return bool(answer), 'ok'


class _AsyncCallableVerifier:
    async def __call__(self, answer: str) -> tuple[bool, str]:
        return bool(answer), 'ok'


# ---------------------------------------------------------------------------
# Task.initial_messages validation & _PREVALIDATED_TOKEN protection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'bad_messages',
    [
        [],
        ['not-a-dict'],
        [{'role': 'system', 'content': 'sys'}],
        [{'role': 'tool', 'content': 'out'}],
        [{'content': 'missing role'}],
        [{'role': 'assistant', 'content': [{'type': 'text', 'text': 'hi'}]}],
        [{'role': 'assistant', 'content': 123}],
        [{'role': 'assistant', 'content': b'raw'}],
        [{'role': 'user', 'content': b'raw'}],
        [{'role': 'user', 'content': bytearray(b'raw')}],
        [{'role': 'user', 'content': memoryview(b'raw')}],
        [{'role': 'user', 'content': memoryview(b'')}],
        [{'role': 'user', 'content': 123}],
        [{'role': 'user', 'content': {'type': 'text', 'text': 'hi'}}],
        [{'role': 'user', 'content': [{'type': 'audio', 'data': 'x'}]}],
        [{'role': 'user', 'content': [{'type': 'text', 'text': 123}]}],
        [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': '   '}}]}],
        [{'role': 'user', 'content': [123]}],
        [{'role': 'user', 'content': [None]}],
    ],
    ids=[
        'empty_list',
        'non_dict_item',
        'system_role',
        'tool_role',
        'missing_role',
        'assistant_multimodal_list',
        'assistant_int_content',
        'assistant_bytes_content',
        'user_bytes_content',
        'user_bytearray_content',
        'user_memoryview_content',
        'user_empty_memoryview_content',
        'user_int_content',
        'user_bare_dict_content',
        'unsupported_multimodal_type',
        'non_str_text_field',
        'blank_image_url',
        'int_multimodal_item',
        'none_multimodal_item',
    ],
)
def test_task_initial_messages_fail_fast_validation(bad_messages: Any) -> None:
    """validate_initial_messages (snapshot=True/False) and Task reject empty, non-mapping, unsupported-role, invalid top-level content, and invalid multimodal initial_messages."""
    with pytest.raises(ValueError):
        validate_initial_messages(bad_messages)

    with pytest.raises(ValueError):
        validate_initial_messages(bad_messages, snapshot=False)

    with pytest.raises(ValidationError):
        Task(
            system_prompt='sys',
            initial_messages=bad_messages,
            budget_limits=_BUDGET_LIMITS,
        )


def test_task_initial_messages_accepts_valid_multimodal_items() -> None:
    """Task accepts text, valid image_url dicts, native ImageUrl / BinaryContent items, and assistant content=None."""
    img = ImageUrl(url='https://example.test/native.png')
    blob = BinaryContent(data=b'png-bytes', media_type='image/png')
    task = Task(
        system_prompt='sys',
        initial_messages=[
            {
                'role': 'user',
                'content': [
                    'plain text',
                    {'type': 'text', 'text': 'dict text'},
                    {'type': 'image_url', 'image_url': {'url': 'https://example.test/a.png'}},
                    img,
                    blob,
                ],
            },
            {'role': 'assistant', 'content': 'ok'},
            {'role': 'assistant', 'content': None},
        ],
        budget_limits=_BUDGET_LIMITS,
    )

    assert len(task.initial_messages) == 3


@pytest.mark.parametrize(
    'forged_value',
    [True, object(), '_PREVALIDATED_TOKEN'],
    ids=['bool_true', 'foreign_object', 'token_name_str'],
)
def test_task_model_validate_rejects_forged_prevalidated_context(forged_value: Any) -> None:
    """Forged context values cannot bypass Task.initial_messages validation or deep-snapshotting."""
    forged_context = {'_prevalidated_initial_messages': forged_value}

    for bad_messages in ([], [{'role': 'system', 'content': 'sys'}]):
        with pytest.raises(ValidationError):
            Task.model_validate(
                {
                    'system_prompt': 'sys',
                    'initial_messages': bad_messages,
                    'budget_limits': _BUDGET_LIMITS,
                },
                context=forged_context,
            )

    img_part: dict[str, Any] = {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
    ba_buf = bytearray(b'forged-buf')
    native_bin = make_mutable_binary_content(ba_buf)

    raw_content: list[Any] = [img_part, native_bin]
    task = Task.model_validate(
        {
            'system_prompt': 'sys',
            'initial_messages': [{'role': 'user', 'content': raw_content}],
            'budget_limits': _BUDGET_LIMITS,
        },
        context=forged_context,
    )

    raw_content.append('mutated')
    img_part['image_url']['url'] = 'https://evil.test/mutated.png'
    ba_buf[:] = b'0000000000'

    parts = task.initial_messages[0]['content']
    assert len(parts) == 2
    assert parts[0] == {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
    assert isinstance(parts[1], BinaryContent)
    assert type(parts[1].data) is bytes and parts[1].data == b'forged-buf'


# ---------------------------------------------------------------------------
# Task.postcondition & Task.postcondition_name integration
# ---------------------------------------------------------------------------

def test_task_postcondition_accepts_none_sync_async_and_spec_by_identity() -> None:
    """Task accepts None, sync/async callables, and PostconditionSpec preserving exact object identity."""
    limits = make_budget_limits(max_steps=3, max_tokens=1000, max_cost=0.0)
    task_default = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=limits,
    )
    assert task_default.postcondition is None
    assert task_default.postcondition_name is None

    task_verified = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=_sync_verifier,
        postcondition_name='custom_rule',
        budget_limits=limits,
    )
    assert task_verified.postcondition is _sync_verifier
    assert task_verified.postcondition_name == 'custom_rule'

    async_obj = _AsyncCallableVerifier()
    task_async = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=async_obj,
        budget_limits=limits,
    )
    assert task_async.postcondition is async_obj

    spec = PostconditionSpec(fn=async_verifier, name='spec_rule', timeout_seconds=2.0)
    task_spec_implicit = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=spec,
        budget_limits=limits,
    )
    assert task_spec_implicit.postcondition is spec
    assert task_spec_implicit.postcondition_name is None

    task_spec_matching = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=spec,
        postcondition_name='spec_rule',
        budget_limits=limits,
    )
    assert task_spec_matching.postcondition is spec
    assert task_spec_matching.postcondition_name == 'spec_rule'


@pytest.mark.parametrize(
    'bad_fn',
    ['not-callable', 123, object()],
    ids=['str', 'int', 'object'],
)
def test_task_postcondition_rejects_invalid_inputs(bad_fn: Any) -> None:
    """Direct Task construction enforces the TypeError contract via validate_postcondition_input."""
    with pytest.raises(TypeError, match='callable or PostconditionSpec'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=bad_fn,  # type: ignore[arg-type]
            budget_limits=make_budget_limits(max_steps=3, max_tokens=1000, max_cost=0.0),
        )


def test_task_rejects_postcondition_spec_name_conflict() -> None:
    """Setting postcondition_name different from PostconditionSpec.name fails Task validation."""
    spec = PostconditionSpec(fn=async_verifier, name='spec_rule')
    with pytest.raises(ValidationError, match="conflicts with external name 'other_rule'"):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=spec,
            postcondition_name='other_rule',
            budget_limits=make_budget_limits(max_steps=3, max_tokens=1000, max_cost=0.0),
        )


@pytest.mark.parametrize('blank_name', ['', '   ', '\n\t '])
def test_task_rejects_blank_postcondition_name(blank_name: str) -> None:
    """Blank or whitespace-only postcondition_name fails Task validation."""
    with pytest.raises(ValidationError, match='postcondition_name'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=_sync_verifier,
            postcondition_name=blank_name,
            budget_limits=make_budget_limits(max_steps=3, max_tokens=1000, max_cost=0.0),
        )


def test_task_rejects_postcondition_name_without_postcondition() -> None:
    """Setting postcondition_name when postcondition is None fails Task validation."""
    with pytest.raises(ValidationError, match='postcondition_name cannot be set when postcondition is None'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=None,
            postcondition_name='orphan_rule',
            budget_limits=make_budget_limits(max_steps=3, max_tokens=1000, max_cost=0.0),
        )


# ---------------------------------------------------------------------------
# Task.create_async & Task._from_validated
# ---------------------------------------------------------------------------

async def test_task_create_async_builds_frozen_task_offloads_buffers_and_isolates_metadata(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task.create_async freezes large bytearray/memoryview via asyncio.to_thread, preserves postcondition identity, enforces max_attachment_bytes, and isolates metadata before await."""
    caller_meta: dict[str, Any] = {'tenant': 'acme'}

    def _mutate_caller_meta() -> None:
        # Mutate caller_meta during await to verify shallow copy happened synchronously before offloading
        caller_meta['tenant'] = 'mutated-during-await'
        caller_meta['injected'] = True

    to_thread_spy = spy_to_thread(monkeypatch, snapshot_mod, on_call=_mutate_caller_meta)

    large_ba = bytearray(b'a' * 32)
    large_mv_backing = bytearray(b'b' * 32)
    ba_item = make_mutable_binary_content(large_ba)
    mv_item = make_mutable_binary_content(memoryview(large_mv_backing))
    spec = PostconditionSpec(fn=async_verifier, name='async_rule', timeout_seconds=2.0)

    task = await Task.create_async(
        system_prompt='',
        initial_messages=[{'role': 'user', 'content': [ba_item, mv_item]}],
        postcondition=spec,
        postcondition_name='async_rule',
        budget_limits=_BUDGET_LIMITS,
        metadata=caller_meta,
        max_attachment_bytes=64,
        to_thread_threshold_bytes=64,
    )

    assert to_thread_spy.calls == 1
    assert task.system_prompt == ''
    assert task.postcondition is spec
    assert task.postcondition_name == 'async_rule'
    assert task.budget_limits == _BUDGET_LIMITS
    assert task.metadata == {'tenant': 'acme'}

    large_ba[:] = b'0' * 32
    large_mv_backing[:] = b'0' * 32
    parts = task.initial_messages[0]['content']
    assert type(parts[0].data) is bytes and parts[0].data == b'a' * 32
    assert type(parts[1].data) is bytes and parts[1].data == b'b' * 32

    with pytest.raises(ValidationError):
        task.system_prompt = 'mutated'  # type: ignore[misc]

    # Exceeding max_attachment_bytes fails before offloading to asyncio.to_thread
    with pytest.raises(ValueError, match='max_attachment_bytes'):
        await Task.create_async(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': [make_mutable_binary_content(bytearray(b'x' * 65))]}],
            budget_limits=_BUDGET_LIMITS,
            max_attachment_bytes=64,
            to_thread_threshold_bytes=32,
        )
    assert to_thread_spy.calls == 1


@pytest.mark.parametrize(
    ('overrides', 'expected_exc', 'expected_match'),
    [
        ({'system_prompt': None}, TypeError, 'system_prompt must be a str'),
        ({'system_prompt': 123}, TypeError, 'system_prompt must be a str'),
        ({'budget_limits': None}, TypeError, 'budget_limits must be a BudgetLimits instance'),
        ({'budget_limits': {'max_steps': 1}}, TypeError, 'budget_limits must be a BudgetLimits instance'),
        ({'metadata': ['not-a-mapping']}, TypeError, 'metadata must be a Mapping'),
        ({'metadata': 123}, TypeError, 'metadata must be a Mapping'),
        ({'postcondition': 'not-callable'}, TypeError, 'callable or PostconditionSpec'),
        ({'postcondition': 123}, TypeError, 'callable or PostconditionSpec'),
        ({'postcondition_name': '   '}, ValueError, 'postcondition_name'),
        ({'postcondition': None, 'postcondition_name': 'orphan_rule'}, ValueError, 'postcondition is None'),
        (
                {
                    'postcondition': PostconditionSpec(fn=async_verifier, name='spec_rule'),
                    'postcondition_name': 'other_rule',
                },
                ValueError,
                "conflicts with external name 'other_rule'",
        ),
    ],
    ids=[
        'system_prompt_none',
        'system_prompt_int',
        'budget_limits_none',
        'budget_limits_dict',
        'metadata_list',
        'metadata_int',
        'postcondition_str',
        'postcondition_int',
        'postcondition_name_blank',
        'postcondition_name_orphan',
        'postcondition_name_conflict',
    ],
)
async def test_task_create_async_preflight_validation_skips_to_thread_on_invalid_args(
        monkeypatch: pytest.MonkeyPatch,
        overrides: dict[str, Any],
        expected_exc: type[Exception],
        expected_match: str,
) -> None:
    """Task.create_async rejects invalid lightweight arguments before scheduling asyncio.to_thread."""
    to_thread_spy = spy_to_thread(monkeypatch, snapshot_mod)

    large_item = make_mutable_binary_content(bytearray(b'z' * 64))
    kwargs: dict[str, Any] = {
        'system_prompt': 'sys',
        'initial_messages': [{'role': 'user', 'content': [large_item]}],
        'budget_limits': _BUDGET_LIMITS,
        'to_thread_threshold_bytes': 32,
        **overrides,
    }

    with pytest.raises(expected_exc, match=expected_match):
        await Task.create_async(**kwargs)

    assert to_thread_spy.calls == 0


def test_task_from_validated_preserves_frozen_and_remaining_validators() -> None:
    """Task._from_validated preserves frozen=True and remaining field/model validators."""
    prevalidated_task = Task._from_validated(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=_BUDGET_LIMITS,
    )
    with pytest.raises(ValidationError):
        prevalidated_task.system_prompt = 'mutated'  # type: ignore[misc]
    with pytest.raises(ValidationError, match='postcondition_name'):
        Task._from_validated(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=None,
            postcondition_name='orphan',
            budget_limits=_BUDGET_LIMITS,
        )
