"""Contract tests for Pydantic models: extra='forbid', frozen=True, Reply usage, and Task validation."""
from typing import Any

import pytest
from _testing import agent_dict, make_budget_limits, make_mutable_binary_content, model_dict
from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import BinaryContent, ImageUrl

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
from det_spine.domain.task import validate_initial_messages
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
