"""Unit tests for PydanticAI message adaptation, canonical serialization, media hashing, and system instruction attachment."""
import array
import hashlib
from typing import Any

import pytest
from _testing import assistant_resp, make_mutable_binary_content, user_req
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)

import det_spine.runtime.history.adaptation as adaptation_mod
from det_spine._utils import stable_hash
from det_spine.runtime.history import (
    adapt_initial_messages,
    ensure_system_instructions,
    messages_to_canonical_history,
    prepare_model_history,
)
from det_spine.runtime.history.adaptation import _adapt_user_content_item

SYSTEM = 'You are a helpful agent.'


# ---------------------------------------------------------------------------
# ensure_system_instructions: latest ModelRequest semantics
# ---------------------------------------------------------------------------

def test_ensure_system_instructions_checks_latest_request_not_index_zero() -> None:
    """ensure_system_instructions inspects the latest ModelRequest rather than short-circuiting on index 0."""
    # (A) Earlier request has instructions, latest request has None -> attaches to latest request
    msgs_inst: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='q0')], instructions='OLD'),
        ModelResponse(parts=[TextPart(content='a0')]),
        ModelRequest(parts=[UserPromptPart(content='q1')], instructions=None),
    ]
    res_inst = ensure_system_instructions(msgs_inst, 'EFFECTIVE-SYS', force=False)
    assert isinstance(res_inst[0], ModelRequest) and res_inst[0].instructions == 'OLD'
    assert isinstance(res_inst[2], ModelRequest) and res_inst[2].instructions == 'EFFECTIVE-SYS'

    # (B) Earlier request has SystemPromptPart, latest request has none -> attaches to latest request
    msgs_sys_part: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='OLD-PART'), UserPromptPart(content='q0')]),
        ModelResponse(parts=[TextPart(content='a0')]),
        ModelRequest(parts=[UserPromptPart(content='q1')]),
    ]
    res_sys_part = ensure_system_instructions(msgs_sys_part, 'EFFECTIVE-SYS', force=False)
    assert isinstance(res_sys_part[2], ModelRequest) and res_sys_part[2].instructions == 'EFFECTIVE-SYS'

    # (C) force=False leaves latest request untouched when it already carries instructions or SystemPromptPart
    msgs_has_inst: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='q0')], instructions='EXISTING'),
    ]
    assert ensure_system_instructions(msgs_has_inst, 'EFFECTIVE-SYS', force=False) is msgs_has_inst

    msgs_has_part: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='EXISTING-PART'), UserPromptPart(content='q0')]),
    ]
    assert ensure_system_instructions(msgs_has_part, 'EFFECTIVE-SYS', force=False) is msgs_has_part

    # (D) force=True overwrites stale instructions and returns the same list object when already equal
    res_forced = ensure_system_instructions(msgs_has_inst, 'NEW-SYS', force=True)
    assert isinstance(res_forced[0], ModelRequest) and res_forced[0].instructions == 'NEW-SYS'
    assert ensure_system_instructions(res_forced, 'NEW-SYS', force=True) is res_forced

    # (E) Sequence without any ModelRequest prepends a synthetic ModelRequest carrying instructions
    msgs_no_req: list[ModelMessage] = [ModelResponse(parts=[TextPart(content='orphan')])]
    res_no_req = ensure_system_instructions(msgs_no_req, 'EFFECTIVE-SYS', force=False)
    assert len(res_no_req) == 2
    assert isinstance(res_no_req[0], ModelRequest)
    assert res_no_req[0].instructions == 'EFFECTIVE-SYS'
    assert res_no_req[1] == msgs_no_req[0]


# ---------------------------------------------------------------------------
# Output-validation retry preserves prior assistant turns
# ---------------------------------------------------------------------------

def test_output_validation_retry_excludes_only_immediately_preceding_rejected_response() -> None:
    """Output-validation RetryFeedbackPart drops only the directly preceding rejected draft, keeping prior assistant turns."""
    history: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q1'),
        assistant_resp('a1'),
        user_req('q2'),
        assistant_resp('rejected draft 1'),
        ModelRequest(
            parts=[
                RetryFeedbackPart(
                    content='[observation] Postcondition not satisfied: need JSON',
                    retry=RetryInfo(cause='model_retry'),
                )
            ]
        ),
        assistant_resp('rejected draft 2'),
        ModelRequest(
            parts=[
                RetryFeedbackPart(
                    content='[observation] Postcondition not satisfied: still not JSON',
                    retry=RetryInfo(cause='model_retry'),
                )
            ]
        ),
        assistant_resp('{"status": "ok"}'),
    ]

    canonical = messages_to_canonical_history(history)
    _, window = prepare_model_history(history, system_prompt=SYSTEM)

    assert window.messages == canonical
    assert [(m['role'], m['content']) for m in canonical if m['role'] == 'assistant'] == [
        ('assistant', 'a0'),
        ('assistant', 'a1'),
        ('assistant', '{"status": "ok"}'),
    ]
    assert all('rejected draft' not in str(m.get('content') or '') for m in canonical)
    assert len(canonical) == 8


# ---------------------------------------------------------------------------
# Canonical serialization details, multimodal hashing, and user content validation
# ---------------------------------------------------------------------------

def test_canonical_history_distinguishes_tool_return_tool_retry_and_output_retry() -> None:
    """messages_to_canonical_history maps ToolReturnPart (ok/retried/failed) to role='tool' and output retry to role='user'."""
    tool_retry = ToolReturnPart(
        tool_name='echo',
        content='fix field value',
        tool_call_id='call_2',
        outcome='retried',
    )
    tool_failed = ToolReturnPart(
        tool_name='failing',
        content='ERROR execution_failed. Internal boom.',
        tool_call_id='call_3',
        outcome='failed',
    )
    output_retry = RetryFeedbackPart(
        content='[observation] need valid JSON',
        retry=RetryInfo(cause='model_retry'),
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='ok-result', tool_call_id='call_1'),
            tool_retry,
            tool_failed,
            output_retry,
        ]),
    ]

    canonical = messages_to_canonical_history(history)

    assert canonical == [
        {
            'role': 'tool',
            'name': 'echo',
            'tool_call_id': 'call_1',
            'content': 'ok-result',
        },
        {
            'role': 'tool',
            'name': 'echo',
            'tool_call_id': 'call_2',
            'content': tool_retry.model_response_str(),
        },
        {
            'role': 'tool',
            'name': 'failing',
            'tool_call_id': 'call_3',
            'content': tool_failed.model_response_str(),
        },
        {
            'role': 'user',
            'content': output_retry.model_response(),
        },
    ]
    assert 'fix field value' in canonical[1]['content']
    assert 'ERROR execution_failed. Internal boom.' in canonical[2]['content']
    assert '[observation] need valid JSON' in canonical[3]['content']


def test_different_image_urls_produce_different_window_hash() -> None:
    """Distinct ImageUrl payloads must not collide in canonical normalization / window_hash."""
    msg_a = [ModelRequest(parts=[UserPromptPart(content=[ImageUrl(url='https://example.test/a.png')])])]
    msg_b = [ModelRequest(parts=[UserPromptPart(content=[ImageUrl(url='https://example.test/b.png')])])]

    _, win_a = prepare_model_history(msg_a, system_prompt=SYSTEM)
    _, win_b = prepare_model_history(msg_b, system_prompt=SYSTEM)

    assert stable_hash(win_a.messages) != stable_hash(win_b.messages)


def test_different_binary_contents_produce_different_window_hash() -> None:
    """BinaryContent items with distinct bytes or media_type produce distinct hashes, while identical ones match."""
    msg_a = [
        ModelRequest(
            parts=[UserPromptPart(content=[BinaryContent(data=b'img-bytes-a', media_type='image/png')])]
        )
    ]
    msg_a_copy = [
        ModelRequest(
            parts=[UserPromptPart(content=[BinaryContent(data=b'img-bytes-a', media_type='image/png')])]
        )
    ]
    msg_b = [
        ModelRequest(
            parts=[UserPromptPart(content=[BinaryContent(data=b'img-bytes-b', media_type='image/png')])]
        )
    ]
    msg_c = [
        ModelRequest(
            parts=[UserPromptPart(content=[BinaryContent(data=b'img-bytes-a', media_type='image/jpeg')])]
        )
    ]

    _, win_a = prepare_model_history(msg_a, system_prompt=SYSTEM)
    _, win_a_copy = prepare_model_history(msg_a_copy, system_prompt=SYSTEM)
    _, win_b = prepare_model_history(msg_b, system_prompt=SYSTEM)
    _, win_c = prepare_model_history(msg_c, system_prompt=SYSTEM)

    assert stable_hash(win_a.messages) == stable_hash(win_a_copy.messages)
    assert stable_hash(win_a.messages) != stable_hash(win_b.messages)
    assert stable_hash(win_a.messages) != stable_hash(win_c.messages)


def test_canonical_history_uses_memoryview_nbytes_for_binary_content() -> None:
    """messages_to_canonical_history records memoryview.nbytes (not len()) for multi-byte BinaryContent buffers."""
    int_arr = array.array('i', [1, 2, 3])
    mv = memoryview(int_arr)
    assert len(mv) == 3
    assert mv.nbytes == 3 * int_arr.itemsize

    mv_item = make_mutable_binary_content(mv, media_type='application/octet-stream')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=[mv_item])]),
    ]

    canonical = messages_to_canonical_history(history)
    assert canonical == [
        {
            'role': 'user',
            'content': [
                {
                    'type': 'BinaryContent',
                    'media_type': 'application/octet-stream',
                    'data_hash': hashlib.sha256(mv).hexdigest()[:12],
                    'bytes': mv.nbytes,
                }
            ],
        }
    ]


def test_adapt_user_content_item_rejects_invalid_items() -> None:
    """adapt_initial_messages delegates validation fail-fast and _adapt_user_content_item rejects unsupported objects."""
    with pytest.raises(ValueError):
        adapt_initial_messages([{'role': 'user', 'content': [{'type': 'audio', 'data': 'x'}]}])

    with pytest.raises(ValueError, match='Unsupported user content item'):
        _adapt_user_content_item(object())


@pytest.mark.parametrize(
    'bad_content',
    [123, b'raw-bytes', bytearray(b'raw-ba'), memoryview(b'raw-mv'), {'type': 'text', 'text': 'hi'}],
    ids=['int', 'bytes', 'bytearray', 'memoryview', 'bare_dict'],
)
def test_adapt_initial_messages_rejects_invalid_user_content_when_validate_false(bad_content: Any) -> None:
    """adapt_initial_messages(..., validate=False) fails fast with ValueError on unsupported user content types instead of coercing via str()."""
    with pytest.raises(ValueError, match="User message 'content' must be a str, None, or sequence"):
        adapt_initial_messages([{'role': 'user', 'content': bad_content}], validate=False)

    with pytest.raises(ValueError, match="User message 'content' must be a str, None, or sequence"):
        adapt_initial_messages(
            [{'role': 'user', 'content': bad_content}, {'role': 'assistant', 'content': 'ok'}],
            validate=False,
        )


def test_adapt_initial_messages_validate_flag_controls_revalidation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """adapt_initial_messages validates by default (validate=True) and skips re-validation when validate=False."""
    validate_calls = 0
    real_validate = adaptation_mod.validate_initial_messages

    def _spy_validate(messages: Any, **kwargs: Any) -> Any:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(messages, **kwargs)

    monkeypatch.setattr(adaptation_mod, 'validate_initial_messages', _spy_validate)
    messages = [{'role': 'user', 'content': 'hello'}]

    prompt_default, hist_default = adapt_initial_messages(messages)
    assert prompt_default == 'hello'
    assert hist_default == []
    assert validate_calls == 1

    prompt_fast, hist_fast = adapt_initial_messages(messages, validate=False)
    assert prompt_fast == 'hello'
    assert hist_fast == []
    assert validate_calls == 1


def test_adapt_user_content_item_accepts_valid_text_and_image_url() -> None:
    """Valid text, image_url dicts, and native ImageUrl/BinaryContent items convert into expected UserContent values."""
    native_img = ImageUrl(url='https://example.test/native.png')
    native_bin = BinaryContent(data=b'bytes', media_type='image/png')
    user_prompt, history = adapt_initial_messages([
        {
            'role': 'user',
            'content': [
                {'type': 'text', 'text': 'describe'},
                {'type': 'image_url', 'image_url': 'https://example.test/direct.png'},
                {'type': 'image_url', 'image_url': {'url': 'https://example.test/nested.png'}},
                native_img,
                native_bin,
            ],
        },
    ])

    assert history == []
    assert user_prompt == [
        'describe',
        ImageUrl(url='https://example.test/direct.png'),
        ImageUrl(url='https://example.test/nested.png'),
        native_img,
        native_bin,
    ]
