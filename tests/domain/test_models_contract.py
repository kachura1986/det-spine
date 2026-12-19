"""Contract tests for Pydantic models: extra='forbid', frozen=True, deep snapshots, and multimodal mapping validation."""
import array
import asyncio
import base64
import threading
import urllib.parse
from typing import Any

import pytest
from _testing import agent_dict, model_dict
from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import BinaryContent, ImageUrl

import det_spine.domain._snapshot as snapshot_mod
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
from det_spine.domain.task import (
    parse_user_content_mapping,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_initial_messages,
)
from det_spine.tools.base_tools import GetDatetimeArgs

_BUDGET_LIMITS = BudgetLimits(max_steps=5, max_seconds=30.0, max_tokens=1000, max_cost=0.5)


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


def test_parse_user_content_mapping_validates_text_and_image_url_items() -> None:
    """parse_user_content_mapping accepts str/None text and valid image_url specs, and rejects non-str text fields."""
    assert parse_user_content_mapping({'type': 'text', 'text': 'hello'}) == ('text', 'hello')
    assert parse_user_content_mapping({'type': 'text', 'text': None}) == ('text', '')
    assert parse_user_content_mapping({'type': 'text'}) == ('text', '')
    assert parse_user_content_mapping(
        {'type': 'image_url', 'image_url': 'https://example.test/direct.png'}
    ) == ('image_url', 'https://example.test/direct.png')
    assert parse_user_content_mapping(
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/nested.png'}}
    ) == ('image_url', 'https://example.test/nested.png')

    for bad_text in (123, True, ['a'], {'k': 'v'}):
        with pytest.raises(ValueError, match="'text' must be a string or None"):
            parse_user_content_mapping({'type': 'text', 'text': bad_text})


def test_task_and_validate_initial_messages_deep_snapshot_multimodal_inputs() -> None:
    """validate_initial_messages and Task deep-copy nested dicts/lists, vendor_metadata, and freeze bytearray/memoryview."""
    img_part: dict[str, Any] = {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
    ba_buf = bytearray(b'ba-payload')
    mv_backing = bytearray(b'mv-payload')
    bin_meta: dict[str, Any] = {'keys': ['k1']}
    img_meta: dict[str, Any] = {'labels': ['l1']}

    # BinaryContent's Pydantic dataclass constructor validates ``data: bytes`` (coercing bytearray and rejecting
    # memoryview); attach live mutable buffers post-init to exercise runtime buffer freezing in _snapshot_native_multimodal_item
    native_bin_ba = BinaryContent(
        data=b'placeholder',
        media_type='image/png',
        vendor_metadata=bin_meta,
    )
    object.__setattr__(native_bin_ba, 'data', ba_buf)

    native_bin_mv = BinaryContent(
        data=b'placeholder',
        media_type='image/png',
    )
    object.__setattr__(native_bin_mv, 'data', memoryview(mv_backing))

    native_img = ImageUrl(url='https://example.test/native.png', vendor_metadata=img_meta)

    raw_content: list[Any] = [img_part, native_bin_ba, native_bin_mv, native_img]
    raw_messages: list[dict[str, Any]] = [{'role': 'user', 'content': raw_content}]

    snapshotted = validate_initial_messages(raw_messages)
    task = Task(
        system_prompt='sys',
        initial_messages=raw_messages,
        budget_limits=_BUDGET_LIMITS,
    )

    # Mutate all original containers and binary buffers after snapshot/construction
    raw_content.append('mutated-tail')
    img_part['image_url']['url'] = 'https://evil.test/mutated.png'
    ba_buf[:] = b'0000000000'
    mv_backing[:] = b'0000000000'
    bin_meta['keys'].append('mutated')
    img_meta['labels'].append('mutated')

    for result_msgs in (snapshotted, task.initial_messages):
        parts = result_msgs[0]['content']
        assert len(parts) == 4
        assert parts[0] == {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
        assert isinstance(parts[1], BinaryContent)
        assert type(parts[1].data) is bytes and parts[1].data == b'ba-payload'
        assert parts[1].vendor_metadata == {'keys': ['k1']}
        assert isinstance(parts[2], BinaryContent)
        assert type(parts[2].data) is bytes and parts[2].data == b'mv-payload'
        assert isinstance(parts[3], ImageUrl)
        assert parts[3].vendor_metadata == {'labels': ['l1']}


def test_validate_initial_messages_rejects_cyclic_structures() -> None:
    """validate_initial_messages rejects cyclic tuple, dict, and list structures with ValueError (not RecursionError)."""
    cyclic_tuple: tuple[list[Any]] = ([],)
    cyclic_tuple[0].append(cyclic_tuple)

    cyclic_dict: dict[str, Any] = {}
    cyclic_dict['self'] = cyclic_dict

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)

    for payload in (cyclic_tuple, cyclic_dict, cyclic_list):
        with pytest.raises(ValueError, match='unsupported cyclic structure'):
            validate_initial_messages([{'role': 'user', 'content': 'hi', 'extra': payload}])


def test_validate_initial_messages_freezes_bytearray_and_memoryview_inside_tuple() -> None:
    """validate_initial_messages freezes bytearray and memoryview nested inside tuples to immutable bytes."""
    ba_buf = bytearray(b'tuple-ba')
    mv_backing = bytearray(b'tuple-mv')
    raw_messages: list[dict[str, Any]] = [
        {
            'role': 'user',
            'content': 'hi',
            'extra': (ba_buf, memoryview(mv_backing)),
        },
    ]

    snapshotted = validate_initial_messages(raw_messages)

    ba_buf[:] = b'00000000'
    mv_backing[:] = b'00000000'

    frozen_tuple = snapshotted[0]['extra']
    assert type(frozen_tuple) is tuple
    assert type(frozen_tuple[0]) is bytes and frozen_tuple[0] == b'tuple-ba'
    assert type(frozen_tuple[1]) is bytes and frozen_tuple[1] == b'tuple-mv'


def test_validate_initial_messages_enforces_max_attachment_bytes_for_memoryview_nbytes_and_data_uris() -> None:
    """Cumulative attachment byte limits use memoryview.nbytes, decoded data: URI bytes, reject malformed data: URIs, and ignore external URLs."""
    # (A) Non-byte memoryview uses .nbytes (not len())
    int_arr = array.array('i', [1, 2, 3])
    mv = memoryview(int_arr)
    assert len(mv) == 3
    assert mv.nbytes == 3 * int_arr.itemsize

    mv_item = BinaryContent(data=b'x', media_type='application/octet-stream')
    object.__setattr__(mv_item, 'data', mv)
    mv_msgs = [{'role': 'user', 'content': [mv_item]}]

    validate_initial_messages(mv_msgs, snapshot=False, max_attachment_bytes=mv.nbytes)
    with pytest.raises(ValueError, match='max_attachment_bytes'):
        validate_initial_messages(mv_msgs, snapshot=False, max_attachment_bytes=mv.nbytes - 1)

    # (B) Base64 data: URI measures decoded byte size (10 raw bytes -> 16 Base64 chars)
    b64_payload = base64.b64encode(b'0123456789').decode('ascii')
    assert len(b64_payload) == 16
    b64_uri = f'data:image/png;base64,{b64_payload}'

    for item in (
            {'type': 'image_url', 'image_url': {'url': b64_uri}},
            ImageUrl(url=b64_uri),
    ):
        msgs = [{'role': 'user', 'content': [item]}]
        validate_initial_messages(msgs, snapshot=False, max_attachment_bytes=10)
        with pytest.raises(ValueError, match='max_attachment_bytes'):
            validate_initial_messages(msgs, snapshot=False, max_attachment_bytes=9)

    # (C) Malformed data: URI without ',' separator is rejected fail-fast; valid empty data: URIs count as 0 bytes
    for malformed_uri in ('data:image/png;base64', 'data:text/plain', 'DATA:no-comma'):
        for item in (
                {'type': 'image_url', 'image_url': {'url': malformed_uri}},
                ImageUrl(url=malformed_uri),
        ):
            with pytest.raises(ValueError, match="missing ',' separator"):
                validate_initial_messages([{'role': 'user', 'content': [item]}], snapshot=False)

    for empty_uri in ('data:,', 'data:image/png;base64,'):
        validate_initial_messages(
            [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': empty_uri}}]}],
            snapshot=False,
            max_attachment_bytes=1,
        )

    # (D) Text data: URI measures decoded UTF-8 byte size; external https:// URLs count as 0 bytes
    text_uri = 'data:text/plain;charset=utf-8,hello%20world'  # 11 decoded bytes
    text_msgs = [
        {
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': 'https://example.test/' + 'a' * 500}},
                ImageUrl(url='https://example.test/' + 'b' * 500),
                {'type': 'image_url', 'image_url': {'url': text_uri}},
            ],
        },
    ]
    validate_initial_messages(text_msgs, snapshot=False, max_attachment_bytes=11)
    with pytest.raises(ValueError, match='max_attachment_bytes'):
        validate_initial_messages(text_msgs, snapshot=False, max_attachment_bytes=10)

    # (E) Cumulative across multiple attachments in separate messages and shared buffer references
    shared_ba = bytearray(b'123456')
    shared_a = BinaryContent(data=b'x', media_type='image/png')
    shared_b = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(shared_a, 'data', shared_ba)
    object.__setattr__(shared_b, 'data', shared_ba)
    cumulative_msgs = [
        {'role': 'user', 'content': [shared_a]},
        {'role': 'assistant', 'content': 'ok'},
        {'role': 'user', 'content': [shared_b]},
    ]
    snap_shared = validate_initial_messages(cumulative_msgs, snapshot=True, max_attachment_bytes=12)
    with pytest.raises(ValueError, match='max_attachment_bytes'):
        validate_initial_messages(cumulative_msgs, snapshot=False, max_attachment_bytes=11)

    shared_ba[:] = b'000000'
    assert snap_shared[0]['content'][0].data == b'123456'
    assert snap_shared[2]['content'][0].data == b'123456'


@pytest.mark.parametrize(
    'raw_bytes',
    [b'', b'a', b'ab', b'abc', b'0123456789', bytes([0xFB, 0xEF, 0xFF, 0xF8]), bytes(range(64))],
    ids=['empty', 'len1_pad2', 'len2_pad1', 'len3_pad0', 'len10_pad2', 'plus_slash_pad2', 'len64'],
)
def test_estimate_data_uri_bytes_base64_matches_stdlib_oracle_with_all_whitespace_and_percent_escapes(
        raw_bytes: bytes,
) -> None:
    """_estimate_data_uri_bytes matches stdlib unquote+b64decode across all 6 ASCII whitespaces and %XX escapes."""
    encoded = base64.b64encode(raw_bytes).decode('ascii')

    # (A) Plain Base64 and Base64 interspersed with all 6 ASCII whitespace chars (including between trailing '=')
    ws_chars = (' ', '\t', '\n', '\r', '\f', '\v')
    with_literal_ws = ''.join(
        f'{ch}{ws_chars[i % len(ws_chars)]}' for i, ch in enumerate(encoded)
    ) + ' \t\n\r\f\v'

    # (B) Percent-encoded Base64 symbols (+, /, =, lowercase %3d) and all 6 percent-encoded ASCII whitespaces
    ws_escapes = ('%20', '%09', '%0A', '%0D', '%0C', '%0B')
    pct_chunks: list[str] = []
    for i, ch in enumerate(encoded):
        if ch == '+':
            pct_chunks.append('%2B')
        elif ch == '/':
            pct_chunks.append('%2F')
        elif ch == '=':
            pct_chunks.append('%3D' if i % 2 == 0 else '%3d')
        else:
            pct_chunks.append(ch)
        pct_chunks.append(ws_escapes[i % len(ws_escapes)])
    with_percent_escapes = ''.join(pct_chunks) + '%20\t%0A\r%0C%0B'

    for payload in (encoded, with_literal_ws, with_percent_escapes):
        uri = f'  data:image/png;base64,{payload}'
        oracle = len(base64.b64decode(urllib.parse.unquote_to_bytes(payload)))
        assert oracle == len(raw_bytes)
        assert snapshot_mod._estimate_data_uri_bytes(uri) == oracle


@pytest.mark.parametrize(
    ('payload', 'expected_bytes'),
    [
        ('AA====BB', 6),  # interior '=' must not be subtracted as padding
        ('A=B=C=D=', 5),  # only the single trailing '=' counts (7 non-pad chars -> 5 bytes)
        ('A%3DB%3DC%3DD%3D', 5),  # percent-encoded interior %3D ignored; 1 trailing %3D counts
        ('AAAA' + '=' * 10, 9),  # at most 2 trailing '=' counted (14 - 2 = 12 -> 9 bytes)
        ('YQ==\t \n==\r\v', 3),  # at most 2 trailing '=' counted across whitespace (6 - 2 = 4 -> 3 bytes)
        ('YQ%3D%3d%20%3D%3D', 3),  # at most 2 trailing %3D/%3d counted across %20 (6 - 2 = 4 -> 3 bytes)
    ],
    ids=[
        'interior_equals',
        'mixed_interior_and_single_trailing',
        'percent_encoded_interior_and_single_trailing',
        'excessive_trailing_equals',
        'excessive_trailing_equals_with_ws',
        'excessive_trailing_percent_equals',
    ],
)
def test_estimate_data_uri_bytes_base64_caps_trailing_padding_at_two(
        payload: str,
        expected_bytes: int,
) -> None:
    """Non-final '=' / '%3D' and more than two trailing padding markers never underestimate Base64 byte size."""
    uri = f'data:application/octet-stream;base64,{payload}'
    assert snapshot_mod._estimate_data_uri_bytes(uri) == expected_bytes


@pytest.mark.parametrize(
    'payload',
    [
        '',
        'hello%20world',
        'Привет%20мир%21🚀',
        'café 100% %20\n',
        'line1\tline2\r\n%0C%0B  ',
        '日本語%2Fтест%3D42',
    ],
    ids=[
        'empty',
        'ascii_percent',
        'cyrillic_emoji_percent',
        'diacritics_stray_percent_trailing_newline',
        'trailing_whitespace_and_escapes',
        'cjk_cyrillic_escapes',
    ],
)
def test_estimate_data_uri_bytes_text_matches_stdlib_unquote_oracle(payload: str) -> None:
    """Non-Base64 text data: URIs match len(urllib.parse.unquote_to_bytes(payload)) for UTF-8 and %XX escapes."""
    uri = f'  data:text/plain;charset=utf-8,{payload}'
    oracle = len(urllib.parse.unquote_to_bytes(payload))
    assert snapshot_mod._estimate_data_uri_bytes(uri) == oracle


def test_validate_initial_messages_zero_copy_immutable_bytes_and_no_copy_on_limit_exceeded(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Immutable BinaryContent(bytes, vendor_metadata=None) skips copy.deepcopy, and limit rejection happens before copying."""
    raw_bytes = b'immutable-binary-payload'
    native_bin = BinaryContent(data=raw_bytes, media_type='image/png')

    def _forbid_deepcopy(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError('copy.deepcopy must not be called on zero-copy bytes or rejected inputs')

    monkeypatch.setattr(snapshot_mod.copy, 'deepcopy', _forbid_deepcopy)

    snapshotted = validate_initial_messages(
        [{'role': 'user', 'content': [native_bin]}],
        max_attachment_bytes=len(raw_bytes),
    )
    copied_item = snapshotted[0]['content'][0]
    assert isinstance(copied_item, BinaryContent)
    assert copied_item.data is raw_bytes

    # Exceeding max_attachment_bytes rejects before _snapshot_messages / deepcopy runs
    oversized_bin = BinaryContent(data=b'0123456789', media_type='image/png', vendor_metadata={'k': 'v'})
    with pytest.raises(ValueError, match='max_attachment_bytes'):
        validate_initial_messages(
            [{'role': 'user', 'content': [oversized_bin]}],
            max_attachment_bytes=5,
        )


async def test_snapshot_initial_messages_async_offloads_large_mutable_buffers_and_validates_limits(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """snapshot_initial_messages_async validates bounds, offloads mutable buffers >= threshold to asyncio.to_thread, and skips offload for bytes or small buffers."""
    for bad_limit in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError, match='max_attachment_bytes'):
            await snapshot_initial_messages_async(
                [{'role': 'user', 'content': 'hi'}],
                max_attachment_bytes=bad_limit,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match='to_thread_threshold_bytes'):
            await snapshot_initial_messages_async(
                [{'role': 'user', 'content': 'hi'}],
                to_thread_threshold_bytes=bad_limit,  # type: ignore[arg-type]
            )

    to_thread_calls: int = 0
    real_to_thread = snapshot_mod.asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.asyncio, 'to_thread', _spy_to_thread)

    # (A) Immutable bytes above threshold -> no to_thread offload
    raw_bytes = b'x' * 64
    imm_item = BinaryContent(data=raw_bytes, media_type='image/png')
    res_imm = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [imm_item]}],
        to_thread_threshold_bytes=32,
    )
    assert to_thread_calls == 0
    assert res_imm[0]['content'][0].data is raw_bytes

    # (B) Small mutable bytearray below threshold -> no to_thread offload
    small_ba = bytearray(b'a' * 16)
    small_item = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(small_item, 'data', small_ba)
    res_small = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [small_item]}],
        to_thread_threshold_bytes=32,
    )
    assert to_thread_calls == 0
    small_ba[:] = b'0' * 16
    assert type(res_small[0]['content'][0].data) is bytes
    assert res_small[0]['content'][0].data == b'a' * 16

    # (C) Large mutable bytearray + memoryview reaching threshold -> offloaded to asyncio.to_thread
    large_ba = bytearray(b'b' * 32)
    large_mv_backing = bytearray(b'c' * 32)
    large_ba_item = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(large_ba_item, 'data', large_ba)
    large_mv_item = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(large_mv_item, 'data', memoryview(large_mv_backing))

    res_large = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [large_ba_item, large_mv_item]}],
        max_attachment_bytes=64,
        to_thread_threshold_bytes=64,
    )
    assert to_thread_calls == 1
    large_ba[:] = b'0' * 32
    large_mv_backing[:] = b'0' * 32
    assert type(res_large[0]['content'][0].data) is bytes
    assert res_large[0]['content'][0].data == b'b' * 32
    assert type(res_large[0]['content'][1].data) is bytes
    assert res_large[0]['content'][1].data == b'c' * 32

    # (D) Shared mutable buffer referenced twice freezes once in to_thread and shares immutable bytes
    shared_ba = bytearray(b's' * 64)
    shared_a = BinaryContent(data=b'x', media_type='image/png')
    shared_b = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(shared_a, 'data', shared_ba)
    object.__setattr__(shared_b, 'data', shared_ba)

    res_shared = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [shared_a, shared_b]}],
        max_attachment_bytes=128,
        to_thread_threshold_bytes=64,
    )
    assert to_thread_calls == 2
    shared_ba[:] = b'0' * 64
    assert res_shared[0]['content'][0].data == b's' * 64
    assert res_shared[0]['content'][1].data is res_shared[0]['content'][0].data


async def test_snapshot_initial_messages_async_waits_for_worker_thread_on_cancellation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling snapshot_initial_messages_async waits until the worker thread finishes reading caller buffers before raising CancelledError."""
    thread_entered = threading.Event()
    release_thread = threading.Event()
    thread_finished = threading.Event()
    real_freeze = snapshot_mod._freeze_mutable_buffers

    def _gated_freeze(buffers: list[tuple[int, bytearray | memoryview]]) -> dict[int, bytes]:
        thread_entered.set()
        assert release_thread.wait(timeout=5.0)
        result = real_freeze(buffers)
        thread_finished.set()
        return result

    monkeypatch.setattr(snapshot_mod, '_freeze_mutable_buffers', _gated_freeze)

    buf = bytearray(b'z' * 64)
    item = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(item, 'data', buf)

    snap_task = asyncio.create_task(
        snapshot_initial_messages_async(
            [{'role': 'user', 'content': [item]}],
            to_thread_threshold_bytes=32,
        )
    )
    try:
        for _ in range(200):
            if thread_entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert thread_entered.is_set()

        snap_task.cancel()
        await asyncio.sleep(0.02)
        assert not snap_task.done()
        assert not thread_finished.is_set()

        # Repeated cancellation while draining must still keep waiting until worker thread exits
        snap_task.cancel()
        await asyncio.sleep(0.02)
        assert not snap_task.done()

        release_thread.set()
        with pytest.raises(asyncio.CancelledError):
            await snap_task

        assert thread_finished.is_set()
    finally:
        release_thread.set()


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
    native_bin = BinaryContent(data=b'placeholder', media_type='image/png')
    object.__setattr__(native_bin, 'data', ba_buf)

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


async def test_stage_initial_messages_snapshots_structure_sync_and_defers_large_mutable_buffers(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_initial_messages snapshots containers and small buffers synchronously and defers large buffers to finalize_async."""
    for bad_limit in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError, match='max_attachment_bytes'):
            stage_initial_messages(
                [{'role': 'user', 'content': 'hi'}],
                max_attachment_bytes=bad_limit,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match='to_thread_threshold_bytes'):
            stage_initial_messages(
                [{'role': 'user', 'content': 'hi'}],
                to_thread_threshold_bytes=bad_limit,  # type: ignore[arg-type]
            )

    to_thread_calls = 0
    real_to_thread = snapshot_mod.asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.asyncio, 'to_thread', _spy_to_thread)

    # (A) Small mutable buffer + nested dicts/lists/vendor_metadata are frozen synchronously (no to_thread)
    small_ba = bytearray(b'small-buf')
    small_meta: dict[str, Any] = {'tags': ['t1']}
    small_item = BinaryContent(data=b'x', media_type='image/png', vendor_metadata=small_meta)
    object.__setattr__(small_item, 'data', small_ba)
    img_part: dict[str, Any] = {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
    raw_small: list[dict[str, Any]] = [{'role': 'user', 'content': [img_part, small_item]}]

    staged_small = stage_initial_messages(raw_small, to_thread_threshold_bytes=64)
    assert staged_small.deferred_buffers == ()

    img_part['image_url']['url'] = 'https://evil.test/mutated.png'
    small_meta['tags'].append('mutated')
    small_ba[:] = b'000000000'
    raw_small.append({'role': 'user', 'content': 'injected'})

    final_small = await staged_small.finalize_async()
    assert to_thread_calls == 0
    assert len(final_small) == 1
    assert final_small[0]['content'][0] == {'type': 'image_url', 'image_url': {'url': 'https://example.test/orig.png'}}
    assert final_small[0]['content'][1].data == b'small-buf'
    assert final_small[0]['content'][1].vendor_metadata == {'tags': ['t1']}

    # (B) Large mutable bytearray + memoryview defer freezing to finalize_async while containers snapshot immediately
    large_ba = bytearray(b'a' * 32)
    large_mv_backing = bytearray(b'b' * 32)
    large_meta: dict[str, Any] = {'k': ['v1']}
    large_a = BinaryContent(data=b'x', media_type='image/png', vendor_metadata=large_meta)
    large_b = BinaryContent(data=b'x', media_type='image/png')
    large_a_dup = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(large_a, 'data', large_ba)
    object.__setattr__(large_b, 'data', memoryview(large_mv_backing))
    object.__setattr__(large_a_dup, 'data', large_ba)
    img_large: dict[str, Any] = {'type': 'image_url', 'image_url': {'url': 'https://example.test/large.png'}}
    raw_large: list[dict[str, Any]] = [{'role': 'user', 'content': [img_large, large_a, large_b, large_a_dup]}]

    staged_large = stage_initial_messages(raw_large, max_attachment_bytes=96, to_thread_threshold_bytes=64)
    assert len(staged_large.deferred_buffers) == 2

    # Non-binary structures are already isolated before finalize_async() runs
    img_large['image_url']['url'] = 'https://evil.test/changed.png'
    large_meta['k'].append('changed')
    raw_large[0]['content'].append('mutated')

    final_large = await staged_large.finalize_async()
    assert to_thread_calls == 1

    # Mutate buffers after finalize_async to verify frozen bytes
    large_ba[:] = b'0' * 32
    large_mv_backing[:] = b'0' * 32

    parts = final_large[0]['content']
    assert len(parts) == 4
    assert parts[0] == {'type': 'image_url', 'image_url': {'url': 'https://example.test/large.png'}}
    assert type(parts[1].data) is bytes and parts[1].data == b'a' * 32
    assert parts[1].vendor_metadata == {'k': ['v1']}
    assert type(parts[2].data) is bytes and parts[2].data == b'b' * 32
    assert parts[3].data is parts[1].data


async def test_staged_messages_snapshot_finalize_waits_for_worker_thread_on_cancellation(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling StagedMessagesSnapshot.finalize_async waits for the worker thread before raising CancelledError."""
    thread_entered = threading.Event()
    release_thread = threading.Event()
    thread_finished = threading.Event()
    real_freeze = snapshot_mod._freeze_mutable_buffers

    def _gated_freeze(buffers: list[tuple[int, bytearray | memoryview]]) -> dict[int, bytes]:
        thread_entered.set()
        assert release_thread.wait(timeout=5.0)
        result = real_freeze(buffers)
        thread_finished.set()
        return result

    monkeypatch.setattr(snapshot_mod, '_freeze_mutable_buffers', _gated_freeze)

    buf = bytearray(b'q' * 64)
    item = BinaryContent(data=b'x', media_type='image/png')
    object.__setattr__(item, 'data', buf)
    staged = stage_initial_messages([{'role': 'user', 'content': [item]}], to_thread_threshold_bytes=32)

    fin_task = asyncio.create_task(staged.finalize_async())
    try:
        for _ in range(200):
            if thread_entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert thread_entered.is_set()

        fin_task.cancel()
        await asyncio.sleep(0.02)
        assert not fin_task.done()
        assert not thread_finished.is_set()

        release_thread.set()
        with pytest.raises(asyncio.CancelledError):
            await fin_task

        assert thread_finished.is_set()
    finally:
        release_thread.set()
