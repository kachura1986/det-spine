"""Unit and property tests for det_spine.domain._snapshot: deep snapshots, data: URI byte sizing, attachment limits, and async buffer offloading."""
import array
import asyncio
import base64
import binascii
import threading
import urllib.parse
from typing import Any, Literal

import pytest
from _testing import async_verifier, make_budget_limits, make_mutable_binary_content
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from pydantic_ai.messages import BinaryContent, ImageUrl

import det_spine.domain._snapshot as snapshot_mod
from det_spine import PostconditionSpec, Task
from det_spine.domain.task import (
    parse_user_content_mapping,
    snapshot_initial_messages_async,
    stage_initial_messages,
    validate_initial_messages,
)

_BUDGET_LIMITS = make_budget_limits(max_tokens=1000)

_ASCII_WS_TOKENS: tuple[str, ...] = (
    ' ',
    '\t',
    '\n',
    '\r',
    '\f',
    '\v',
    '%20',
    '%09',
    '%0A',
    '%0a',
    '%0D',
    '%0d',
    '%0C',
    '%0c',
    '%0B',
    '%0b',
)
_EQUALS_TOKENS: tuple[str, ...] = ('=', '%3D', '%3d')


# ---------------------------------------------------------------------------
# Multimodal mapping validation, deep snapshots & cyclic guards
# ---------------------------------------------------------------------------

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

    native_bin_ba = make_mutable_binary_content(ba_buf, vendor_metadata=bin_meta)
    native_bin_mv = make_mutable_binary_content(memoryview(mv_backing))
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


# ---------------------------------------------------------------------------
# Attachment byte ceilings, data: URI byte sizing & Hypothesis properties
# ---------------------------------------------------------------------------

def test_validate_initial_messages_enforces_max_attachment_bytes_for_memoryview_nbytes_and_data_uris() -> None:
    """Cumulative attachment byte limits use memoryview.nbytes, decoded data: URI bytes, reject malformed data: URIs, and ignore external URLs."""
    # (A) Non-byte memoryview uses .nbytes (not len())
    int_arr = array.array('i', [1, 2, 3])
    mv = memoryview(int_arr)
    assert len(mv) == 3
    assert mv.nbytes == 3 * int_arr.itemsize

    mv_item = make_mutable_binary_content(mv, media_type='application/octet-stream')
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
    shared_a = make_mutable_binary_content(shared_ba)
    shared_b = make_mutable_binary_content(shared_ba)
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


@st.composite
def _fuzzed_base64_data_uri_cases(draw: st.DrawFn) -> tuple[bytes, str, str, str]:
    """Generate random bytes plus Base64 payloads fuzzed with ASCII whitespace, %XX escapes, and '='."""
    raw_bytes = draw(st.binary(min_size=0, max_size=96))
    leading_ws = draw(st.text(alphabet=' \t\n\r\f\v', max_size=4))
    encoded = base64.b64encode(raw_bytes).decode('ascii')

    valid_tokens: list[str] = []
    for ch in encoded:
        if draw(st.booleans()):
            valid_tokens.append(draw(st.sampled_from(_ASCII_WS_TOKENS)))
        mode = draw(st.sampled_from(('literal', 'pct_upper', 'pct_lower')))
        if mode == 'literal':
            valid_tokens.append(ch)
        elif mode == 'pct_upper':
            valid_tokens.append(f'%{ord(ch):02X}')
        else:
            valid_tokens.append(f'%{ord(ch):02x}')
    if draw(st.booleans()):
        valid_tokens.extend(draw(st.lists(st.sampled_from(_ASCII_WS_TOKENS), max_size=4)))

    valid_payload = ''.join(valid_tokens)

    # Insert arbitrary '=' / '%3D' / '%3d' and whitespace tokens at random slots
    fuzzed_tokens = list(valid_tokens)
    insertions = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=len(fuzzed_tokens)),
                st.sampled_from((*_EQUALS_TOKENS, *_ASCII_WS_TOKENS)),
            ),
            min_size=0,
            max_size=8,
        )
    )
    for pos, token in insertions:
        idx = min(pos, len(fuzzed_tokens))
        fuzzed_tokens.insert(idx, token)

    fuzzed_payload = ''.join(fuzzed_tokens)
    return raw_bytes, leading_ws, valid_payload, fuzzed_payload


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(case=_fuzzed_base64_data_uri_cases())
def test_property_estimate_data_uri_bytes_base64_matches_oracle_and_never_underestimates(
        case: tuple[bytes, str, str, str],
) -> None:
    """Fuzzed Base64 data: URIs match stdlib b64decode on valid payloads and never underestimate with interior/extra '='."""
    raw_bytes, leading_ws, valid_payload, fuzzed_payload = case

    valid_uri = f'{leading_ws}data:image/png;base64,{valid_payload}'
    valid_oracle = len(base64.b64decode(urllib.parse.unquote_to_bytes(valid_payload)))
    assert valid_oracle == len(raw_bytes)
    assert snapshot_mod._estimate_data_uri_bytes(valid_uri) == valid_oracle

    fuzzed_uri = f'{leading_ws}data:application/octet-stream;base64,{fuzzed_payload}'
    fuzzed_estimate = snapshot_mod._estimate_data_uri_bytes(fuzzed_uri)
    unquoted = urllib.parse.unquote_to_bytes(fuzzed_payload)
    non_ws = bytes(b for b in unquoted if b not in b' \t\n\r\f\v')
    trailing_eq = min(2, len(non_ws) - len(non_ws.rstrip(b'=')))
    expected_from_unquoted = ((len(non_ws) - trailing_eq) * 3) // 4

    assert fuzzed_estimate == expected_from_unquoted
    assert fuzzed_estimate >= len(raw_bytes)
    try:
        decoded_fuzzed = base64.b64decode(unquoted)
    except binascii.Error:
        pass
    else:
        assert fuzzed_estimate >= len(decoded_fuzzed)


@st.composite
def _fuzzed_text_data_uri_cases(draw: st.DrawFn) -> tuple[str, str]:
    """Generate non-Base64 text data: URI payloads mixing Unicode text, ASCII whitespace, '=', and %XX escapes."""
    leading_ws = draw(st.text(alphabet=' \t\n\r\f\v', max_size=4))
    hex_escape = st.integers(min_value=0, max_value=255).flatmap(
        lambda b: st.sampled_from((f'%{b:02X}', f'%{b:02x}'))
    )
    parts = draw(
        st.lists(
            st.one_of(
                st.text(max_size=12),
                st.sampled_from(_ASCII_WS_TOKENS),
                st.sampled_from(_EQUALS_TOKENS),
                hex_escape,
            ),
            max_size=12,
        )
    )
    return leading_ws, ''.join(parts)


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(case=_fuzzed_text_data_uri_cases())
def test_property_estimate_data_uri_bytes_text_matches_stdlib_unquote_oracle(
        case: tuple[str, str],
) -> None:
    """Fuzzed non-Base64 text data: URIs match len(urllib.parse.unquote_to_bytes(payload)) exactly."""
    leading_ws, payload = case
    uri = f'{leading_ws}data:text/plain;charset=utf-8,{payload}'
    assert snapshot_mod._estimate_data_uri_bytes(uri) == len(urllib.parse.unquote_to_bytes(payload))


# ---------------------------------------------------------------------------
# Zero-copy fast path, staging & asyncio.to_thread buffer offloading
# ---------------------------------------------------------------------------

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

    to_thread_calls = 0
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
    small_item = make_mutable_binary_content(small_ba)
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
    large_ba_item = make_mutable_binary_content(large_ba)
    large_mv_item = make_mutable_binary_content(memoryview(large_mv_backing))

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
    shared_a = make_mutable_binary_content(shared_ba)
    shared_b = make_mutable_binary_content(shared_ba)

    res_shared = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [shared_a, shared_b]}],
        max_attachment_bytes=128,
        to_thread_threshold_bytes=64,
    )
    assert to_thread_calls == 2
    shared_ba[:] = b'0' * 64
    assert res_shared[0]['content'][0].data == b's' * 64
    assert res_shared[0]['content'][1].data is res_shared[0]['content'][0].data


async def test_mixed_small_and_large_mutable_buffers_offload_both_in_stage_and_async_snapshot(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cumulative mutable size reaches threshold, both a small bytearray and a >= threshold buffer are offloaded together."""
    offloaded_batches: list[set[int]] = []
    real_freeze = snapshot_mod._freeze_mutable_buffers
    real_to_thread = snapshot_mod.asyncio.to_thread
    to_thread_calls = 0

    def _spy_freeze(buffers: list[tuple[int, bytearray | memoryview]]) -> dict[int, bytes]:
        offloaded_batches.append({buf_id for buf_id, _ in buffers})
        return real_freeze(buffers)

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod, '_freeze_mutable_buffers', _spy_freeze)
    monkeypatch.setattr(snapshot_mod.asyncio, 'to_thread', _spy_to_thread)

    # (A) stage_initial_messages: small bytearray (8 bytes) + large bytearray (64 bytes >= threshold 64)
    small_stage_ba = bytearray(b'small-ba')
    large_stage_ba = bytearray(b'L' * 64)
    small_stage_item = make_mutable_binary_content(small_stage_ba)
    large_stage_item = make_mutable_binary_content(large_stage_ba)

    staged = stage_initial_messages(
        [{'role': 'user', 'content': [small_stage_item, large_stage_item]}],
        to_thread_threshold_bytes=64,
    )
    assert {buf_id for buf_id, _ in staged.deferred_buffers} == {id(small_stage_ba), id(large_stage_ba)}
    assert staged.messages[0]['content'][0].data is small_stage_ba
    assert staged.messages[0]['content'][1].data is large_stage_ba

    final_staged = await staged.finalize_async()
    assert to_thread_calls == 1
    assert offloaded_batches[-1] == {id(small_stage_ba), id(large_stage_ba)}

    small_stage_ba[:] = b'0' * 8
    large_stage_ba[:] = b'0' * 64
    assert type(final_staged[0]['content'][0].data) is bytes and final_staged[0]['content'][0].data == b'small-ba'
    assert type(final_staged[0]['content'][1].data) is bytes and final_staged[0]['content'][1].data == b'L' * 64

    # (B) snapshot_initial_messages_async: small bytearray (8 bytes) + large memoryview (64 bytes >= threshold 64)
    small_async_ba = bytearray(b'tiny-buf')
    large_async_backing = bytearray(b'M' * 64)
    large_async_mv = memoryview(large_async_backing)
    small_async_item = make_mutable_binary_content(small_async_ba)
    large_async_item = make_mutable_binary_content(large_async_mv)

    final_async = await snapshot_initial_messages_async(
        [{'role': 'user', 'content': [small_async_item, large_async_item]}],
        to_thread_threshold_bytes=64,
    )
    assert to_thread_calls == 2
    assert offloaded_batches[-1] == {id(small_async_ba), id(large_async_mv)}

    small_async_ba[:] = b'0' * 8
    large_async_backing[:] = b'0' * 64
    assert type(final_async[0]['content'][0].data) is bytes and final_async[0]['content'][0].data == b'tiny-buf'
    assert type(final_async[0]['content'][1].data) is bytes and final_async[0]['content'][1].data == b'M' * 64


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
    small_item = make_mutable_binary_content(small_ba, vendor_metadata=small_meta)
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
    large_a = make_mutable_binary_content(large_ba, vendor_metadata=large_meta)
    large_b = make_mutable_binary_content(memoryview(large_mv_backing))
    large_a_dup = make_mutable_binary_content(large_ba)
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


@pytest.mark.parametrize('mode', ['snapshot_async', 'staged_finalize'])
async def test_offloaded_buffer_freezing_waits_for_worker_thread_on_cancellation(
        monkeypatch: pytest.MonkeyPatch,
        mode: Literal['snapshot_async', 'staged_finalize'],
) -> None:
    """Cancelling snapshot_initial_messages_async or StagedMessagesSnapshot.finalize_async drains the worker thread before raising CancelledError."""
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

    item = make_mutable_binary_content(bytearray(b'z' * 64))
    messages = [{'role': 'user', 'content': [item]}]

    if mode == 'snapshot_async':
        coro = snapshot_initial_messages_async(messages, to_thread_threshold_bytes=32)
    else:
        staged = stage_initial_messages(messages, to_thread_threshold_bytes=32)
        coro = staged.finalize_async()

    task = asyncio.create_task(coro)
    try:
        for _ in range(200):
            if thread_entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert thread_entered.is_set()

        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not thread_finished.is_set()

        # Repeated cancellation while draining must still wait until worker thread exits
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()

        release_thread.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert thread_finished.is_set()
    finally:
        release_thread.set()


# ---------------------------------------------------------------------------
# Task.create_async: non-blocking factory, pre-flight validation & offloading
# ---------------------------------------------------------------------------

async def test_task_create_async_builds_frozen_task_offloads_buffers_and_isolates_metadata(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task.create_async freezes large bytearray/memoryview via asyncio.to_thread, preserves postcondition identity, enforces max_attachment_bytes, and isolates metadata before await."""
    to_thread_calls = 0
    real_to_thread = snapshot_mod.asyncio.to_thread
    caller_meta: dict[str, Any] = {'tenant': 'acme'}

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        # Mutate caller_meta during await to verify shallow copy happened synchronously before offloading
        caller_meta['tenant'] = 'mutated-during-await'
        caller_meta['injected'] = True
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.asyncio, 'to_thread', _spy_to_thread)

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

    assert to_thread_calls == 1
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
    assert to_thread_calls == 1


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
    to_thread_calls = 0
    real_to_thread = snapshot_mod.asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.asyncio, 'to_thread', _spy_to_thread)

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

    assert to_thread_calls == 0
