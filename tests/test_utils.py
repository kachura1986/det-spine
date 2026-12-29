"""Unit tests for shared internal helpers in det_spine._utils."""
import functools
import logging
import re
from collections.abc import Iterator, Mapping

import pytest
from _testing import (
    BAD_NON_NEGATIVE_FLOATS,
    BAD_NON_NEGATIVE_INTS,
    BAD_POSITIVE_FLOATS,
    BAD_POSITIVE_INTS,
)

from det_spine._utils import (
    get_header_ci,
    is_async_callable,
    stable_hash,
    strip_reasoning_tags,
    truncate_text,
    validate_non_negative_finite_number,
    validate_non_negative_int,
    validate_positive_finite_number,
    validate_positive_int,
    validation_hint,
)
from det_spine.tools.errors import validation_hint as errors_validation_hint


def test_validation_hint_reexport_identity() -> None:
    """det_spine.tools.errors.validation_hint is the same object as det_spine._utils.validation_hint."""
    assert errors_validation_hint is validation_hint


def test_validation_hint_custom_labels_and_empty_hint() -> None:
    """Custom root_label/schema_label/empty_hint are honored for empty error lists and root-level errors."""
    custom_empty = 'Return a single JSON object matching the output schema.'
    assert validation_hint(
        [],
        root_label='Answer',
        schema_label='output schema',
        empty_hint=custom_empty,
    ) == custom_empty

    root_error = [{'type': 'json_invalid', 'loc': (), 'msg': 'Invalid JSON'}]
    hint = validation_hint(
        root_error,
        root_label='Answer',
        schema_label='output schema',
        empty_hint=custom_empty,
    )
    assert hint.startswith('Answer:')
    assert 'output schema' in hint
    assert 'Arguments' not in hint
    assert 'argument schema' not in hint


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('<think>internal chain of thought</think>Final answer.', 'Final answer.'),
        ('<reasoning>internal chain of thought</reasoning>Final answer.', 'Final answer.'),
        (
                '<think>\nStep 1: analyze input\nStep 2: verify constraints\n</think>\nResult: 42',
                'Result: 42',
        ),
        (
                '<reasoning>\nStep 1: analyze input\nStep 2: verify constraints\n</reasoning>\nResult: 42',
                'Result: 42',
        ),
        (
                '<think>first thought</think><reasoning>second thought</reasoning>'
                'Part A <think>\nthird thought\n</think>Part B',
                'Part A Part B',
        ),
        (
                '<think>outer <reasoning>inner</reasoning> trailing thought</think>Clean answer',
                'Clean answer',
        ),
        ('  \n\t <think>thought</think> \n\n  Trimmed answer.  \t\n ', 'Trimmed answer.'),
        (' \n <think>only reasoning</think>\n<reasoning>more</reasoning> \t ', ''),
        ('<think>partial thought cut off by token limit\nstill thinking...', ''),
        ('<reasoning>partial thought cut off by token limit\nstill thinking...', ''),
        ('Partial answer.\n<think>cut off mid-thought', 'Partial answer.'),
        ('Partial answer.\n<reasoning>cut off mid-thought', 'Partial answer.'),
        ('  <thinking>keep me</thinking> Answer text.  ', '<thinking>keep me</thinking> Answer text.'),
    ],
    ids=[
        'single_line_think',
        'single_line_reasoning',
        'multiline_think',
        'multiline_reasoning',
        'multiple_sequential_blocks',
        'nested_different_tags',
        'surrounding_whitespace',
        'tag_only_becomes_empty',
        'unclosed_think_mid_reasoning',
        'unclosed_reasoning_mid_reasoning',
        'unclosed_think_after_partial_answer',
        'unclosed_reasoning_after_partial_answer',
        'plain_text_and_unrelated_tags',
    ],
)
def test_strip_reasoning_tags_normalizes_whitespace_and_strips_tags(raw: str, expected: str) -> None:
    assert strip_reasoning_tags(raw) == expected


def test_is_async_callable_unwraps_partials_and_rejects_sync_or_classes() -> None:
    async def _async_fn(a: int, b: int = 0) -> int:
        return a + b

    def _sync_fn(a: int, b: int = 0) -> int:
        return a + b

    def _sync_returning_coro(a: int):
        return _async_fn(a)

    class _AsyncCallableObj:
        async def __call__(self, a: int, b: int = 0) -> int:
            return a + b

    class _SyncCallableObj:
        def __call__(self, a: int, b: int = 0) -> int:
            return a + b

    async_obj = _AsyncCallableObj()
    sync_obj = _SyncCallableObj()

    assert is_async_callable(_async_fn) is True
    assert is_async_callable(async_obj) is True
    assert is_async_callable(functools.partial(_async_fn, 1)) is True
    assert is_async_callable(functools.partial(functools.partial(_async_fn, 1), b=2)) is True
    assert is_async_callable(functools.partial(async_obj, 1)) is True
    assert is_async_callable(functools.partial(functools.partial(async_obj, 1), b=2)) is True

    assert is_async_callable(_sync_fn) is False
    assert is_async_callable(_sync_returning_coro) is False
    assert is_async_callable(sync_obj) is False
    assert is_async_callable(functools.partial(_sync_fn, 1)) is False
    assert is_async_callable(functools.partial(sync_obj, 1)) is False
    assert is_async_callable(functools.partial(functools.partial(sync_obj, 1), b=2)) is False
    assert is_async_callable(_AsyncCallableObj) is False
    assert is_async_callable(functools.partial(_AsyncCallableObj)) is False
    assert is_async_callable(_SyncCallableObj) is False
    assert is_async_callable(functools.partial(_SyncCallableObj)) is False
    assert is_async_callable(None) is False
    assert is_async_callable(123) is False


@pytest.mark.parametrize(
    ('validator', 'valid_values'),
    [
        (validate_positive_int, (1, 42)),
        (validate_positive_finite_number, (1, 0.5, 2.5)),
        (validate_non_negative_int, (0, 1, 42)),
        (validate_non_negative_finite_number, (0, 0.0, 1, 2.5)),
    ],
    ids=[
        'positive_int',
        'positive_finite_number',
        'non_negative_int',
        'non_negative_finite_number',
    ],
)
def test_numeric_validators_accept_valid_values(validator, valid_values) -> None:
    for value in valid_values:
        validator(value, label='limit')


@pytest.mark.parametrize(
    ('validator', 'invalid_values'),
    [
        (validate_positive_int, BAD_POSITIVE_INTS),
        (validate_positive_finite_number, BAD_POSITIVE_FLOATS),
        (validate_non_negative_int, BAD_NON_NEGATIVE_INTS),
        (validate_non_negative_finite_number, BAD_NON_NEGATIVE_FLOATS),
    ],
    ids=[
        'positive_int',
        'positive_finite_number',
        'non_negative_int',
        'non_negative_finite_number',
    ],
)
def test_numeric_validators_reject_invalid_values(validator, invalid_values) -> None:
    for bad_value in invalid_values:
        with pytest.raises(ValueError, match='limit'):
            validator(bad_value, label='limit')


def test_hash_falls_back_to_repr_on_incomparable_keys() -> None:
    """stable_hash falls back to repr() when json.dumps(sort_keys=True) raises TypeError."""
    malformed = {1: 'a', 'b': 2}
    digest = stable_hash(malformed)

    assert re.fullmatch(r'[0-9a-f]{12}', digest)
    assert digest == stable_hash({1: 'a', 'b': 2})


def test_truncate_text_preserves_head_tail_and_exact_removed_count() -> None:
    text = "HEAD-" + ("x" * 500) + "-TAIL"  # 510 chars
    result = truncate_text(text, 100)

    assert len(result) == 100
    assert result.startswith("HEAD-")
    assert result.endswith("-TAIL")
    assert "…[truncated 433 chars]…" in result

    # Boundary where marker (24 chars) + 1 tail char = 25 fits exactly
    min_marker_text = "start" + ("x" * 1990) + "Z"  # 1996 chars
    boundary = truncate_text(min_marker_text, 25)
    assert len(boundary) == 25
    assert boundary == "…[truncated 1995 chars]…Z"


def test_truncate_text_returns_unchanged_when_within_budget() -> None:
    text = "exact-fit"
    assert truncate_text(text, len(text)) is text
    assert truncate_text(text, len(text) + 10) is text


@pytest.mark.parametrize("text,max_chars,expected", [
    ("", 0, ""),
    ("", -5, ""),
    ("", 10, ""),
    ("a" * 2000, -1, ""),
    ("a" * 2000, 0, ""),
    ("a" * 2000, 1, "a"),
    ("a" * 2000, 24, "a" * 24),  # marker itself is 24 chars -> hard-sliced without marker
    ("HEAD-" + ("x" * 100) + "-TAIL", 23, ("HEAD-" + ("x" * 100) + "-TAIL")[:23]),
    ("HEAD-" + ("x" * 100) + "-TAIL", 25, "H…[truncated 108 chars]…L"),
])
def test_truncate_text_edge_cases(text: str, max_chars: int, expected: str) -> None:
    result = truncate_text(text, max_chars)

    assert result == expected
    assert len(result) <= max(0, max_chars)


@pytest.mark.parametrize(
    'headers,name,expected',
    [
        (None, 'Retry-After', None),
        ({}, 'Retry-After', None),
        ({'Retry-After': '5'}, 'Retry-After', '5'),
        ({'retry-after': '5'}, 'Retry-After', '5'),
        ({'RETRY-AFTER': '5'}, 'Retry-After', '5'),
        ({'X-Should-Retry': False}, 'x-should-retry', False),
        ({123: 'ignored', 'rEtRy-AfTeR': '0'}, 'Retry-After', '0'),
        ({'Other': '1'}, 'Retry-After', None),
    ],
    ids=[
        'none_headers',
        'empty_mapping',
        'exact_case',
        'lowercase_fallback',
        'uppercase_scan',
        'falsy_bool_value_preserved',
        'non_str_key_skipped_mixed_case',
        'missing_header',
    ],
)
def test_get_header_ci_mapping_lookup(headers, name: str, expected) -> None:
    assert get_header_ci(headers, name) is expected


def test_get_header_ci_non_mapping_objects_and_errors() -> None:
    class _LowerOnlyHeaders:
        def get(self, key: str):
            return '7.5' if key == 'retry-after' else None

    class _TitleOnlyHeaders:
        def get(self, key: str):
            return 'false' if key == 'X-Should-Retry' else None

    class _UpperOnlyHeaders:
        def get(self, key: str):
            return 'false' if key == 'X-SHOULD-RETRY' else None

    class _ItemsOnlyHeaders:
        def items(self):
            return [('x-ShOuLd-ReTrY', 'false')]

    class _FalsyExactHeaders:
        def get(self, key: str):
            return False if key == 'x-should-retry' else None

    class _RaisingHeaders:
        def get(self, key: str):
            raise RuntimeError(f'boom: {key}')

    class _RaisingMapping(Mapping[str, str]):
        def __getitem__(self, key: str) -> str:
            raise RuntimeError(f'boom getitem: {key}')

        def __iter__(self) -> Iterator[str]:
            raise RuntimeError('boom iter')

        def __len__(self) -> int:
            return 1

    class _RaisingItemsMapping(Mapping[str, str]):
        def __getitem__(self, key: str) -> str:
            raise KeyError(key)

        def __iter__(self) -> Iterator[str]:
            raise RuntimeError('boom iter')

        def __len__(self) -> int:
            return 1

    class _NonCallableGet:
        get = 'not-callable'

    assert get_header_ci(_LowerOnlyHeaders(), 'Retry-After') == '7.5'
    assert get_header_ci(_TitleOnlyHeaders(), 'x-should-retry') == 'false'
    assert get_header_ci(_UpperOnlyHeaders(), 'x-should-retry') == 'false'
    assert get_header_ci(_ItemsOnlyHeaders(), 'x-should-retry') == 'false'
    assert get_header_ci(_FalsyExactHeaders(), 'x-should-retry') is False
    assert get_header_ci(_RaisingHeaders(), 'Retry-After') is None
    assert get_header_ci(_RaisingMapping(), 'Retry-After') is None
    assert get_header_ci(_RaisingItemsMapping(), 'Retry-After') is None
    assert get_header_ci(_NonCallableGet(), 'Retry-After') is None
    assert get_header_ci(object(), 'Retry-After') is None


def test_get_header_ci_falls_back_to_items_when_get_raises(caplog: pytest.LogCaptureFixture) -> None:
    class _BrokenGetHeaders:
        def get(self, key: str) -> str | None:
            raise RuntimeError(f'broken get for {key}')

        def items(self) -> list[tuple[str, str]]:
            return [('x-should-retry', 'false')]

    with caplog.at_level(logging.DEBUG, logger='det_spine._utils'):
        value = get_header_ci(_BrokenGetHeaders(), 'x-should-retry')

    assert value == 'false'
    assert any(
        record.levelno == logging.DEBUG and '.get() lookup failed' in record.getMessage()
        for record in caplog.records
    )
