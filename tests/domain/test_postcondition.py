"""Unit tests for det_spine.domain.postcondition: sync/async/PostconditionSpec validation, unpacking, naming, and evaluation."""
import asyncio
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from _testing import assert_no_resource_warnings, async_verifier
from pydantic import BaseModel, ConfigDict, Field, RootModel, computed_field, model_serializer

from det_spine.domain import (
    PostconditionSpec,
    evaluate_postcondition,
    evaluate_postcondition_async,
    resolve_postcondition_name,
    unpack_postcondition,
    validate_output_schema,
    validate_postcondition,
    validate_postcondition_input,
)
from det_spine.domain.postcondition import parse_structured_json


def _sync_verifier(answer: str) -> tuple[bool, str]:
    return bool(answer), 'ok'


class _SyncCallableVerifier:
    def __call__(self, answer: str) -> tuple[bool, str]:
        return bool(answer), 'ok'


class _AsyncCallableVerifier:
    async def __call__(self, answer: str) -> tuple[bool, str]:
        return bool(answer), 'ok'


# ---------------------------------------------------------------------------
# PostconditionSpec & unpack_postcondition
# ---------------------------------------------------------------------------

def test_postcondition_spec_accepts_valid_sync_and_async_configurations():
    """PostconditionSpec exposes is_async accurately and validates optional name and timeout_seconds."""
    sync_spec = PostconditionSpec(fn=_sync_verifier, name='sync_rule')
    assert sync_spec.fn is _sync_verifier
    assert sync_spec.name == 'sync_rule'
    assert sync_spec.timeout_seconds is None
    assert sync_spec.is_async is False

    sync_obj_spec = PostconditionSpec(fn=_SyncCallableVerifier())
    assert sync_obj_spec.is_async is False

    async_spec = PostconditionSpec(fn=async_verifier, name='async_rule', timeout_seconds=1.5)
    assert async_spec.fn is async_verifier
    assert async_spec.name == 'async_rule'
    assert async_spec.timeout_seconds == 1.5
    assert async_spec.is_async is True

    async_obj_spec = PostconditionSpec(fn=_AsyncCallableVerifier(), timeout_seconds=2)
    assert async_obj_spec.is_async is True
    assert async_obj_spec.timeout_seconds == 2


def test_unpack_postcondition_extracts_fn_timeout_and_is_async():
    """unpack_postcondition returns (fn, timeout_seconds, is_async) for bare callables and PostconditionSpec."""
    sync_obj = _SyncCallableVerifier()
    async_obj = _AsyncCallableVerifier()
    sync_lambda = lambda answer: (True, answer)  # noqa: E731

    assert unpack_postcondition(_sync_verifier) == (_sync_verifier, None, False)
    assert unpack_postcondition(sync_lambda) == (sync_lambda, None, False)
    assert unpack_postcondition(sync_obj) == (sync_obj, None, False)
    assert unpack_postcondition(async_verifier) == (async_verifier, None, True)
    assert unpack_postcondition(async_obj) == (async_obj, None, True)
    assert unpack_postcondition(PostconditionSpec(fn=_sync_verifier, name='s')) == (_sync_verifier, None, False)
    assert unpack_postcondition(PostconditionSpec(fn=async_verifier, name='a', timeout_seconds=1.5)) == (
        async_verifier,
        1.5,
        True,
    )
    assert unpack_postcondition(PostconditionSpec(fn=async_obj)) == (async_obj, None, True)


def test_postcondition_spec_rejects_invalid_fn_name_timeout_and_sync_with_timeout():
    """PostconditionSpec fails fast on non-callable fn, blank name, bad timeout_seconds, or sync callable with timeout."""
    for bad_fn in (None, 'not-callable', 123, object()):
        with pytest.raises(TypeError, match='PostconditionSpec.fn must be callable'):
            PostconditionSpec(fn=bad_fn)  # type: ignore[arg-type]

    for bad_name in ('', '   ', '\n\t ', 123):
        with pytest.raises(ValueError, match='PostconditionSpec.name'):
            PostconditionSpec(fn=_sync_verifier, name=bad_name)  # type: ignore[arg-type]

    for bad_timeout in (0, -1.0, math.nan, math.inf, -math.inf, True, False, '1.0'):
        with pytest.raises(ValueError, match='timeout_seconds'):
            PostconditionSpec(fn=async_verifier, timeout_seconds=bad_timeout)  # type: ignore[arg-type]

    for sync_fn in (_sync_verifier, lambda answer: (True, answer), _SyncCallableVerifier()):
        with pytest.raises(ValueError, match='timeout_seconds cannot be set for a synchronous'):
            PostconditionSpec(fn=sync_fn, timeout_seconds=1.0)


# ---------------------------------------------------------------------------
# validate_postcondition (backward-compatible sync validator) & validate_postcondition_input
# ---------------------------------------------------------------------------

def test_validate_postcondition_backward_compat_sync_only_contract():
    """Backward-compatible validate_postcondition accepts sync callables by identity and rejects non-callables/async callables with rule name."""
    for sync_fn in (_sync_verifier, lambda answer: (True, answer), _SyncCallableVerifier()):
        assert validate_postcondition(sync_fn) is sync_fn

    for bad_fn in (None, 'not-callable', 123, object()):
        with pytest.raises(TypeError, match='postcondition must be a synchronous callable'):
            validate_postcondition(bad_fn)

    for async_fn in (async_verifier, _AsyncCallableVerifier()):
        with pytest.raises(TypeError, match='async callable'):
            validate_postcondition(async_fn)

    for bad_named in ('not-callable', async_verifier):
        with pytest.raises(TypeError, match="postcondition 'valid_json'"):
            validate_postcondition(bad_named, name='valid_json')


@pytest.mark.parametrize(
    'verifier',
    [
        _sync_verifier,
        lambda answer: (True, answer),
        _SyncCallableVerifier(),
        async_verifier,
        _AsyncCallableVerifier(),
        PostconditionSpec(fn=_sync_verifier),
        PostconditionSpec(fn=async_verifier, timeout_seconds=1.0),
        PostconditionSpec(fn=async_verifier, name='matching_rule', timeout_seconds=1.0),
    ],
    ids=[
        'sync_fn',
        'lambda',
        'sync_callable_object',
        'async_fn',
        'async_callable_object',
        'sync_spec_unnamed',
        'async_spec_unnamed',
        'async_spec_named',
    ],
)
def test_validate_postcondition_input_preserves_identity(verifier):
    """validate_postcondition_input returns valid sync/async callables and specs unchanged by identity."""
    assert validate_postcondition_input(verifier) is verifier
    assert validate_postcondition_input(verifier, name='matching_rule') is verifier


def test_validate_postcondition_input_rejects_invalid_inputs_blank_name_and_name_conflict():
    """validate_postcondition_input rejects non-callables, blank external names, and conflicting spec.name."""
    for bad_input in (None, 'not-callable', 123, object()):
        with pytest.raises(TypeError, match='callable or PostconditionSpec'):
            validate_postcondition_input(bad_input)

    with pytest.raises(TypeError, match="postcondition 'valid_json'"):
        validate_postcondition_input('not-callable', name='valid_json')

    for bad_name in ('', '   ', '\n\t ', 123):
        with pytest.raises(ValueError, match='postcondition_name'):
            validate_postcondition_input(_sync_verifier, name=bad_name)  # type: ignore[arg-type]

    named_spec = PostconditionSpec(fn=async_verifier, name='spec_rule')
    with pytest.raises(ValueError, match="conflicts with external name 'other_rule'"):
        validate_postcondition_input(named_spec, name='other_rule')


# ---------------------------------------------------------------------------
# resolve_postcondition_name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'fn',
    [
        _sync_verifier,
        lambda answer: (True, answer),
        _SyncCallableVerifier(),
        async_verifier,
        _AsyncCallableVerifier(),
    ],
    ids=['function', 'lambda', 'sync_callable_object', 'async_function', 'async_callable_object'],
)
def test_resolve_postcondition_name_prefers_explicit_name(fn):
    """An explicit catalog rule name takes precedence over __name__ or class name."""
    assert resolve_postcondition_name(fn, 'valid_json_report') == 'valid_json_report'


def test_resolve_postcondition_name_falls_back_to_callable_or_class_name():
    """When name is None, resolves function __name__, '<lambda>', or callable instance class name."""
    assert resolve_postcondition_name(_sync_verifier) == '_sync_verifier'
    assert resolve_postcondition_name(async_verifier) == 'async_verifier'
    assert resolve_postcondition_name(lambda answer: (True, answer)) == '<lambda>'
    assert resolve_postcondition_name(_SyncCallableVerifier()) == '_SyncCallableVerifier'
    assert resolve_postcondition_name(_AsyncCallableVerifier()) == '_AsyncCallableVerifier'

    blank_named = _SyncCallableVerifier()
    blank_named.__name__ = '   '  # type: ignore[attr-defined]
    assert resolve_postcondition_name(blank_named) == '_SyncCallableVerifier'


def test_resolve_postcondition_name_handles_postcondition_spec_and_conflicts():
    """PostconditionSpec uses spec.name when external name is None, falls back to fn name, and rejects mismatches."""
    named_spec = PostconditionSpec(fn=async_verifier, name='spec_rule')
    unnamed_fn_spec = PostconditionSpec(fn=async_verifier)
    unnamed_obj_spec = PostconditionSpec(fn=_AsyncCallableVerifier())

    assert resolve_postcondition_name(named_spec) == 'spec_rule'
    assert resolve_postcondition_name(named_spec, 'spec_rule') == 'spec_rule'
    assert resolve_postcondition_name(unnamed_fn_spec) == 'async_verifier'
    assert resolve_postcondition_name(unnamed_fn_spec, 'catalog_key') == 'catalog_key'
    assert resolve_postcondition_name(unnamed_obj_spec) == '_AsyncCallableVerifier'

    with pytest.raises(ValueError, match="conflicts with external name 'different_key'"):
        resolve_postcondition_name(named_spec, 'different_key')


@pytest.mark.parametrize('bad_name', ['', '   ', '\n\t ', 123], ids=['empty', 'spaces', 'whitespace', 'non_str'])
def test_resolve_postcondition_name_rejects_invalid_explicit_name(bad_name):
    """Explicit blank or non-string rule names raise ValueError."""
    with pytest.raises(ValueError, match='postcondition_name'):
        resolve_postcondition_name(_sync_verifier, bad_name)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# evaluate_postcondition & evaluate_postcondition_async
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'expected',
    [
        (True, 'ok'),
        (False, 'missing required field'),
        (False, ''),
    ],
    ids=['ok', 'failed_with_note', 'failed_empty_note'],
)
def test_evaluate_postcondition_returns_valid_pair(expected: tuple[bool, str]):
    """Valid (bool, str) return values are returned verbatim and the answer is passed through unchanged."""
    seen: list[str] = []

    def verifier(answer: str) -> tuple[bool, str]:
        seen.append(answer)
        return expected

    assert evaluate_postcondition(verifier, 'candidate answer') == expected
    assert seen == ['candidate answer']


def test_evaluate_postcondition_propagates_verifier_exception():
    """Exceptions raised inside the verifier propagate unchanged to the caller."""

    def broken(_answer: str) -> tuple[bool, str]:
        raise RuntimeError('verifier boom')

    with pytest.raises(RuntimeError, match='verifier boom'):
        evaluate_postcondition(broken, 'answer')


@pytest.mark.parametrize(
    'bad_return',
    [
        'not a tuple',
        'ab',
        (),
        [True, 'note'],
        (1, 'note'),
        (True, 123),
        (False, None),
        (False, {'k': 'v'}),
        (True, 'a', 'b'),
        None,
    ],
    ids=[
        'str',
        'two_char_str',
        'empty_tuple',
        'list',
        'int_instead_of_bool',
        'int_note',
        'none_note',
        'dict_note',
        'three_tuple',
        'none',
    ],
)
def test_evaluate_postcondition_rejects_invalid_return_shape(bad_return):
    """Returning anything other than a (bool, str) 2-tuple raises TypeError."""
    with pytest.raises(TypeError, match=r'\(bool, str\) tuple'):
        evaluate_postcondition(lambda _answer: bad_return, 'answer')  # type: ignore[arg-type,return-value]


def test_evaluate_postcondition_closes_unexpected_coroutine_without_runtime_warning():
    """A sync verifier dynamically returning a coroutine has the coroutine closed and raises TypeError without RuntimeWarning."""

    def sneaky_sync(answer: str):
        return async_verifier(answer)

    class _DummyAwaitable:
        def __await__(self):
            yield

    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with pytest.raises(TypeError, match='returned an awaitable'):
            evaluate_postcondition(sneaky_sync, 'candidate')  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='returned an awaitable'):
        evaluate_postcondition(lambda _a: _DummyAwaitable(), 'candidate')  # type: ignore[arg-type,return-value]


async def test_evaluate_postcondition_async_supports_sync_async_and_spec_timeout():
    """evaluate_postcondition_async handles sync callables, async callables, and PostconditionSpec with timeout."""
    assert await evaluate_postcondition_async(_sync_verifier, 'hello') == (True, 'ok')
    assert await evaluate_postcondition_async(PostconditionSpec(fn=_sync_verifier), 'hello') == (True, 'ok')
    assert await evaluate_postcondition_async(async_verifier, 'hello') == (True, 'ok')
    assert await evaluate_postcondition_async(_AsyncCallableVerifier(), 'hello') == (True, 'ok')

    async def slow_ok(answer: str) -> tuple[bool, str]:
        await asyncio.sleep(0.02)
        return True, f'checked:{answer}'

    fast_spec = PostconditionSpec(fn=slow_ok, name='fast_check', timeout_seconds=1.0)
    assert await evaluate_postcondition_async(fast_spec, 'ans') == (True, 'checked:ans')

    async def hanging(_answer: str) -> tuple[bool, str]:
        await asyncio.sleep(5.0)
        return True, 'unreachable'

    timeout_spec = PostconditionSpec(fn=hanging, name='tight_check', timeout_seconds=0.03)
    with pytest.raises(TimeoutError):
        await evaluate_postcondition_async(timeout_spec, 'ans')


async def test_evaluate_postcondition_async_closes_unexpected_coroutine_and_rejects_bad_returns():
    """evaluate_postcondition_async closes unexpected coroutines without RuntimeWarning and validates return shapes."""

    def sneaky_sync(answer: str):
        return async_verifier(answer)

    async def bad_async_shape(_answer: str):
        return 'not-a-tuple'

    async def async_returning_coroutine(answer: str):
        return async_verifier(answer)

    with assert_no_resource_warnings(categories=(ResourceWarning, RuntimeWarning)):
        with pytest.raises(TypeError, match='returned an awaitable'):
            await evaluate_postcondition_async(sneaky_sync, 'candidate')  # type: ignore[arg-type]

        with pytest.raises(TypeError, match='returned an awaitable'):
            await evaluate_postcondition_async(
                PostconditionSpec(fn=sneaky_sync),  # type: ignore[arg-type]
                'candidate',
            )

        with pytest.raises(TypeError, match=r'\(bool, str\) tuple'):
            await evaluate_postcondition_async(async_returning_coroutine, 'candidate')  # type: ignore[arg-type]

    with pytest.raises(TypeError, match=r'\(bool, str\) tuple'):
        await evaluate_postcondition_async(bad_async_shape, 'candidate')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# validate_output_schema
# ---------------------------------------------------------------------------

class _ProbeModel(BaseModel):
    intent: str
    priority: str = 'medium'
    reason: str = Field(default='ok', description='why')


class _RecursiveNode(BaseModel):
    name: str
    children: list['_RecursiveNode'] = Field(default_factory=list)


_RecursiveNode.model_rebuild()


class _JsonSchemaExtraSetModel(BaseModel):
    name: str = Field(json_schema_extra={'type': 'set'})


def test_validate_output_schema_accepts_plain_and_recursive_models():
    """Plain object models, recursive models, and models with json_schema_extra={'type': 'set'} pass."""
    assert validate_output_schema(_ProbeModel) is _ProbeModel
    assert validate_output_schema(_RecursiveNode) is _RecursiveNode
    assert validate_output_schema(_JsonSchemaExtraSetModel) is _JsonSchemaExtraSetModel
    assert validate_output_schema(_ProbeModel, name='probe') is _ProbeModel


@pytest.mark.parametrize(
    'bad_schema',
    ['not-a-class', 123, object(), list, int, _sync_verifier, None],
    ids=['str', 'int', 'object_instance', 'list_type', 'int_type', 'function', 'none'],
)
def test_validate_output_schema_rejects_non_base_model_with_type_error(bad_schema):
    """Non-BaseModel inputs (including non-class values) raise TypeError."""
    with pytest.raises(TypeError, match='BaseModel subclass'):
        validate_output_schema(bad_schema)


@pytest.mark.parametrize(
    'bad_schema',
    [
        RootModel[list[int]],
        RootModel[str],
        RootModel[int | str],
    ],
    ids=['root_list', 'root_str', 'root_union'],
)
def test_validate_output_schema_rejects_non_object_roots(bad_schema):
    """RootModel[list/str/union] roots are rejected because AgentResult.data must be a dict."""
    with pytest.raises(ValueError, match='object JSON Schema root'):
        validate_output_schema(bad_schema)


@pytest.mark.parametrize('blank_name', ['', '   ', '\n\t '])
def test_validate_output_schema_rejects_blank_name(blank_name: str):
    """A blank output_schema_name raises ValueError before schema inspection."""
    with pytest.raises(ValueError, match='output_schema_name'):
        validate_output_schema(_ProbeModel, name=blank_name)


class _SetFieldModel(BaseModel):
    tags: set[str]


class _FrozenSetFieldModel(BaseModel):
    tags: frozenset[int]


class _NestedSetModel(BaseModel):
    inner: _SetFieldModel


class _UnionSetModel(BaseModel):
    value: set[int] | str


class _DictSetModel(BaseModel):
    mapping: dict[str, set[int]]


class _ListFrozenSetModel(BaseModel):
    items: list[frozenset[int]]


class _TupleSetModel(BaseModel):
    pair: tuple[set[int], ...]


class _RecursiveSetNode(BaseModel):
    name: str
    children: list['_RecursiveSetNode'] = Field(default_factory=list)
    tags: set[str] = Field(default_factory=set)


_RecursiveSetNode.model_rebuild()


@pytest.mark.parametrize(
    'bad_model',
    [
        _SetFieldModel,
        _FrozenSetFieldModel,
        _NestedSetModel,
        _UnionSetModel,
        _DictSetModel,
        _ListFrozenSetModel,
        _TupleSetModel,
        _RecursiveSetNode,
    ],
    ids=[
        'set_field',
        'frozenset_field',
        'nested_model',
        'union_branch',
        'dict_container',
        'list_container',
        'tuple_container',
        'recursive_model',
    ],
)
def test_validate_output_schema_rejects_unordered_set_fields(bad_model):
    """set/frozenset fields are rejected at any depth: direct, nested, union, containers, recursive."""
    with pytest.raises(ValueError, match='set or frozenset'):
        validate_output_schema(bad_model)


def test_validate_output_schema_resolves_ref_chain_root_model():
    """RootModel[_RecursiveNode] resolves its top-level #/$defs$ref to an object root and passes; RootModel[_RecursiveSetNode] still finds the nested set field."""
    assert validate_output_schema(RootModel[_RecursiveNode]) is not None
    with pytest.raises(ValueError, match='set or frozenset'):
        validate_output_schema(RootModel[_RecursiveSetNode])


def test_validate_output_schema_rejects_bare_base_model() -> None:
    """The bare BaseModel class itself is rejected rather than accepted as an output schema."""
    with pytest.raises(ValueError, match='concrete BaseModel subclass'):
        validate_output_schema(BaseModel)


class _DefaultMetadataSetModel(BaseModel):
    meta: dict[str, str] = Field(default={'type': 'set'})


def test_validate_output_schema_ignores_default_metadata_type_set() -> None:
    """A Field default containing {'type': 'set'} metadata must not trigger a false set/frozenset rejection."""
    assert validate_output_schema(_DefaultMetadataSetModel) is _DefaultMetadataSetModel


class _CallableFieldModel(BaseModel):
    callback: Callable[[int], int]


def test_validate_output_schema_rejects_callable_field() -> None:
    """A Callable field cannot produce a JSON Schema and is rejected with ValueError."""
    with pytest.raises(ValueError, match='cannot generate a valid JSON Schema'):
        validate_output_schema(_CallableFieldModel)


class _TwoHopRefModel(BaseModel):
    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        return {
            '$ref': '#/$defs/Hop1',
            '$defs': {
                'Hop1': {'$ref': '#/$defs/Hop2'},
                'Hop2': {'type': 'object', 'properties': {'value': {'type': 'string'}}},
            },
        }


class _TwoHopRefArrayModel(BaseModel):
    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        return {
            '$ref': '#/$defs/Hop1',
            '$defs': {
                'Hop1': {'$ref': '#/$defs/Hop2'},
                'Hop2': {'type': 'array', 'items': {'type': 'string'}},
            },
        }


def test_validate_output_schema_resolves_two_hop_ref_chain_root() -> None:
    """A two-step #/$defs$ref chain resolves to the final node: object passes, array fails."""
    assert validate_output_schema(_TwoHopRefModel) is _TwoHopRefModel
    with pytest.raises(ValueError, match='object JSON Schema root'):
        validate_output_schema(_TwoHopRefArrayModel)


class _UnserializableSchema(BaseModel):
    value: 'UndefinedForwardRef'  # type: ignore[name-defined]  # noqa: F821


class _NonObjectSerializerModel(BaseModel):
    items: list[int]

    @model_serializer
    def _serialize_as_list(self) -> list[int]:
        return self.items


def test_validate_output_schema_rejects_unserializable_and_non_object_serializer_schemas():
    """Schemas that cannot generate a JSON Schema or serialize to a non-object root are rejected with ValueError."""
    with pytest.raises(ValueError, match='cannot generate a valid JSON Schema'):
        validate_output_schema(_UnserializableSchema)

    with pytest.raises(ValueError, match='serialize to an object JSON Schema root'):
        validate_output_schema(_NonObjectSerializerModel)


# ---------------------------------------------------------------------------
# parse_structured_json
# ---------------------------------------------------------------------------

class _ClassificationProbe(BaseModel):
    model_config = ConfigDict(extra='forbid')

    intent: str
    priority: str
    reason: str


def test_parse_structured_json_accepts_clean_json_and_canonicalizes():
    """Clean JSON parses to (True, canonical_data, canonical_json) with sorted keys and ensure_ascii=False."""
    raw = '{"reason": "привет", "intent": "support", "priority": "high"}'
    ok, data, canonical_json = parse_structured_json(raw, _ClassificationProbe)

    assert ok is True
    assert data == {'intent': 'support', 'priority': 'high', 'reason': 'привет'}
    assert canonical_json == '{"intent": "support", "priority": "high", "reason": "привет"}'
    assert list(json.loads(canonical_json).keys()) == ['intent', 'priority', 'reason']


def test_parse_structured_json_accepts_single_json_fence_wrapping_whole_text():
    """Exactly one outer ```json or ``` fence wrapping the entire text is unwrapped."""
    body = '{"intent": "sales", "priority": "low", "reason": "quote"}'

    for fenced in (f'```json\n{body}\n```', f'```\n{body}\n```', f'  ```JSON\n{body}\n```  '):
        ok, data, _ = parse_structured_json(fenced, _ClassificationProbe)
        assert ok is True
        assert data['intent'] == 'sales'


def test_parse_structured_json_accepts_single_line_fences() -> None:
    """Single-line ```json {...}``` and ``` {...}``` fences wrapping the whole text parse successfully."""
    body = '{"intent": "sales", "priority": "low", "reason": "quote"}'

    for fenced in (f'```json {body}```', f'``` {body}```'):
        ok, data, _ = parse_structured_json(fenced, _ClassificationProbe)
        assert ok is True
        assert data == {'intent': 'sales', 'priority': 'low', 'reason': 'quote'}


@pytest.mark.parametrize('bad_text', ['[1, 2]', 'not json'])
def test_parse_structured_json_rejects_non_object_json_with_answer_labels(bad_text: str) -> None:
    """Non-object JSON and plain prose fail closed with answer-oriented hints, never tool-argument wording."""
    ok, hint = parse_structured_json(bad_text, _ClassificationProbe)

    assert ok is False
    assert 'Answer' in hint or 'JSON object' in hint
    assert 'Arguments' not in hint
    assert 'argument schema' not in hint


class _FloatProbeSchema(BaseModel):
    score: float


class _OptionalFloatProbeSchema(BaseModel):
    score: float | None = None


class _DecimalProbeSchema(BaseModel):
    score: Decimal


class _OptionalDecimalProbeSchema(BaseModel):
    score: Decimal | None = None


class _AllowInfNanDecimalSchema(BaseModel):
    score: Decimal = Field(allow_inf_nan=True)


@pytest.mark.parametrize(
    'raw',
    [
        '{"score": "NaN"}',
        '{"score": "Infinity"}',
        '{"score": "-Infinity"}',
        '{"score": NaN}',
        '{"score": Infinity}',
        '{"score": -Infinity}',
    ],
    ids=['nan_str', 'inf_str', 'neg_inf_str', 'nan_bare', 'inf_bare', 'neg_inf_bare'],
)
@pytest.mark.parametrize(
    'schema',
    [_FloatProbeSchema, _OptionalFloatProbeSchema],
    ids=['float', 'optional_float'],
)
def test_parse_structured_json_rejects_non_finite_numbers(raw: str, schema: type[BaseModel]) -> None:
    """NaN and Infinity values (quoted or bare) are rejected for float and optional float fields."""
    ok, hint = parse_structured_json(raw, schema)

    assert ok is False
    assert 'NaN or Infinity' in hint


@pytest.mark.parametrize(
    'raw',
    [
        '{"score": "NaN"}',
        '{"score": "Infinity"}',
        '{"score": "-Infinity"}',
    ],
    ids=['decimal_nan', 'decimal_inf', 'decimal_neg_inf'],
)
@pytest.mark.parametrize(
    'schema',
    [_DecimalProbeSchema, _OptionalDecimalProbeSchema, _AllowInfNanDecimalSchema],
    ids=['decimal', 'optional_decimal', 'allow_inf_nan_decimal'],
)
def test_parse_structured_json_rejects_non_finite_decimals(raw: str, schema: type[BaseModel]) -> None:
    """Non-finite Decimal values ('NaN', 'Infinity', '-Infinity') are rejected fail-closed."""
    ok, hint = parse_structured_json(raw, schema)

    assert ok is False
    assert 'NaN or Infinity' in hint


class _ExtraAllowUntypedSchema(BaseModel):
    model_config = ConfigDict(extra='allow')

    intent: str


class _ExtraAllowFloatSchema(BaseModel):
    model_config = ConfigDict(extra='allow')
    __pydantic_extra__: dict[str, float]

    intent: str


class _ExtraAllowDecimalSchema(BaseModel):
    model_config = ConfigDict(extra='allow')
    __pydantic_extra__: dict[str, Decimal]

    intent: str


@dataclass
class _MetricDataclass:
    score: float
    amount: Decimal = Decimal('1.0')


class _NestedDataclassSchema(BaseModel):
    metric: _MetricDataclass


class _ComputedFloatNaNSchema(BaseModel):
    intent: str

    @computed_field
    @property
    def score(self) -> float:
        return float('nan')


class _ComputedDecimalInfSchema(BaseModel):
    intent: str

    @computed_field
    @property
    def ratio(self) -> Decimal:
        return Decimal('Infinity')


@pytest.mark.parametrize(
    ('schema', 'raw'),
    [
        (_ExtraAllowUntypedSchema, '{"intent": "support", "extra_score": NaN}'),
        (_ExtraAllowUntypedSchema, '{"intent": "support", "extra_score": Infinity}'),
        (_ExtraAllowUntypedSchema, '{"intent": "support", "extra_score": -Infinity}'),
        (_ExtraAllowFloatSchema, '{"intent": "support", "extra_score": "NaN"}'),
        (_ExtraAllowFloatSchema, '{"intent": "support", "extra_score": "Infinity"}'),
        (_ExtraAllowFloatSchema, '{"intent": "support", "extra_score": "-Infinity"}'),
        (_ExtraAllowDecimalSchema, '{"intent": "support", "extra_score": "NaN"}'),
        (_ExtraAllowDecimalSchema, '{"intent": "support", "extra_score": "Infinity"}'),
        (_ExtraAllowDecimalSchema, '{"intent": "support", "extra_score": "-Infinity"}'),
        (_NestedDataclassSchema, '{"metric": {"score": "NaN"}}'),
        (_NestedDataclassSchema, '{"metric": {"score": "Infinity"}}'),
        (_NestedDataclassSchema, '{"metric": {"score": "-Infinity"}}'),
        (_NestedDataclassSchema, '{"metric": {"score": 1.0, "amount": "NaN"}}'),
        (_NestedDataclassSchema, '{"metric": {"score": 1.0, "amount": "Infinity"}}'),
        (_NestedDataclassSchema, '{"metric": {"score": 1.0, "amount": "-Infinity"}}'),
        (_ComputedFloatNaNSchema, '{"intent": "support"}'),
        (_ComputedDecimalInfSchema, '{"intent": "support"}'),
    ],
    ids=[
        'extra_allow_untyped_nan',
        'extra_allow_untyped_inf',
        'extra_allow_untyped_neg_inf',
        'extra_allow_float_nan',
        'extra_allow_float_inf',
        'extra_allow_float_neg_inf',
        'extra_allow_decimal_nan',
        'extra_allow_decimal_inf',
        'extra_allow_decimal_neg_inf',
        'nested_dataclass_float_nan',
        'nested_dataclass_float_inf',
        'nested_dataclass_float_neg_inf',
        'nested_dataclass_decimal_nan',
        'nested_dataclass_decimal_inf',
        'nested_dataclass_decimal_neg_inf',
        'computed_field_float_nan',
        'computed_field_decimal_inf',
    ],
)
def test_parse_structured_json_rejects_non_finite_in_extra_dataclass_and_computed_fields(
        schema: type[BaseModel],
        raw: str,
) -> None:
    """Non-finite floats/Decimals inside extra='allow', nested @dataclass, and @computed_field fail closed."""
    ok, hint = parse_structured_json(raw, schema)

    assert ok is False
    assert 'NaN or Infinity' in hint


class _FloatKeyMappingSchema(BaseModel):
    scores: dict[float, str]


class _DecimalKeyMappingSchema(BaseModel):
    scores: dict[Decimal, str]


@pytest.mark.parametrize(
    ('schema', 'raw'),
    [
        (_FloatKeyMappingSchema, '{"scores": {"NaN": "x"}}'),
        (_FloatKeyMappingSchema, '{"scores": {"Infinity": "x"}}'),
        (_FloatKeyMappingSchema, '{"scores": {"-Infinity": "x"}}'),
        (_DecimalKeyMappingSchema, '{"scores": {"NaN": "x"}}'),
        (_DecimalKeyMappingSchema, '{"scores": {"Infinity": "x"}}'),
        (_DecimalKeyMappingSchema, '{"scores": {"-Infinity": "x"}}'),
    ],
    ids=[
        'float_key_nan',
        'float_key_inf',
        'float_key_neg_inf',
        'decimal_key_nan',
        'decimal_key_inf',
        'decimal_key_neg_inf',
    ],
)
def test_parse_structured_json_rejects_non_finite_mapping_keys(
        schema: type[BaseModel],
        raw: str,
) -> None:
    """Non-finite float and Decimal keys in Mapping fields fail closed before model_dump(mode='json')."""
    ok, hint = parse_structured_json(raw, schema)

    assert ok is False
    assert 'NaN or Infinity' in hint


@pytest.mark.parametrize(
    'bad_text',
    [
        'Here is the result:\n```json\n{"intent": "support", "priority": "high", "reason": "ok"}\n```\nDone.',
        '```json\n{"intent": "support", "priority": "high", "reason": "ok"}\n```\ntrailing prose',
        '```python\n{"intent": "support", "priority": "high", "reason": "ok"}\n```',
        '````json\n{"intent": "support", "priority": "high", "reason": "ok"}\n````',
        '',
        '   ',
        '{"intent": "support", "priority": "high", "reason": "ok"',
        'not json at all',
        '{"intent": "support", "priority": "high"}',
        '{"intent": "support", "priority": "high", "reason": "ok", "extra": 1}',
    ],
    ids=[
        'prose_around_fence',
        'trailing_prose_after_fence',
        'python_fence',
        'double_backtick_fence',
        'empty',
        'whitespace',
        'truncated_json',
        'plain_prose',
        'missing_field',
        'extra_forbidden_field',
    ],
)
def test_parse_structured_json_rejects_invalid_inputs(bad_text: str):
    """Prose outside fences, wrong fence language, double fences, empty text, broken/missing/extra fields fail closed."""
    ok, hint = parse_structured_json(bad_text, _ClassificationProbe)

    assert ok is False
    assert isinstance(hint, str) and hint.strip()


def test_parse_structured_json_rejects_double_fences_and_never_extracts_from_prose():
    """Nested/double fences and JSON embedded in prose are never extracted."""
    body = '{"intent": "support", "priority": "high", "reason": "ok"}'
    for text in (
            f'```json\n```json\n{body}\n```\n```',
            f'prefix {body} suffix',
            f'```json\n{body}\n```\n```json\n{body}\n```',
    ):
        ok, _ = parse_structured_json(text, _ClassificationProbe)
        assert ok is False
