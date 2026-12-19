"""Unit tests for det_spine.domain.postcondition: sync/async/PostconditionSpec validation, unpacking, naming, evaluation, and Task integration."""
import asyncio
import gc
import math
import warnings

import pytest
from _testing import async_verifier
from pydantic import ValidationError

from det_spine import BudgetLimits, Task
from det_spine.domain import (
    PostconditionSpec,
    evaluate_postcondition,
    evaluate_postcondition_async,
    resolve_postcondition_name,
    unpack_postcondition,
    validate_postcondition,
    validate_postcondition_input,
)


def _sync_verifier(answer: str) -> tuple[bool, str]:
    return bool(answer), 'ok'


class _SyncCallableVerifier:
    def __call__(self, answer: str) -> tuple[bool, str]:
        return bool(answer), 'ok'


class _AsyncCallableVerifier:
    async def __call__(self, answer: str) -> tuple[bool, str]:
        return bool(answer), 'ok'


def _budget_limits() -> BudgetLimits:
    return BudgetLimits(max_steps=3, max_seconds=30.0, max_tokens=1000, max_cost=0.0)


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
# validate_postcondition (backward-compatible sync validator)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'fn',
    [
        _sync_verifier,
        lambda answer: (True, answer),
        _SyncCallableVerifier(),
    ],
    ids=['function', 'lambda', 'sync_callable_object'],
)
def test_validate_postcondition_accepts_sync_callables(fn):
    """Synchronous functions, lambdas, and callable objects are accepted and returned by identity."""
    assert validate_postcondition(fn) is fn


@pytest.mark.parametrize(
    'bad_fn',
    [None, 'not-callable', 123, object()],
    ids=['none', 'str', 'int', 'object'],
)
def test_validate_postcondition_rejects_non_callables(bad_fn):
    """Non-callable values fail fast with TypeError."""
    with pytest.raises(TypeError, match='postcondition must be a synchronous callable'):
        validate_postcondition(bad_fn)


@pytest.mark.parametrize(
    'async_fn',
    [async_verifier, _AsyncCallableVerifier()],
    ids=['async_function', 'async_callable_object'],
)
def test_validate_postcondition_rejects_async_callables(async_fn):
    """Coroutine functions and objects with async __call__ fail fast with TypeError."""
    with pytest.raises(TypeError, match='async callable'):
        validate_postcondition(async_fn)


@pytest.mark.parametrize(
    'bad_fn',
    ['not-callable', async_verifier],
    ids=['non_callable', 'async_callable'],
)
def test_validate_postcondition_includes_rule_name_in_error(bad_fn):
    """When ``name`` is provided, the TypeError message identifies the catalog rule."""
    with pytest.raises(TypeError, match="postcondition 'valid_json'"):
        validate_postcondition(bad_fn, name='valid_json')


# ---------------------------------------------------------------------------
# validate_postcondition_input (sync + async + PostconditionSpec)
# ---------------------------------------------------------------------------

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
# evaluate_postcondition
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

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(TypeError, match='returned an awaitable'):
            evaluate_postcondition(sneaky_sync, 'candidate')  # type: ignore[arg-type]
        gc.collect()
        gc.collect()

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    with pytest.raises(TypeError, match='returned an awaitable'):
        evaluate_postcondition(lambda _a: _DummyAwaitable(), 'candidate')  # type: ignore[arg-type,return-value]


# ---------------------------------------------------------------------------
# evaluate_postcondition_async
# ---------------------------------------------------------------------------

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

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        with pytest.raises(TypeError, match='returned an awaitable'):
            await evaluate_postcondition_async(sneaky_sync, 'candidate')  # type: ignore[arg-type]

        with pytest.raises(TypeError, match='returned an awaitable'):
            await evaluate_postcondition_async(
                PostconditionSpec(fn=sneaky_sync),  # type: ignore[arg-type]
                'candidate',
            )

        with pytest.raises(TypeError, match=r'\(bool, str\) tuple'):
            await evaluate_postcondition_async(async_returning_coroutine, 'candidate')  # type: ignore[arg-type]

        gc.collect()
        gc.collect()

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    with pytest.raises(TypeError, match=r'\(bool, str\) tuple'):
        await evaluate_postcondition_async(bad_async_shape, 'candidate')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task.postcondition & Task.postcondition_name integration
# ---------------------------------------------------------------------------

def test_task_postcondition_accepts_none_sync_async_and_spec_by_identity():
    """Task accepts None, sync/async callables, and PostconditionSpec preserving exact object identity."""
    task_default = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        budget_limits=_budget_limits(),
    )
    assert task_default.postcondition is None
    assert task_default.postcondition_name is None

    task_verified = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=_sync_verifier,
        postcondition_name='custom_rule',
        budget_limits=_budget_limits(),
    )
    assert task_verified.postcondition is _sync_verifier
    assert task_verified.postcondition_name == 'custom_rule'

    async_obj = _AsyncCallableVerifier()
    task_async = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=async_obj,
        budget_limits=_budget_limits(),
    )
    assert task_async.postcondition is async_obj

    spec = PostconditionSpec(fn=async_verifier, name='spec_rule', timeout_seconds=2.0)
    task_spec_implicit = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=spec,
        budget_limits=_budget_limits(),
    )
    assert task_spec_implicit.postcondition is spec
    assert task_spec_implicit.postcondition_name is None

    task_spec_matching = Task(
        system_prompt='sys',
        initial_messages=[{'role': 'user', 'content': 'hi'}],
        postcondition=spec,
        postcondition_name='spec_rule',
        budget_limits=_budget_limits(),
    )
    assert task_spec_matching.postcondition is spec
    assert task_spec_matching.postcondition_name == 'spec_rule'


@pytest.mark.parametrize(
    'bad_fn',
    ['not-callable', 123, object()],
    ids=['str', 'int', 'object'],
)
def test_task_postcondition_rejects_invalid_inputs(bad_fn):
    """Direct Task construction enforces the TypeError contract via validate_postcondition_input."""
    with pytest.raises(TypeError, match='callable or PostconditionSpec'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=bad_fn,  # type: ignore[arg-type]
            budget_limits=_budget_limits(),
        )


def test_task_rejects_postcondition_spec_name_conflict():
    """Setting postcondition_name different from PostconditionSpec.name fails Task validation."""
    spec = PostconditionSpec(fn=async_verifier, name='spec_rule')
    with pytest.raises(ValidationError, match="conflicts with external name 'other_rule'"):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=spec,
            postcondition_name='other_rule',
            budget_limits=_budget_limits(),
        )


@pytest.mark.parametrize('blank_name', ['', '   ', '\n\t '])
def test_task_rejects_blank_postcondition_name(blank_name: str):
    """Blank or whitespace-only postcondition_name fails Task validation."""
    with pytest.raises(ValidationError, match='postcondition_name'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=_sync_verifier,
            postcondition_name=blank_name,
            budget_limits=_budget_limits(),
        )


def test_task_rejects_postcondition_name_without_postcondition():
    """Setting postcondition_name when postcondition is None fails Task validation."""
    with pytest.raises(ValidationError, match='postcondition_name cannot be set when postcondition is None'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=None,
            postcondition_name='orphan_rule',
            budget_limits=_budget_limits(),
        )
