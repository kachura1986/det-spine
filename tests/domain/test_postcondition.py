"""Unit tests for det_spine.domain.postcondition: callable validation, rule naming, evaluation contract, and Task integration."""
import pytest
from _testing import async_verifier
from pydantic import ValidationError

from det_spine import BudgetLimits, Task
from det_spine.domain import evaluate_postcondition, resolve_postcondition_name, validate_postcondition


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
# validate_postcondition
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
# resolve_postcondition_name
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
def test_resolve_postcondition_name_prefers_explicit_name(fn):
    """An explicit catalog rule name takes precedence over __name__ or class name."""
    assert resolve_postcondition_name(fn, 'valid_json_report') == 'valid_json_report'


def test_resolve_postcondition_name_falls_back_to_callable_or_class_name():
    """When name is None, resolves function __name__, '<lambda>', or callable instance class name."""
    assert resolve_postcondition_name(_sync_verifier) == '_sync_verifier'
    assert resolve_postcondition_name(lambda answer: (True, answer)) == '<lambda>'
    assert resolve_postcondition_name(_SyncCallableVerifier()) == '_SyncCallableVerifier'

    blank_named = _SyncCallableVerifier()
    blank_named.__name__ = '   '  # type: ignore[attr-defined]
    assert resolve_postcondition_name(blank_named) == '_SyncCallableVerifier'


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


# ---------------------------------------------------------------------------
# Task.postcondition & Task.postcondition_name integration
# ---------------------------------------------------------------------------

def test_task_postcondition_accepts_none_and_sync_callable():
    """Task defaults postcondition and postcondition_name to None and preserves valid values."""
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


@pytest.mark.parametrize(
    'bad_fn',
    ['not-callable', 123, async_verifier, _AsyncCallableVerifier()],
    ids=['str', 'int', 'async_fn', 'async_callable_object'],
)
def test_task_postcondition_rejects_invalid_and_async_callables(bad_fn):
    """Direct Task construction enforces the same TypeError contract via validate_postcondition."""
    with pytest.raises(TypeError, match='synchronous callable'):
        Task(
            system_prompt='sys',
            initial_messages=[{'role': 'user', 'content': 'hi'}],
            postcondition=bad_fn,  # type: ignore[arg-type]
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
