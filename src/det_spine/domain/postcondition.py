from collections.abc import Callable
from typing import Any, cast

from .._utils import is_async_callable, is_non_empty_str

type Postcondition = Callable[[str], tuple[bool, str]]


def validate_postcondition(fn: Any, *, name: str | None = None) -> Postcondition:
    """
    Validate that ``fn`` is a synchronous callable suitable for ``Task.postcondition``.

    CONTRACT: ``validate_output`` invokes ``postcondition(answer)`` synchronously. Rejects non-callables and
    ``async def`` callables fail-fast so an unawaited coroutine never slips through to the verification step.

    Args:
        fn: Candidate postcondition verifier.
        name: Optional rule name from the postcondition catalog for error messages.

    Returns:
        The validated synchronous callable, unchanged.

    Raises:
        TypeError: If ``fn`` is not callable or is an async callable.
    """
    label = f"postcondition '{name}'" if name is not None else 'postcondition'

    if not callable(fn):
        raise TypeError(f"{label} must be a synchronous callable; got {type(fn).__name__}.")

    if is_async_callable(fn):
        raise TypeError(f"{label} must be a synchronous callable; got async callable {type(fn).__name__}.")

    return cast(Postcondition, fn)


def resolve_postcondition_name(postcondition: Postcondition, name: str | None = None) -> str:
    """
    Resolve a non-empty rule identifier for ``postcondition`` suitable for trace records.

    CONTRACT: an explicit ``name`` (e.g. catalog key from ``agents.yaml``) takes precedence so anonymous
    lambdas keep their configured rule name; when ``name`` is ``None``, falls back to ``postcondition.__name__``
    if it is a non-empty string, or ``type(postcondition).__name__`` for callable instances.

    Args:
        postcondition: Synchronous final-answer verifier.
        name: Explicit rule identifier, or ``None`` for ad-hoc callables.

    Returns:
        Non-empty rule identifier.

    Raises:
        ValueError: If ``name`` is provided and is not a non-empty string.
    """
    if name is not None:
        if not is_non_empty_str(name):
            raise ValueError('postcondition_name must be a non-empty string when provided.')
        return name

    raw_name = getattr(postcondition, '__name__', None)
    if is_non_empty_str(raw_name):
        return raw_name

    return type(postcondition).__name__


def evaluate_postcondition(postcondition: Postcondition, answer: str) -> tuple[bool, str]:
    """
    Invoke ``postcondition`` synchronously and validate its ``(bool, str)`` return contract.

    CONTRACT: raises ``TypeError`` if the return value is not a 2-tuple of ``(bool, str)``; any exception
    raised by ``postcondition`` itself propagates unchanged to the caller.

    Args:
        postcondition: Synchronous final-answer verifier.
        answer: Candidate final answer produced by the model.

    Returns:
        Validated ``(ok, note)`` pair.

    Raises:
        TypeError: If ``postcondition`` returns anything other than a ``(bool, str)`` tuple.
    """
    res: Any = postcondition(answer)
    if not (
            isinstance(res, tuple)
            and len(res) == 2
            and isinstance(res[0], bool)
            and isinstance(res[1], str)
    ):
        raise TypeError(f'Postcondition must return a (bool, str) tuple; got {type(res).__name__}.')

    return res[0], res[1]
