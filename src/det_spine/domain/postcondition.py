import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

from .._utils import is_async_callable, is_non_empty_str, validate_positive_finite_number

type Postcondition = Callable[[str], tuple[bool, str]]
type AsyncPostcondition = Callable[[str], Awaitable[tuple[bool, str]]]
type PostconditionFn = Postcondition | AsyncPostcondition


@dataclass(frozen=True, slots=True)
class PostconditionSpec:
    """
    Configuration wrapper around a synchronous or asynchronous postcondition verifier.

    CONTRACT: validates ``fn`` callability, optional non-empty ``name``, and optional positive finite
    ``timeout_seconds`` fail-fast at construction. Setting ``timeout_seconds`` on a synchronous callable
    is rejected immediately with ``ValueError`` because sync code cannot be cancelled by ``asyncio.timeout()``.
    """

    fn: PostconditionFn
    name: str | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f'PostconditionSpec.fn must be callable; got {type(self.fn).__name__}.')

        if self.name is not None and not is_non_empty_str(self.name):
            raise ValueError('PostconditionSpec.name must be a non-empty string when provided.')

        if self.timeout_seconds is not None:
            validate_positive_finite_number(self.timeout_seconds, label='timeout_seconds')
            if not is_async_callable(self.fn):
                raise ValueError(
                    'PostconditionSpec.timeout_seconds cannot be set for a synchronous postcondition callable.'
                )

    @property
    def is_async(self) -> bool:
        """Return True if ``fn`` is an async callable per :func:`~det_spine._utils.is_async_callable`."""
        return is_async_callable(self.fn)


type PostconditionInput = Postcondition | AsyncPostcondition | PostconditionSpec


def unpack_postcondition(postcondition: PostconditionInput) -> tuple[PostconditionFn, float | None, bool]:
    """
    Extract ``(fn, timeout_seconds, is_async)`` from a bare callable or :class:`PostconditionSpec`.

    CONTRACT: single source of truth shared between :func:`evaluate_postcondition_async` and runtime output
    validation so sync/async classification and optional per-rule timeout extraction stay consistent.
    """
    if isinstance(postcondition, PostconditionSpec):
        return postcondition.fn, postcondition.timeout_seconds, postcondition.is_async

    return postcondition, None, is_async_callable(postcondition)


def validate_postcondition(fn: Any, *, name: str | None = None) -> Postcondition:
    """
    Validate that ``fn`` is a synchronous callable suitable for synchronous postcondition evaluation.

    CONTRACT: strict sync-only validator for callers that disallow ``async def`` callables and
    :class:`PostconditionSpec` (use :func:`validate_postcondition_input` for the general case). Rejects non-callables
    and async callables fail-fast so an unawaited coroutine never slips through to a synchronous verification step.

    Args:
        fn: Candidate synchronous postcondition verifier.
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


def validate_postcondition_input(verifier: Any, *, name: str | None = None) -> PostconditionInput:
    """
    Validate a synchronous callable, async callable, or :class:`PostconditionSpec` fail-fast.

    CONTRACT: returns valid inputs by identity (never wrapping bare callables in ``PostconditionSpec``).
    When ``verifier`` is a :class:`PostconditionSpec` with a non-``None`` ``spec.name`` and an explicit
    external ``name`` is also provided, both names must match or ``ValueError`` is raised fail-fast.

    Args:
        verifier: Candidate postcondition callable or :class:`PostconditionSpec`.
        name: Optional external rule name (e.g. catalog key or ``postcondition_name``).

    Returns:
        The validated input object, unchanged (by identity).

    Raises:
        ValueError: If ``name`` is blank/non-string or conflicts with ``verifier.name``.
        TypeError: If ``verifier`` is neither callable nor a :class:`PostconditionSpec`.
    """
    if name is not None and not is_non_empty_str(name):
        raise ValueError('postcondition_name must be a non-empty string when provided.')

    if isinstance(verifier, PostconditionSpec):
        if verifier.name is not None and name is not None and verifier.name != name:
            raise ValueError(f"PostconditionSpec name {verifier.name!r} conflicts with external name {name!r}.")

        return verifier

    label = f"postcondition '{name}'" if name is not None else 'postcondition'
    if not callable(verifier):
        raise TypeError(f"{label} must be a callable or PostconditionSpec; got {type(verifier).__name__}.")

    return cast(PostconditionFn, verifier)


def resolve_postcondition_name(postcondition: PostconditionInput, name: str | None = None) -> str:
    """
    Resolve a non-empty rule identifier for ``postcondition`` suitable for trace records.

    CONTRACT: an explicit external ``name`` (e.g. catalog key from ``agents.yaml``) must not conflict with
    ``PostconditionSpec.name`` when both are provided; when ``name`` is ``None``, ``PostconditionSpec.name`` is used
    first, falling back to ``fn.__name__`` if it is a non-empty string or ``type(fn).__name__`` for callable instances.

    Args:
        postcondition: Synchronous/async callable or :class:`PostconditionSpec`.
        name: Explicit external rule identifier, or ``None``.

    Returns:
        Non-empty rule identifier.

    Raises:
        ValueError: If ``name`` is provided and is not a non-empty string, or conflicts with ``PostconditionSpec.name``.
    """
    if name is not None and not is_non_empty_str(name):
        raise ValueError('postcondition_name must be a non-empty string when provided.')

    if isinstance(postcondition, PostconditionSpec):
        if name is not None:
            if postcondition.name is not None and postcondition.name != name:
                raise ValueError(
                    f"PostconditionSpec name {postcondition.name!r} conflicts with external name {name!r}."
                )
            return name
        if postcondition.name is not None:
            return postcondition.name
        target: Any = postcondition.fn
    else:
        if name is not None:
            return name
        target = postcondition

    raw_name = getattr(target, '__name__', None)
    if is_non_empty_str(raw_name):
        return raw_name

    return type(target).__name__


def _validate_postcondition_result(res: Any) -> tuple[bool, str]:
    """Validate that a postcondition returned a ``(bool, str)`` 2-tuple, closing stray coroutines."""
    if not (
            isinstance(res, tuple)
            and len(res) == 2
            and isinstance(res[0], bool)
            and isinstance(res[1], str)
    ):
        if inspect.iscoroutine(res):
            res.close()
        raise TypeError(f'Postcondition must return a (bool, str) tuple; got {type(res).__name__}.')

    return res[0], res[1]


def evaluate_postcondition(postcondition: Postcondition, answer: str) -> tuple[bool, str]:
    """
    Invoke ``postcondition`` synchronously and validate its ``(bool, str)`` return contract.

    CONTRACT: if ``postcondition`` unexpectedly returns an awaitable, closes it when it is a coroutine
    (preventing ``RuntimeWarning``) and raises ``TypeError``. Raises ``TypeError`` if the return value is
    not a 2-tuple of ``(bool, str)``; any exception raised by ``postcondition`` itself propagates unchanged.

    Args:
        postcondition: Synchronous final-answer verifier.
        answer: Candidate final answer produced by the model.

    Returns:
        Validated ``(ok, note)`` pair.

    Raises:
        TypeError: If ``postcondition`` returns an awaitable or anything other than a ``(bool, str)`` tuple.
    """
    res: Any = postcondition(answer)
    if inspect.isawaitable(res):
        if inspect.iscoroutine(res):
            res.close()
        raise TypeError(
            f'Synchronous postcondition returned an awaitable ({type(res).__name__}); '
            'declare it as an async callable instead.'
        )

    return _validate_postcondition_result(res)


async def evaluate_postcondition_async(postcondition: PostconditionInput, answer: str) -> tuple[bool, str]:
    """
    Invoke a sync callable, async callable, or :class:`PostconditionSpec` and validate ``(bool, str)``.

    CONTRACT: delegates synchronous callables to :func:`evaluate_postcondition` (closing any unexpected
    coroutine and raising ``TypeError`` without ``RuntimeWarning``). Awaits async callables, enforcing
    ``PostconditionSpec.timeout_seconds`` via ``asyncio.timeout()`` when configured, and validates the
    ``(bool, str)`` return tuple.

    Args:
        postcondition: Synchronous/async callable or :class:`PostconditionSpec`.
        answer: Candidate final answer produced by the model.

    Returns:
        Validated ``(ok, note)`` pair.

    Raises:
        TypeError: If a sync verifier returns an awaitable, an async verifier returns a non-awaitable,
            or the resolved value is not a ``(bool, str)`` tuple.
        TimeoutError: If ``PostconditionSpec.timeout_seconds`` expires while awaiting an async verifier.
    """
    fn, timeout_seconds, is_async = unpack_postcondition(postcondition)

    if not is_async:
        return evaluate_postcondition(cast(Postcondition, fn), answer)

    async def _invoke_async() -> Any:
        raw: Any = fn(answer)
        if not inspect.isawaitable(raw):
            raise TypeError(f'Async postcondition must return an awaitable; got {type(raw).__name__}.')
        return await raw

    if timeout_seconds is not None:
        async with asyncio.timeout(timeout_seconds):
            res = await _invoke_async()
    else:
        res = await _invoke_async()

    return _validate_postcondition_result(res)
