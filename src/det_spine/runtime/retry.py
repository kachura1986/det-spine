"""Bounded transient LLM retry orchestration helpers for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
import inspect
import time
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from ..domain import DEFAULT_RETRY_SETTINGS, MIN_EXPECTED_TOKENS, Budget, RetrySettings
from ..providers import is_timeout_error
from ._internal import _is_budget_time_expired, _RunnerAbort
from .errors import classify_pydantic_llm_error
from .models import build_effective_model_settings
from .output import elapsed_ms, log_internal_exception

__all__ = [
    'RetryFailure',
    'RetryFailureKind',
    'RetrySuccess',
    'execute_with_retry',
    'has_retry_budget',
    'retry_backoff',
]

# budget_exhausted: wall-clock expired before attempt start / during backoff sleep (step unstarted, budget.steps
# not incremented, no trace.error in _request_with_retry); budget_time: expired after step start (emits trace.error)
type RetryFailureKind = Literal['budget_exhausted', 'budget_time', 'llm_timeout', 'llm_transient', 'llm_error']


@dataclass(frozen=True, slots=True)
class RetrySuccess[T]:
    """Successful outcome returned by :func:`execute_with_retry`."""

    value: T
    latency_ms: int


@dataclass(frozen=True, slots=True)
class RetryFailure:
    """Terminal failure outcome returned by :func:`execute_with_retry`."""

    kind: RetryFailureKind
    exc: Exception | None
    latency_ms: int


def retry_backoff(remaining_seconds: float, settings: RetrySettings = DEFAULT_RETRY_SETTINGS) -> float:
    """Return retry backoff in seconds, capped at ``remaining_seconds / 4``."""
    return min(settings.backoff_seconds, remaining_seconds / 4)


def has_retry_budget(budget: Budget, settings: RetrySettings = DEFAULT_RETRY_SETTINGS) -> bool:
    """Return True if wall-clock and token budgets allow a retry (ignores step limit)."""
    remaining = budget.remaining_seconds()
    backoff = retry_backoff(remaining, settings)

    # The retry needs time to back off AND time to actually run the retry model request;
    # settings.min_timeout_seconds reserves the latter
    if remaining <= backoff + settings.min_timeout_seconds:
        return False

    return budget.remaining_tokens() >= MIN_EXPECTED_TOKENS


def _operation_takes_timeout(operation: Callable[..., Any]) -> bool:
    """Return True if ``operation`` declares two or more required positional parameters."""
    try:
        sig = inspect.signature(operation)
    except (TypeError, ValueError):
        return False

    required_positional_count = sum(
        1
        for param in sig.parameters.values()
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and param.default is inspect.Parameter.empty
    )
    return required_positional_count >= 2


async def execute_with_retry[T](
        operation: (
                Callable[[PydanticModelSettings], Awaitable[T]]
                | Callable[[PydanticModelSettings, float], Awaitable[T]]
        ),
        *,
        model: Model,
        base_settings: PydanticModelSettings | None,
        budget: Budget,
        retry_settings: RetrySettings,
        request_timeout_seconds: float,
        provider: str | None,
        log_prefix: str,
        before_attempt: Callable[[], Awaitable[None] | None] | None = None,
        can_retry_extra: Callable[[], bool] | None = None,
        on_retry: Callable[[Exception, int], None] | None = None,
) -> RetrySuccess[T] | RetryFailure:
    """
    Execute a bounded async LLM operation with financially safe transient retries.

    CONTRACT:
    - Checks ``budget.remaining_seconds() > 0`` before invoking ``before_attempt`` so expiring during backoff sleep
      never consumes an unstarted step and returns ``RetryFailure(kind='budget_exhausted', exc=None, latency_ms=0)``.
      Supports both synchronous and async ``before_attempt`` hooks (re-checking remaining wall-clock budget after
      awaiting an async hook).
    - Propagates ``_RunnerAbort`` untouched without logging or retrying.
    - Runs ``operation`` inside nested ``asyncio.timeout(remaining)`` and ``asyncio.timeout(request_timeout_seconds)``
      scopes so overall run wall-clock expiry returns ``RetryFailure(kind='budget_time', ...)`` (even on coarse-grained
      OS timers where ``budget.remaining_seconds()`` has not yet ticked to ``<= 0``), while a non-retryable
      per-request/transport timeout while run wall-clock time remains returns ``RetryFailure(kind='llm_timeout', ...)``
      without retrying.
    - Classifies other exceptions via :func:`classify_pydantic_llm_error`; retries only up to
      ``retry_settings.max_retries`` when ``kind == 'llm_transient'``, ``can_retry_extra()``
      (if provided) is True, and :func:`has_retry_budget` allows it.
    - Invokes ``on_retry(exc, latency_ms)`` before sleeping only after a retry has been approved.
    """
    takes_timeout = _operation_takes_timeout(operation)
    if takes_timeout:
        warnings.warn(
            'Passing a 2-argument operation(settings, timeout) to execute_with_retry is deprecated; '
            'use operation(settings) instead. Scheduled for removal in 0.12.0.',
            DeprecationWarning,
            stacklevel=2,
        )

    for attempt in range(retry_settings.max_retries + 1):
        remaining = budget.remaining_seconds()
        if remaining <= 0:
            return RetryFailure(kind='budget_exhausted', exc=None, latency_ms=0)

        if before_attempt is not None:
            before_res = before_attempt()
            if inspect.isawaitable(before_res):
                await before_res
                remaining = budget.remaining_seconds()
                if remaining <= 0:
                    return RetryFailure(kind='budget_time', exc=None, latency_ms=0)

        timeout = min(remaining, request_timeout_seconds)
        effective_settings = build_effective_model_settings(
            model=model,
            budget=budget,
            timeout=timeout,
            base_settings=base_settings,
        )

        budget_cm: asyncio.Timeout | None = None
        t0 = time.monotonic()
        try:
            async with asyncio.timeout(remaining) as budget_cm:
                async with asyncio.timeout(request_timeout_seconds):
                    if takes_timeout:
                        value = await cast(
                            Callable[[PydanticModelSettings, float], Awaitable[T]],
                            operation,
                        )(effective_settings, timeout)
                    else:
                        value = await cast(
                            Callable[[PydanticModelSettings], Awaitable[T]],
                            operation,
                        )(effective_settings)
            return RetrySuccess(value=value, latency_ms=elapsed_ms(t0))
        except _RunnerAbort:
            raise
        except Exception as exc:  # noqa: BLE001
            latency_ms = elapsed_ms(t0)
            log_internal_exception(
                f'{log_prefix} failed.' if attempt == 0 else f'{log_prefix} retry failed.',
                exc,
                step=budget.steps,
            )

            if _is_budget_time_expired(budget_cm, budget):
                return RetryFailure(kind='budget_time', exc=exc, latency_ms=latency_ms)

            if classify_pydantic_llm_error(exc, provider=provider):
                kind: RetryFailureKind = 'llm_transient'
            elif is_timeout_error(exc):
                kind = 'llm_timeout'
            else:
                kind = 'llm_error'

            can_retry = (
                    attempt < retry_settings.max_retries
                    and kind == 'llm_transient'
                    and (can_retry_extra is None or can_retry_extra())
                    and has_retry_budget(budget, retry_settings)
            )
            if not can_retry:
                return RetryFailure(kind=kind, exc=exc, latency_ms=latency_ms)

            if on_retry is not None:
                on_retry(exc, latency_ms)

            backoff = retry_backoff(budget.remaining_seconds(), retry_settings)
            if backoff > 0:
                await asyncio.sleep(backoff)

    # Defensive type-narrowing guard for mypy (loop always returns or raises)
    raise AssertionError('unreachable: retry loop exhausted without outcome')
