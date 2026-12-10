from collections.abc import Mapping

import pydantic_ai.exceptions as _pai_exceptions

from det_spine.providers import ErrorCategory, ProviderRetryRule, RetryDecision, classify_retry

__all__ = ['classify_pydantic_llm_error']

_ModelConnectionError: type[BaseException] | None = getattr(_pai_exceptions, 'ModelConnectionError', None)
_ModelQuotaExceededError: type[BaseException] | None = getattr(_pai_exceptions, 'ModelQuotaExceededError', None)
_ModelRateLimitError: type[BaseException] | None = getattr(_pai_exceptions, 'ModelRateLimitError', None)


def _inspect_pydantic_exception(exc: BaseException) -> RetryDecision | ErrorCategory:
    """
    Map PydanticAI exception hierarchy metadata onto :class:`RetryDecision` or :class:`ErrorCategory`.
    """
    if getattr(exc, 'provider_retry_hint', None) is False:
        return RetryDecision.NO_RETRY

    if _ModelQuotaExceededError is not None and isinstance(exc, _ModelQuotaExceededError):
        return RetryDecision.NO_RETRY

    if _ModelConnectionError is not None and isinstance(exc, _ModelConnectionError):
        phase = getattr(exc, 'phase', None)
        if phase == 'connect':
            return RetryDecision.RETRY
        if phase in ('read', 'write', 'pool'):
            return RetryDecision.NO_RETRY
        return RetryDecision.UNKNOWN

    # Report the category instead of granting RETRY directly: the final decision is delegated to the
    # registered provider rule in classify_retry, which owns provider-specific rate-limit policy
    if _ModelRateLimitError is not None and isinstance(exc, _ModelRateLimitError):
        return ErrorCategory.RATE_LIMIT

    return RetryDecision.UNKNOWN


def classify_pydantic_llm_error(
        exc: BaseException,
        *,
        provider: str | None = None,
        provider_rules: Mapping[str, ProviderRetryRule] | None = None,
) -> bool:
    """
    Classify an exception raised during a PydanticAI model request as retryable or permanent.

    Args:
        exc: Exception raised by a PydanticAI ``Model.request`` call.
        provider: Explicit provider identifier (e.g. ``'openai'``), or ``None`` when unknown.
        provider_rules: Optional provider rule registry override for testing.

    Returns:
        ``True`` iff retrying the failed call is permitted by core safety invariants and ``provider``.
    """
    return classify_retry(
        exc,
        provider=provider,
        node_inspector=_inspect_pydantic_exception,
        provider_rules=provider_rules,
    )
