"""PydanticAI exception classification adapter for ``det_spine.runtime``.

INTERNAL: this module is not part of the public ``det_spine`` API and is excluded from
backward-compatibility guarantees (see ``docs/deprecation-policy.md``).
"""

from collections.abc import Mapping

from det_spine.providers import ErrorCategory, ProviderRetryRule, RetryDecision, classify_retry

try:
    from pydantic_ai.exceptions import ModelConnectionError, ModelQuotaExceededError, ModelRateLimitError
except ImportError as exc:
    raise ImportError(
        'det_spine requires pydantic-ai-slim[openai]>=2.73.0,<3.0.0 exposing '
        'ModelConnectionError, ModelQuotaExceededError, and ModelRateLimitError '
        '(see docs/adr/0005-pydantic-ai-integration-contract.md).'
    ) from exc

__all__ = ['classify_pydantic_llm_error']


def _inspect_pydantic_exception(exc: BaseException) -> RetryDecision | ErrorCategory:
    """
    Map PydanticAI exception hierarchy metadata onto :class:`RetryDecision` or :class:`ErrorCategory`.
    """
    if getattr(exc, 'provider_retry_hint', None) is False:
        return RetryDecision.NO_RETRY

    # An error raised after response streaming began is strictly post-connect and must never retry
    if getattr(exc, 'in_stream', None) is True:
        return RetryDecision.NO_RETRY

    if isinstance(exc, ModelQuotaExceededError):
        return RetryDecision.NO_RETRY

    if isinstance(exc, ModelConnectionError):
        phase = getattr(exc, 'phase', None)
        if phase == 'connect':
            return RetryDecision.RETRY
        if phase is not None:
            return RetryDecision.NO_RETRY
        return RetryDecision.UNKNOWN

    # Report the category instead of granting RETRY directly: the final decision is delegated to the
    # registered provider rule in classify_retry, which owns provider-specific rate-limit policy
    if isinstance(exc, ModelRateLimitError):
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
