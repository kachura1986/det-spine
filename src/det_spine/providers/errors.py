import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from types import MappingProxyType, ModuleType
from typing import Any, Final

import httpx2
from openai import APITimeoutError

from det_spine._utils import extract_http_status_code, get_header_ci

_httpx: ModuleType | None
try:
    import httpx
except ImportError:
    _httpx = None
else:
    _httpx = httpx

__all__ = [
    'CANDIDATE_RETRY_STATUSES',
    'ErrorCategory',
    'NON_RETRYABLE_QUOTA_CODES',
    'NodeInspector',
    'ProviderRetryRule',
    'RetryDecision',
    'classify_retry',
    'extract_http_status',
    'has_provider_rule',
    'is_timeout_error',
]

# Candidate HTTP statuses eligible for provider-specific retry evaluation.
# HTTP 500 is intentionally excluded because it may occur after upstream billing or be deterministic on the payload
CANDIDATE_RETRY_STATUSES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})

# Permanent quota and billing error codes that may arrive with HTTP 429 and must never be retried
NON_RETRYABLE_QUOTA_CODES: Final[frozenset[str]] = frozenset({
    'insufficient_quota',
    'billing_hard_limit_reached',
    'quota_exceeded',
    'billing_not_active',
    'credit_balance_exhausted',
    'organization_spend_limit_exceeded',
    'project_spend_limit_exceeded',
    'organization_usage_limit_exceeded',
})

_MAX_QUOTA_INSPECTION_DEPTH: Final[int] = 6
_MAX_QUOTA_SCAN_ITEMS: Final[int] = 16
_MAX_MESSAGE_SCAN_CHARS: Final[int] = 4096


class RetryDecision(Enum):
    """Tri-state retry classification verdict for an individual exception node."""

    RETRY = 'retry'
    NO_RETRY = 'no_retry'
    UNKNOWN = 'unknown'


class ErrorCategory(Enum):
    """Framework-neutral error category reported by an optional node inspector to provider rules."""

    RATE_LIMIT = 'rate_limit'


type NodeInspector = Callable[[BaseException], RetryDecision | ErrorCategory]
type ProviderRetryRule = Callable[[BaseException, ErrorCategory | None], RetryDecision]

_CONNECT_TIMEOUT_TYPES: Final[tuple[type[BaseException], ...]] = (
    httpx2.ConnectTimeout,
    *((_httpx.ConnectTimeout,) if _httpx is not None else ()),
)

_CONNECT_ERROR_TYPES: Final[tuple[type[BaseException], ...]] = (
    httpx2.ConnectError,
    *((_httpx.ConnectError,) if _httpx is not None else ()),
)

_NON_CONNECT_TIMEOUT_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    TimeoutError,
    httpx2.TimeoutException,
    *((_httpx.TimeoutException,) if _httpx is not None else ()),
)

# Note: _CONNECT_TIMEOUT_TYPES MUST be checked before _GLOBAL_VETO_EXCEPTIONS because
# ConnectTimeout subclasses TimeoutException in both httpx and httpx2.
# ConnectionRefusedError is intentionally excluded so ConnectError(__cause__=ConnectionRefusedError) stays retryable
_GLOBAL_VETO_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    TimeoutError,
    httpx2.TimeoutException,
    httpx2.ReadError,
    httpx2.WriteError,
    httpx2.CloseError,
    httpx2.ProtocolError,
    httpx2.RemoteProtocolError,
    httpx2.LocalProtocolError,
    *(
        (
            _httpx.TimeoutException,
            _httpx.ReadError,
            _httpx.WriteError,
            _httpx.CloseError,
            _httpx.ProtocolError,
            _httpx.RemoteProtocolError,
            _httpx.LocalProtocolError,
        )
        if _httpx is not None
        else ()
    ),
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)


def is_timeout_error(exc: BaseException) -> bool:
    """
    Return True if ``exc`` represents a non-connect request or transport timeout.

    CONTRACT: walks the full ``__cause__`` and ``__context__`` graph in breadth-first order (cycle-safe via ``id``).
    Recognizes ``TimeoutError``, ``openai.APITimeoutError``, ``httpx2.TimeoutException``, and optional
    ``httpx.TimeoutException``. Excludes confirmed TCP/TLS connect-phase timeouts (``_CONNECT_TIMEOUT_TYPES``) and
    their internal ``__cause__`` chain, which are classified as transient connect failures rather than
    post-connect request timeouts.
    """
    visited: set[int] = set()
    queue: deque[BaseException] = deque([exc])
    saw_api_timeout = False
    saw_connect_timeout = False

    while queue:
        cur = queue.popleft()
        exc_id = id(cur)
        if exc_id in visited:
            continue
        visited.add(exc_id)

        if isinstance(cur, _CONNECT_TIMEOUT_TYPES):
            saw_connect_timeout = True
            context = cur.__context__
            if context is not None and context is not cur.__cause__:
                queue.append(context)
            continue

        if isinstance(cur, _NON_CONNECT_TIMEOUT_EXCEPTIONS):
            return True

        if isinstance(cur, APITimeoutError):
            saw_api_timeout = True

        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)

    return saw_api_timeout and not saw_connect_timeout


def extract_http_status(exc: BaseException) -> int | None:
    """
    Delegate to ``extract_http_status_code(exc)`` with ``include_status_attr=False`` (reads only
    ``exc.status_code`` and ``exc.response.status_code``, excluding ``bool``).
    """
    return extract_http_status_code(exc)


def _headers_forbid_retry(headers: Any) -> bool:
    """Return True if ``headers`` explicitly sets ``x-should-retry`` to ``false``."""
    raw_val = get_header_ci(headers, 'x-should-retry')
    if raw_val is False:
        return True

    return isinstance(raw_val, str) and raw_val.strip().lower() == 'false'


def _has_retry_disabled_header(exc: BaseException) -> bool:
    """Return True if ``exc`` or its attached HTTP response carries ``x-should-retry: false``."""
    if _headers_forbid_retry(getattr(exc, 'headers', None)):
        return True

    response = getattr(exc, 'response', None)
    return _headers_forbid_retry(getattr(response, 'headers', None))


def _contains_quota_code(value: Any, *, _depth: int = 0) -> bool:
    """Recursively check structured error payloads or strings for non-retryable quota/billing codes."""
    if value is None or _depth > _MAX_QUOTA_INSPECTION_DEPTH:
        return False

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False

        lowered = stripped.lower()
        if lowered in NON_RETRYABLE_QUOTA_CODES:
            return True

        if stripped.startswith('{') and len(stripped) <= _MAX_MESSAGE_SCAN_CHARS:
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if parsed is not None and _contains_quota_code(parsed, _depth=_depth + 1):
                return True

        bounded = lowered[:_MAX_MESSAGE_SCAN_CHARS]
        return any(code in bounded for code in NON_RETRYABLE_QUOTA_CODES)

    if isinstance(value, Mapping):
        for key in ('code', 'type', 'error_code', 'status', 'error', 'message'):
            if key in value and _contains_quota_code(value[key], _depth=_depth + 1):
                return True
        for item in value.values():
            if isinstance(item, (Mapping, Sequence)) and not isinstance(item, (str, bytes, bytearray)):
                if _contains_quota_code(item, _depth=_depth + 1):
                    return True

        return False

    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return any(_contains_quota_code(item, _depth=_depth + 1) for item in value[:_MAX_QUOTA_SCAN_ITEMS])

    for attr in ('code', 'type', 'error_code', 'error'):
        attr_val = getattr(value, attr, None)
        if attr_val is not None and _contains_quota_code(attr_val, _depth=_depth + 1):
            return True

    return False


def _read_buffered_response_content(response: Any) -> bytes | bytearray | None:
    """Return already-buffered response bytes without triggering unread stream I/O."""
    if response is None:
        return None

    # Require strict ``is True`` so truthy mocks or custom descriptors never trigger stream reads
    if getattr(response, 'is_stream_consumed', False) is True:
        try:
            content = response.content
        except Exception:  # noqa: BLE001
            content = None
        if isinstance(content, (bytes, bytearray)):
            return content

    raw_content = getattr(response, '_content', None)
    return raw_content if isinstance(raw_content, (bytes, bytearray)) else None


def _has_quota_or_billing_error(exc: BaseException) -> bool:
    """
    Return True if ``exc`` carries any permanent quota or billing exhaustion indicator.

    CONTRACT: inspects ``code``, ``type``, ``error``, ``body``, ``provider_error_code``, ``provider_error_type``,
    already-buffered ``response`` JSON payloads (never triggering unread stream I/O), and bounded exception text
    so quota 429 errors are rejected even when not mapped to a dedicated SDK subclass.
    """
    for attr in ('code', 'type', 'error', 'body', 'provider_error_code', 'provider_error_type'):
        if _contains_quota_code(getattr(exc, attr, None)):
            return True

    response = getattr(exc, 'response', None)
    raw_content = _read_buffered_response_content(response)
    if raw_content is not None and 0 < len(raw_content) <= _MAX_MESSAGE_SCAN_CHARS:
        try:
            decoded = raw_content.decode('utf-8', errors='ignore')
        except Exception:  # noqa: BLE001
            decoded = ''
        if decoded and _contains_quota_code(decoded):
            return True

    try:
        rendered = str(exc)
    except Exception:  # noqa: BLE001
        rendered = ''

    return bool(rendered) and _contains_quota_code(rendered[:_MAX_MESSAGE_SCAN_CHARS])


def _openai_retry_rule(exc: BaseException, category: ErrorCategory | None = None) -> RetryDecision:
    """
    Classify HTTP status and categorized rate-limit errors for the ``'openai'`` provider.

    CONTRACT: applies to both ``OpenAIResponsesModel`` and ``OpenAIChatModel`` (via ``infer_provider``);
    see ADR 0001 (``docs/adr/0001-financially-safe-retries.md``) for the financial-safety rationale:
        - ``429`` or ``ErrorCategory.RATE_LIMIT`` (after global veto checks rule out quota/billing
          exhaustion and ``x-should-retry: false``) returns ``RETRY``.
        - ``502``, ``503``, and ``504`` return ``NO_RETRY`` (even when an ``Idempotency-Key`` request header
          is present).
        - Nodes without an HTTP status and without ``ErrorCategory.RATE_LIMIT`` return ``UNKNOWN``.
    """
    status = extract_http_status(exc)
    if status is None:
        if category is ErrorCategory.RATE_LIMIT:
            return RetryDecision.RETRY
        return RetryDecision.UNKNOWN

    if status == 429:
        return RetryDecision.RETRY

    return RetryDecision.NO_RETRY


_PROVIDER_RULES: Final[Mapping[str, ProviderRetryRule]] = MappingProxyType({
    'openai': _openai_retry_rule,
})


def has_provider_rule(provider: str | None, *, provider_rules: Mapping[str, ProviderRetryRule] | None = None) -> bool:
    """Return True if ``provider`` has a registered retry rule."""
    if not isinstance(provider, str) or not provider:
        return False

    rules = _PROVIDER_RULES if provider_rules is None else provider_rules
    return provider in rules


def classify_retry(
        exc: BaseException,
        *,
        provider: str | None = None,
        node_inspector: NodeInspector | None = None,
        provider_rules: Mapping[str, ProviderRetryRule] | None = None,
) -> bool:
    """
    Classify an exception graph as financially safe to retry (``True``) or non-retryable (``False``).

    CONTRACT:
        - Walks the full ``__cause__`` and ``__context__`` graph in breadth-first order (cycle-safe via ``id``).
        - Per-node veto precedence follows steps 1–6: global metadata vetoes (steps 1–4) are evaluated before
          ``ConnectTimeout`` on the same node; ``ConnectTimeout`` (step 5, checked before ``_GLOBAL_VETO_EXCEPTIONS``
          because it subclasses ``TimeoutException``) prunes only its own ``__cause__`` chain; and global
          transport/timeout vetoes (step 6) override ``ConnectTimeout`` and every positive transport or provider signal
          whenever present in any other unpruned branch (``__context__``, parent, or sibling nodes).
        - Only confirmed connect-phase failures are retryable at the transport layer; post-connect errors
          (non-connect timeouts, read/write/protocol errors, socket teardown) are never retried.
        - Candidate HTTP statuses and adapter-reported error categories delegate to the explicitly supplied
          ``provider`` rule; unknown providers and unclassified exceptions always default to ``False``.

    Per-node evaluation order is documented in the numbered inline comments inside the function.

    Args:
        exc: Root exception raised by an LLM request.
        provider: Explicit provider identifier (e.g. ``'openai'``), or ``None`` when unknown.
        node_inspector: Optional adapter callback (used by ``runtime``) to classify framework-specific
            wrapper exceptions or report their :class:`ErrorCategory` without importing them into the core package.
        provider_rules: Optional rule registry override (defaults to internal ``_PROVIDER_RULES``).

    Returns:
        ``True`` iff retrying the failed call is permitted by both global safety invariants and provider rules.
    """
    if isinstance(exc, TimeoutError):
        return False

    rules = _PROVIDER_RULES if provider_rules is None else provider_rules
    provider_rule = rules.get(provider) if isinstance(provider, str) and provider else None

    visited: set[int] = set()
    queue: deque[BaseException] = deque([exc])

    saw_connect_timeout = False
    saw_api_timeout = False
    has_retry_signal = False

    while queue:
        cur = queue.popleft()
        exc_id = id(cur)
        if exc_id in visited:
            continue
        visited.add(exc_id)

        # 1-4. Global metadata vetoes: evaluated BEFORE ConnectTimeout so no node can bypass them
        if getattr(cur, 'provider_retry_hint', None) is False:
            return False

        if _has_retry_disabled_header(cur):
            return False

        if _has_quota_or_billing_error(cur):
            return False

        status = extract_http_status(cur)
        if status is not None and status not in CANDIDATE_RETRY_STATUSES:
            return False

        # 5. TCP/TLS connect timeout occurs before any HTTP request body is sent. Prune its own __cause__ chain
        # (httpcore ConnectTimeout -> builtin TimeoutError), while still inspecting any independent __context__ branch
        if isinstance(cur, _CONNECT_TIMEOUT_TYPES):
            saw_connect_timeout = True
            has_retry_signal = True
            context = cur.__context__
            if context is not None and context is not cur.__cause__:
                queue.append(context)
            continue

        # 6. Global transport, timeout, and socket tear-down vetoes (unbypassable by provider rules)
        if isinstance(cur, _GLOBAL_VETO_EXCEPTIONS):
            return False

        # 7. Adapter inspection, transport connect signals, and explicit provider rule
        category: ErrorCategory | None = None
        if node_inspector is not None:
            inspected = node_inspector(cur)
            if inspected is RetryDecision.NO_RETRY:
                return False
            if inspected is RetryDecision.RETRY:
                has_retry_signal = True
            elif isinstance(inspected, ErrorCategory):
                category = inspected

        # APITimeoutError subclasses APIConnectionError; defer until the full graph confirms ConnectTimeout
        if isinstance(cur, APITimeoutError):
            saw_api_timeout = True
        elif isinstance(cur, _CONNECT_ERROR_TYPES):
            has_retry_signal = True

        if provider_rule is not None:
            rule_decision = provider_rule(cur, category)
            if rule_decision is RetryDecision.NO_RETRY:
                return False
            if rule_decision is RetryDecision.RETRY:
                has_retry_signal = True

        # 8. Walk remaining causal and contextual edges
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)

    if saw_api_timeout and not saw_connect_timeout:
        return False

    return has_retry_signal
