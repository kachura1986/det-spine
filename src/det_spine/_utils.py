import functools
import hashlib
import inspect
import json
import math
import re
from typing import Any, TypeGuard

RE_REASONING_TAGS = re.compile(r'<(reasoning|think)>.*?(?:</\1>|$)', flags=re.DOTALL)


def get_header_ci(headers: Any, name: str) -> Any:
    """Return header ``name`` from ``headers`` using case-insensitive lookup, or ``None`` if absent."""
    if headers is None:
        return None

    target = name.lower()

    try:
        getter = getattr(headers, 'get', None)
        if callable(getter):
            candidates = dict.fromkeys((
                name,
                target,
                '-'.join(part.capitalize() for part in target.split('-')),
                target.upper(),
            ))
            for candidate in candidates:
                val = getter(candidate)
                if val is not None:
                    return val

        items_fn = getattr(headers, 'items', None)
        if callable(items_fn):
            for key, item in items_fn():
                if isinstance(key, str) and key.lower() == target:
                    return item
    except Exception:  # noqa: BLE001
        return None

    return None


def is_async_callable(fn: Any) -> bool:
    """Return True only for async def callables (rejects sync functions returning awaitables)."""
    # Sync prologues would run before asyncio.wait_for, breaking timeout/budget guarantees
    while isinstance(fn, functools.partial):
        fn = fn.func

    if isinstance(fn, type):
        return False

    if inspect.iscoroutinefunction(fn):
        return True

    call = getattr(fn, '__call__', None)

    return call is not None and inspect.iscoroutinefunction(call)


def is_non_empty_str(value: Any) -> TypeGuard[str]:
    """Return True if value is a str containing at least one non-whitespace character."""
    return isinstance(value, str) and bool(value.strip())


def is_positive_int(value: Any) -> TypeGuard[int]:
    """Return True if value is a positive int (excluding bool)."""
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def is_positive_finite_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is a positive finite int or float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def is_non_negative_int(value: Any) -> TypeGuard[int]:
    """Return True if value is a non-negative int (excluding bool)."""
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def is_non_negative_finite_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is a non-negative finite int or float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def validate_positive_int(value: Any, *, label: str) -> None:
    """Raise ValueError unless value is a positive int (excluding bool)."""
    if not is_positive_int(value):
        raise ValueError(f"{label} must be a positive int.")


def validate_positive_finite_number(value: Any, *, label: str) -> None:
    """Raise ValueError unless value is a positive finite int or float (excluding bool)."""
    if not is_positive_finite_number(value):
        raise ValueError(f"{label} must be a positive finite number.")


def validate_non_negative_int(value: Any, *, label: str) -> None:
    """Raise ValueError unless value is a non-negative int (excluding bool)."""
    if not is_non_negative_int(value):
        raise ValueError(f"{label} must be a non-negative int.")


def validate_non_negative_finite_number(value: Any, *, label: str) -> None:
    """Raise ValueError unless value is a non-negative finite int or float (excluding bool)."""
    if not is_non_negative_finite_number(value):
        raise ValueError(f"{label} must be a non-negative finite number.")


def stable_hash(obj: Any) -> str:
    """
    Return a 12-char unsalted SHA-256 hex digest for PII scrubbing and call fingerprinting.

    CONTRACT: deterministic, unsalted SHA-256 truncated to 12 hex chars — anti-PII measure for free-text user data,
    NOT a cryptographic commitment (low-entropy values like ``top_k``/``min_price`` are recoverable by enumeration for
    post-mortem diffing; high-entropy secrets are not reversible). Non-JSON-serializable values are converted via
    ``default=str``; falls back to ``repr`` only when ``json.dumps(..., sort_keys=True)`` raises ``TypeError``
    (incomparable dict keys in malformed calls; deterministic within a process, though not across processes for objects
    with address-based ``repr``). Circular references are not caught and raise ``ValueError``.
    """
    try:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        # Fallback to repr is deterministic within a single process
        blob = repr(obj)

    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def strip_reasoning_tags(text: str) -> str:
    """Strip <reasoning>/<think> blocks (including unclosed truncated tags) and whitespace."""
    return RE_REASONING_TAGS.sub('', text).strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Cap plain-text output to ``max_chars`` with a 2/3 head and 1/3 tail around a truncation marker."""
    if max_chars <= 0:
        return ''
    if len(text) <= max_chars:
        return text

    keep = max_chars
    while keep > 0:
        marker = f'…[truncated {len(text) - keep} chars]…'
        if keep + len(marker) <= max_chars:
            head = keep * 2 // 3
            tail = keep - head
            return text[:head] + marker + (text[len(text) - tail:] if tail else '')
        keep = max_chars - len(marker)
    return text[:max_chars]
