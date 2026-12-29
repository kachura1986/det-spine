import functools
import hashlib
import inspect
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, TypeGuard

logger = logging.getLogger(__name__)

RE_REASONING_TAGS = re.compile(r'<(reasoning|think)>.*?(?:</\1>|$)', flags=re.DOTALL)
STABLE_HASH_CHARS: Final[int] = 12
UNKNOWN_TOOL_PLACEHOLDER: Final[str] = '<unknown>'
CONSUMER_TIMED_OUT_ATTR: Final[str] = '_det_spine_consumer_timed_out'


_TYPE_HINTS: dict[str, str] = {
    'int_parsing': 'provide a value of the correct numeric type.',
    'int_type': 'provide a value of the correct numeric type.',
    'float_parsing': 'provide a value of the correct numeric type.',
    'float_type': 'provide a value of the correct numeric type.',
    'finite_number': 'provide a finite number (not NaN or Infinity).',
    'string_type': 'provide a string.',
}

_LIMIT_HINTS: dict[str, tuple[str, str]] = {
    'string_too_short': ('min_length', 'provide a string at least {} characters long.'),
    'string_too_long': ('max_length', 'shorten the string to at most {} characters.'),
    'greater_than_equal': ('ge', 'the value must be greater than or equal to {}.'),
    'less_than_equal': ('le', 'the value must be less than or equal to {}.'),
    'greater_than': ('gt', 'the value must be greater than {}.'),
    'less_than': ('lt', 'the value must be less than {}.'),
}


def _format_single_error(
        error: Mapping[str, Any],
        *,
        root_label: str = 'Arguments',
        schema_label: str = 'argument schema',
) -> str:
    """Format a single Pydantic error dict into an actionable hint for the LLM."""
    location = '.'.join(str(x) for x in error.get('loc', ()))
    field = f"Field '{location}'" if location else root_label
    error_type = error.get('type', '')

    if error_type == 'missing':
        return f"Provide the required field '{location}'."

    if error_type == 'extra_forbidden':
        return f"Field '{location}' is not supported by the schema; remove it."

    if error_type == 'value_error':
        message = str(error.get('msg', 'Invalid value.')).removeprefix('Value error, ').rstrip('.')
        return f"{field}: {message}."

    if error_type in _LIMIT_HINTS:
        ctx_key, template = _LIMIT_HINTS[error_type]
        ctx = error.get('ctx') or {}
        return f"{field}: {template.format(ctx.get(ctx_key))}"

    if error_type in _TYPE_HINTS:
        return f"{field}: {_TYPE_HINTS[error_type]}"

    return f"{field}: the value does not match the {schema_label}."


def validation_hint(
        errors: Sequence[Mapping[str, Any]],
        *,
        root_label: str = 'Arguments',
        schema_label: str = 'argument schema',
        empty_hint: str = 'Correct the arguments according to the tool schema.',
) -> str:
    """
    Convert Pydantic validation errors into a hint for the LLM.

    ``root_label`` / ``schema_label`` / ``empty_hint`` default to tool-argument wording;
    structured-output callers pass answer-oriented labels instead.
    """
    hints = [
        _format_single_error(error, root_label=root_label, schema_label=schema_label)
        for error in errors
    ]

    return '; '.join(hints) or empty_hint


def extract_http_status_code(exc: BaseException, *, include_status_attr: bool = False) -> int | None:
    """Extract an integer HTTP status code from ``exc`` or ``exc.response``, or ``None`` if absent."""
    status = getattr(exc, 'status_code', None)
    if status is None and include_status_attr:
        status = getattr(exc, 'status', None)
    if status is None:
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', None)

    if isinstance(status, int) and not isinstance(status, bool):
        return status

    return None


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
    except Exception:
        logger.debug('Header .get() lookup failed for %r; falling back to .items()', name, exc_info=True)

    try:
        items_fn = getattr(headers, 'items', None)
        if callable(items_fn):
            for key, item in items_fn():
                if isinstance(key, str) and key.lower() == target:
                    return item
    except Exception:
        logger.debug('Header .items() lookup failed for %r', name, exc_info=True)
        return None

    return None


def is_async_callable(fn: Any) -> bool:
    """
    Return True for ``async def`` functions/methods, callable instances with ``async def __call__``,
    and ``functools.partial`` chains wrapping them; rejects classes (``type``) and sync functions returning awaitables.
    """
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

    CONTRACT: deterministic, unsalted SHA-256 truncated to 12 hex chars — anti-PII pseudonymization for free-text
    user data, NOT a cryptographic commitment (see ADR 0002, ``docs/adr/0002-zero-pii-trace-boundary.md``).
    Serializes with ``json.dumps(..., sort_keys=True, ensure_ascii=False, default=str)``; falls back to ``repr``
    only when ``sort_keys=True`` raises ``TypeError`` (incomparable dict keys in malformed calls; deterministic
    within a process, though not across processes for objects with address-based ``repr``). Circular references are
    not caught and raise ``ValueError``.
    """
    try:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        # Fallback to repr is deterministic within a single process
        blob = repr(obj)

    return hashlib.sha256(blob.encode()).hexdigest()[:STABLE_HASH_CHARS]


def strip_reasoning_tags(text: str) -> str:
    """Strip <reasoning>/<think> blocks (including unclosed truncated tags) and whitespace."""
    return RE_REASONING_TAGS.sub('', text).strip()


def truncate_text(text: str, max_chars: int) -> str:
    """
    Cap plain-text output to ``max_chars`` with a 2/3 head and 1/3 tail around a truncation marker.

    Returns ``''`` when ``max_chars <= 0``, and falls back to ``text[:max_chars]`` if ``max_chars`` is too
    small to fit even the truncation marker.
    """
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
