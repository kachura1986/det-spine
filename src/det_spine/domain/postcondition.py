import asyncio
import inspect
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from typing import Any, Literal, cast

from pydantic import BaseModel, PydanticUndefinedAnnotation, PydanticUserError, ValidationError

from .._utils import (
    is_async_callable,
    is_non_empty_str,
    validate_positive_finite_number,
    validation_hint,
)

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


_JSON_FENCE_OPEN_RE = re.compile(r'^```(?:json)?(?:[ \t]*\r?\n|[ \t]+)', re.IGNORECASE)


def _unwrap_single_json_fence(text: str) -> str:
    """
    Strip exactly one outer ```json / ``` fence when it wraps the whole text.

    CONTRACT: fail-closed — returns the stripped text unchanged unless it starts with a bare ``` or
    ```json opening fence (case-insensitive) followed by a newline or inline whitespace and ends with a
    closing ``` fence with no other ``` sequence inside the body. Never extracts ``{...}`` from
    surrounding prose.
    """
    stripped = text.strip()
    if not (stripped.startswith('```') and stripped.endswith('```')):
        return stripped
    if stripped.startswith('````') or stripped.endswith('````'):
        return stripped

    match = _JSON_FENCE_OPEN_RE.match(stripped)
    if match is None:
        return stripped

    body = stripped[match.end():]
    closing = body.rfind('```')
    if closing == -1:
        return stripped

    inner = body[:closing]
    if '```' in inner:
        return stripped

    return inner.strip()


def _reject_unordered_set_schemas(core_schema: Any, *, label: str) -> None:
    """
    Recursively reject ``set`` / ``frozenset`` fields in a Pydantic core schema.

    CONTRACT: set iteration order depends on ``PYTHONHASHSEED``, which would make canonical JSON
    output and ``window_hash`` non-deterministic; fails fast with ``ValueError``. Skips ``metadata``,
    ``config``, ``cls``, and ``function`` mapping keys (user-supplied ``json_schema_extra`` metadata
    must not trigger false rejections) and guards against reference cycles via visited sets.
    ``default`` is also skipped so user-supplied default values are not inspected.
    """
    visited_nodes: set[int] = set()
    visited_models: set[type[BaseModel]] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            node_id = id(node)
            if node_id in visited_nodes:
                return
            visited_nodes.add(node_id)

            node_type = node.get('type')
            if node_type in ('set', 'frozenset'):
                raise ValueError(
                    f"{label} must not contain set or frozenset fields "
                    "(non-deterministic JSON ordering)."
                )

            if node_type == 'model':
                cls = node.get('cls')
                if (
                        isinstance(cls, type)
                        and issubclass(cls, BaseModel)
                        and cls not in visited_models
                ):
                    visited_models.add(cls)
                    nested = getattr(cls, '__pydantic_core_schema__', None)
                    if isinstance(nested, Mapping):
                        _walk(nested)

            for key, value in node.items():
                if key in ('metadata', 'config', 'cls', 'function', 'default'):
                    continue
                _walk(value)
        elif isinstance(node, (list, tuple)):
            node_id = id(node)
            if node_id in visited_nodes:
                return
            visited_nodes.add(node_id)
            for item in node:
                _walk(item)

    _walk(core_schema)


def _resolve_json_schema_root(json_schema: Any) -> Any:
    """
    Follow top-level ``#/$defs/...`` ``$ref`` chains and return the resolved root node.

    CONTRACT: ``$defs`` is read once from the document root so multi-step references
    (e.g. ``RootModel[RecursiveNode]``) keep resolving after the first hop.
    """
    root_node = json_schema
    defs = json_schema.get('$defs') if isinstance(json_schema, dict) else None
    seen_refs: set[str] = set()
    while isinstance(root_node, dict):
        ref = root_node.get('$ref')
        if not (isinstance(ref, str) and ref.startswith('#/$defs/') and ref not in seen_refs):
            break
        seen_refs.add(ref)
        def_name = ref[len('#/$defs/'):]
        if not (isinstance(defs, dict) and isinstance(defs.get(def_name), dict)):
            break
        root_node = defs[def_name]
    return root_node


def validate_output_schema(schema: Any, *, name: str | None = None) -> type[BaseModel]:
    """
    Validate a Pydantic ``BaseModel`` subclass as a structured-output schema fail-fast.

    CONTRACT:
    - ``schema`` must be a ``type`` subclassing :class:`pydantic.BaseModel` (``TypeError`` otherwise);
      the bare :class:`BaseModel` class itself is rejected with ``ValueError``.
    - The JSON Schema root must resolve to an object (``type == 'object'``) in both validation and serialization modes
      (the latter rejects custom ``@model_serializer`` returning non-objects); a top-level ``$ref`` into ``$defs``
      (produced by recursive models) is resolved first. ``RootModel[list[...]]``, scalar, and union roots are rejected
      with ``ValueError`` so :attr:`AgentResult.data` is always a dict.
    - The Pydantic core schema is traversed recursively and any ``set`` / ``frozenset`` field is rejected
      with ``ValueError`` (non-deterministic JSON ordering would break canonicalization and ``window_hash``).

    Args:
        schema: Candidate output schema class.
        name: Optional catalog/rule name used in error messages.

    Returns:
        ``schema`` unchanged when valid.

    Raises:
        TypeError: If ``schema`` is not a ``BaseModel`` subclass.
        ValueError: If ``name`` is blank, JSON Schema generation fails, the root is not an object,
            or the schema contains ``set`` / ``frozenset`` fields.
    """
    if name is not None and not is_non_empty_str(name):
        raise ValueError('output_schema_name must be a non-empty string when provided.')

    label = f"output_schema '{name}'" if name is not None else 'output_schema'

    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise TypeError(f"{label} must be a Pydantic BaseModel subclass; got {schema!r}.")

    if schema is BaseModel:
        raise ValueError(f'{label} must be a concrete BaseModel subclass, not BaseModel itself.')

    try:
        json_schema = schema.model_json_schema()
        serialization_schema = schema.model_json_schema(mode='serialization')
    except (PydanticUserError, PydanticUndefinedAnnotation) as exc:
        raise ValueError(f"{label} cannot generate a valid JSON Schema: {exc}") from exc

    root_node = _resolve_json_schema_root(json_schema)
    if not isinstance(root_node, dict) or root_node.get('type') != 'object':
        got = root_node.get('type') if isinstance(root_node, dict) else None
        raise ValueError(
            f"{label} must have an object JSON Schema root (got type={got!r}); "
            "RootModel[list[...]] and scalar/union roots are not supported."
        )

    ser_root = _resolve_json_schema_root(serialization_schema)
    if not isinstance(ser_root, dict) or ser_root.get('type') != 'object':
        got = ser_root.get('type') if isinstance(ser_root, dict) else None
        raise ValueError(
            f"{label} must serialize to an object JSON Schema root (got type={got!r}); "
            "a custom @model_serializer returning a non-object value is not supported."
        )

    core_schema = getattr(schema, '__pydantic_core_schema__', None)
    if not isinstance(core_schema, Mapping):
        raise ValueError(f"{label} does not expose a Pydantic core schema.")

    try:
        _reject_unordered_set_schemas(core_schema, label=label)
    except PydanticUserError as exc:
        raise ValueError(f"{label} cannot be inspected: {exc}") from exc

    return schema


def _contains_non_finite_number(value: Any, *, _visited: set[int] | None = None) -> bool:
    """
    Recursively detect non-finite ``float`` / ``Decimal`` values in parsed model data.

    CONTRACT: walks ``BaseModel`` instances (``model_fields``, ``model_computed_fields``, and
    ``model_extra``), dataclass instances, ``Mapping`` (both keys and values), ``list``, and
    ``tuple``; reference cycles are guarded by an ``id()`` visited set.
    """
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    if isinstance(value, BaseModel):
        if _visited is None:
            _visited = set()
        value_id = id(value)
        if value_id in _visited:
            return False
        _visited.add(value_id)
        model_cls = type(value)
        for field_name in model_cls.model_fields:
            if _contains_non_finite_number(getattr(value, field_name, None), _visited=_visited):
                return True
        for computed_name in model_cls.model_computed_fields:
            if _contains_non_finite_number(getattr(value, computed_name, None), _visited=_visited):
                return True
        extra = value.model_extra
        if isinstance(extra, Mapping) and _contains_non_finite_number(extra, _visited=_visited):
            return True
        return False
    if is_dataclass(value) and not isinstance(value, type):
        if _visited is None:
            _visited = set()
        value_id = id(value)
        if value_id in _visited:
            return False
        _visited.add(value_id)
        for dc_field in fields(value):
            if _contains_non_finite_number(getattr(value, dc_field.name, None), _visited=_visited):
                return True
        return False
    if isinstance(value, Mapping):
        if _visited is None:
            _visited = set()
        value_id = id(value)
        if value_id in _visited:
            return False
        _visited.add(value_id)
        return any(
            _contains_non_finite_number(key, _visited=_visited)
            or _contains_non_finite_number(item, _visited=_visited)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        if _visited is None:
            _visited = set()
        value_id = id(value)
        if value_id in _visited:
            return False
        _visited.add(value_id)
        return any(_contains_non_finite_number(item, _visited=_visited) for item in value)
    return False


def parse_structured_json(
        cleaned_text: str,
        schema: type[BaseModel],
) -> tuple[Literal[True], dict[str, Any], str] | tuple[Literal[False], str]:
    """
    Fail-closed parse of a model answer into a canonical JSON object for ``schema``.

    CONTRACT: accepts text already stripped of reasoning tags; removes at most one outer
    ```` ```json ```` / ```` ``` ```` fence only when it wraps the entire text (no prose extraction). On success returns
    ``(True, canonical_data, canonical_json)`` where ``canonical_data`` is ``model_dump(mode='json')`` and
    ``canonical_json`` is ``json.dumps(..., sort_keys=True, ensure_ascii=False)``. On failure returns ``(False, hint)``
    with an actionable hint built via :func:`~det_spine._utils.validation_hint`.
    """
    candidate = _unwrap_single_json_fence(cleaned_text)

    try:
        parsed = schema.model_validate_json(candidate)
    except ValidationError as exc:
        errors = exc.errors()
        hint = validation_hint(
            errors,
            root_label='Answer',
            schema_label='output schema',
            empty_hint='Return a single JSON object matching the output schema.',
        )
        if any(err.get('type') == 'json_invalid' for err in errors):
            return (
                False,
                'Return a single valid JSON object without surrounding prose or markdown fences. '
                f'{hint}',
            )
        return False, hint

    if _contains_non_finite_number(parsed):
        return False, 'Answer must not contain NaN or Infinity numeric values.'

    canonical_data = parsed.model_dump(mode='json')
    if not isinstance(canonical_data, dict):
        return False, 'Output JSON root must be an object.'

    try:
        canonical_json = json.dumps(canonical_data, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except ValueError:
        return False, 'Answer must not contain NaN or Infinity numeric values.'

    return True, canonical_data, canonical_json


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
