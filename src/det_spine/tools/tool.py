import copy
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel

from .._utils import (
    is_non_empty_str,
    truncate_text,
    validate_non_negative_finite_number,
    validate_positive_finite_number,
    validate_positive_int,
)

_MAX_ERROR_MESSAGE_CHARS: Final[int] = 2_000
_MAX_ERROR_HINT_CHARS: Final[int] = 200

type TemporaryFailureLogLevel = Literal['warning', 'info', 'debug']


class ToolErrorCode(StrEnum):
    VALIDATION = 'validation'
    UNKNOWN_TOOL = 'unknown_tool'
    DOMAIN_REFUSED = 'domain_refused'
    EXECUTION_FAILED = 'execution_failed'
    TEMPORARY_FAILURE = 'temporary_failure'


def _validate_tool_error_fields(
        *,
        owner: str,
        error_code: Any,
        message: Any,
        hint: Any,
        retryable: Any,
        retry_after: Any,
        forbid_unknown_tool: bool = False,
) -> float | None:
    """Validate shared error fields for :class:`ToolError` and :class:`ToolDomainError`, normalizing ``retry_after``."""
    if not isinstance(error_code, ToolErrorCode):
        raise TypeError(f'{owner} error_code must be a ToolErrorCode; got {type(error_code).__name__}.')

    if forbid_unknown_tool and error_code is ToolErrorCode.UNKNOWN_TOOL:
        raise ValueError(f'{owner} cannot use ToolErrorCode.UNKNOWN_TOOL.')

    if not is_non_empty_str(message):
        raise ValueError(f'{owner} message must be a non-empty string.')

    if not isinstance(hint, str):
        raise TypeError(f'{owner} hint must be a str; got {type(hint).__name__}.')

    if not isinstance(retryable, bool):
        raise TypeError(f'{owner} retryable must be a bool; got {type(retryable).__name__}.')

    if retry_after is None:
        return None

    validate_non_negative_finite_number(retry_after, label=f'{owner} retry_after')
    return float(retry_after)


@dataclass(frozen=True)
class ToolError:
    """
    Structured error payload carried by a failed :class:`ToolResult` or returned directly from a tool.

    CONTRACT: validates field types and bounds in ``__post_init__`` (normalizing ``retry_after`` to ``float``),
    truncates ``message`` to 2,000 characters and ``hint`` to 200 characters, and automatically sets
    ``is_user_message=True`` for ``ToolErrorCode.DOMAIN_REFUSED``. Returning a ``ToolError`` directly from a tool
    is handled by :meth:`~det_spine.tools.registry.ToolRegistry.invoke` via
    :func:`~det_spine.tools.errors.domain_refusal_result` (which defines the logging matrix and forces
    ``is_user_message=True``); returning ``ToolErrorCode.UNKNOWN_TOOL`` from a tool is forbidden and converted
    to an internal ``EXECUTION_FAILED`` error.
    """

    error_code: ToolErrorCode
    message: str
    hint: str = ''
    retryable: bool = False
    retry_after: float | None = None
    is_user_message: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        normalized_retry_after = _validate_tool_error_fields(
            owner='ToolError',
            error_code=self.error_code,
            message=self.message,
            hint=self.hint,
            retryable=self.retryable,
            retry_after=self.retry_after,
        )
        if normalized_retry_after is not None:
            object.__setattr__(self, 'retry_after', normalized_retry_after)

        if not isinstance(self.is_user_message, bool):
            raise TypeError(f'is_user_message must be a bool; got {type(self.is_user_message).__name__}.')

        if len(self.message) > _MAX_ERROR_MESSAGE_CHARS:
            object.__setattr__(self, 'message', truncate_text(self.message, _MAX_ERROR_MESSAGE_CHARS))

        if len(self.hint) > _MAX_ERROR_HINT_CHARS:
            object.__setattr__(self, 'hint', self.hint[: _MAX_ERROR_HINT_CHARS - 3] + '...')

        # DOMAIN_REFUSED always originates from domain/tool code, so fail-closed to hashed tracing
        if self.error_code is ToolErrorCode.DOMAIN_REFUSED and not self.is_user_message:
            object.__setattr__(self, 'is_user_message', True)

    def to_model(self) -> str:
        """Format the error message for the LLM."""
        text = f'ERROR {self.error_code.value}. {self.message}.'

        if self.hint.strip():
            text += f' Hint: {self.hint}.'

        if self.retry_after is not None:
            text += f' Retry after {self.retry_after:.1f} sec.'

        if self.retryable:
            text += ' Retry is possible.'
        else:
            text += ' Retrying with the same arguments will not help.'

        return text


class ToolDomainError(Exception):
    """
    Controlled business or domain refusal raised (or returned) from a tool implementation.

    CONTRACT: validates fields at construction and forbids ``ToolErrorCode.UNKNOWN_TOOL`` (which is reserved for
    unregistered tool redaction). Converted to a user-sourced :class:`ToolError` via :meth:`to_tool_error` and
    handled by :meth:`~det_spine.tools.registry.ToolRegistry.invoke` through
    :func:`~det_spine.tools.errors.domain_refusal_result` (see its docstring for the logging matrix, and
    :func:`~det_spine.runtime.toolset.build_registry_toolset` for retry/caching routing).
    """

    def __init__(
            self,
            message: str,
            *,
            hint: str = '',
            retryable: bool = False,
            error_code: ToolErrorCode = ToolErrorCode.DOMAIN_REFUSED,
            retry_after: float | None = None,
    ) -> None:
        normalized_retry_after = _validate_tool_error_fields(
            owner='ToolDomainError',
            error_code=error_code,
            message=message,
            hint=hint,
            retryable=retryable,
            retry_after=retry_after,
            forbid_unknown_tool=True,
        )

        super().__init__(message)
        self.message = message
        self.hint = hint
        self.retryable = retryable
        self.error_code = error_code
        self.retry_after = normalized_retry_after

    def to_tool_error(self) -> ToolError:
        """Convert this exception into a user-sourced :class:`ToolError`."""
        return ToolError(
            error_code=self.error_code,
            message=self.message,
            hint=self.hint,
            retryable=self.retryable,
            retry_after=self.retry_after,
            is_user_message=True,
        )


class ToolStatus(StrEnum):
    OK = 'ok'
    ERROR = 'error'


@dataclass(frozen=True)
class ToolOutput:
    """
    Optional tool return wrapper carrying model-facing ``content`` alongside a side-channel ``activate_tools`` signal
    for dynamic deferred toolsets.

    CONTRACT: validates ``activate_tools`` fail-fast in ``__post_init__`` — rejects ``str``, ``bytes``, ``bytearray``,
    ``memoryview``, ``Mapping``, and non-iterable objects with ``TypeError``, rejects non-string elements with
    ``TypeError`` and empty/whitespace-only strings with ``ValueError``, and normalizes any other valid iterable of
    non-empty strings (e.g. ``list[str]``) into a ``tuple[str, ...]``.
    """

    content: Any
    activate_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        raw: Any = self.activate_tools
        if isinstance(raw, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(raw, Iterable):
            raise TypeError(
                'ToolOutput.activate_tools must be an iterable of non-empty strings '
                f'(not str, bytes-like, or Mapping); got {type(raw).__name__}.'
            )

        normalized: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise TypeError(
                    f'ToolOutput.activate_tools items must be non-empty strings; got {type(item).__name__}.'
                )
            if not is_non_empty_str(item):
                raise ValueError('ToolOutput.activate_tools items must be non-empty strings.')
            normalized.append(item)

        if type(raw) is not tuple:
            object.__setattr__(self, 'activate_tools', tuple(normalized))


@dataclass(frozen=True)
class ToolResult:
    status: ToolStatus
    content: str = ''
    error: ToolError | None = None
    truncated: bool = False
    # Key names for tracing; already redacted by ToolRegistry.invoke. Empty on validation errors and unknown tools
    args_keys: tuple[str, ...] = field(default_factory=tuple)
    # Tool names requested for activation by a ToolOutput return; scoped by the runtime against activatable_tools
    activated_tools: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.status, ToolStatus):
            raise TypeError("'status' must be a ToolStatus.")

        if self.status is ToolStatus.OK and self.error is not None:
            raise ValueError('Successful ToolResult must not contain an error.')

        if self.status is ToolStatus.ERROR and self.error is None:
            raise ValueError('Failed ToolResult must contain an error.')

    @property
    def retryable(self) -> bool:
        return self.error is not None and self.error.retryable

    def to_model(self) -> str:
        """Convert the tool result into text that can be sent to the model."""
        if self.status is ToolStatus.OK:
            # Truncation is already signaled in-band: non-string outputs get `_truncated` / `_truncated_fields`
            # via `truncate_for_model()`, while string outputs get `…[truncated N chars]…` via `truncate_text()`.
            # Adding another text suffix here would corrupt JSON payloads
            return self.content

        assert self.error is not None
        return self.error.to_model()


def _is_object_schema(node: Mapping[str, Any]) -> bool:
    """Return True if a JSON Schema node describes an object type."""
    node_type = node.get('type')
    if node_type == 'object':
        return True
    if isinstance(node_type, list) and 'object' in node_type:
        return True
    # Catch implicit JSON Schema object nodes where "type": "object" is omitted
    return 'properties' in node or 'additionalProperties' in node


def _walk_json_schema(node: Any, visit: Callable[[Mapping[str, Any], str], None], *, path: str = '$') -> None:
    """Recursively traverse JSON Schema nodes, invoking ``visit(node, path)`` on each mapping node."""
    if not isinstance(node, Mapping):
        return

    visit(node, path)

    props = node.get('properties')
    if isinstance(props, Mapping):
        for prop_name, prop_schema in props.items():
            _walk_json_schema(prop_schema, visit, path=f'{path}.properties.{prop_name}')

    if 'items' in node:
        _walk_json_schema(node['items'], visit, path=f'{path}.items')

    prefix_items = node.get('prefixItems')
    if isinstance(prefix_items, list):
        for idx, item_schema in enumerate(prefix_items):
            _walk_json_schema(item_schema, visit, path=f'{path}.prefixItems[{idx}]')

    for combinator in ('anyOf', 'oneOf', 'allOf'):
        branches = node.get(combinator)
        if isinstance(branches, list):
            for idx, branch in enumerate(branches):
                _walk_json_schema(branch, visit, path=f'{path}.{combinator}[{idx}]')

    for defs_key in ('$defs', 'definitions'):
        defs = node.get(defs_key)
        if isinstance(defs, Mapping):
            for def_name, def_schema in defs.items():
                _walk_json_schema(def_schema, visit, path=f'{path}.{defs_key}.{def_name}')


def validate_strict_json_schema(schema: Mapping[str, Any], *, tool_name: str) -> None:
    """
    Validate that ``schema`` satisfies OpenAI Structured Outputs strict-mode JSON Schema constraints.

    CONTRACT: recursively inspects the root schema, ``properties``, ``items``, ``prefixItems``, ``anyOf`` / ``oneOf`` /
    ``allOf``, and ``$defs``/``definitions``. Every object node must declare ``additionalProperties: false`` (use
    ``ConfigDict(extra='forbid')`` and avoid free-form ``dict`` fields) and list all ``properties`` keys in ``required``
    (remove default values or declare required nullable fields ``T | None`` without defaults).

    Raises:
        ValueError: If any object node violates OpenAI strict-mode schema requirements.
    """

    def _check_node(node: Mapping[str, Any], path: str) -> None:
        if not _is_object_schema(node):
            return

        if node.get('additionalProperties') is not False:
            raise ValueError(
                f"Tool '{tool_name}' has strict=True, but schema at '{path}' does not set "
                "additionalProperties=false (add ConfigDict(extra='forbid') and avoid free-form dict fields)."
            )

        props = node.get('properties')
        if isinstance(props, Mapping) and props:
            raw_required = node.get('required')
            required_set = set(raw_required) if isinstance(raw_required, list) else set()
            missing = sorted(set(props) - required_set)
            if missing:
                raise ValueError(
                    f"Tool '{tool_name}' has strict=True, but schema at '{path}' has optional properties "
                    f"not listed in 'required': {missing} (remove default values or use required nullable fields)."
                )

    _walk_json_schema(schema, _check_node)


def normalize_strict_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``schema`` with ``required: []`` added to empty strict object nodes."""
    normalized = copy.deepcopy(dict(schema))

    def _normalize_node(node: Mapping[str, Any], _path: str) -> None:
        if isinstance(node, dict) and _is_object_schema(node):
            props = node.get('properties')
            if isinstance(props, Mapping) and not props and 'required' not in node:
                node['required'] = []

    _walk_json_schema(normalized, _normalize_node)
    return normalized


@dataclass(frozen=True)
class Tool:
    """
    A single tool exposed to the agent.

    CONTRACT: validates field invariants fail-fast at construction — ``name`` (non-empty ``str``), ``description``
    (``str``; empty string allowed), ``args_model`` (``BaseModel`` subclass), ``truncate`` / ``concurrency_safe`` /
    ``takes_context`` (``bool``), ``strict`` (``bool | None``), optional positive ``max_output_chars`` /
    ``timeout_seconds``, and strict JSON Schema when ``strict=True`` (async-callability of ``fn`` is enforced lazily
    by :class:`~det_spine.tools.registry.ToolRegistry` upon registration).

    Practical integration risks:

    - If ``fn`` returns ``str`` (including manually serialized JSON), exceeding the output limit applies text truncation
      via ``truncate_text`` with a ``…[truncated N chars]…`` marker, which breaks JSON validity; for structured JSON
      truncation (``truncate_for_model``) in :meth:`~det_spine.tools.registry.ToolRegistry.invoke`, ``fn`` should
      return a non-string structured object (``dict``, ``list``, Pydantic model, dataclass, etc., after unpacking
      :class:`ToolOutput`). During history trimming to ``per_tool_msg_limit`` before each model request, both raw
      ``dict`` / ``list`` payloads and serialized JSON object/array strings are truncated structurally via
      ``truncate_for_model``.
    - ``args_model`` should use ``ConfigDict(extra='forbid')``: with the default ``extra='ignore'``
      extra fields are silently dropped, while ``extra='allow'`` forwards them into ``fn(**args)`` and
      causes an unrecoverable ``EXECUTION_FAILED`` unless ``fn`` accepts ``**kwargs``.
    - ``model_dump()`` is called without ``by_alias=True``, so ``fn(**args)`` receives Python field
      names, not their aliases.
    - Setting ``strict=True`` enables provider strict JSON Schema enforcement (e.g. OpenAI Structured Outputs),
      which requires ``ConfigDict(extra='forbid')`` (``additionalProperties: false``) on every object schema and
      forbids optional fields omitted from ``required`` (validated fail-fast at construction).
    """

    name: str
    description: str
    fn: Callable[..., Awaitable[Any]]
    args_model: type[BaseModel]
    truncate: bool = True
    max_output_chars: int | None = None
    timeout_seconds: float | None = None
    concurrency_safe: bool = False
    takes_context: bool = False
    strict: bool | None = None

    def __post_init__(self) -> None:
        if not is_non_empty_str(self.name):
            raise ValueError('Tool name must be a non-empty string.')

        if not isinstance(self.description, str):
            raise TypeError(
                f"Tool '{self.name}': description must be a str; got {type(self.description).__name__}."
            )

        if not (isinstance(self.args_model, type) and issubclass(self.args_model, BaseModel)):
            raise TypeError(
                f"Tool '{self.name}': args_model must be a Pydantic BaseModel subclass; got {self.args_model!r}."
            )

        if not isinstance(self.truncate, bool):
            raise TypeError(
                f"Tool '{self.name}': truncate must be a bool; got {type(self.truncate).__name__}."
            )

        if not isinstance(self.concurrency_safe, bool):
            raise TypeError(
                f"Tool '{self.name}': concurrency_safe must be a bool; got {type(self.concurrency_safe).__name__}."
            )

        if not isinstance(self.takes_context, bool):
            raise TypeError(
                f"Tool '{self.name}': takes_context must be a bool; got {type(self.takes_context).__name__}."
            )

        if self.strict is not None and not isinstance(self.strict, bool):
            raise TypeError(
                f"Tool '{self.name}': strict must be a bool or None; got {type(self.strict).__name__}."
            )

        if self.max_output_chars is not None:
            validate_positive_int(self.max_output_chars, label=f"Tool '{self.name}': max_output_chars")

        if self.timeout_seconds is not None:
            validate_positive_finite_number(self.timeout_seconds, label=f"Tool '{self.name}': timeout_seconds")

        if self.strict is True:
            validate_strict_json_schema(self.parameters, tool_name=self.name)

    @property
    def parameters(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()


def measure_tool_schema_chars(
        *,
        name: str,
        description: str | None,
        parameters_json_schema: Mapping[str, Any],
        strict: bool | None,
) -> int:
    """
    Return the compact JSON character weight of a single prepared tool definition.

    INTERNAL: cross-layer helper shared between pre-flight schema estimation and runtime
    ``InstrumentedModel``; intentionally omitted from ``det_spine.tools.__all__`` and
    ``det_spine.__all__``. Normalizes empty ``description=''`` to ``None`` so pre-flight
    measurements stay byte-identical to PydanticAI ``ToolDefinition`` instances.
    """
    payload = {
        'name': name,
        'description': description or None,
        'parameters_json_schema': parameters_json_schema,
        'strict': strict,
    }
    try:
        return len(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), default=str))
    except (TypeError, ValueError):
        return len(repr(payload))


def estimate_tool_schema_chars(tool: Tool) -> int:
    """
    Return the serialized character weight of ``tool`` using runtime schema normalization.

    INTERNAL: prepares ``tool.parameters`` via :func:`normalize_strict_json_schema` when
    ``tool.strict is True`` (matching ``_make_tool_prepare()`` in ``det_spine.runtime.toolset``)
    and delegates to :func:`measure_tool_schema_chars`; intentionally omitted from
    ``det_spine.tools.__all__`` and ``det_spine.__all__``.

    Raises:
        TypeError: If ``tool`` is not a :class:`Tool` instance.
    """
    if not isinstance(tool, Tool):
        raise TypeError(f'tool must be a Tool instance; got {type(tool).__name__}.')

    prepared_schema = (
        normalize_strict_json_schema(tool.parameters)
        if tool.strict is True
        else dict(tool.parameters)
    )
    return measure_tool_schema_chars(
        name=tool.name,
        description=tool.description,
        parameters_json_schema=prepared_schema,
        strict=tool.strict,
    )
