import copy
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel

from .._utils import is_non_empty_str, truncate_text, validate_positive_finite_number, validate_positive_int

_MAX_ERROR_MESSAGE_CHARS: Final[int] = 2_000
_MAX_ERROR_HINT_CHARS: Final[int] = 200

type TemporaryFailureLogLevel = Literal['warning', 'info', 'debug']


class ToolErrorCode(StrEnum):
    VALIDATION = 'validation'
    UNKNOWN_TOOL = 'unknown_tool'
    DOMAIN_REFUSED = 'domain_refused'
    EXECUTION_FAILED = 'execution_failed'
    TEMPORARY_FAILURE = 'temporary_failure'


@dataclass(frozen=True)
class ToolError:
    """
    Structured error payload carried by a failed :class:`ToolResult` or returned directly from a tool.

    CONTRACT: returning a ``ToolError`` directly from a tool is handled by :meth:`ToolRegistry.invoke` via
    ``domain_refusal_result()`` with ``is_user_message=True`` so ``Trace.tool()`` redacts ``message`` to ``None``
    and records only ``error_hash`` / ``error_chars`` (computed after the 2,000-character truncation in
    ``__post_init__``) to preserve PII-minimized tracing (no raw PII). Returning ``ToolErrorCode.UNKNOWN_TOOL`` from
    a tool is forbidden (converted to an internal ``EXECUTION_FAILED`` error). Returning
    ``ToolErrorCode.EXECUTION_FAILED`` logs a ``WARNING`` on every call without ``exc_info``, while
    ``ToolErrorCode.TEMPORARY_FAILURE`` logs at ``temporary_failure_log_level`` (default ``'warning'``,
    configurable via :class:`~det_spine.config.ToolSettings` / :class:`ToolRegistry`) without ``exc_info`` — a
    deliberate operational trade-off to keep flapping upstreams visible in standard logs without ``ERROR``
    tracebacks — and other codes (``DOMAIN_REFUSED``, ``VALIDATION``) log at ``DEBUG``.
    """

    error_code: ToolErrorCode
    message: str
    hint: str = ''
    retryable: bool = False
    retry_after: float | None = None
    is_user_message: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.error_code, ToolErrorCode):
            raise TypeError(f'ToolError error_code must be a ToolErrorCode; got {type(self.error_code).__name__}.')

        if not is_non_empty_str(self.message):
            raise ValueError('ToolError message must be a non-empty string.')

        if not isinstance(self.hint, str):
            raise TypeError(f'ToolError hint must be a str; got {type(self.hint).__name__}.')

        if not isinstance(self.retryable, bool):
            raise TypeError(f'ToolError retryable must be a bool; got {type(self.retryable).__name__}.')

        if self.retry_after is not None:
            if (
                    isinstance(self.retry_after, bool)
                    or not isinstance(self.retry_after, (int, float))
                    or not math.isfinite(self.retry_after)
                    or self.retry_after < 0
            ):
                raise ValueError('ToolError retry_after must be a non-negative finite number or None.')
            object.__setattr__(self, 'retry_after', float(self.retry_after))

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

    CONTRACT: handled by :meth:`ToolRegistry.invoke` via ``domain_refusal_result()`` as a structured
    ``ToolResult(status=ToolStatus.ERROR)`` with ``ToolError.is_user_message=True`` — logged at ``DEBUG`` by
    default (``DOMAIN_REFUSED``, as well as ``VALIDATION``), at ``WARNING`` on every call when ``error_code`` is
    overridden to ``EXECUTION_FAILED``, at ``temporary_failure_log_level`` (default ``'warning'``) when
    overridden to ``TEMPORARY_FAILURE``, and never via ``logger.error`` with a traceback.
    Hashed as ``error_hash`` / ``error_chars`` in JSONL ``Trace.tool()`` records to preserve PII-minimized tracing
    (no raw PII), cached in ``failed_actions`` when ``retryable=False`` (``ToolFailed``), and surfaced via
    ``ModelRetry`` when ``retryable=True``. ``ToolErrorCode.UNKNOWN_TOOL`` is forbidden because it triggers
    unknown-tool name redaction in traces.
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
        if not is_non_empty_str(message):
            raise ValueError('ToolDomainError message must be a non-empty string.')

        if not isinstance(hint, str):
            raise TypeError(f'ToolDomainError hint must be a str; got {type(hint).__name__}.')

        if not isinstance(retryable, bool):
            raise TypeError(f'ToolDomainError retryable must be a bool; got {type(retryable).__name__}.')

        if not isinstance(error_code, ToolErrorCode):
            raise TypeError(f'ToolDomainError error_code must be a ToolErrorCode; got {type(error_code).__name__}.')

        if error_code is ToolErrorCode.UNKNOWN_TOOL:
            raise ValueError('ToolDomainError cannot use ToolErrorCode.UNKNOWN_TOOL.')

        if retry_after is not None:
            if (
                    isinstance(retry_after, bool)
                    or not isinstance(retry_after, (int, float))
                    or not math.isfinite(retry_after)
                    or retry_after < 0
            ):
                raise ValueError('ToolDomainError retry_after must be a non-negative finite number or None.')
            retry_after = float(retry_after)

        super().__init__(message)
        self.message = message
        self.hint = hint
        self.retryable = retryable
        self.error_code = error_code
        self.retry_after = retry_after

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
    Optional tool return wrapper carrying model-facing ``content`` alongside a side-channel
    ``activate_tools`` signal for dynamic deferred toolsets.
    """

    content: Any
    activate_tools: tuple[str, ...] = ()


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

        # __post_init__ enforces that an ERROR result always carries a ToolError
        assert self.error is not None
        return self.error.to_model()


def _is_object_schema(node: Mapping[str, Any]) -> bool:
    """Return True if a JSON Schema node describes an object type."""
    node_type = node.get('type')
    if node_type == 'object':
        return True
    if isinstance(node_type, list) and 'object' in node_type:
        return True
    return 'properties' in node or 'additionalProperties' in node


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

    def _walk(node: Any, path: str) -> None:
        if not isinstance(node, Mapping):
            return

        if _is_object_schema(node):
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

        props = node.get('properties')
        if isinstance(props, Mapping):
            for prop_name, prop_schema in props.items():
                _walk(prop_schema, f'{path}.properties.{prop_name}')

        if 'items' in node:
            _walk(node['items'], f'{path}.items')

        prefix_items = node.get('prefixItems')
        if isinstance(prefix_items, list):
            for idx, item_schema in enumerate(prefix_items):
                _walk(item_schema, f'{path}.prefixItems[{idx}]')

        for combinator in ('anyOf', 'oneOf', 'allOf'):
            branches = node.get(combinator)
            if isinstance(branches, list):
                for idx, branch in enumerate(branches):
                    _walk(branch, f'{path}.{combinator}[{idx}]')

        for defs_key in ('$defs', 'definitions'):
            defs = node.get(defs_key)
            if isinstance(defs, Mapping):
                for def_name, def_schema in defs.items():
                    _walk(def_schema, f'{path}.{defs_key}.{def_name}')

    _walk(schema, '$')


def normalize_strict_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``schema`` with ``required: []`` added to empty strict object nodes."""
    normalized = copy.deepcopy(dict(schema))

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return

        if _is_object_schema(node):
            props = node.get('properties')
            if isinstance(props, Mapping) and not props and 'required' not in node:
                node['required'] = []

        props = node.get('properties')
        if isinstance(props, dict):
            for prop_schema in props.values():
                _walk(prop_schema)

        if 'items' in node:
            _walk(node['items'])

        prefix_items = node.get('prefixItems')
        if isinstance(prefix_items, list):
            for item_schema in prefix_items:
                _walk(item_schema)

        for combinator in ('anyOf', 'oneOf', 'allOf'):
            branches = node.get(combinator)
            if isinstance(branches, list):
                for branch in branches:
                    _walk(branch)

        for defs_key in ('$defs', 'definitions'):
            defs = node.get(defs_key)
            if isinstance(defs, dict):
                for def_schema in defs.values():
                    _walk(def_schema)

    _walk(normalized)
    return normalized


@dataclass(frozen=True)
class Tool:
    """
    A single tool exposed to the agent.

    CONTRACT: four practical integration risks:

    - If ``fn`` returns ``str`` (including manually serialized JSON), exceeding the output limit applies text truncation
      via ``truncate_text`` with a ``…[truncated N chars]…`` marker, which breaks JSON validity; for structured JSON
      truncation (``truncate_for_model``) ``fn`` must return ``dict`` or ``list``.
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
