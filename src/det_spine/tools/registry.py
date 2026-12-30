import asyncio
import inspect
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any, Final

from pydantic import ValidationError

from .._utils import (
    is_async_callable,
    is_non_empty_str,
    stable_hash,
    truncate_text,
    validate_positive_finite_number,
    validate_positive_int,
)
from .context import ToolContext
from .errors import (
    _resolve_temporary_failure_log_level,
    domain_refusal_result,
    handle_execution_exception,
    unknown_tool_result,
    validation_error_result,
    validation_hint,
)
from .tool import (
    TemporaryFailureLogLevel,
    Tool,
    ToolDomainError,
    ToolError,
    ToolErrorCode,
    ToolOutput,
    ToolResult,
    ToolStatus,
)
from .truncation import truncate_for_model

# Absolute memory safety ceiling applied to every tool output, even when truncate=False
_HARD_MAX_OUTPUT_CHARS: Final[int] = 500_000


def _attach_args_keys(res: ToolResult, keys: tuple[str, ...]) -> ToolResult:
    """
    Attach redacted schema field names to post-validation error results for tracing.
    Every error path in `invoke()` that has validated arguments MUST go through this helper — a bare
    `return` would emit empty `args_keys` and break the no-raw-names trace guarantee.
    """
    return replace(res, args_keys=keys)


class ToolRegistry:
    """Registry of tools available to the agent."""

    def __init__(
            self,
            tools: Iterable[Tool],
            default_timeout_seconds: float | None = None,
            max_output_chars: int | None = None,
            *,
            temporary_failure_log_level: TemporaryFailureLogLevel = 'warning',
    ) -> None:
        """
        Initialize the registry with the given tools.

        CONTRACT: validates fail-fast — positive `default_timeout_seconds`/`max_output_chars` when
        provided (`None` only for an empty registry), every item a `Tool` with async-callable `fn`
        (a sync tool would bypass timeout and run budget), and unique names. Per-tool field checks are
        enforced by `Tool` `__post_init__`.
        """
        if default_timeout_seconds is not None:
            validate_positive_finite_number(default_timeout_seconds, label="default_timeout_seconds")
        if max_output_chars is not None:
            validate_positive_int(max_output_chars, label="max_output_chars")
        _resolve_temporary_failure_log_level(temporary_failure_log_level)

        self._default_timeout_seconds = default_timeout_seconds
        self._max_output_chars = max_output_chars
        self._temporary_failure_log_level: TemporaryFailureLogLevel = temporary_failure_log_level
        self._tools: dict[str, Tool] = {}

        for tool in tools:
            if not isinstance(tool, Tool):
                raise TypeError(f"tools items must be Tool instances; got {type(tool).__name__}.")

            if not is_async_callable(tool.fn):
                raise TypeError(f"tool '{tool.name}' must be an async callable; got {type(tool.fn).__name__}.")

            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: '{tool.name}'.")

            self._tools[tool.name] = tool

        if self._tools:
            if default_timeout_seconds is None:
                raise ValueError("default_timeout_seconds is required when tools are registered.")
            if max_output_chars is None:
                raise ValueError("max_output_chars is required when tools are registered.")

    @staticmethod
    def fingerprint(call: Any) -> str:
        """
        Return a stable fingerprint of the tool name and raw arguments; used to detect repeated identical calls.
        Hashes raw `call` inputs before Pydantic validation; tolerates malformed shapes so calls with valid
        `id`/`name` envelopes still reach `invoke()` as structured `VALIDATION` results.
        """
        if isinstance(call, Mapping):
            raw_payload: dict[str, Any] = {
                'n': call.get('name'),
                'a': call.get('arguments', {}),
            }
        else:
            raw_payload = {'raw': call}

        return stable_hash(raw_payload)

    async def invoke(
            self,
            call: Any,
            *,
            timeout: float | None = None,
            truncate: bool | None = None,
            context: ToolContext | None = None,
    ) -> ToolResult:
        """
        Execute a tool call and convert failures into `ToolResult` errors.

        CONTRACT: standard `Exception` failures become structured errors; `asyncio.CancelledError` and
        other `BaseException` subclasses plus caller contract violations (`TypeError`, `ValueError`,
        `RuntimeError`) propagate intentionally. `_HARD_MAX_OUTPUT_CHARS` is always enforced even when
        `truncate=False`; a `ToolOutput` return forwards `activate_tools` to
        `ToolResult.activated_tools`. See `docs/manual.md#output-truncation-contract`.
        """
        if truncate is not None and not isinstance(truncate, bool):
            raise TypeError(f'truncate must be a bool or None; got {type(truncate).__name__}.')

        if not isinstance(call, Mapping):
            return validation_error_result(
                "Invalid tool call structure.",
                "Provide a mapping with 'name' and 'arguments' fields.",
            )

        name = call.get('name')
        if not is_non_empty_str(name):
            return validation_error_result(
                "Invalid tool name.",
                "Provide a non-empty string in the 'name' field.",
            )

        if 'arguments' not in call:
            return validation_error_result(
                "Tool arguments are missing.",
                "Provide 'arguments' as an object, even if it is empty.",
            )

        args = call['arguments']
        if not isinstance(args, dict):
            return validation_error_result(
                "Invalid tool arguments structure.",
                "The 'arguments' field must be an object with named fields.",
            )

        tool = self._tools.get(name)

        if tool is None:
            available = ', '.join(sorted(self._tools))

            return unknown_tool_result(name, available)

        try:
            validated = tool.args_model.model_validate(args)
            args = validated.model_dump()
        except ValidationError as exc:
            return validation_error_result(
                'Invalid tool arguments.',
                validation_hint(exc.errors()),
            )

        # CONTRACT: intersect with `model_fields` so `extra='allow'` keys never leak into traces;
        # `model_dump()` omits `by_alias=True` (see `Tool`) so keys match `model_fields`
        safe_keys = tuple(sorted(set(args) & set(tool.args_model.model_fields)))

        if tool.takes_context and context is None:
            raise ValueError(
                f"Tool '{name}' requires a ToolContext (takes_context=True), but context=None was passed."
            )

        try:
            out = tool.fn(context, **args) if tool.takes_context else tool.fn(**args)
        except Exception as exc:  # noqa: BLE001
            return _attach_args_keys(
                handle_execution_exception(
                    name,
                    exc,
                    temporary_failure_log_level=self._temporary_failure_log_level,
                ),
                safe_keys,
            )

        # Registry guarantees fn is async (see __init__). This is an invariant check, not a fallback
        if not inspect.isawaitable(out):
            raise TypeError(f"Tool '{name}' returned a non-awaitable; async callable expected.")

        per_tool_cap = tool.timeout_seconds if tool.timeout_seconds is not None else self._default_timeout_seconds
        if per_tool_cap is None:
            raise RuntimeError("default_timeout_seconds is not configured.")
        # CONTRACT: both bounds apply — caller's `timeout` (typically budget.remaining_seconds()) and the
        # per-tool ceiling. The per-tool ceiling is authoritative: a tool declared with timeout_seconds=0.05
        # must not run for 300s just because the run budget allowed it
        effective = min(per_tool_cap, timeout) if timeout is not None else per_tool_cap

        try:
            out = await asyncio.wait_for(out, timeout=effective)
        except Exception as exc:  # noqa: BLE001
            return _attach_args_keys(
                handle_execution_exception(
                    name,
                    exc,
                    temporary_failure_log_level=self._temporary_failure_log_level,
                ),
                safe_keys,
            )

        if isinstance(out, ToolDomainError):
            return _attach_args_keys(
                domain_refusal_result(
                    name,
                    out,
                    temporary_failure_log_level=self._temporary_failure_log_level,
                ),
                safe_keys,
            )

        if isinstance(out, ToolError):
            if out.error_code is ToolErrorCode.UNKNOWN_TOOL:
                return _attach_args_keys(
                    handle_execution_exception(
                        name,
                        ValueError('Tool cannot return ToolErrorCode.UNKNOWN_TOOL.'),
                        temporary_failure_log_level=self._temporary_failure_log_level,
                    ),
                    safe_keys,
                )
            return _attach_args_keys(
                domain_refusal_result(
                    name,
                    out,
                    temporary_failure_log_level=self._temporary_failure_log_level,
                ),
                safe_keys,
            )

        activated_tools: tuple[str, ...] = ()
        if isinstance(out, ToolOutput):
            activated_tools = out.activate_tools
            out = out.content

        do_truncate = tool.truncate if truncate is None else truncate
        budget = tool.max_output_chars if tool.max_output_chars is not None else self._max_output_chars
        if budget is None:
            raise RuntimeError("max_output_chars is not configured.")

        effective_cap = min(budget, _HARD_MAX_OUTPUT_CHARS) if do_truncate else _HARD_MAX_OUTPUT_CHARS

        # Keep plain `str` outputs on text truncation (see `Tool`) to avoid double JSON-encoding
        if isinstance(out, str):
            if len(out) > effective_cap:
                content, was_truncated = truncate_text(out, effective_cap), True
            else:
                content, was_truncated = out, False
        else:
            content, was_truncated = truncate_for_model(out, effective_cap)

        return ToolResult(
            status=ToolStatus.OK,
            content=content,
            truncated=was_truncated,
            args_keys=safe_keys,
            activated_tools=activated_tools,
        )
