from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Self

from .._utils import is_async_callable, is_non_empty_str, validate_positive_finite_number
from .tool import Tool


class ToolsetMode(StrEnum):
    STATIC = 'static'
    DYNAMIC = 'dynamic'


@dataclass(frozen=True)
class ToolSelectContext:
    """Read-only per-step context passed to a dynamic :class:`Toolset` resolver."""

    run_id: str
    agent_name: str | None
    step: int
    last_user_message: str
    activated_tools: frozenset[str]
    metadata: Mapping[str, Any]


type ToolResolver = Callable[[ToolSelectContext], Awaitable[Sequence[str]]]


@dataclass(frozen=True)
class Toolset:
    """
    Named static or dynamic group of :class:`Tool` instances.

    CONTRACT: ``mode`` is explicit (``STATIC`` vs ``DYNAMIC``) and validated fail-fast in ``__post_init__``. Static
    toolsets expose all their tools on every step and forbid dynamic options. Dynamic toolsets must enable at least one
    dynamic mechanism: ``deferred=True`` (pull activation via ``ToolOutput.activate_tools``) and/or an async
    ``resolver`` with a positive finite ``resolve_timeout_seconds`` (push selection before each LLM step). Item
    validation for ``tools`` (``isinstance(..., Tool)`` and async-callability of ``tool.fn``) is enforced by
    :class:`~det_spine.tools.registry.ToolRegistry` upon registration.

    Raises:
        ValueError: If ``name`` is blank, ``on_resolve_error`` is neither ``'fallback'`` nor ``'fail'``, ``tools`` is
            empty or has duplicate tool names, ``always_visible`` or ``fallback_tools`` references unknown tools,
            ``mode=STATIC`` sets any dynamic option (``deferred``, ``resolver``, ``resolve_timeout_seconds``,
            ``always_visible``, or ``fallback_tools``), ``mode=DYNAMIC`` enables neither ``deferred`` nor
            ``resolver``, ``resolver`` is set without ``resolve_timeout_seconds``, or ``resolve_timeout_seconds``
            is not a positive finite number.
        TypeError: If ``mode`` is not a :class:`ToolsetMode`, ``deferred`` is not a ``bool``, or ``resolver`` is
            provided and is not an async callable.
    """

    name: str
    mode: ToolsetMode
    tools: tuple[Tool, ...]
    # Only for mode=DYNAMIC (except on_resolve_error, which is accepted but ignored for mode=STATIC):
    # - deferred=True: hides tools except always_visible; remaining tools open via ToolOutput.activate_tools (Pull).
    # - resolver != None: selects tool names before each LLM step (Push).
    # - deferred=True + resolver != None: Hybrid (Push resolver before each LLM step + Pull activation).
    # - resolve_timeout_seconds (validated if provided), fallback_tools, and on_resolve_error are ignored at
    #   runtime when resolver is None.
    deferred: bool = False
    always_visible: tuple[str, ...] = ()
    resolver: ToolResolver | None = None
    resolve_timeout_seconds: float | None = None
    fallback_tools: tuple[str, ...] = ()
    on_resolve_error: Literal['fallback', 'fail'] = 'fallback'

    def __post_init__(self) -> None:
        if not is_non_empty_str(self.name):
            raise ValueError('Toolset name must be a non-empty string.')

        if not isinstance(self.mode, ToolsetMode):
            raise TypeError(f"Toolset '{self.name}': mode must be a ToolsetMode; got {type(self.mode).__name__}.")

        if not isinstance(self.deferred, bool):
            raise TypeError(f"Toolset '{self.name}': deferred must be a bool; got {type(self.deferred).__name__}.")

        if self.on_resolve_error not in ('fallback', 'fail'):
            raise ValueError(
                f"Toolset '{self.name}': on_resolve_error must be 'fallback' or 'fail', got {self.on_resolve_error!r}."
            )

        if not self.tools:
            raise ValueError(f"Toolset '{self.name}' must contain at least one tool.")

        tool_names: set[str] = set()
        for tool in self.tools:
            if tool.name in tool_names:
                raise ValueError(f"Toolset '{self.name}' contains duplicate tool name: '{tool.name}'.")
            tool_names.add(tool.name)

        unknown_always = sorted(set(self.always_visible) - tool_names)
        if unknown_always:
            raise ValueError(
                f"Toolset '{self.name}': always_visible contains unknown tools {unknown_always}; "
                f"available: {sorted(tool_names)}"
            )

        unknown_fallback = sorted(set(self.fallback_tools) - tool_names)
        if unknown_fallback:
            raise ValueError(
                f"Toolset '{self.name}': fallback_tools contains unknown tools {unknown_fallback}; "
                f"available: {sorted(tool_names)}"
            )

        if self.mode is ToolsetMode.STATIC:
            if (
                    self.deferred
                    or self.resolver is not None
                    or self.resolve_timeout_seconds is not None
                    or self.always_visible
                    or self.fallback_tools
            ):
                raise ValueError(
                    f"Toolset '{self.name}' has mode=STATIC and cannot set deferred, resolver, "
                    "resolve_timeout_seconds, always_visible, or fallback_tools."
                )
            return

        if not self.deferred and self.resolver is None:
            raise ValueError(
                f"Toolset '{self.name}' has mode=DYNAMIC and must set deferred=True or provide a resolver."
            )

        if self.resolver is not None:
            if not is_async_callable(self.resolver):
                raise TypeError(
                    f"Toolset '{self.name}': resolver must be an async callable; got {type(self.resolver).__name__}."
                )
            if self.resolve_timeout_seconds is None:
                raise ValueError(f"Toolset '{self.name}': resolve_timeout_seconds is required when resolver is set.")
            validate_positive_finite_number(
                self.resolve_timeout_seconds,
                label=f"Toolset '{self.name}': resolve_timeout_seconds",
            )
        elif self.resolve_timeout_seconds is not None:
            validate_positive_finite_number(
                self.resolve_timeout_seconds,
                label=f"Toolset '{self.name}': resolve_timeout_seconds",
            )

    @classmethod
    def static(cls, name: str, tools: Sequence[Tool]) -> Self:
        """Create a static toolset whose tools are always visible on every step."""
        return cls(
            name=name,
            mode=ToolsetMode.STATIC,
            tools=tuple(tools),
        )

    @classmethod
    def dynamic(
            cls,
            name: str,
            tools: Sequence[Tool],
            *,
            deferred: bool = True,
            always_visible: Sequence[str] = (),
            resolver: ToolResolver | None = None,
            resolve_timeout_seconds: float | None = None,
            fallback_tools: Sequence[str] = (),
            on_resolve_error: Literal['fallback', 'fail'] = 'fallback',
    ) -> Self:
        """Create a dynamic toolset supporting deferred pull activation, push resolution, or both."""
        return cls(
            name=name,
            mode=ToolsetMode.DYNAMIC,
            tools=tuple(tools),
            deferred=deferred,
            always_visible=tuple(always_visible),
            resolver=resolver,
            resolve_timeout_seconds=resolve_timeout_seconds,
            fallback_tools=tuple(fallback_tools),
            on_resolve_error=on_resolve_error,
        )
