"""Managed PydanticAI toolset adapters and concurrency gating for ``det_spine.runtime``.

Public symbols in this module are limited to the explicitly documented :class:`ToolConcurrencyGate`
primitive (none of this module's other symbols are re-exported in ``det_spine.runtime.__all__``).
All other classes and helpers in this module are INTERNAL and excluded from backward-compatibility
guarantees (see ``docs/deprecation-policy.md``).
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from pydantic_ai import ModelRetry, RunContext, ToolFailed
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset

from .._context import get_current_run_id
from .._utils import validate_positive_int
from ..domain import TerminationReason, ToolCall
from ..tools import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSelectContext,
    Toolset,
    ToolsetMode,
    ToolStatus,
)
from ..tools.errors import already_failed_result
from ..tools.tool import normalize_strict_json_schema
from ._internal import (
    _DET_SPINE_TOOLSET_ATTR,
    _emit_paired_tool_events,
    _emit_tool_finished,
    _emit_tool_started,
    _is_budget_time_expired,
    _merge_termination_reason,
    _TerminationAbort,
)
from .deps import FingerprintLock, PydanticRunDeps
from .output import elapsed_ms, log_internal_exception

logger = logging.getLogger(__name__)


class ToolConcurrencyGate:
    """
    Writer-preference reader/writer gate bounding concurrent tool execution within a batch.

    CONTRACT: tools marked ``concurrency_safe=True`` run concurrently up to ``max_concurrent`` while no
    exclusive tool is active or waiting (preventing writer starvation). Tools marked ``concurrency_safe=False``
    run exclusively with ``_active_safe == 0``. Cancelling a waiting exclusive caller decrements
    ``_exclusive_waiters`` and wakes blocked callers via ``notify_all()`` so no deadlock can occur.
    """

    def __init__(self, max_concurrent: int) -> None:
        validate_positive_int(max_concurrent, label='max_concurrent')
        self._max_concurrent = max_concurrent
        self._cond = asyncio.Condition()
        self._active_safe = 0
        self._exclusive_active = False
        self._exclusive_waiters = 0

    @asynccontextmanager
    async def slot(self, *, concurrency_safe: bool) -> AsyncIterator[None]:
        """Acquire a shared (``concurrency_safe=True``) or exclusive execution slot."""
        if concurrency_safe:
            async with self._cond:
                await self._cond.wait_for(
                    lambda: (
                            not self._exclusive_active
                            and self._exclusive_waiters == 0
                            and self._active_safe < self._max_concurrent
                    )
                )
                self._active_safe += 1

            try:
                yield
            finally:
                async with self._cond:
                    self._active_safe -= 1
                    self._cond.notify_all()
            return

        async with self._cond:
            self._exclusive_waiters += 1
            acquired = False
            try:
                await self._cond.wait_for(
                    lambda: not self._exclusive_active and self._active_safe == 0
                )
                self._exclusive_active = True
                acquired = True
            finally:
                self._exclusive_waiters -= 1
                if not acquired:
                    self._cond.notify_all()

        try:
            yield
        finally:
            async with self._cond:
                self._exclusive_active = False
                self._cond.notify_all()


def _extract_last_user_message(messages: Sequence[ModelMessage]) -> str:
    """
    Extract plain text from the latest ``UserPromptPart`` in ``messages``.

    CONTRACT: ignores non-text multimodal items (``ImageUrl``, ``BinaryContent``, etc.) without calling
    ``str(...)`` on binary or media objects; returns ``''`` when no textual user content is present.
    """
    for msg in reversed(messages):
        if not isinstance(msg, ModelRequest):
            continue
        for part in reversed(msg.parts):
            if not isinstance(part, UserPromptPart):
                continue
            content = part.content
            if isinstance(content, str):
                return content
            if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray, memoryview)):
                return '\n'.join(item for item in content if isinstance(item, str))
            return ''

    return ''


def _validate_resolved_tool_names(raw: Any, *, toolset_name: str) -> list[str]:
    """Validate that a dynamic toolset resolver returned an iterable of tool name strings."""
    if isinstance(raw, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError(
            f"Toolset '{toolset_name}' resolver must return an iterable of tool name strings "
            f"(not str, bytes-like, or Mapping); got {type(raw).__name__}."
        )

    resolved: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(
                f"Toolset '{toolset_name}' resolver items must be strings; got {type(item).__name__}."
            )
        resolved.append(item)

    return resolved


def _make_tool_prepare(
        parameters_schema: dict[str, Any],
        *,
        strict: bool | None = None,
) -> Callable[[RunContext[PydanticRunDeps], ToolDefinition], Awaitable[ToolDefinition]]:
    """Return a prepare hook that supplies the exact ``Tool.parameters`` JSON schema and ``strict`` flag."""
    prepared_schema = (
        normalize_strict_json_schema(parameters_schema)
        if strict is True
        else dict(parameters_schema)
    )

    async def _prepare(ctx: RunContext[PydanticRunDeps], tool_def: ToolDefinition) -> ToolDefinition:
        del ctx
        return replace(
            tool_def,
            parameters_json_schema=dict(prepared_schema),
            strict=strict,
        )

    return _prepare


@asynccontextmanager
async def _fingerprint_lock(deps: PydanticRunDeps, fp: str) -> AsyncIterator[None]:
    """
    Acquire and release the reference-counted per-fingerprint serialization lock for ``fp``.

    CONTRACT: entry lookup/creation and ``ref_count`` increment execute synchronously before ``await``
    (atomic within one event-loop tick). Cleanup in ``finally`` is strictly synchronous without ``await``
    (never acquiring ``deps.tools.lock``) so external cancellation cannot interrupt ``ref_count``
    decrement or leak stale keys in ``deps.tools.fp_locks``. Releases ``entry.lock`` only when
    ``acquired`` is True and evicts ``fp`` once ``ref_count`` reaches zero.
    """
    fp_locks = deps.tools.fp_locks
    entry = fp_locks.get(fp)
    if entry is None:
        entry = FingerprintLock()
        fp_locks[fp] = entry
    entry.ref_count += 1
    acquired = False
    try:
        await entry.lock.acquire()
        acquired = True
        yield
    finally:
        if acquired:
            entry.lock.release()
        entry.ref_count -= 1
        if entry.ref_count == 0 and fp_locks.get(fp) is entry:
            del fp_locks[fp]


async def _preflight_tool_call(
        deps: PydanticRunDeps,
        *,
        call: ToolCall,
        call_id: str,
        tool_name: str,
        fp: str,
) -> None:
    """
    Phase 1: check remaining wall-clock time (``remaining_seconds``) and any already-latched batch
    ``termination_reason``, enforce anti-loop ``repeat_limit``, and consult the ``failed_actions`` cache under
    ``tools.lock``.
    """
    tools = deps.tools
    progress = deps.progress
    cached_failure: tuple[int, ToolResult] | None = None

    async with tools.lock:
        if deps.budget.remaining_seconds() <= 0:
            progress.termination_reason = _merge_termination_reason(
                progress.termination_reason,
                TerminationReason.BUDGET_TIME,
            )

        if progress.termination_reason is not None:
            raise _TerminationAbort(progress.termination_reason)

        # Count identical calls before checking failed_actions so repeated irrecoverable calls
        # still trip REPEATED_ACTION instead of looping indefinitely on already_failed
        count = tools.action_counts.get(fp, 0) + 1
        tools.action_counts[fp] = count

        if count > deps.policy.repeat_limit:
            tools.has_tool_results = True
            progress.termination_reason = _merge_termination_reason(
                progress.termination_reason,
                TerminationReason.REPEATED_ACTION,
            )
            raise _TerminationAbort(progress.termination_reason)

        if fp in tools.failed_actions:
            step = deps.budget.steps
            res = already_failed_result(tool_name)
            deps.trace.tool(step, call, res, 0)
            tools.has_tool_results = True
            cached_failure = (step, res)

    if cached_failure is not None:
        step, res = cached_failure
        await _emit_paired_tool_events(
            deps,
            step=step,
            tool_call_id=call_id,
            tool_name=tool_name,
            result=res,
        )
        raise ToolFailed(res.to_model())


async def _invoke_under_gate(
        deps: PydanticRunDeps,
        *,
        registry: ToolRegistry,
        call: ToolCall,
        call_id: str,
        tool_name: str,
        concurrency_safe: bool,
) -> tuple[int, ToolResult, int, int | None]:
    """Phase 2: execute the tool under the RW concurrency gate outside ``tools.lock``."""
    tools = deps.tools
    progress = deps.progress

    async with tools.gate.slot(concurrency_safe=concurrency_safe):
        async with tools.lock:
            remaining = deps.budget.remaining_seconds()
            if remaining <= 0:
                progress.termination_reason = _merge_termination_reason(
                    progress.termination_reason,
                    TerminationReason.BUDGET_TIME,
                )
            if progress.termination_reason is not None:
                raise _TerminationAbort(progress.termination_reason)
            step = deps.budget.steps

        active_call_key: int | None = None
        if deps.event_sink is not None:
            await _emit_tool_started(
                deps,
                step=step,
                tool_call_id=call_id,
                tool_name=tool_name,
            )
            t0 = time.monotonic()
            # Register immediately without an intervening await (such as tools.lock) so an outer
            # timeout cannot cancel between ToolStartedEvent delivery and active_tool_calls tracking
            active_call_key = tools.active_tool_call_seq
            tools.active_tool_call_seq += 1
            tools.active_tool_calls[active_call_key] = (step, call_id, tool_name, t0)
            remaining = deps.budget.remaining_seconds()
            if remaining <= 0:
                progress.termination_reason = _merge_termination_reason(
                    progress.termination_reason,
                    TerminationReason.BUDGET_TIME,
                )
            if progress.termination_reason is not None:
                raise _TerminationAbort(progress.termination_reason)
        else:
            t0 = time.monotonic()

        tool_ctx = ToolContext(
            run_id=deps.trace.run_id,
            agent_name=deps.trace.agent_name,
            step=step,
            remaining_seconds=remaining,
            metadata=MappingProxyType(deps.task.metadata),
        )

        budget_cm: asyncio.Timeout | None = None
        try:
            async with asyncio.timeout(remaining) as budget_cm:
                res = await registry.invoke(call, timeout=remaining, context=tool_ctx)
        except TimeoutError as exc:
            if _is_budget_time_expired(budget_cm, deps.budget):
                async with tools.lock:
                    progress.termination_reason = _merge_termination_reason(
                        progress.termination_reason,
                        TerminationReason.BUDGET_TIME,
                    )
                    abort_reason = progress.termination_reason
                raise _TerminationAbort(abort_reason) from exc
            raise

        latency_ms = elapsed_ms(t0)
        exceeded = (
            TerminationReason.BUDGET_TIME
            if (budget_cm is not None and budget_cm.expired())
            else deps.budget.exceeded_without_steps()
        )
        if exceeded is not None:
            async with tools.lock:
                progress.termination_reason = _merge_termination_reason(
                    progress.termination_reason,
                    exceeded,
                )

        return step, res, latency_ms, active_call_key


async def _commit_tool_outcome(
        deps: PydanticRunDeps,
        *,
        call: ToolCall,
        call_id: str,
        tool_name: str,
        fp: str,
        step: int,
        res: ToolResult,
        latency_ms: int,
        active_call_key: int | None,
) -> str:
    """Phase 3: unconditionally trace and update run state before emitting finish event and checking abort/budget."""
    tools = deps.tools
    progress = deps.progress

    async with tools.lock:
        deps.trace.tool(step, call, res, latency_ms)
        if active_call_key is not None:
            tools.active_tool_calls.pop(active_call_key, None)
        tools.has_tool_results = True

        if res.status is ToolStatus.OK:
            order = tools.tool_call_order.get(call_id)
            if order is None:
                order = (step, tools.fallback_tool_order)
                tools.fallback_tool_order += 1
            if tools.last_tool_ok_order is None or order > tools.last_tool_ok_order:
                tools.last_tool_ok = res.content
                tools.last_tool_ok_order = order
            if res.activated_tools:
                disallowed = sorted({
                    name for name in res.activated_tools if name not in tools.activatable_tools
                })
                if disallowed:
                    logger.warning(
                        'Tool requested activation of disallowed tools | step=%s | tool=%s | disallowed=%s',
                        step,
                        tool_name,
                        disallowed,
                        extra={'run_id': get_current_run_id(), 'step': step, 'tool': tool_name},
                    )
                tools.activated_tools.update(
                    name for name in res.activated_tools if name in tools.activatable_tools
                )
        elif res.status is ToolStatus.ERROR and not res.retryable:
            tools.failed_actions.add(fp)

        exceeded = deps.budget.exceeded_without_steps()
        if exceeded is not None:
            progress.termination_reason = _merge_termination_reason(
                progress.termination_reason,
                exceeded,
            )

        abort_reason = progress.termination_reason

    await _emit_tool_finished(
        deps,
        step=step,
        tool_call_id=call_id,
        tool_name=tool_name,
        result=res,
        duration_ms=latency_ms,
    )

    if abort_reason is not None:
        raise _TerminationAbort(abort_reason)

    if res.status is ToolStatus.OK:
        return res.to_model()

    if res.retryable:
        raise ModelRetry(res.to_model())

    raise ToolFailed(res.to_model())


def _make_tool_handler(spine_tool: Tool, registry: ToolRegistry) -> Callable[..., Awaitable[str]]:
    """Wrap a ``ToolRegistry`` entry as a PydanticAI tool function preserving spine invariants."""
    tool_name = spine_tool.name
    concurrency_safe = spine_tool.concurrency_safe

    async def _handler(ctx: RunContext[PydanticRunDeps], /, **kwargs: Any) -> str:
        deps = ctx.deps
        call_id = ctx.tool_call_id or tool_name
        call: ToolCall = {
            'id': call_id,
            'name': tool_name,
            'arguments': dict(kwargs),
        }
        fp = registry.fingerprint(call)

        async with _fingerprint_lock(deps, fp):
            await _preflight_tool_call(
                deps,
                call=call,
                call_id=call_id,
                tool_name=tool_name,
                fp=fp,
            )
            step, res, latency_ms, active_call_key = await _invoke_under_gate(
                deps,
                registry=registry,
                call=call,
                call_id=call_id,
                tool_name=tool_name,
                concurrency_safe=concurrency_safe,
            )
            return await _commit_tool_outcome(
                deps,
                call=call,
                call_id=call_id,
                tool_name=tool_name,
                fp=fp,
                step=step,
                res=res,
                latency_ms=latency_ms,
                active_call_key=active_call_key,
            )

    return _handler


class _SpineDynamicToolset(WrapperToolset[PydanticRunDeps]):
    """
    PydanticAI ``WrapperToolset`` filtering registered tools per step according to configured :class:`Toolset`s.

    CONTRACT: marked with ``_DET_SPINE_TOOLSET_ATTR = True`` so ``_validate_external_agent()`` recognizes it as managed.
    Combines always-visible native/static/anchor/activated tools with per-step async ``resolver`` outputs bounded by
    nested ``asyncio.timeout(remaining)`` and ``asyncio.timeout(resolve_timeout_seconds)``, preserving deterministic
    registration order.
    """

    def __init__(
            self,
            wrapped: FunctionToolset[PydanticRunDeps],
            *,
            native_tool_names: frozenset[str],
            toolsets: Sequence[Toolset],
    ) -> None:
        super().__init__(wrapped)
        setattr(self, _DET_SPINE_TOOLSET_ATTR, True)
        self._toolsets = tuple(toolsets)
        static_toolset_names = frozenset(
            tool.name
            for ts in self._toolsets
            if ts.mode is ToolsetMode.STATIC
            for tool in ts.tools
        )
        always_visible_names = frozenset(
            name
            for ts in self._toolsets
            if ts.mode is ToolsetMode.DYNAMIC
            for name in ts.always_visible
        )
        self._base_visible_names: frozenset[str] = (
                native_tool_names | static_toolset_names | always_visible_names
        )
        self._resolver_toolsets: tuple[tuple[Toolset, frozenset[str]], ...] = tuple(
            (ts, frozenset(tool.name for tool in ts.tools))
            for ts in self._toolsets
            if ts.mode is ToolsetMode.DYNAMIC and ts.resolver is not None
        )

    async def get_tools(self, ctx: RunContext[PydanticRunDeps]) -> dict[str, ToolsetTool[PydanticRunDeps]]:
        all_tools = await self.wrapped.get_tools(ctx)
        deps = ctx.deps

        visible: set[str] = set(self._base_visible_names | deps.tools.activated_tools)

        if self._resolver_toolsets:
            last_user_text = _extract_last_user_message(ctx.messages)
            for ts, own_names in self._resolver_toolsets:
                remaining = deps.budget.remaining_seconds()
                if remaining <= 0:
                    raise _TerminationAbort(TerminationReason.BUDGET_TIME)

                select_ctx = ToolSelectContext(
                    run_id=deps.trace.run_id,
                    agent_name=deps.trace.agent_name,
                    step=deps.budget.steps + 1,
                    last_user_message=last_user_text,
                    activated_tools=frozenset(deps.tools.activated_tools),
                    metadata=MappingProxyType(deps.task.metadata),
                )

                assert ts.resolver is not None
                assert ts.resolve_timeout_seconds is not None
                budget_cm: asyncio.Timeout | None = None
                t0 = time.monotonic()

                try:
                    async with asyncio.timeout(remaining) as budget_cm:
                        async with asyncio.timeout(ts.resolve_timeout_seconds):
                            selected = await ts.resolver(select_ctx)
                            selected = _validate_resolved_tool_names(selected, toolset_name=ts.name)
                            if (
                                    deps.budget.remaining_seconds() <= 0
                                    or (time.monotonic() - t0) >= ts.resolve_timeout_seconds
                            ):
                                raise TimeoutError(
                                    f"Toolset '{ts.name}' resolver timed out."
                                )
                except Exception as exc:
                    latency_ms = elapsed_ms(t0)
                    log_internal_exception(
                        f"Toolset resolver '{ts.name}' failed.",
                        exc,
                        step=deps.budget.steps,
                    )
                    if _is_budget_time_expired(budget_cm, deps.budget):
                        raise _TerminationAbort(TerminationReason.BUDGET_TIME) from exc

                    deps.trace.error(
                        step=deps.budget.steps,
                        kind='toolset_resolve_error',
                        message=ts.name,
                        latency_ms=latency_ms,
                        budget=deps.budget,
                    )
                    if ts.on_resolve_error == 'fallback':
                        visible.update(ts.fallback_tools)
                        continue
                    raise _TerminationAbort(TerminationReason.LLM_ERROR) from exc

                visible.update(name for name in selected if name in own_names)

        return {name: tool for name, tool in all_tools.items() if name in visible}


def build_registry_toolset(
        tools: Sequence[Tool],
        registry: ToolRegistry,
        *,
        max_retries: int,
        toolsets: Sequence[Toolset] = (),
) -> AbstractToolset[PydanticRunDeps]:
    """
    Adapt selected ``det_spine`` tools, ``toolsets``, and ``ToolRegistry`` into a managed PydanticAI toolset.

    CONTRACT:
    - The inner ``FunctionToolset`` registers every native and ``toolsets`` tool; each handler delegates schema
      validation, timeouts, truncation, ``ToolContext`` injection, and ``args_keys`` redaction to
      :meth:`ToolRegistry.invoke`, while enforcing per-run ``policy.repeat_limit``, per-fingerprint serialization,
      reader/writer concurrency gating, ``last_tool_ok`` fallback tracking, scoped dynamic tool activation,
      unconditional post-execution tracing, paired lifecycle tool events, and post-call ``Budget`` checks.
    - Tool error routing: non-retryable ``ToolResult`` errors (``retryable=False``, including permanent
      :class:`~det_spine.tools.ToolDomainError` refusals) are cached in ``failed_actions`` and surfaced via
      ``ToolFailed``; retryable errors (``retryable=True``) bypass ``failed_actions`` and surface via
      ``ModelRetry``.
    - When ``toolsets`` is non-empty, the result is wrapped in :class:`_SpineDynamicToolset`, which filters
      the visible tool set per step (push resolvers and pull activation); otherwise the bare ``FunctionToolset``
      is returned.
    """
    inner: FunctionToolset[PydanticRunDeps] = FunctionToolset(max_retries=max_retries)
    setattr(inner, _DET_SPINE_TOOLSET_ATTR, True)

    all_tools: list[Tool] = list(tools)
    for ts in toolsets:
        all_tools.extend(ts.tools)

    for spine_tool in all_tools:
        inner.add_function(
            _make_tool_handler(spine_tool, registry),
            name=spine_tool.name,
            description=spine_tool.description,
            takes_ctx=True,
            prepare=_make_tool_prepare(spine_tool.parameters, strict=spine_tool.strict),
        )

    if not toolsets:
        return inner

    return _SpineDynamicToolset(
        inner,
        native_tool_names=frozenset(t.name for t in tools),
        toolsets=toolsets,
    )
