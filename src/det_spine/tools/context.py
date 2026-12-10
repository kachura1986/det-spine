from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class ToolContext:
    """
    Read-only runtime context injected into tools declared with ``takes_context=True``.

    CONTRACT: never exposed in ``args_model.model_json_schema()`` so the LLM cannot see or spoof these fields through
    tool arguments. ``remaining_seconds`` is a point-in-time snapshot of the remaining run wall-clock budget captured
    right before ``ToolRegistry.invoke()`` starts (after any wait in ``ToolConcurrencyGate``); it does not tick down
    during tool execution (which is still bounded by ``asyncio.wait_for``). ``metadata`` is a read-only
    ``MappingProxyType`` view over ``Task.metadata`` (shallow-immutable; never serialized to JSONL traces).
    """

    run_id: str
    agent_name: str | None
    step: int
    remaining_seconds: float
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
