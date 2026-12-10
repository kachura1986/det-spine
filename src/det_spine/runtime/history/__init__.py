"""Internal history adaptation, instruction attachment, and window-trimming helpers for ``det_spine.runtime``.

INTERNAL: this subpackage is not part of the public top-level ``det_spine`` API. Functions such as
:func:`prepare_model_history` return internal types (such as ``AgentContextWindow`` from
``det_spine.context.context_window``) that are intentionally omitted from public package exports.
"""

from .adaptation import (
    adapt_initial_messages,
    is_discarded_model_response,
    messages_to_canonical_history,
    tool_call_from_part,
)
from .instructions import ensure_system_instructions
from .trimming import prepare_model_history, trim_model_messages

__all__ = [
    'adapt_initial_messages',
    'ensure_system_instructions',
    'is_discarded_model_response',
    'messages_to_canonical_history',
    'prepare_model_history',
    'tool_call_from_part',
    'trim_model_messages',
]
