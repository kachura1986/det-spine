from enum import StrEnum


class TerminationReason(StrEnum):
    """Normalized terminal outcome explaining why an agent run stopped."""

    DONE = 'done'
    """Task completed and all configured verification (``output_schema`` and/or ``postcondition``) passed successfully."""

    DONE_UNVERIFIED = 'done_unverified'
    """Task completed without output_schema/postcondition verification (none configured, or disabled for this run via ``output_schema=None`` / ``postcondition=None``)."""

    BUDGET_STEPS = 'budget_steps'
    """The maximum number of LLM decision steps has been reached."""

    BUDGET_TIME = 'budget_time'
    """The maximum wall-clock execution time has been reached."""

    BUDGET_TOKENS = 'budget_tokens'
    """The maximum LLM token budget has been reached or exceeded, or the pre-flight check found ``remaining_tokens() < MIN_EXPECTED_TOKENS``."""

    BUDGET_COST = 'budget_cost'
    """The maximum allowed LLM cost has been reached or exceeded, or the pre-flight cost estimate exceeded ``remaining_cost()``."""

    NO_PROGRESS = 'no_progress'
    """The agent run is no longer making useful progress: repeated empty responses, incomplete error/unknown responses, tool fan-out beyond ``max_tool_calls_per_step``, or ``UnexpectedModelBehavior`` while budget remains."""

    OUTPUT_TRUNCATED = 'output_truncated'
    """Consecutive replies truncated at ``max_output_tokens`` exceeded ``policy.truncation_limit``."""

    CONTENT_FILTER = 'content_filter'
    """The model response was blocked by provider content filtering or refusal."""

    REPEATED_ACTION = 'repeated_action'
    """The agent run attempted the same tool action too many times."""

    LLM_TIMEOUT = 'llm_timeout'
    """A single LLM request timed out (``request_timeout_seconds`` or transport read/write/pool timeout) while overall run wall-clock time remained; not retried to prevent double-billing."""

    LLM_ERROR = 'llm_error'
    """The LLM request failed while execution time remained, usage extraction/accounting failed (``extract_response_usage`` including ``strict_usage=True``, or ``budget.record_llm``), response normalization or ``Reply`` construction failed (``normalize_model_response``), a discarded placeholder leaked to output validation (``discarded_response_leak``), the model returned a malformed ``tool_calls`` envelope (missing ``id`` or ``name``), or a dynamic toolset resolver failed with ``on_resolve_error='fail'``."""

    POSTCONDITION_FAILED = 'postcondition_failed'
    """Output schema or postcondition verification failed past ``policy.postcondition_limit``; the last cleaned candidate answer (after ``strip_reasoning_tags``) is preserved."""

    POSTCONDITION_ERROR = 'postcondition_error'
    """Output schema parsing or postcondition verification raised an exception, returned an invalid shape, or hit ``PostconditionSpec.timeout_seconds``; the cleaned candidate answer (after ``strip_reasoning_tags``) is preserved."""

    CONTEXT_OVERFLOW = 'context_overflow'
    """The context (system prompt, visible tool JSON schemas via ``tool_schema_chars`` / ``tool_schemas_too_large``, or pinned turns) exceeded the configured budget; shorten the dialog, narrow visible tools, or raise ``ContextLimits``."""


class Finalization(StrEnum):
    """How the final answer was produced when post-``max_steps`` finalization was attempted."""

    LLM = 'llm'
    """The model produced a final answer in the finalizer."""

    FALLBACK = 'fallback'
    """Deterministic fallback from the last successful tool result (or last tool error if none succeeded)."""

    NONE = 'none'
    """No finalization answer was produced (normal path, non-finalized termination, ``finalize_on_max_steps=False``, ``fail_closed_on_budget=True``, or fallback with no tool messages)."""
