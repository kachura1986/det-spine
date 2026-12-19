from enum import StrEnum


class TerminationReason(StrEnum):
    # Task completed and the configured postcondition was verified successfully
    DONE = 'done'

    # Task completed without postcondition verification (not configured or disabled for this run via postcondition=None)
    DONE_UNVERIFIED = 'done_unverified'

    # The maximum number of LLM decision steps has been reached
    BUDGET_STEPS = 'budget_steps'

    # The maximum wall-clock execution time has been reached
    BUDGET_TIME = 'budget_time'

    # The maximum LLM token budget has been reached or exceeded, or the pre-flight check
    # found remaining_tokens() < MIN_EXPECTED_TOKENS
    BUDGET_TOKENS = 'budget_tokens'

    # The maximum allowed LLM cost has been reached or exceeded, or the pre-flight cost
    # estimate exceeded remaining_cost()
    BUDGET_COST = 'budget_cost'

    # The agent run is no longer making useful progress: repeated empty responses, incomplete error/unknown responses,
    # tool fan-out beyond max_tool_calls_per_step, or UnexpectedModelBehavior while budget remains
    NO_PROGRESS = 'no_progress'

    # Consecutive replies truncated at max_output_tokens exceeded policy.truncation_limit
    OUTPUT_TRUNCATED = 'output_truncated'

    # The model response was blocked by provider content filtering or refusal
    CONTENT_FILTER = 'content_filter'

    # The agent run attempted the same tool action too many times
    REPEATED_ACTION = 'repeated_action'

    # A single LLM request timed out (request_timeout_seconds or transport read/write/pool timeout)
    # while overall run wall-clock time remained; not retried to prevent double-billing
    LLM_TIMEOUT = 'llm_timeout'

    # The LLM request failed while execution time remained, usage accounting failed (budget.record_llm),
    # the model returned a malformed tool_calls envelope (missing id or name), or a dynamic toolset
    # resolver failed with on_resolve_error='fail'
    LLM_ERROR = 'llm_error'

    # Postcondition verification failed past policy.postcondition_limit; the last candidate answer is preserved
    POSTCONDITION_FAILED = 'postcondition_failed'

    # Postcondition verification raised an exception, returned an invalid shape, or hit PostconditionSpec.timeout_seconds;
    # the candidate answer is preserved
    POSTCONDITION_ERROR = 'postcondition_error'

    # The context (system prompt + pinned turns) exceeded the configured budget;
    # the request must be retried with a shorter dialog
    CONTEXT_OVERFLOW = 'context_overflow'


class Finalization(StrEnum):
    # The model produced a final answer in the finalizer
    LLM = 'llm'

    # Deterministic fallback from the last successful tool result (or last tool error if none succeeded)
    FALLBACK = 'fallback'

    # No finalization answer was produced (normal path, non-finalized termination, finalize_on_max_steps=False,
    # fail_closed_on_budget=True, or fallback with no tool messages)
    NONE = 'none'
