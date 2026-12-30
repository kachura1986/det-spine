from typing import Final

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_REQUEST_TIMEOUT_SECONDS: Final[float] = 120.0
DEFAULT_MAX_TOOL_CALLS_PER_STEP: Final[int] = 8


class RetrySettings(BaseModel):
    """
    Per-agent transient LLM retry policy.

    CONTRACT: bounds only transient retry count, backoff delay, and minimum remaining wall-clock time required to
    attempt a retry; per-request timeout is configured separately via `ModelSettings.request_timeout_seconds`.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    max_retries: int = Field(
        default=1,
        ge=0,
        le=2,
        description="Maximum number of retries after an initial transient LLM failure (0 disables retries).",
    )
    backoff_seconds: float = Field(
        default=1.0,
        ge=0,
        allow_inf_nan=False,
        description="Base backoff delay in seconds before a retry (capped at remaining_seconds / 4; 0 disables sleep).",
    )
    min_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Minimum wall-clock budget in seconds that must remain after backoff to allow a retry attempt.",
    )


DEFAULT_RETRY_SETTINGS: Final = RetrySettings()


class AgentPolicy(BaseModel):
    """
    Agent limit and execution policy.

    CONTRACT: upper bounds on abnormal-situation counters prevent indefinite looping on source failures, repeated
    retries, truncated outputs, output_schema/postcondition failures, or excessive single-step tool fan-out, while
    `max_concurrent_tools` caps parallel execution of tools marked `concurrency_safe=True` within a batch.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    empty_limit: int = Field(
        gt=0,
        le=5,
        description=(
            "Maximum consecutive no-progress responses allowed (empty, incomplete error/unknown, or exceeding "
            "max_tool_calls_per_step) before terminating with TerminationReason.NO_PROGRESS on the "
            "(empty_limit + 1)-th consecutive such step. IncompleteReason.CONTENT_FILTER terminates the run "
            "immediately with CONTENT_FILTER, while IncompleteReason.MAX_OUTPUT_TOKENS is bounded by "
            "truncation_limit."
        ),
    )
    repeat_limit: int = Field(
        gt=0,
        le=10,
        description="Maximum total identical tool calls allowed in a run (1 = no retries).",
    )
    truncation_limit: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum retries after IncompleteReason.MAX_OUTPUT_TOKENS without intervening progress before "
            "terminating with TerminationReason.OUTPUT_TRUNCATED (0 stops on the first truncated reply; "
            "counter resets only on a valid progress step)."
        ),
    )
    postcondition_limit: int | None = Field(
        default=None,
        ge=0,
        le=10,
        description=(
            "Optional maximum number of retries after failed output_schema or postcondition checks before "
            "terminating with TerminationReason.POSTCONDITION_FAILED (0 stops on the first failure; None bounds "
            "retries only by BudgetLimits.max_steps)."
        ),
    )
    fail_closed_on_budget: bool = Field(
        default=False,
        description=(
            "When True, any BUDGET_* termination returns answer=None and Finalization.NONE "
            "(skipping post-max_steps finalization even when finalize_on_max_steps=True) so unverified "
            "partial answers are never returned on budget exhaustion."
        ),
    )
    finalize_on_max_steps: bool = Field(
        default=True,
        description=(
            "When True (and fail_closed_on_budget is False), max_steps is exhausted, and the run contains at "
            "least one tool result, the finalizer makes one additional tool-less LLM call to synthesize a final "
            "answer from the collected history; on failure or insufficient budget a deterministic fallback "
            "(Finalization.FALLBACK) is returned from the collected tool results."
        ),
    )
    max_tool_calls_per_step: int | None = Field(
        default=DEFAULT_MAX_TOOL_CALLS_PER_STEP,
        gt=0,
        le=50,
        description=(
            "Maximum number of tool calls permitted in a single LLM step (defaults to "
            "DEFAULT_MAX_TOOL_CALLS_PER_STEP; pass None to disable the cap). When exceeded, "
            "the whole batch is discarded before execution and counted as a no-progress step toward empty_limit."
        ),
    )
    max_concurrent_tools: int = Field(
        default=4,
        gt=0,
        le=32,
        description=(
            "Maximum number of concurrency_safe=True tool calls executed concurrently within a single batch. "
            "Tools with concurrency_safe=False always run exclusively."
        ),
    )
