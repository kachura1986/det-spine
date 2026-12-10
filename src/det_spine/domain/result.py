from pydantic import BaseModel, ConfigDict, Field, model_validator

from .reason import Finalization, TerminationReason


class AgentResult(BaseModel):
    """Stable result of a completed agent run."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: str = Field(
        min_length=1,
        description="Run identifier; matches the trace file stem."
    )
    agent_name: str | None = Field(
        default=None,
        description="Agent that produced this result (None for ad-hoc runs)."
    )

    reason: TerminationReason
    verified: bool = Field(
        default=False,
        description=(
            "Whether the final answer passed the configured postcondition. "
            "Invariant: ``verified`` is True if and only if ``reason == TerminationReason.DONE``."
        ),
    )
    answer: str | None = Field(
        default=None,
        description=(
            "Final answer; ``None`` when no answer was produced. A budget limit does not necessarily leave this "
            "``None`` — it may still be populated via finalization/fallback on ``BUDGET_STEPS`` or when the last "
            "completed answer itself breached a budget (unless ``AgentPolicy.fail_closed_on_budget=True``). "
            "WARNING: with a postcondition configured, a non-empty answer is verified only when "
            "``verified is True`` (``reason == TerminationReason.DONE``); for ``BUDGET_*``, "
            "``POSTCONDITION_FAILED``, and ``POSTCONDITION_ERROR`` the answer is unverified or rejected."
        ),
    )

    steps: int = Field(
        ge=0,
        description="LLM decision steps executed, including retries; mirrors Budget.steps."
    )
    tokens: int = Field(
        ge=0, description="Total tokens consumed (input + output); mirrors Budget.tokens."
    )
    cost: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Accumulated cost in the tariff currency (typically USD); use Decimal for exact monetary math.",
    )
    seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Wall-clock duration of the run, in seconds."
    )
    history_len: int = Field(
        ge=0, description="Length of the final conversation history (number of messages)."
    )

    trace_path: str | None = Field(
        default=None,
        description="Path to the trace file; None if the trace is unavailable (e.g. tracing disabled).",
    )
    finalization: Finalization = Field(
        default=Finalization.NONE,
        description=(
            "How the final answer was produced. LLM — synthesized by the model in the finalizer; "
            "FALLBACK — deterministic fallback from the last tool result or error; "
            "NONE — no finalization answer was produced (not attempted or fallback had no tool messages)."
        ),
    )

    @model_validator(mode='after')
    def _check_verified_consistency(self) -> 'AgentResult':
        """CONTRACT: ``verified`` must be True iff ``reason is TerminationReason.DONE``."""
        expected = self.reason is TerminationReason.DONE
        if self.verified is not expected:
            raise ValueError(
                f"verified={self.verified} is inconsistent with reason={self.reason.value!r}; "
                f"expected verified={expected}."
            )

        return self

    @model_validator(mode='after')
    def _check_finalization_consistency(self) -> "AgentResult":
        """
        CONTRACT: ``Finalization.LLM`` is set exclusively by ``finalize_after_max_steps`` after a non-empty
        ``reply.text`` is accepted; ``Finalization.NONE`` and ``Finalization.FALLBACK`` intentionally
        do not constrain ``answer``.
        """
        if self.finalization is Finalization.LLM and (self.answer is None or not self.answer.strip()):
            raise ValueError("Answer must be a non-empty string when finalization=LLM")

        return self
