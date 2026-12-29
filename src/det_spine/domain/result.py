from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .reason import Finalization, TerminationReason


class AgentResult(BaseModel):
    """
    Stable result of a completed agent run.

    CONTRACT: cross-field invariants enforced at construction (see ADR 0003,
    ``docs/adr/0003-verify-before-delivery.md``):
    - ``verified`` is ``True`` if and only if ``reason is TerminationReason.DONE``.
    - ``finalization is Finalization.LLM`` requires ``answer`` to be a non-empty, non-whitespace string
      (``Finalization.NONE`` and ``Finalization.FALLBACK`` do not constrain ``answer``).
    - A non-empty ``answer`` with ``verified is False`` holds an unverified or rejected candidate: this occurs on
      ``DONE_UNVERIFIED``, ``POSTCONDITION_FAILED``, ``POSTCONDITION_ERROR``, ``BUDGET_STEPS`` finalization/fallback,
      or final-step ``BUDGET_*`` overruns (unless ``AgentPolicy.fail_closed_on_budget=True``, which forces
      ``answer=None`` and ``Finalization.NONE`` on all ``BUDGET_*`` terminations).
    - ``data`` is populated only when ``verified`` is ``True`` and ``answer`` is a non-empty string: it holds the
      parsed, JSON-normalized structured output matching the task's ``output_schema``.
    """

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
        description="Whether the final answer passed the configured output_schema and/or postcondition verification.",
    )
    answer: str | None = Field(
        default=None,
        description=(
            "Final answer, or None when no answer was produced. A non-empty value is verified only when "
            "verified is True; otherwise it may hold an unverified candidate or fallback."
        ),
    )
    data: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Parsed and JSON-normalized structured output matching output_schema when verified is True; "
            "None when output_schema is not configured or the output was not verified."
        ),
    )

    steps: int = Field(
        ge=0,
        description="LLM decision steps executed, including retries; mirrors Budget.steps."
    )
    tokens: int = Field(
        ge=0, description="Total tokens consumed (input + output); mirrors Budget.tokens."
    )
    in_tokens: int = Field(
        default=0,
        ge=0,
        description="Total input tokens consumed (includes cached read and cache write tokens); mirrors Budget.in_tokens.",
    )
    out_tokens: int = Field(
        default=0,
        ge=0,
        description="Total output tokens consumed (includes reasoning tokens); mirrors Budget.out_tokens.",
    )
    cached_tokens: int = Field(
        default=0,
        ge=0,
        description="Total cache-read tokens included in in_tokens; mirrors Budget.cached_tokens.",
    )
    cache_write_tokens: int = Field(
        default=0,
        ge=0,
        description="Total cache-write tokens included in in_tokens; mirrors Budget.cache_write_tokens.",
    )
    reasoning_tokens: int = Field(
        default=0,
        ge=0,
        description="Total reasoning tokens included in out_tokens; mirrors Budget.reasoning_tokens.",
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
        description="How the final answer was produced (Finalization enum: 'llm', 'fallback', or 'none').",
    )

    @model_validator(mode='after')
    def _check_verified_consistency(self) -> Self:
        expected = self.reason is TerminationReason.DONE
        if self.verified is not expected:
            raise ValueError(
                f"verified={self.verified} is inconsistent with reason={self.reason.value!r}; "
                f"expected verified={expected}."
            )

        return self

    @model_validator(mode='after')
    def _check_finalization_consistency(self) -> Self:
        if self.finalization is Finalization.LLM and (self.answer is None or not self.answer.strip()):
            raise ValueError("Answer must be a non-empty string when finalization=LLM")

        return self

    @model_validator(mode='after')
    def _check_data_consistency(self) -> Self:
        if self.data is not None and (
                not self.verified or self.answer is None or not self.answer.strip()
        ):
            raise ValueError(
                "data can only be populated when verified is True and answer is a non-empty string."
            )

        return self
