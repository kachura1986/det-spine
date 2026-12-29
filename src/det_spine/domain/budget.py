import math
import time
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .._utils import validate_non_negative_finite_number, validate_non_negative_int
from .reason import TerminationReason

# Pre-flight threshold: do not start an LLM call when remaining tokens are strictly below this value
MIN_EXPECTED_TOKENS: Final[int] = 500
_BUDGET_WARNING_RATIO: Final[float] = 0.8
_TOKENS_PER_MILLION: Final[float] = 1_000_000.0


class TariffRates(BaseModel):
    """
    Immutable per-million token tariff schedule in a single billing currency (typically USD).

    CONTRACT: bills each token category at most once (no double-counting). For OpenAI and Gemini,
    ``cache_write_cost_per_million`` can remain ``None`` (no-op since ``cache_write_tokens == 0``),
    whereas for Anthropic / AWS Bedrock it should be set explicitly according to the configured
    cache TTL (e.g. 1.25x or 2.0x input cost).
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    input_cost_per_million: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Cost per 1M input tokens.",
    )
    output_cost_per_million: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Cost per 1M output tokens.",
    )
    cached_input_cost_per_million: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Optional cost per 1M cache-read input tokens; falls back to input_cost_per_million when None."
        ),
    )
    cache_write_cost_per_million: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Optional cost per 1M cache-write input tokens (e.g. Anthropic / AWS Bedrock); "
            "falls back to input_cost_per_million when None."
        ),
    )
    reasoning_output_cost_per_million: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Optional cost per 1M reasoning output tokens; falls back to output_cost_per_million when None."
        ),
    )

    @field_validator('*', mode='before')
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError('Tariff rate must be a non-negative finite number, not bool.')

        return value

    def calculate_cost(
            self,
            *,
            in_tokens: int,
            out_tokens: int,
            cached_tokens: int = 0,
            cache_write_tokens: int = 0,
            reasoning_tokens: int = 0,
    ) -> float:
        """
        Calculate estimated LLM call cost for the given token breakdown without double-counting.

        CONTRACT: requires all token counts to be non-negative strict ``int`` values (rejects ``bool``) and
        clamps inconsistent gateway breakdowns so billable token counts never go negative.

        Raises:
            ValueError: If any token count is negative or not a strict ``int``.
        """
        for label, count in (
                ('in_tokens', in_tokens),
                ('out_tokens', out_tokens),
                ('cached_tokens', cached_tokens),
                ('cache_write_tokens', cache_write_tokens),
                ('reasoning_tokens', reasoning_tokens),
        ):
            validate_non_negative_int(count, label=label)

        if in_tokens == 0 and out_tokens == 0:
            return 0.0

        eff_cached = min(cached_tokens, in_tokens)
        eff_cache_write = min(cache_write_tokens, in_tokens - eff_cached)
        billable_in = in_tokens - eff_cached - eff_cache_write
        eff_reasoning = min(reasoning_tokens, out_tokens)
        billable_out = out_tokens - eff_reasoning

        r_cached = (
            self.cached_input_cost_per_million
            if self.cached_input_cost_per_million is not None
            else self.input_cost_per_million
        )
        r_cache_write = (
            self.cache_write_cost_per_million
            if self.cache_write_cost_per_million is not None
            else self.input_cost_per_million
        )
        r_reasoning = (
            self.reasoning_output_cost_per_million
            if self.reasoning_output_cost_per_million is not None
            else self.output_cost_per_million
        )

        return (
                billable_in * self.input_cost_per_million
                + eff_cached * r_cached
                + eff_cache_write * r_cache_write
                + billable_out * self.output_cost_per_million
                + eff_reasoning * r_reasoning
        ) / _TOKENS_PER_MILLION


class _LLMUsage(BaseModel):
    """Per-call usage delta; validated before accumulation so negative values cannot refund budget."""

    model_config = ConfigDict(frozen=True)

    in_tokens: int = Field(ge=0, strict=True)
    out_tokens: int = Field(ge=0, strict=True)
    cached_tokens: int = Field(default=0, ge=0, strict=True)
    cache_write_tokens: int = Field(default=0, ge=0, strict=True)
    reasoning_tokens: int = Field(default=0, ge=0, strict=True)
    cost: float = Field(ge=0, allow_inf_nan=False)


class BudgetLimits(BaseModel):
    """
    Resource limits for an agent run.

    CONTRACT: the extra finalization call after ``max_steps`` does not increment the step counter.
    ``max_tokens`` stays ``gt=0`` (rather than ``>= MIN_EXPECTED_TOKENS``) so ad-hoc runs and tests
    can exercise ``BUDGET_TOKENS``; configured agents enforce the floor in ``AgentConfig``.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    max_steps: int = Field(
        gt=0,
        description=(
            "Maximum number of LLM decision steps. Each attempt of an LLM call (including retries of "
            "transient failures) consumes one step; max_steps=1 disables retry. When the limit is "
            "reached, one additional finalization call (tools disabled) may be made if allowed by policy "
            "and remaining wall-clock / token budgets."
        ),
    )
    max_seconds: float = Field(gt=0, allow_inf_nan=False, description="Maximum wall-clock time in seconds.")
    max_tokens: int = Field(gt=0, description="Token budget for LLM input and output.")
    max_cost: float = Field(
        ge=0,
        allow_inf_nan=False,
        description=(
            "Cost budget for LLM usage, in the currency of the configured tariff (typically USD). "
            "A value of 0 means a free model: the run proceeds as long as no nonzero cost is recorded."
        ),
    )


class Budget(BaseModel):
    """
    Tracks resource usage against the configured limits of an agent run.

    CONTRACT: usage is checked before/after resource-consuming operations, so tokens, time, and cost may
    temporarily exceed their limits before the run is stopped.
    """

    model_config = ConfigDict(validate_assignment=True, extra='forbid')

    limits: BudgetLimits
    started: float = Field(default_factory=time.monotonic, description="Monotonic start timestamp.")
    steps: int = Field(
        default=0,
        ge=0,
        description=(
            "LLM decision steps executed, including retries. Incremented before each LLM call attempt, "
            "so failed calls are also accounted for."
        ),
    )
    tokens: int = Field(default=0, ge=0, description="Total tokens consumed.")
    in_tokens: int = Field(
        default=0,
        ge=0,
        description="Total input tokens consumed (includes cached read and cache write tokens).",
    )
    out_tokens: int = Field(
        default=0,
        ge=0,
        description="Total output tokens consumed (includes reasoning tokens when reported by the provider).",
    )
    cached_tokens: int = Field(
        default=0,
        ge=0,
        description="Total cache-read tokens included in in_tokens.",
    )
    cache_write_tokens: int = Field(
        default=0,
        ge=0,
        description="Total cache-write tokens included in in_tokens.",
    )
    reasoning_tokens: int = Field(
        default=0,
        ge=0,
        description="Total reasoning tokens included in out_tokens.",
    )
    cost: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Accumulated cost of the run in the currency of the configured tariff."
    )

    def elapsed(self) -> float:
        """Return elapsed wall-clock seconds since the budget start."""
        return time.monotonic() - self.started

    def remaining_seconds(self) -> float:
        """Return remaining wall-clock seconds, clamped at 0.0."""
        return max(0.0, self.limits.max_seconds - self.elapsed())

    def remaining_tokens(self) -> int:
        """Return remaining token budget, clamped at 0."""
        return max(0, self.limits.max_tokens - self.tokens)

    def remaining_cost(self) -> float:
        """
        Return the remaining LLM cost budget.

        CONTRACT: returns ``math.inf`` for a free model (``max_cost == 0``), so callers must not treat the result as
        a finite cap.
        """
        if self.limits.max_cost == 0:
            return math.inf

        return max(0.0, self.limits.max_cost - self.cost)

    def remaining_steps(self) -> int:
        """Return remaining LLM decision steps, clamped at 0."""
        return max(0, self.limits.max_steps - self.steps)

    def can_start_step(self) -> bool:
        """Return True when the step limit has not yet been reached."""
        return self.steps < self.limits.max_steps

    def exceeded_without_steps(self) -> TerminationReason | None:
        """
        Check whether any budget limit other than steps has been reached or exceeded.

        CONTRACT: steps are intentionally not checked here — the final allowed LLM step must be processed
        before the run is stopped. Checks are ordered time → tokens → cost.
        """
        if self.elapsed() >= self.limits.max_seconds:
            return TerminationReason.BUDGET_TIME

        if self.tokens >= self.limits.max_tokens:
            return TerminationReason.BUDGET_TOKENS

        if self.limits.max_cost > 0:
            if self.cost >= self.limits.max_cost:
                return TerminationReason.BUDGET_COST
        elif self.cost > 0:
            return TerminationReason.BUDGET_COST

        return None

    def record_llm(
            self,
            in_tokens: int,
            out_tokens: int,
            cost: float,
            *,
            cached_tokens: int = 0,
            cache_write_tokens: int = 0,
            reasoning_tokens: int = 0,
    ) -> None:
        """
        Record resource usage for a completed LLM call atomically.

        Raises:
            ValidationError: If any per-call value is negative, token counts are not strict ints, or ``cost``
            is not finite.
        """
        usage = _LLMUsage(
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
            cost=cost,
        )
        new_tokens = self.tokens + usage.in_tokens + usage.out_tokens
        new_in_tokens = self.in_tokens + usage.in_tokens
        new_out_tokens = self.out_tokens + usage.out_tokens
        new_cached_tokens = self.cached_tokens + usage.cached_tokens
        new_cache_write_tokens = self.cache_write_tokens + usage.cache_write_tokens
        new_reasoning_tokens = self.reasoning_tokens + usage.reasoning_tokens
        new_cost = self.cost + usage.cost
        if not math.isfinite(new_cost):
            _LLMUsage(in_tokens=0, out_tokens=0, cost=new_cost)

        # Bypass repeated validate_assignment passes after single-pass _LLMUsage validation
        object.__setattr__(self, 'tokens', new_tokens)
        object.__setattr__(self, 'in_tokens', new_in_tokens)
        object.__setattr__(self, 'out_tokens', new_out_tokens)
        object.__setattr__(self, 'cached_tokens', new_cached_tokens)
        object.__setattr__(self, 'cache_write_tokens', new_cache_write_tokens)
        object.__setattr__(self, 'reasoning_tokens', new_reasoning_tokens)
        object.__setattr__(self, 'cost', new_cost)
        self.__pydantic_fields_set__.update((
            'tokens',
            'in_tokens',
            'out_tokens',
            'cached_tokens',
            'cache_write_tokens',
            'reasoning_tokens',
            'cost',
        ))

    def ratios(self) -> dict[str, float]:
        """Calculate utilization ratios for steps, time, tokens, and cost; values may exceed 1.0."""
        return {
            'steps': self.steps / max(self.limits.max_steps, 1),
            'time': self.elapsed() / max(self.limits.max_seconds, 1e-9),
            'tokens': self.tokens / max(self.limits.max_tokens, 1),
            'cost': self.cost / max(self.limits.max_cost, 1e-9),
        }

    def soft_warning(self) -> str | None:
        """
        Return a warning when any budget utilization reaches 80%, so the agent can finish before a hard stop.

        CONTRACT: returns the warning text when any budget utilization ratio reaches 80%; whether and how
        often it is injected into the prompt is controlled by the runtime.
        """
        worst = max(self.ratios().values())

        if worst >= _BUDGET_WARNING_RATIO or math.isclose(
                worst, _BUDGET_WARNING_RATIO, rel_tol=1e-9, abs_tol=1e-12
        ):
            return (
                "WARNING: more than 80% of the run budget has been used. Finish the task: "
                "provide the best available answer and explicitly list anything that remains unverified."
            )

        return None

    def snapshot(self, *, elapsed_seconds: float | None = None) -> dict[str, str]:
        """
        Return a human-readable snapshot of current budget usage.

        Args:
            elapsed_seconds: Optional pre-sampled wall-clock duration in seconds (defaults to ``self.elapsed()``)
                so callers can keep ``seconds`` consistent across trace fields and ``AgentResult``.

        Raises:
            ValueError: If ``elapsed_seconds`` is provided and is not a non-negative finite number.
        """
        if elapsed_seconds is None:
            elapsed = self.elapsed()
        else:
            validate_non_negative_finite_number(elapsed_seconds, label='elapsed_seconds')
            elapsed = float(elapsed_seconds)

        return {
            'steps': f'{self.steps}/{self.limits.max_steps}',
            'tokens': f'{self.tokens}/{self.limits.max_tokens}',
            'cost': f'{self.cost:.6f}/{self.limits.max_cost}',
            'seconds': f'{elapsed:.1f}/{self.limits.max_seconds}',
        }
