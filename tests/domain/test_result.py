"""Unit tests for AgentResult: finalization enum, defaults, invariants, and numeric bounds."""
import pytest
from pydantic import ValidationError

from det_spine import AgentResult, Finalization, TerminationReason

# ---------------------------------------------------------------------------
# AgentResult: finalization enum, defaults, and agent_name serialization
# ---------------------------------------------------------------------------

def test_agent_result_finalization_enum():
    """Finalization.LLM/FALLBACK/NONE serialize to 'llm'/'fallback'/'none' (StrEnum)."""
    for value, expected in [
        (Finalization.LLM, "llm"),
        (Finalization.FALLBACK, "fallback"),
        (Finalization.NONE, "none"),
    ]:
        r = AgentResult(
            run_id="r1",
            reason=TerminationReason.BUDGET_STEPS,
            answer="x",
            steps=1,
            tokens=1,
            cost=0.0,
            seconds=0.1,
            history_len=1,
            trace_path="/tmp/t",
            finalization=value,
        )
        assert r.model_dump(mode="json")["finalization"] == expected


def test_agent_result_defaults_and_agent_name_serialization():
    """AgentResult defaults agent_name to None, verified to False (rejected for DONE), and finalization to NONE, and preserves explicit agent_name."""
    default_r = AgentResult(
        run_id="r1",
        reason=TerminationReason.DONE_UNVERIFIED,
        answer="x",
        steps=1,
        tokens=1,
        cost=0.0,
        seconds=0.1,
        history_len=1,
        trace_path="/tmp/t",
    )
    assert default_r.agent_name is None
    assert default_r.verified is False
    assert default_r.finalization == Finalization.NONE
    assert default_r.in_tokens == 0
    assert default_r.out_tokens == 0
    assert default_r.cached_tokens == 0
    assert default_r.cache_write_tokens == 0
    assert default_r.reasoning_tokens == 0

    with pytest.raises(ValidationError, match="verified"):
        AgentResult(
            run_id="r1",
            reason=TerminationReason.DONE,
            answer="ok",
            steps=1,
            tokens=1,
            cost=0.0,
            seconds=0.1,
            history_len=1,
            trace_path=None,
        )

    named_r = AgentResult(
        run_id="r1",
        agent_name="classifier_agent",
        reason=TerminationReason.DONE_UNVERIFIED,
        answer="x",
        steps=1,
        tokens=1,
        cost=0.0,
        seconds=0.1,
        history_len=1,
        trace_path="/tmp/t",
    )
    assert named_r.agent_name == "classifier_agent"
    assert named_r.model_dump()["agent_name"] == "classifier_agent"


def test_agent_result_token_breakdown_defaults_serialization_and_tokens_compatibility():
    """AgentResult defaults all 5 token breakdown fields to 0 for direct tokens=1 construction and serializes them via model_dump()."""
    minimal = AgentResult(**_done_kwargs(tokens=1))
    dumped_minimal = minimal.model_dump()
    assert minimal.tokens == 1
    assert dumped_minimal["in_tokens"] == 0
    assert dumped_minimal["out_tokens"] == 0
    assert dumped_minimal["cached_tokens"] == 0
    assert dumped_minimal["cache_write_tokens"] == 0
    assert dumped_minimal["reasoning_tokens"] == 0

    detailed = AgentResult(
        **_done_kwargs(
            tokens=150,
            in_tokens=100,
            out_tokens=50,
            cached_tokens=20,
            cache_write_tokens=10,
            reasoning_tokens=15,
        )
    )
    dumped = detailed.model_dump()
    assert dumped["tokens"] == 150
    assert dumped["in_tokens"] == 100
    assert dumped["out_tokens"] == 50
    assert dumped["cached_tokens"] == 20
    assert dumped["cache_write_tokens"] == 10
    assert dumped["reasoning_tokens"] == 15


# ---------------------------------------------------------------------------
# AgentResult: verified invariant, finalization consistency, and bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reason", list(TerminationReason), ids=lambda r: r.value)
def test_agent_result_enforces_verified_iff_done_invariant(reason: TerminationReason):
    """AgentResult requires verified=True iff reason is TerminationReason.DONE across all termination reasons."""
    expected_verified = reason is TerminationReason.DONE
    base_kwargs = {
        "run_id": "r1",
        "reason": reason,
        "answer": "ok",
        "steps": 1,
        "tokens": 1,
        "cost": 0.0,
        "seconds": 0.1,
        "history_len": 1,
        "trace_path": None,
    }

    valid = AgentResult(**base_kwargs, verified=expected_verified)
    assert valid.verified is expected_verified

    with pytest.raises(ValidationError, match="verified"):
        AgentResult(**base_kwargs, verified=not expected_verified)


@pytest.mark.parametrize("bad_answer", [None, "", "   ", "\n\t "])
def test_agent_result_rejects_llm_finalization_without_answer(bad_answer):
    """AgentResult enforces _check_finalization_consistency: Finalization.LLM requires a non-whitespace answer."""
    with pytest.raises(ValidationError, match="finalization=LLM"):
        AgentResult(
            run_id="r1",
            reason=TerminationReason.BUDGET_STEPS,
            answer=bad_answer,
            steps=1,
            tokens=1,
            cost=0.0,
            seconds=0.1,
            history_len=1,
            trace_path=None,
            finalization=Finalization.LLM,
        )


@pytest.mark.parametrize("finalization,answer", [
    (Finalization.LLM, "synthesized answer"),
    (Finalization.FALLBACK, None),
    (Finalization.NONE, None),
])
def test_agent_result_accepts_valid_finalization_answer_pairs(finalization: Finalization, answer: str | None):
    """Positive controls: Finalization.LLM with non-empty answer and FALLBACK/NONE with answer=None succeed."""
    r = AgentResult(
        run_id="r1",
        reason=TerminationReason.BUDGET_STEPS,
        answer=answer,
        steps=1,
        tokens=1,
        cost=0.0,
        seconds=0.1,
        history_len=1,
        trace_path=None,
        finalization=finalization,
    )
    assert r.finalization is finalization
    assert r.answer == answer


@pytest.mark.parametrize("overrides", [
    {"steps": -1},
    {"tokens": -1},
    {"in_tokens": -1},
    {"out_tokens": -1},
    {"cached_tokens": -1},
    {"cache_write_tokens": -1},
    {"reasoning_tokens": -1},
    {"history_len": -1},
    {"cost": -0.01},
    {"cost": float("inf")},
    {"cost": float("-inf")},
    {"cost": float("nan")},
    {"seconds": -0.1},
    {"seconds": float("inf")},
    {"seconds": float("-inf")},
    {"seconds": float("nan")},
], ids=[
    'steps_neg',
    'tokens_neg',
    'in_tokens_neg',
    'out_tokens_neg',
    'cached_tokens_neg',
    'cache_write_tokens_neg',
    'reasoning_tokens_neg',
    'history_len_neg',
    'cost_neg',
    'cost_inf',
    'cost_neg_inf',
    'cost_nan',
    'seconds_neg',
    'seconds_inf',
    'seconds_neg_inf',
    'seconds_nan',
])
def test_agent_result_rejects_invalid_numeric_bounds(overrides: dict):
    """AgentResult rejects negative counters and non-finite (inf/nan) cost or seconds."""
    kwargs = {
        "run_id": "r1",
        "reason": TerminationReason.DONE,
        "verified": True,
        "answer": "ok",
        "steps": 1,
        "tokens": 1,
        "cost": 0.0,
        "seconds": 0.1,
        "history_len": 1,
        "trace_path": None,
        **overrides,
    }
    with pytest.raises(ValidationError):
        AgentResult(**kwargs)


# ---------------------------------------------------------------------------
# AgentResult: data invariant (structured output)
# ---------------------------------------------------------------------------

def _done_kwargs(**overrides) -> dict:
    kwargs = {
        "run_id": "r1",
        "reason": TerminationReason.DONE,
        "verified": True,
        "answer": '{"intent": "support"}',
        "steps": 1,
        "tokens": 1,
        "cost": 0.0,
        "seconds": 0.1,
        "history_len": 1,
        "trace_path": None,
    }
    kwargs.update(overrides)
    return kwargs


def test_agent_result_accepts_data_for_verified_done_with_answer():
    """data is populated only for verified DONE runs with a non-empty answer."""
    r = AgentResult(**_done_kwargs(data={"intent": "support", "priority": "high"}))
    assert r.data == {"intent": "support", "priority": "high"}

    r_none = AgentResult(**_done_kwargs())
    assert r_none.data is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"reason": TerminationReason.DONE_UNVERIFIED, "verified": False},
        {"reason": TerminationReason.BUDGET_STEPS, "verified": False},
        {"answer": None},
        {"answer": ""},
        {"answer": "   "},
    ],
    ids=[
        "done_unverified_reason",
        "budget_reason",
        "answer_none",
        "answer_empty",
        "answer_blank",
    ],
)
def test_agent_result_rejects_data_without_verified_done_answer(overrides: dict):
    """data cannot be populated unless verified=True, reason=DONE, and answer is non-empty."""
    with pytest.raises(ValidationError, match="data can only be populated"):
        AgentResult(**_done_kwargs(data={"a": 1}, **overrides))


def test_agent_result_rejects_data_when_verified_false_with_done_reason():
    """verified=False with reason=DONE and data fails validation (verified invariant or data invariant)."""
    with pytest.raises(ValidationError):
        AgentResult(**_done_kwargs(data={"a": 1}, verified=False))
