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
    {"history_len": -1},
    {"cost": -0.01},
    {"cost": float("inf")},
    {"cost": float("-inf")},
    {"cost": float("nan")},
    {"seconds": -0.1},
    {"seconds": float("inf")},
    {"seconds": float("-inf")},
    {"seconds": float("nan")},
], ids=['steps_neg', 'tokens_neg', 'history_len_neg', 'cost_neg', 'cost_inf', 'cost_neg_inf', 'cost_nan', 'seconds_neg',
        'seconds_inf', 'seconds_neg_inf', 'seconds_nan'])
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
