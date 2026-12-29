"""Unit tests for deterministic fallback, unpaired tool-call closing, and pre-flight cost checks in det_spine.runtime.finalizer."""
import pytest
from _testing import (
    collect_tool_ids,
    make_budget_limits,
    make_run_deps,
    make_task,
    make_text_model,
    read_jsonl,
)
from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import AgentPolicy, Finalization, TariffRates, Trace, TraceWriter
from det_spine.runtime.deps import LLMRunConfig, ToolRunState
from det_spine.runtime.finalizer import FINALIZE_ANCHOR, deterministic_fallback, finalize_after_max_steps
from det_spine.runtime.history import messages_to_canonical_history

# ---------------------------------------------------------------------------
# Deterministic fallback — direct unit tests
# ---------------------------------------------------------------------------

def test_deterministic_fallback_uses_last_tool_ok():
    """When last_tool_ok is set, it is used verbatim at the end of the answer, not embedded mid-template."""
    history = [
        {"role": "tool", "content": "ERROR execution_failed. boom."},
        {"role": "tool", "content": "older-ok"},
    ]
    result = deterministic_fallback(history, '{"id": 1, "name": "ok"}')

    assert result is not None
    assert result.startswith(
        "The model could not produce a final answer within the step limit."
    )
    assert result.endswith('\n{"id": 1, "name": "ok"}')


def test_deterministic_fallback_does_not_cap_last_tool_ok():
    """last_tool_ok is already capped upstream, so deterministic_fallback must pass it through verbatim without re-truncating."""
    big = 'x' * 100_000
    result = deterministic_fallback([{"role": "tool", "content": big}], big)

    assert result is not None
    assert big in result  # passed through verbatim — no re-truncation


def test_deterministic_fallback_returns_error_explanation_when_all_errors():
    """Surface tool failure details when no tool succeeded (last_tool_ok=None) instead of returning None."""
    history = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "content": "ERROR execution_failed. boom."},
    ]
    result = deterministic_fallback(history, None)

    assert result is not None
    assert "ERROR" in result


def test_deterministic_fallback_extracts_error_from_tool_failed_canonical_history():
    """Canonical history built from a ToolFailed ToolReturnPart surfaces its error message in deterministic_fallback."""
    messages = [
        ModelRequest(parts=[
            ToolReturnPart(
                tool_name="failing",
                content="ERROR execution_failed. Tool 'failing' failed due to an internal error.",
                tool_call_id="c1",
                outcome="failed",
            ),
        ]),
    ]
    canonical = messages_to_canonical_history(messages)
    result = deterministic_fallback(canonical, None)

    assert result is not None
    assert "The last tool call failed:\n" in result
    assert "ERROR execution_failed. Tool 'failing' failed due to an internal error." in result


def test_deterministic_fallback_returns_none_when_no_tools():
    """No tool messages at all → None (caller leaves answer=None)."""
    history = [{"role": "user", "content": "hi"}]
    result = deterministic_fallback(history, None)

    assert result is None


def test_deterministic_fallback_empty_string_last_tool_ok_takes_success_branch():
    """Empty-string last_tool_ok is treated as set (``is not None``); tightening to ``if last_tool_ok:`` would flip this path."""
    history = [{"role": "tool", "content": "ERROR execution_failed. boom."}]

    result = deterministic_fallback(history, "")

    assert result is not None
    assert "Here is the most recent tool result:" in result
    # Success branch must not fall through to the error-explanation content.
    assert "ERROR" not in result


def test_deterministic_fallback_selects_last_error_and_handles_none():
    """Avoid TypeError on content=None and report only the latest tool error, not stale earlier ones."""
    history = [
        {"role": "tool", "content": "first error"},
        {"role": "tool", "content": None},
        {"role": "assistant", "content": "thinking"},
    ]
    result = deterministic_fallback(history, None)

    assert result is not None
    assert "The last tool call failed:\n" in result
    assert not result.endswith("first error")


# ---------------------------------------------------------------------------
# Unpaired tool call closing in finalize_after_max_steps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("captured", "expected_ids"),
    [
        (
                [
                    ModelRequest(parts=[UserPromptPart(content="run batch")]),
                    ModelResponse(parts=[
                        ToolCallPart(tool_name="echo", args={"value": "one"}, tool_call_id="c1"),
                        ToolCallPart(tool_name="echo", args={"value": "two"}, tool_call_id="c2"),
                    ]),
                    ModelRequest(parts=[
                        ToolReturnPart(tool_name="echo", content="PAYLOAD:one", tool_call_id="c1"),
                    ]),
                ],
                {"c1", "c2"},
        ),
        (
                [
                    ModelRequest(parts=[UserPromptPart(content="run aborted step")]),
                    ModelResponse(parts=[
                        ToolCallPart(tool_name="echo", args={"value": "only"}, tool_call_id="c_orphan"),
                    ]),
                ],
                {"c_orphan"},
        ),
    ],
    ids=["partial_batch_missing_second_return", "trailing_response_without_any_return"],
)
async def test_finalize_after_max_steps_closes_unpaired_tool_calls(
        captured: list[ModelMessage],
        expected_ids: set[str],
) -> None:
    """finalize_after_max_steps pairs every orphaned ToolCallPart with a synthetic ToolReturnPart before calling the model."""
    sent_messages: list[ModelMessage] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        sent_messages.extend(messages)
        return ModelResponse(
            parts=[TextPart(content="synthesized final answer")],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    base_model = FunctionModel(_handler, model_name="fake-finalizer")
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
    deps, trace = make_run_deps(
        policy=policy,
        tools=ToolRunState.from_policy(
            policy,
            has_tool_results=True,
            last_tool_ok="PAYLOAD:one",
        ),
        max_steps=1,
        max_tokens=5000,
        steps=1,
    )
    with trace:
        answer, finalization = await finalize_after_max_steps(
            base_model=base_model,
            deps=deps,
            captured=captured,
        )

    assert answer == "synthesized final answer"
    assert finalization is Finalization.LLM

    call_ids, return_ids = collect_tool_ids(sent_messages)
    return_parts = [
        part
        for msg in sent_messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]

    assert call_ids == expected_ids
    assert return_ids == expected_ids
    assert len(return_parts) == len(expected_ids)
    if "c1" in expected_ids:
        c1_return = next(part for part in return_parts if part.tool_call_id == "c1")
        assert c1_return.content == "PAYLOAD:one"


# ---------------------------------------------------------------------------
# Finalize warning: output_schema JSON instruction suffix
# ---------------------------------------------------------------------------

class _FinalizerProbeSchema(BaseModel):
    intent: str


@pytest.mark.parametrize('with_schema', [True, False], ids=['with_output_schema', 'without_output_schema'])
async def test_finalize_after_max_steps_json_suffix_depends_on_output_schema(with_schema: bool) -> None:
    """The finalize warning carries the raw-JSON instruction suffix only when task.output_schema is configured."""
    sent_messages: list[ModelMessage] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        sent_messages.extend(messages)
        return ModelResponse(
            parts=[TextPart(content='{"intent": "support"}')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    base_model = FunctionModel(_handler, model_name='fake-finalizer-schema')
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
    task = make_task(
        output_schema=_FinalizerProbeSchema if with_schema else None,
        budget_limits=make_budget_limits(max_steps=1, max_tokens=5000),
    )
    deps, trace = make_run_deps(
        task=task,
        policy=policy,
        tools=ToolRunState.from_policy(
            policy,
            has_tool_results=True,
            last_tool_ok='PAYLOAD:one',
        ),
        max_steps=1,
        max_tokens=5000,
        steps=1,
    )
    with trace:
        await finalize_after_max_steps(
            base_model=base_model,
            deps=deps,
            captured=[
                ModelRequest(parts=[UserPromptPart(content='run batch')]),
                ModelResponse(parts=[
                    ToolCallPart(tool_name='echo', args={'value': 'one'}, tool_call_id='c1'),
                ]),
                ModelRequest(parts=[
                    ToolReturnPart(tool_name='echo', content='PAYLOAD:one', tool_call_id='c1'),
                ]),
            ],
        )

    instructions = '\n'.join(
        msg.instructions
        for msg in sent_messages
        if isinstance(msg, ModelRequest) and getattr(msg, 'instructions', None)
    )
    assert FINALIZE_ANCHOR in instructions
    has_json_suffix = 'single raw JSON object' in instructions
    assert has_json_suffix is with_schema


# ---------------------------------------------------------------------------
# Pre-flight cost checks in finalize_after_max_steps
# ---------------------------------------------------------------------------

async def test_finalize_after_max_steps_enforces_remaining_cost_and_preflight_estimate(
        trace_writer: TraceWriter,
) -> None:
    """finalize_after_max_steps skips LLM when remaining_cost <= 0 or pre-flight estimate exceeds remaining_cost, while allowing max_cost=0 and tariff=None."""
    captured: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="x" * 2_000)]),
        ModelResponse(parts=[ToolCallPart(tool_name="echo", args={"value": "saved"}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="echo", content="PAYLOAD:saved", tool_call_id="c1")]),
    ]
    high_tariff = TariffRates(input_cost_per_million=100.0, output_cost_per_million=100.0)
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)

    # (A) remaining_cost <= 0.0 (even with tariff=None) skips LLM and emits single budget_exhausted fallback
    with Trace(trace_writer) as trace_zero:
        deps_zero, _ = make_run_deps(
            trace=trace_zero,
            policy=policy,
            llm=LLMRunConfig(tariff=None),
            tools=ToolRunState.from_policy(policy, has_tool_results=True, last_tool_ok="PAYLOAD:saved"),
            max_steps=1,
            max_tokens=5000,
            max_cost=0.05,
            steps=1,
        )
        deps_zero.budget.cost = 0.05
        ans_zero, fin_zero = await finalize_after_max_steps(
            base_model=make_text_model("synthesized final answer", model_name="fake-finalizer-cost"),
            deps=deps_zero,
            captured=captured,
        )
    assert trace_writer.flush()
    assert deps_zero.budget.tokens == 0
    assert fin_zero is Finalization.FALLBACK
    assert ans_zero is not None and "PAYLOAD:saved" in ans_zero
    assert trace_zero.path is not None
    fb_zero = [r for r in read_jsonl(trace_zero.path) if r.get("kind") == "finalization_fallback"]
    assert len(fb_zero) == 1 and fb_zero[0]["message"] == "budget_exhausted"

    # (B) Positive remaining_cost (0.01) below estimated_min_cost (~0.053) skips LLM with budget_exhausted
    with Trace(trace_writer) as trace_pre:
        deps_pre, _ = make_run_deps(
            trace=trace_pre,
            policy=policy,
            llm=LLMRunConfig(tariff=high_tariff),
            tools=ToolRunState.from_policy(policy, has_tool_results=True, last_tool_ok="PAYLOAD:saved"),
            max_steps=1,
            max_tokens=5000,
            max_cost=0.02,
            steps=1,
        )
        deps_pre.budget.cost = 0.01
        ans_pre, fin_pre = await finalize_after_max_steps(
            base_model=make_text_model("synthesized final answer", model_name="fake-finalizer-cost"),
            deps=deps_pre,
            captured=captured,
        )
    assert trace_writer.flush()
    assert deps_pre.budget.tokens == 0
    assert fin_pre is Finalization.FALLBACK
    assert ans_pre is not None and "PAYLOAD:saved" in ans_pre
    assert trace_pre.path is not None
    recs_pre = read_jsonl(trace_pre.path)
    fb_pre = [r for r in recs_pre if r.get("kind") == "finalization_fallback"]
    assert len(fb_pre) == 1 and fb_pre[0]["message"] == "budget_exhausted"
    assert not any(r["t"] == "finalize" for r in recs_pre)
    assert not any(r.get("kind") == "finalization_overrun" for r in recs_pre)

    # (C) Free model (max_cost=0.0 -> remaining_cost is inf) proceeds even with high tariff
    deps_free, trace_free = make_run_deps(
        policy=policy,
        llm=LLMRunConfig(tariff=high_tariff),
        tools=ToolRunState.from_policy(policy, has_tool_results=True, last_tool_ok="PAYLOAD:saved"),
        max_steps=1,
        max_tokens=5000,
        max_cost=0.0,
        steps=1,
    )
    with trace_free:
        ans_free, fin_free = await finalize_after_max_steps(
            base_model=make_text_model("synthesized final answer", model_name="fake-finalizer-cost"),
            deps=deps_free,
            captured=captured,
        )
    assert deps_free.budget.tokens == 15
    assert fin_free is Finalization.LLM
    assert ans_free == "synthesized final answer"

    # (D) Paid model with remaining_cost > 0 and tariff=None skips heuristic estimate and runs LLM
    deps_no_tariff, trace_no_tariff = make_run_deps(
        policy=policy,
        llm=LLMRunConfig(tariff=None),
        tools=ToolRunState.from_policy(policy, has_tool_results=True, last_tool_ok="PAYLOAD:saved"),
        max_steps=1,
        max_tokens=5000,
        max_cost=0.001,
        steps=1,
    )
    with trace_no_tariff:
        ans_nt, fin_nt = await finalize_after_max_steps(
            base_model=make_text_model("synthesized final answer", model_name="fake-finalizer-cost"),
            deps=deps_no_tariff,
            captured=captured,
        )
    assert deps_no_tariff.budget.tokens == 15
    assert fin_nt is Finalization.LLM
    assert ans_nt == "synthesized final answer"
