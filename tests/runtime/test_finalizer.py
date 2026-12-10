"""Unit tests for deterministic fallback and unpaired tool-call closing in det_spine.runtime.finalizer."""
import pytest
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

from det_spine import AgentPolicy, Budget, BudgetLimits, Finalization, Task, Trace
from det_spine.runtime.deps import PydanticRunDeps, ToolRunState
from det_spine.runtime.finalizer import deterministic_fallback, finalize_after_max_steps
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
    """last_tool_ok is already capped upstream (ToolRegistry.invoke -> truncate_text); deterministic_fallback
    must not re-truncate it (double-truncation embeds duplicate markers).

    The `big in result` assertion is the sole guard: any re-truncation drops the contiguous
    100_000-char run. Format details are not asserted.
    """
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
    limits = BudgetLimits(max_steps=1, max_seconds=30.0, max_tokens=5000, max_cost=0.5)
    budget = Budget(limits=limits, steps=1)
    policy = AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True)
    task = Task(
        system_prompt="You are a helpful agent.",
        initial_messages=[{"role": "user", "content": "hi"}],
        budget_limits=limits,
    )
    with Trace(None) as trace:
        deps = PydanticRunDeps.create(
            task=task,
            trace=trace,
            budget=budget,
            policy=policy,
            tools=ToolRunState.from_policy(
                policy,
                has_tool_results=True,
                last_tool_ok="PAYLOAD:one",
            ),
        )
        answer, finalization = await finalize_after_max_steps(
            base_model=base_model,
            deps=deps,
            captured=captured,
        )

    assert answer == "synthesized final answer"
    assert finalization is Finalization.LLM

    call_ids = {
        part.tool_call_id
        for msg in sent_messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    }
    return_parts = [
        part
        for msg in sent_messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    return_ids = {part.tool_call_id for part in return_parts}

    assert call_ids == expected_ids
    assert return_ids == expected_ids
    assert len(return_parts) == len(expected_ids)
    if "c1" in expected_ids:
        c1_return = next(part for part in return_parts if part.tool_call_id == "c1")
        assert c1_return.content == "PAYLOAD:one"
