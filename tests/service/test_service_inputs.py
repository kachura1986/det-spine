"""Tests for AgentService.__init__ fail-fast validation, pre-slot input checks, attachment byte limits, and snapshotting."""
import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from _testing import (
    BAD_BLANK_STRS,
    BAD_POSITIVE_FLOATS,
    BAD_POSITIVE_INTS,
    FakeRunner,
    assert_free_slots,
    async_verifier,
    make_agent_config,
    make_budget_limits,
    make_mutable_binary_content,
    make_pydantic_runner,
    make_text_model,
    spy_to_thread,
    user_msg,
)
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.domain._snapshot as snapshot_mod
import det_spine.domain.task as task_mod
import det_spine.runtime.runner as runner_mod
import det_spine.service as service_mod
from det_spine import (
    DEFAULT_EVENT_SINK_TIMEOUT_SECONDS,
    ContextLimits,
    MessageContent,
    Task,
    TerminationReason,
    Trace,
    build_agent_services,
)
from det_spine.domain import PostconditionSpec
from det_spine.service import AgentService


@dataclass(frozen=True)
class _StrMessage:
    """Narrow covariant Message implementation with ``content: str``."""

    role: Literal["user"]
    content: str


@dataclass(frozen=True)
class _MultimodalMessage:
    """Covariant Message implementation carrying multimodal sequences."""

    role: Literal["user", "assistant"]
    content: MessageContent


# ---------------------------------------------------------------------------
# AgentService.__init__ fail-fast validation
# ---------------------------------------------------------------------------

def test_system_prompt_and_agent_name_validation_in_init_fails_fast(service_kwargs):
    """AgentService.__init__ allows empty system_prompt, rejects non-str system_prompt with TypeError, and rejects invalid agent_name with ValueError."""
    for valid_prompt in ("", "   "):
        svc = AgentService(
            **{**service_kwargs, "system_prompt": valid_prompt},
            semaphore=asyncio.Semaphore(1),
        )
        assert svc._system_prompt == valid_prompt

    for bad_prompt in (None, 123, ["sys"], b"sys"):
        with pytest.raises(TypeError, match="system_prompt must be a str"):
            AgentService(
                **{**service_kwargs, "system_prompt": bad_prompt},
                semaphore=asyncio.Semaphore(1),
            )

    for bad_agent_name in (*BAD_BLANK_STRS, 123, ["agent"]):
        with pytest.raises(ValueError, match="agent_name"):
            AgentService(
                **service_kwargs,
                semaphore=asyncio.Semaphore(1),
                agent_name=bad_agent_name,  # type: ignore[arg-type]
            )


def test_queue_timeout_seconds_validation_in_init_fails_fast(service_kwargs):
    """AgentService.__init__ accepts None or positive finite queue_timeout_seconds and rejects invalid values."""
    for valid_timeout in (None, 1, 0.25):
        svc = AgentService(
            **service_kwargs,
            semaphore=asyncio.Semaphore(1),
            queue_timeout_seconds=valid_timeout,
        )
        assert svc._queue_timeout_seconds == valid_timeout

    for bad_timeout in BAD_POSITIVE_FLOATS:
        with pytest.raises(ValueError, match="queue_timeout_seconds"):
            AgentService(
                **service_kwargs,
                semaphore=asyncio.Semaphore(1),
                queue_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )


def test_invalid_postcondition_name_in_init_fails_fast(service_kwargs):
    """Invalid, orphan, or conflicting postcondition_name fails fast in AgentService.__init__."""
    runner = FakeRunner()

    with pytest.raises(ValueError, match="postcondition is None"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=None,
            postcondition_name="orphan_rule",
        )

    with pytest.raises(ValueError, match="postcondition_name"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=lambda _a: (True, "ok"),
            postcondition_name="   ",
        )

    with pytest.raises(ValueError, match="conflicts with external name 'other_rule'"):
        AgentService(
            **{**service_kwargs, "runner": runner},
            semaphore=asyncio.Semaphore(1),
            postcondition=PostconditionSpec(fn=async_verifier, name="spec_rule"),
            postcondition_name="other_rule",
        )


def test_agent_semaphore_same_instance_as_global_fails_fast(service_kwargs):
    """Passing the same Semaphore instance to both semaphore and agent_semaphore raises ValueError."""
    shared = asyncio.Semaphore(2)
    with pytest.raises(ValueError, match="agent_semaphore"):
        AgentService(**service_kwargs, semaphore=shared, agent_semaphore=shared)


@pytest.mark.parametrize("bad_timeout", BAD_POSITIVE_FLOATS)
def test_service_validates_sink_timeout_seconds_and_runner_timeout_fail_fast(
        service_kwargs,
        bad_timeout: Any,
):
    """AgentService.__init__ validates sink_timeout_seconds and inherited runner.sink_timeout_seconds fail-fast."""
    with pytest.raises(ValueError, match="sink_timeout_seconds"):
        AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1), sink_timeout_seconds=bad_timeout)

    class _BadTimeoutRunner(FakeRunner):
        sink_timeout_seconds = bad_timeout

    with pytest.raises(ValueError, match="runner.sink_timeout_seconds"):
        AgentService(
            **{**service_kwargs, "runner": _BadTimeoutRunner()},
            semaphore=asyncio.Semaphore(1),
        )


def test_service_inherits_runner_sink_timeout_seconds_and_allows_explicit_override(service_kwargs):
    """AgentService defaults to runner.sink_timeout_seconds when present, else DEFAULT_EVENT_SINK_TIMEOUT_SECONDS, and allows explicit override including None."""
    plain_svc = AgentService(**service_kwargs, semaphore=asyncio.Semaphore(1))
    assert plain_svc._sink_timeout_seconds == DEFAULT_EVENT_SINK_TIMEOUT_SECONDS

    runner_with_custom = make_pydantic_runner(sink_timeout_seconds=1.25)
    assert runner_with_custom.sink_timeout_seconds == 1.25

    inherited_svc = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
    )
    assert inherited_svc._sink_timeout_seconds == 1.25

    overridden_none = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
        sink_timeout_seconds=None,
    )
    assert overridden_none._sink_timeout_seconds is None

    overridden_val = AgentService(
        **{**service_kwargs, "runner": runner_with_custom},
        semaphore=asyncio.Semaphore(1),
        sink_timeout_seconds=0.5,
    )
    assert overridden_val._sink_timeout_seconds == 0.5


# ---------------------------------------------------------------------------
# Pre-slot validation & attachment byte limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("messages", "run_kwargs", "expected_exc", "expected_match"),
    [
        ([], {}, ValueError, "Messages cannot be empty"),
        ([user_msg(role="system", content="bad")], {}, ValueError, "only 'user' and 'assistant' are allowed"),
        ([user_msg(content=[{"type": "audio", "data": "x"}])], {}, ValueError, None),  # type: ignore[arg-type]
        ([user_msg("hi")], {"metadata": ["not-a-mapping"]}, TypeError, "metadata must be a Mapping"),
        ([user_msg()], {"postcondition": "not-callable"}, TypeError, "callable or PostconditionSpec"),
        ([user_msg()], {"postcondition": 123}, TypeError, "callable or PostconditionSpec"),
        (
                [user_msg()],
                {
                    "postcondition": PostconditionSpec(fn=async_verifier, name="spec_rule"),
                    "postcondition_name": "other_rule",
                },
                ValueError,
                "conflicts with external name",
        ),
        ([user_msg()], {"postcondition_name": "orphan_override"}, ValueError, "explicit postcondition override"),
        (
                [user_msg()],
                {"postcondition": None, "postcondition_name": "orphan_disable"},
                ValueError,
                "postcondition is None",
        ),
        ([user_msg()], {"postcondition": None, "postcondition_name": "   "}, ValueError, "postcondition_name"),
        (
                [user_msg()],
                {"postcondition": lambda _a: (True, "ok"), "postcondition_name": "   "},
                ValueError,
                "postcondition_name",
        ),
    ],
    ids=[
        "empty_messages",
        "invalid_role",
        "invalid_multimodal",
        "invalid_metadata",
        "postcondition_str",
        "postcondition_int",
        "postcondition_spec_name_conflict",
        "orphan_postcondition_name",
        "postcondition_none_with_name",
        "postcondition_none_with_blank_name",
        "postcondition_override_with_blank_name",
    ],
)
async def test_run_validation_fails_before_semaphore_and_trace(
        service_kwargs,
        trace_writer,
        messages: Any,
        run_kwargs: dict[str, Any],
        expected_exc: type[Exception],
        expected_match: str | None,
):
    """Input validation in run() raises BEFORE acquiring the semaphore and writes no Trace file."""
    runner = FakeRunner()
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
        postcondition=lambda _a: (True, "ok"),
        postcondition_name="default_rule",
    )

    # Hold the only slot so any attempt to acquire the semaphore would raise AgentQueueTimeoutError.
    await semaphore.acquire()
    try:
        with pytest.raises(expected_exc, match=expected_match):
            await service.run(messages, **run_kwargs)
    finally:
        semaphore.release()

    assert trace_writer.flush()
    assert runner.calls == []
    assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
    await assert_free_slots(semaphore, 1)


async def test_service_max_attachment_bytes_validation_and_pre_semaphore_rejection(
        service_kwargs,
        trace_writer,
):
    """max_attachment_bytes is validated in __init__ and enforced in run() BEFORE semaphore acquisition and Trace creation."""
    for bad_limit in BAD_POSITIVE_INTS:
        with pytest.raises(ValueError, match="max_attachment_bytes"):
            AgentService(
                **service_kwargs,
                semaphore=asyncio.Semaphore(1),
                max_attachment_bytes=bad_limit,  # type: ignore[arg-type]
            )

    runner = FakeRunner()
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
        max_attachment_bytes=8,
    )

    oversized = BinaryContent(data=b"0123456789", media_type="image/png")
    await semaphore.acquire()
    try:
        with pytest.raises(ValueError, match="max_attachment_bytes"):
            await service.run([_MultimodalMessage(role="user", content=[oversized])])
    finally:
        semaphore.release()

    assert trace_writer.flush()
    assert runner.calls == []
    assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
    await assert_free_slots(semaphore, 1)


async def test_runner_preflight_and_builder_enforce_context_max_attachment_bytes(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct PydanticAgentRunner.run() rejects oversized attachments before adapt_initial_messages, and build_agent_services wires it into AgentService."""
    model_calls = 0
    adapt_calls = 0
    adapt_kwargs: list[dict[str, Any]] = []
    real_adapt = runner_mod.adapt_initial_messages

    def _spy_adapt(messages: Any, **kwargs: Any) -> Any:
        nonlocal adapt_calls
        adapt_calls += 1
        adapt_kwargs.append(dict(kwargs))
        return real_adapt(messages, **kwargs)

    monkeypatch.setattr(runner_mod, "adapt_initial_messages", _spy_adapt)

    def _counting_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        del messages, info
        model_calls += 1
        return ModelResponse(
            parts=[TextPart(content="ok")],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    runner = make_pydantic_runner(
        model=FunctionModel(_counting_handler, model_name="fake-preflight"),
        context_limits=ContextLimits(max_attachment_bytes=8),
    )
    assert runner.max_attachment_bytes == 8

    oversized_bin = BinaryContent(data=b"0123456789", media_type="image/png")
    task = Task(
        system_prompt="sys",
        initial_messages=[{"role": "user", "content": [oversized_bin]}],
        budget_limits=make_budget_limits(max_steps=1, max_seconds=10, max_tokens=1000, max_cost=0),
    )

    with Trace(None) as trace:
        with pytest.raises(ValueError, match="max_attachment_bytes"):
            await runner.run(task, trace=trace)
    assert adapt_calls == 0
    assert model_calls == 0

    services = build_agent_services(
        {
            "capped_agent": make_agent_config(tools=(), context={"max_attachment_bytes": 8}),
            "uncapped_agent": make_agent_config(tools=(), context={"max_attachment_bytes": None}),
        },
        model_factory=lambda _m: make_text_model("ok"),
        trace_writer=None,
        tools=[],
        max_concurrent_runs=1,
    )

    with pytest.raises(ValueError, match="max_attachment_bytes"):
        await services["capped_agent"].run([_MultimodalMessage(role="user", content=[oversized_bin])])

    uncapped_res = await services["uncapped_agent"].run([_MultimodalMessage(role="user", content=[oversized_bin])])
    assert uncapped_res.reason is TerminationReason.DONE_UNVERIFIED
    assert uncapped_res.answer == "ok"
    assert adapt_calls == 1
    assert adapt_kwargs == [{"validate": False}]


@pytest.mark.parametrize(
    ("service_limit", "runner_limit", "should_reject"),
    [
        (None, 8, True),
        (16, 8, True),
        (8, 16, True),
        (None, None, False),
    ],
    ids=[
        "service_none_inherits_runner_8",
        "runner_stricter_8_wins_over_16",
        "service_stricter_8_wins_over_16",
        "both_none_uncapped",
    ],
)
async def test_service_and_runner_enforce_unified_stricter_max_attachment_bytes_before_semaphore(
        service_kwargs,
        trace_writer,
        service_limit: int | None,
        runner_limit: int | None,
        should_reject: bool,
) -> None:
    """AgentService combines its own max_attachment_bytes with runner.max_attachment_bytes via min() before semaphore acquisition."""
    runner = make_pydantic_runner(
        model=make_text_model("ok"),
        context_limits=ContextLimits(max_attachment_bytes=runner_limit),
    )
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
        max_attachment_bytes=service_limit,
    )
    payload = BinaryContent(data=b"0123456789", media_type="image/png")

    if should_reject:
        await semaphore.acquire()
        try:
            with pytest.raises(ValueError, match="max_attachment_bytes"):
                await service.run([_MultimodalMessage(role="user", content=[payload])])
        finally:
            semaphore.release()

        assert trace_writer.flush()
        assert list(trace_writer.runs_dir.glob("*.jsonl")) == []
        await assert_free_slots(semaphore, 1)
    else:
        res = await service.run([_MultimodalMessage(role="user", content=[payload])])
        assert res.reason is TerminationReason.DONE_UNVERIFIED
        assert res.answer == "ok"


# ---------------------------------------------------------------------------
# Pre-slot snapshotting, single-pass isolation & asyncio.to_thread offloading
# ---------------------------------------------------------------------------

async def test_service_run_offloads_large_mutable_bytearray_to_thread(
        service_kwargs,
        monkeypatch: pytest.MonkeyPatch,
):
    """AgentService.run() offloads materialization of large mutable bytearray attachments to asyncio.to_thread."""
    to_thread_spy = spy_to_thread(monkeypatch, snapshot_mod)

    large_buf = bytearray(b"x" * task_mod.LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES)
    large_bin = make_mutable_binary_content(large_buf)

    runner = FakeRunner()
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    res = await service.run([_MultimodalMessage(role="user", content=[large_bin])])

    assert res.answer == "ok"
    assert to_thread_spy.calls == 1
    captured_item = runner.calls[0]["task"].initial_messages[0]["content"][0]
    assert isinstance(captured_item, BinaryContent)
    assert type(captured_item.data) is bytes
    assert len(captured_item.data) == task_mod.LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES


async def test_messages_snapshotted_before_semaphore_acquisition(service_kwargs):
    """Caller mutations to ``messages`` while queued on the semaphore do not affect the run."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()
    call_index = 0

    async def _hook(*args, **kwargs):
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            first_entered.set()
            await gate.wait()

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore)

    first = asyncio.create_task(service.run([user_msg(content="first")]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    queued_messages = [user_msg(role="user", content="initial")]
    second = asyncio.create_task(service.run(queued_messages))

    # Let ``second`` run validation + snapshot and suspend on ``self._semaphore``.
    await asyncio.sleep(0)

    # Mutate both the list and the message item while ``second`` is waiting for a slot.
    queued_messages[0].content = "mutated"
    queued_messages.append(user_msg(role="system", content="injected"))

    gate.set()
    await asyncio.gather(first, second)

    assert len(runner.calls) == 2
    assert runner.calls[1]["task"].initial_messages == [{"role": "user", "content": "initial"}]


async def test_service_run_snapshots_initial_messages_once_across_service_task_and_runner(
        service_kwargs,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AgentService.run() runs snapshot_initial_messages_async once without redundant validate_initial_messages(snapshot=True) passes and accepts covariant Message subtypes."""
    image_part: dict[str, Any] = {
        "type": "image_url",
        "image_url": {"url": "https://example.test/single-pass.png"},
    }
    snapshot_calls = 0
    validate_snapshot_calls = 0

    real_snapshot_async = task_mod.snapshot_initial_messages_async
    real_validate = task_mod.validate_initial_messages

    async def _spy_snapshot_async(messages: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return await real_snapshot_async(messages, **kwargs)

    def _spy_validate(messages: Any, *, snapshot: bool = True, **kwargs: Any) -> list[dict[str, Any]] | None:
        nonlocal validate_snapshot_calls
        if snapshot:
            validate_snapshot_calls += 1
        return real_validate(messages, snapshot=snapshot, **kwargs)

    monkeypatch.setattr(service_mod, "snapshot_initial_messages_async", _spy_snapshot_async)
    monkeypatch.setattr(task_mod, "validate_initial_messages", _spy_validate)
    monkeypatch.setattr(runner_mod, "validate_initial_messages", _spy_validate)

    runner = make_pydantic_runner(
        model=make_text_model("single-pass-ok", model_name="fake-single-pass", repeat_last=True),
    )
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    result = await service.run([_MultimodalMessage(role="user", content=["describe", image_part])])

    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.answer == "single-pass-ok"
    assert snapshot_calls == 1
    assert validate_snapshot_calls == 0

    # Narrow covariant Message subtype (role: Literal['user'], content: str) passes statically without # type: ignore
    str_result = await service.run([_StrMessage(role="user", content="plain")])
    assert str_result.reason is TerminationReason.DONE_UNVERIFIED
    assert str_result.answer == "single-pass-ok"


async def test_service_metadata_snapshots_before_semaphore(service_kwargs):
    """Caller mutation to metadata while queued on the semaphore does not affect Task.metadata."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()
    call_idx = 0

    async def _hook(task: Task, trace: Trace) -> None:
        nonlocal call_idx
        del task, trace
        call_idx += 1
        if call_idx == 1:
            first_entered.set()
            await gate.wait()

    runner = FakeRunner(_hook)
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
    )

    first = asyncio.create_task(service.run([user_msg("first")], metadata={"tenant": "t1"}))
    await asyncio.wait_for(first_entered.wait(), timeout=2.0)

    caller_meta = {"tenant": "t2", "role": "analyst"}
    second = asyncio.create_task(service.run([user_msg("second")], metadata=caller_meta))
    await asyncio.sleep(0)

    caller_meta["tenant"] = "MUTATED"
    caller_meta["injected"] = "evil"

    gate.set()
    await asyncio.gather(first, second)

    assert runner.calls[1]["task"].metadata == {"tenant": "t2", "role": "analyst"}
