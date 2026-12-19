"""Tests for AgentService semaphore concurrency limiting, queue timeouts, and pre-slot input snapshotting.

CONTRACT: validation and history/metadata snapshotting precede semaphore acquisition (no slot starvation
or queued input mutation); queue wait is excluded from BudgetLimits.max_seconds; queue_timeout_seconds
bounds only slot acquisition without leaking or over-releasing slots; two-level agent_semaphore -> semaphore
acquisition prevents slow agents from starving the global pool and rolls back cleanly on timeout/cancellation.
"""
import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from _testing import FakeRunner, assert_free_slots, async_verifier, make_agent_config, make_text_model, user_msg
from pydantic import ValidationError
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.domain._snapshot as snapshot_mod
import det_spine.domain.task as task_mod
import det_spine.runtime.runner as runner_mod
import det_spine.service as service_mod
from det_spine import (
    AgentPolicy,
    AgentResult,
    BudgetLimits,
    ContextLimits,
    MessageContent,
    PydanticAgentRunner,
    Task,
    TerminationReason,
    Trace,
    build_agent_services,
)
from det_spine.domain import PostconditionSpec
from det_spine.runtime import build_pydantic_runner
from det_spine.service import AgentQueueTimeoutError, AgentService
from det_spine.tools import ToolRegistry


@dataclass(frozen=True)
class _StrMessage:
    """Narrow covariant Message implementation with ``content: str``."""

    role: Literal['user']
    content: str


@dataclass(frozen=True)
class _MultimodalMessage:
    """Covariant Message implementation carrying multimodal sequences."""

    role: Literal['user', 'assistant']
    content: MessageContent


def _make_pydantic_runner(
        model: Model,
        *,
        tools: ToolRegistry | None = None,
        policy: AgentPolicy | None = None,
        max_steps: int = 4,
) -> PydanticAgentRunner:
    """Build a PydanticAgentRunner with default empty tools and minimal policy for E2E service tests."""
    resolved_registry = (
        tools if tools is not None else ToolRegistry([], default_timeout_seconds=1.0, max_output_chars=1000)
    )
    return build_pydantic_runner(
        model=model,
        tools=list(resolved_registry._tools.values()),
        registry=resolved_registry,
        policy=policy if policy is not None else AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=max_steps,
    )


def _text_response(text: str) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=text)],
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


async def test_semaphore_limits_concurrent_runs(service_kwargs):
    """With Semaphore(2), at most 2 of 4 runs execute simultaneously; the rest queue."""
    concurrent = 0
    peak = 0
    gate = asyncio.Event()
    two_entered = asyncio.Event()

    async def _hook(*args, **kwargs):
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        if concurrent == 2:
            two_entered.set()
        try:
            await gate.wait()
        finally:
            concurrent -= 1

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(2)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore)

    tasks = [
        asyncio.create_task(service.run([user_msg()]))
        for _ in range(4)
    ]

    # Deterministically wait until two runs are inside runner.run().
    await asyncio.wait_for(two_entered.wait(), timeout=5.0)
    assert peak == 2

    gate.set()
    await asyncio.gather(*tasks)

    # Peak stayed at 2 across the whole lifetime.
    assert peak == 2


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
    for bad_limit in (0, -1, True, False, 1.5):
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


async def test_service_run_offloads_large_mutable_bytearray_to_thread(
        service_kwargs,
        monkeypatch: pytest.MonkeyPatch,
):
    """AgentService.run() offloads materialization of large mutable bytearray attachments to asyncio.to_thread."""
    to_thread_calls: int = 0
    real_to_thread = snapshot_mod.asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.asyncio, "to_thread", _spy_to_thread)

    large_buf = bytearray(b"x" * task_mod.LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES)
    large_bin = BinaryContent(data=b"placeholder", media_type="image/png")
    object.__setattr__(large_bin, "data", large_buf)

    runner = FakeRunner()
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    res = await service.run([_MultimodalMessage(role="user", content=[large_bin])])

    assert res.answer == "ok"
    assert to_thread_calls == 1
    captured_item = runner.calls[0]["task"].initial_messages[0]["content"][0]
    assert isinstance(captured_item, BinaryContent)
    assert type(captured_item.data) is bytes
    assert len(captured_item.data) == task_mod.LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES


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
        return _text_response("ok")

    runner = build_pydantic_runner(
        model=FunctionModel(_counting_handler, model_name="fake-preflight"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=1,
        context_limits=ContextLimits(max_attachment_bytes=8),
    )
    assert runner.max_attachment_bytes == 8

    oversized_bin = BinaryContent(data=b"0123456789", media_type="image/png")
    task = Task(
        system_prompt="sys",
        initial_messages=[{"role": "user", "content": [oversized_bin]}],
        budget_limits=BudgetLimits(max_steps=1, max_seconds=10, max_tokens=1000, max_cost=0),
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
    runner = build_pydantic_runner(
        model=make_text_model("ok"),
        tools=[],
        registry=ToolRegistry([]),
        policy=AgentPolicy(empty_limit=1, repeat_limit=1),
        max_steps=1,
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
        service_kwargs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AgentService.run() runs snapshot_initial_messages_async and _deep_snapshot once (not in Task._from_validated or adapt_initial_messages) and accepts covariant Message subtypes."""
    image_part: dict[str, Any] = {
        "type": "image_url",
        "image_url": {"url": "https://example.test/single-pass.png"},
    }
    snapshot_calls = 0
    validate_snapshot_calls = 0
    in_snapshot_pass = False
    image_part_snapshots = 0
    post_validate_snapshots: list[Any] = []

    real_snapshot_async = task_mod.snapshot_initial_messages_async
    real_validate = task_mod.validate_initial_messages
    real_deep_snapshot = snapshot_mod._deep_snapshot

    async def _spy_snapshot_async(messages: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal snapshot_calls, in_snapshot_pass
        snapshot_calls += 1
        in_snapshot_pass = True
        try:
            return await real_snapshot_async(messages, **kwargs)
        finally:
            in_snapshot_pass = False

    def _spy_validate(messages: Any, *, snapshot: bool = True, **kwargs: Any) -> list[dict[str, Any]] | None:
        nonlocal validate_snapshot_calls
        if snapshot:
            validate_snapshot_calls += 1
        return real_validate(messages, snapshot=snapshot, **kwargs)

    def _spy_deep_snapshot(value: Any, **kwargs: Any) -> Any:
        nonlocal image_part_snapshots
        if value == image_part:
            image_part_snapshots += 1
        if not in_snapshot_pass:
            post_validate_snapshots.append(value)
        return real_deep_snapshot(value, **kwargs)

    monkeypatch.setattr(service_mod, "snapshot_initial_messages_async", _spy_snapshot_async)
    monkeypatch.setattr(task_mod, "validate_initial_messages", _spy_validate)
    monkeypatch.setattr(snapshot_mod, "_deep_snapshot", _spy_deep_snapshot)

    model = FunctionModel(
        lambda _msgs, _info: _text_response("single-pass-ok"),
        model_name="fake-single-pass",
    )
    runner = _make_pydantic_runner(model, max_steps=1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    result = await service.run([_MultimodalMessage(role="user", content=["describe", image_part])])

    assert result.reason is TerminationReason.DONE_UNVERIFIED
    assert result.answer == "single-pass-ok"
    assert snapshot_calls == 1
    assert validate_snapshot_calls == 0
    assert image_part_snapshots == 1
    assert post_validate_snapshots == []

    # Narrow covariant Message subtype (role: Literal['user'], content: str) passes statically without # type: ignore
    str_result = await service.run([_StrMessage(role="user", content="plain")])
    assert str_result.reason is TerminationReason.DONE_UNVERIFIED
    assert str_result.answer == "single-pass-ok"

    # Task._from_validated still preserves frozen=True and remaining Task validators.
    prevalidated_task = Task._from_validated(
        system_prompt="sys",
        initial_messages=[{"role": "user", "content": "hi"}],
        budget_limits=service_kwargs["budget_limits"],
    )
    with pytest.raises(ValidationError):
        prevalidated_task.system_prompt = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="postcondition_name"):
        Task._from_validated(
            system_prompt="sys",
            initial_messages=[{"role": "user", "content": "hi"}],
            postcondition=None,
            postcondition_name="orphan",
            budget_limits=service_kwargs["budget_limits"],
        )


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


async def test_queue_wait_not_counted_in_budget(service_kwargs):
    """Budget.started is captured at slot acquisition, not at run() entry.

    Capturing it before the semaphore would burn the 0.2s limit on the 0.3s queue wait
    and terminate the run with BUDGET_TIME instead of DONE_UNVERIFIED.
    """
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    call_num = 0

    async def _gated_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_num
        del messages, info
        call_num += 1
        current = call_num
        if current == 1:
            first_entered.set()
            await release_first.wait()
        return _text_response(f"done-{current}")

    kwargs = {
        **service_kwargs,
        "runner": _make_pydantic_runner(FunctionModel(_gated_handler, model_name="fake-gated"), max_steps=1),
        "budget_limits": BudgetLimits(
            max_steps=1, max_seconds=0.2, max_tokens=1000, max_cost=0,
        ),
    }

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**kwargs, semaphore=semaphore)

    # First run holds the slot while its LLM call is blocked.
    first = asyncio.create_task(service.run([user_msg()]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    # Second run queues on the semaphore; the wait exceeds max_seconds.
    second = asyncio.create_task(service.run([user_msg()]))

    await asyncio.sleep(0.3)
    release_first.set()

    _, result = await asyncio.gather(first, second)

    assert result.reason == TerminationReason.DONE_UNVERIFIED
    assert result.answer == "done-2"


async def test_queue_timeout_raises_and_does_not_leak_slot(service_kwargs):
    """Timing out while waiting for a slot raises AgentQueueTimeoutError without corrupting semaphore capacity."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()

    async def _hook(*args, **kwargs):
        first_entered.set()
        await gate.wait()

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=0.05)

    first = asyncio.create_task(service.run([user_msg(content="first")]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    with pytest.raises(AgentQueueTimeoutError, match="Timed out waiting for a free agent slot"):
        await service.run([user_msg(content="timed_out")])

    assert len(runner.calls) == 1
    assert semaphore.locked() is True

    gate.set()
    await first

    await assert_free_slots(semaphore, 1)


async def test_queued_run_succeeds_when_slot_frees_before_timeout(service_kwargs):
    """A queued run completes normally when the slot frees within queue_timeout_seconds (no false timeout)."""
    first_entered = asyncio.Event()
    gate = asyncio.Event()

    async def _hook(*args, **kwargs):
        first_entered.set()
        await gate.wait()

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=1.0)

    first = asyncio.create_task(service.run([user_msg(content="first")]))
    await asyncio.wait_for(first_entered.wait(), timeout=5.0)

    second = asyncio.create_task(service.run([user_msg(content="second")]))
    await asyncio.sleep(0.02)
    gate.set()

    first_res, second_res = await asyncio.gather(first, second)

    assert first_res.answer == "ok"
    assert second_res.answer == "ok"
    await assert_free_slots(semaphore, 1)


async def test_queue_timeout_does_not_abort_running_task(service_kwargs):
    """queue_timeout_seconds bounds only semaphore acquisition, not runner execution once acquired."""

    async def _hook(*args, **kwargs):
        await asyncio.sleep(0.12)

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore, queue_timeout_seconds=0.05)

    result = await service.run([user_msg()])

    assert result.answer == "ok"
    await assert_free_slots(semaphore, 1)


async def test_queue_timeout_storm_preserves_semaphore_balance(service_kwargs):
    """50 concurrent requests with queue_timeout=0.05 must not leak or over-release semaphore permits."""
    max_concurrent = 4
    active = 0
    all_slots_taken = asyncio.Event()
    release_active = asyncio.Event()

    async def _hook(*args, **kwargs):
        nonlocal active
        try:
            active += 1
            if active == max_concurrent:
                all_slots_taken.set()
            await release_active.wait()
        finally:
            active -= 1

    runner = FakeRunner(_hook)

    semaphore = asyncio.Semaphore(max_concurrent)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        queue_timeout_seconds=0.05,
    )

    tasks = [asyncio.create_task(service.run([user_msg(content=f"req-{i}")])) for i in range(50)]
    await asyncio.wait_for(all_slots_taken.wait(), timeout=5.0)

    # Wait longer than queue_timeout_seconds so all 46 queued requests are guaranteed to time out.
    await asyncio.sleep(0.1)
    release_active.set()

    outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    succeeded = [r for r in outcomes if isinstance(r, AgentResult)]
    timed_out = [r for r in outcomes if isinstance(r, AgentQueueTimeoutError)]

    assert len(succeeded) == max_concurrent
    assert len(timed_out) == 50 - max_concurrent
    await assert_free_slots(semaphore, max_concurrent)


# ---------------------------------------------------------------------------
# Two-level concurrency: agent_semaphore -> global semaphore
# ---------------------------------------------------------------------------

def test_agent_semaphore_same_instance_as_global_fails_fast(service_kwargs):
    """Passing the same Semaphore instance to both semaphore and agent_semaphore raises ValueError."""
    shared = asyncio.Semaphore(2)
    with pytest.raises(ValueError, match="agent_semaphore"):
        AgentService(**service_kwargs, semaphore=shared, agent_semaphore=shared)


async def test_agent_semaphore_prevents_slow_agent_from_starving_global_pool(service_kwargs):
    """Queued runs on a slow agent wait on agent_semaphore without consuming global semaphore slots."""
    global_sem = asyncio.Semaphore(2)
    slow_sem = asyncio.Semaphore(1)

    slow_entered = asyncio.Event()
    release_slow = asyncio.Event()
    slow_in_flight = 0
    slow_peak = 0

    async def _slow_hook(*args, **kwargs):
        nonlocal slow_in_flight, slow_peak
        slow_in_flight += 1
        slow_peak = max(slow_peak, slow_in_flight)
        slow_entered.set()
        try:
            await release_slow.wait()
        finally:
            slow_in_flight -= 1

    slow_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner(_slow_hook)},
        semaphore=global_sem,
        agent_semaphore=slow_sem,
    )
    fast_runner = FakeRunner()
    fast_service = AgentService(
        **{**service_kwargs, "runner": fast_runner},
        semaphore=global_sem,
    )

    # Launch 3 slow runs: 1 executes, 2 queue on slow_sem without touching the 2nd global slot.
    slow_tasks = [asyncio.create_task(slow_service.run([user_msg(f"slow-{i}")])) for i in range(3)]
    await asyncio.wait_for(slow_entered.wait(), timeout=5.0)
    await asyncio.sleep(0.02)

    assert slow_in_flight == 1
    assert slow_sem.locked() is True
    assert global_sem.locked() is False

    # Fast agent must run immediately using the remaining global slot.
    fast_res = await asyncio.wait_for(fast_service.run([user_msg("fast")]), timeout=1.0)
    assert fast_res.answer == "ok"
    assert len(fast_runner.calls) == 1

    release_slow.set()
    await asyncio.gather(*slow_tasks)

    assert slow_peak == 1
    await assert_free_slots(slow_sem, 1)
    await assert_free_slots(global_sem, 2)


async def test_agent_semaphore_rolls_back_on_global_queue_timeout_and_cancellation(service_kwargs):
    """Timeout or cancellation while waiting on global semaphore releases the already-acquired agent_semaphore."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    runner = FakeRunner()

    timed_service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=0.05,
    )
    cancellable_service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=None,
    )

    await global_sem.acquire()
    try:
        # (A) Acquires agent_sem, times out on global_sem -> agent_sem must be released cleanly.
        with pytest.raises(AgentQueueTimeoutError):
            await timed_service.run([user_msg("timeout")])
        await assert_free_slots(agent_sem, 1)

        # (B) Acquires agent_sem, cancelled while waiting on global_sem -> agent_sem must be released cleanly.
        task = asyncio.create_task(cancellable_service.run([user_msg("cancel")]))
        await asyncio.sleep(0.02)
        assert agent_sem.locked() is True

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await assert_free_slots(agent_sem, 1)
    finally:
        global_sem.release()

    assert runner.calls == []
    await assert_free_slots(global_sem, 1)
    await assert_free_slots(agent_sem, 1)

    res = await timed_service.run([user_msg("ok-after-rollback")])
    assert res.answer == "ok"
    await assert_free_slots(global_sem, 1)
    await assert_free_slots(agent_sem, 1)


async def test_two_level_queue_timeout_shares_single_deadline_across_both_semaphores(service_kwargs):
    """queue_timeout_seconds bounds the combined wait across agent_semaphore and global semaphore."""
    global_sem = asyncio.Semaphore(1)
    agent_sem = asyncio.Semaphore(1)
    runner = FakeRunner()

    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=global_sem,
        agent_semaphore=agent_sem,
        queue_timeout_seconds=0.08,
    )

    await agent_sem.acquire()
    await global_sem.acquire()

    async def _release_staggered() -> None:
        # Release agent_sem after 0.05s (within 0.08s), then keep global_sem busy past 0.08s total.
        await asyncio.sleep(0.05)
        agent_sem.release()
        await asyncio.sleep(0.06)
        global_sem.release()

    releaser = asyncio.create_task(_release_staggered())
    try:
        with pytest.raises(AgentQueueTimeoutError):
            await service.run([user_msg("combined-timeout")])
    finally:
        await releaser

    assert runner.calls == []
    await assert_free_slots(agent_sem, 1)
    await assert_free_slots(global_sem, 1)


async def test_ten_parallel_agents_respect_individual_and_global_semaphores(service_kwargs):
    """Ten parallel agents with individual agent_semaphores and one shared global semaphore enforce both caps without leaking permits."""
    agent_count = 10
    per_agent_cap = 1
    global_cap = 4
    requests_per_agent = 3

    global_sem = asyncio.Semaphore(global_cap)
    agent_sems = [asyncio.Semaphore(per_agent_cap) for _ in range(agent_count)]

    global_active = 0
    global_peak = 0
    per_agent_active = [0] * agent_count
    per_agent_peak = [0] * agent_count

    def _make_hook(agent_idx: int):
        async def _hook(*args, **kwargs):
            nonlocal global_active, global_peak
            global_active += 1
            global_peak = max(global_peak, global_active)
            per_agent_active[agent_idx] += 1
            per_agent_peak[agent_idx] = max(per_agent_peak[agent_idx], per_agent_active[agent_idx])
            try:
                await asyncio.sleep(0.005)
            finally:
                per_agent_active[agent_idx] -= 1
                global_active -= 1

        return _hook

    services = [
        AgentService(
            **{**service_kwargs, "runner": FakeRunner(_make_hook(idx))},
            semaphore=global_sem,
            agent_semaphore=agent_sems[idx],
            agent_name=f"agent_{idx}",
        )
        for idx in range(agent_count)
    ]

    tasks = [
        asyncio.create_task(services[idx].run([user_msg(f"agent-{idx}-req-{req}")]))
        for req in range(requests_per_agent)
        for idx in range(agent_count)
    ]
    results = await asyncio.gather(*tasks)

    assert len(results) == agent_count * requests_per_agent
    assert all(res.answer == "ok" for res in results)
    assert 1 < global_peak <= global_cap
    assert all(peak == per_agent_cap for peak in per_agent_peak)
    await assert_free_slots(global_sem, global_cap)
    for sem in agent_sems:
        await assert_free_slots(sem, per_agent_cap)
