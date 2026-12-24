"""Tests for AgentService Trace ownership, ContextVar run_id binding, postcondition overrides, and error cleanup."""
import asyncio
import logging
from typing import Any

import pytest
from _testing import (
    FakeRunner,
    assert_free_slots,
    assert_no_resource_warnings,
    async_verifier,
    fake_result,
    make_budget_limits,
    read_jsonl,
    user_msg,
)

from det_spine import (
    TRACE_SCHEMA_VERSION,
    UNSET,
    AgentResult,
    Finalization,
    Task,
    TerminationReason,
    Trace,
    TraceWriter,
    get_current_run_id,
)
from det_spine._context import bind_run_id
from det_spine._utils import stable_hash
from det_spine.domain import PostconditionSpec
from det_spine.service import AgentService


async def test_multi_turn_dialog_with_assistant_role_preserved(service_kwargs):
    """Multi-turn history with 'user' and 'assistant' roles passes validation in order (unlike rejected 'system'/'tool' roles)."""
    runner = FakeRunner()

    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))
    dialog = [
        user_msg(role="user", content="Hello"),
        user_msg(role="assistant", content="Hi! How can I help?"),
        user_msg(role="user", content="What time is it?"),
    ]

    await service.run(dialog)

    assert runner.calls[0]["task"].initial_messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help?"},
        {"role": "user", "content": "What time is it?"},
    ]


async def test_service_forwards_configuration_to_task_and_trace(tmp_path):
    """system_prompt, budget_limits and trace_writer reach Task, Trace and runner unchanged."""
    runner = FakeRunner()

    budget_limits = make_budget_limits(max_steps=5, max_seconds=30, max_tokens=2000, max_cost=0.1)
    runs_dir = tmp_path / "custom_runs"
    with TraceWriter(runs_dir) as writer:
        service = AgentService(
            runner=runner,
            system_prompt="Custom system instructions.",
            trace_writer=writer,
            budget_limits=budget_limits,
            semaphore=asyncio.Semaphore(1),
        )

        await service.run([user_msg()])

    trace = runner.calls[0]["trace"]
    assert runner.calls[0]["task"].system_prompt == "Custom system instructions."
    assert runner.calls[0]["task"].budget_limits == budget_limits
    assert trace.path.parent == runs_dir
    records = read_jsonl(trace.path)
    assert len(records) == 1
    assert records[0]["schema_version"] == TRACE_SCHEMA_VERSION
    assert records[0]["t"] == "start"
    assert records[0]["model"] is None
    assert records[0]["budget_limits"] == budget_limits.model_dump()


# ---------------------------------------------------------------------------
# agent_name, ContextVar run_id binding & closed TraceWriter fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("agent_name", [None, "classifier_agent"])
async def test_agent_name_propagated_to_trace(service_kwargs, agent_name):
    """agent_name (default None) reaches Trace.agent_name; runner sees an open Trace and AgentService closes it via ``with trace:`` without ResourceWarning."""
    seen_closed_inside: list[bool] = []

    async def _observing_hook(*, task: Task, trace: Trace) -> AgentResult:
        del task
        seen_closed_inside.append(trace.closed)
        return fake_result()

    runner = FakeRunner(_observing_hook)

    semaphore = asyncio.Semaphore(1)
    kwargs = {**service_kwargs, "runner": runner, "semaphore": semaphore}
    if agent_name is not None:
        kwargs["agent_name"] = agent_name

    service = AgentService(**kwargs)

    with assert_no_resource_warnings():
        await service.run([user_msg()])

    trace = runner.calls[0]["trace"]
    assert seen_closed_inside == [False]
    assert trace.agent_name == agent_name
    assert trace.closed is True


@pytest.mark.parametrize("outer_run_id", [None, "outer-run-id"], ids=["no_outer", "with_outer"])
@pytest.mark.parametrize("should_raise", [False, True], ids=["ok", "raises"])
async def test_run_id_bound_during_run_and_restored_on_exit(
        service_kwargs,
        outer_run_id,
        should_raise,
):
    """run_id is bound to the active ContextVar during runner.run and restored in finally on any exit."""
    observed: dict[str, Any] = {}

    async def _hook(*args, **kwargs):
        observed["expected_run_id"] = kwargs["trace"].run_id
        observed["bound_run_id"] = get_current_run_id()
        if should_raise:
            raise RuntimeError("boom inside runner")

    runner = FakeRunner(_hook)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    async def _execute() -> None:
        if should_raise:
            with pytest.raises(RuntimeError, match="boom inside runner"):
                await service.run([user_msg()])
        else:
            await service.run([user_msg()])

    assert get_current_run_id() is None
    if outer_run_id is not None:
        with bind_run_id(outer_run_id):
            await _execute()
            assert get_current_run_id() == outer_run_id
    else:
        await _execute()
        assert get_current_run_id() is None

    assert observed["bound_run_id"] == observed["expected_run_id"]
    assert get_current_run_id() is None


async def test_closed_trace_writer_falls_back_to_noop_trace(service_kwargs, trace_writer, caplog):
    """A closed TraceWriter logs a warning and continues with a no-op Trace(None)."""

    async def _hook(*args, **kwargs):
        return AgentResult(
            run_id=kwargs["trace"].run_id,
            reason=TerminationReason.DONE,
            verified=True,
            answer="ok",
            steps=1,
            tokens=10,
            cost=0.0,
            seconds=0.1,
            history_len=1,
            trace_path=None,
            finalization=Finalization.NONE,
        )

    runner = FakeRunner(_hook)

    assert trace_writer.close() is True
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=asyncio.Semaphore(1))

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        result = await service.run([user_msg()])

    assert result.answer == "ok"
    assert result.trace_path is None
    assert runner.calls[0]["trace"].path is None
    assert runner.calls[0]["trace"].run_id
    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    assert warnings_logged[0].error_code == "trace_create_failed"
    assert warnings_logged[0].run_id == result.run_id


# ---------------------------------------------------------------------------
# postcondition: precedence and __init__ fail-fast validation
# ---------------------------------------------------------------------------

async def test_postcondition_name_default_and_override_isolation(service_kwargs):
    """Omitting postcondition or passing UNSET inherits service default; None disables it; override without name resets postcondition_name to None."""

    def init_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    def per_run_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    def explicit_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    spec_verifier = PostconditionSpec(fn=async_verifier, name="spec_override_rule", timeout_seconds=1.5)

    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        postcondition=init_verifier,
        postcondition_name="service_default_rule",
    )

    await service.run([user_msg(content="q1")])
    await service.run([user_msg(content="q2")], postcondition=UNSET)
    await service.run([user_msg(content="q3")], postcondition=None)
    await service.run([user_msg(content="q4")], postcondition=per_run_verifier)
    await service.run(
        [user_msg(content="q5")],
        postcondition=explicit_verifier,
        postcondition_name="explicit_override_rule",
    )
    await service.run([user_msg(content="q6")], postcondition=async_verifier)
    await service.run([user_msg(content="q7")], postcondition=spec_verifier)
    await service.run(
        [user_msg(content="q8")],
        postcondition=spec_verifier,
        postcondition_name="spec_override_rule",
    )

    assert runner.calls[0]["task"].postcondition is init_verifier
    assert runner.calls[0]["task"].postcondition_name == "service_default_rule"
    assert runner.calls[1]["task"].postcondition is init_verifier
    assert runner.calls[1]["task"].postcondition_name == "service_default_rule"
    assert runner.calls[2]["task"].postcondition is None
    assert runner.calls[2]["task"].postcondition_name is None
    assert runner.calls[3]["task"].postcondition is per_run_verifier
    assert runner.calls[3]["task"].postcondition_name is None
    assert runner.calls[4]["task"].postcondition is explicit_verifier
    assert runner.calls[4]["task"].postcondition_name == "explicit_override_rule"
    assert runner.calls[5]["task"].postcondition is async_verifier
    assert runner.calls[5]["task"].postcondition_name is None
    assert runner.calls[6]["task"].postcondition is spec_verifier
    assert runner.calls[6]["task"].postcondition_name is None
    assert runner.calls[7]["task"].postcondition is spec_verifier
    assert runner.calls[7]["task"].postcondition_name == "spec_override_rule"


async def test_postcondition_none_logs_oneshot_warning_when_service_default_configured(
        service_kwargs,
        caplog,
):
    """Explicit postcondition=None on a service with a default postcondition logs a single WARNING per instance."""

    def init_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        agent_name="verified_agent",
        postcondition=init_verifier,
        postcondition_name="service_default_rule",
    )

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        # Validation failure before acquiring a slot must not burn the one-shot warning flag.
        with pytest.raises(ValueError, match="Messages cannot be empty"):
            await service.run([], postcondition=None)
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

        await service.run([user_msg(content="q1")], postcondition=None)
        await service.run([user_msg(content="q2")], postcondition=None)

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    rec = warnings_logged[0]
    assert rec.error_code == "postcondition_disabled_for_run"
    assert rec.agent == "verified_agent"
    assert rec.rule == "service_default_rule"
    assert rec.run_id == runner.calls[0]["trace"].run_id

    # PostconditionSpec default uses spec.name in the warning when postcondition_name is None.
    caplog.clear()
    spec_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="spec_agent",
        postcondition=PostconditionSpec(fn=async_verifier, name="spec_default_rule"),
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await spec_service.run([user_msg(content="q_spec")], postcondition=None)
    spec_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(spec_warnings) == 1
    assert spec_warnings[0].rule == "spec_default_rule"

    # Control: a service without a default postcondition stays silent on postcondition=None.
    caplog.clear()
    unverified_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="plain_agent",
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await unverified_service.run([user_msg(content="q3")], postcondition=None)
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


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

    for bad_agent_name in ("", "   ", "\n\t ", 123, ["agent"]):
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

    for bad_timeout in (0, -0.5, True, False, float("nan"), float("inf"), float("-inf"), "1.0"):
        with pytest.raises(ValueError, match="queue_timeout_seconds"):
            AgentService(
                **service_kwargs,
                semaphore=asyncio.Semaphore(1),
                queue_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# Trace lifecycle ownership and unexpected_error recording
# ---------------------------------------------------------------------------

async def test_unhandled_runner_exception_records_unexpected_error_and_closes_trace(
        service_kwargs,
        trace_writer,
):
    """An unhandled exception in runner.run() records zero-PII t='unexpected_error', closes Trace, and releases the slot for queued requests."""
    secret_msg = "SECRET-RUNNER-CRASH-PAYLOAD"
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _exploding_hook(*, task: Task, trace: Trace) -> AgentResult:
        nonlocal calls
        del task
        calls += 1
        assert trace.closed is False
        if calls == 1:
            entered.set()
            await release.wait()
            raise RuntimeError(secret_msg)
        return fake_result()

    runner = FakeRunner(_exploding_hook)
    semaphore = asyncio.Semaphore(1)
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=semaphore,
        agent_name="crash_agent",
    )

    with assert_no_resource_warnings():
        first = asyncio.create_task(service.run([user_msg(content="first")]))
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        second = asyncio.create_task(service.run([user_msg(content="second")]))
        await asyncio.sleep(0)

        release.set()

        with pytest.raises(RuntimeError, match=secret_msg):
            await first

        second_result = await second

    assert second_result.reason == TerminationReason.DONE
    assert second_result.answer == "ok"

    trace = runner.calls[0]["trace"]
    assert trace.closed is True
    assert runner.calls[1]["trace"].closed is True
    assert trace.path is not None
    assert trace_writer.flush()

    raw = trace.path.read_text(encoding="utf-8")
    assert secret_msg not in raw

    records = read_jsonl(trace.path)
    assert [r["t"] for r in records] == ["start", "unexpected_error"]
    assert all(r["schema_version"] == TRACE_SCHEMA_VERSION for r in records)
    rec = records[1]
    assert rec["t"] == "unexpected_error"
    assert rec["agent"] == "crash_agent"
    assert rec["kind"] == "RuntimeError"
    assert rec["message_hash"] == stable_hash(secret_msg)
    assert rec["message_chars"] == len(secret_msg)
    await assert_free_slots(semaphore, 1)


async def test_unhandled_runner_exception_with_closed_trace_writer_propagates_cleanly(
        service_kwargs,
        trace_writer,
):
    """With a closed TraceWriter (no-op Trace(None)), an unhandled runner error propagates cleanly."""

    async def _exploding_hook(*, task: Task, trace: Trace) -> AgentResult:
        assert trace.path is None
        raise ValueError("boom with closed writer")

    runner = FakeRunner(_exploding_hook)
    assert trace_writer.close() is True

    semaphore = asyncio.Semaphore(1)
    service = AgentService(**{**service_kwargs, "runner": runner}, semaphore=semaphore)

    assert get_current_run_id() is None
    with assert_no_resource_warnings():
        with pytest.raises(ValueError, match="boom with closed writer"):
            await service.run([user_msg()])

    assert runner.calls[0]["trace"].closed is True
    assert get_current_run_id() is None
    await assert_free_slots(semaphore, 1)
