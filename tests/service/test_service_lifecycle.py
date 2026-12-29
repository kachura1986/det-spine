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
from pydantic import BaseModel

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
# postcondition: precedence and per-run overrides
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


# ---------------------------------------------------------------------------
# output_schema: precedence and per-run overrides
# ---------------------------------------------------------------------------

class _LifecycleSchemaA(BaseModel):
    intent: str


class _LifecycleSchemaB(BaseModel):
    priority: str


async def test_output_schema_default_and_override_isolation(service_kwargs):
    """Omitting output_schema or passing UNSET inherits service default; None disables it; a BaseModel override resets output_schema_name to None."""
    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        output_schema=_LifecycleSchemaA,
        output_schema_name="service_default_schema",
    )

    await service.run([user_msg(content="q1")])
    await service.run([user_msg(content="q2")], output_schema=UNSET)
    await service.run([user_msg(content="q3")], output_schema=None)
    await service.run([user_msg(content="q4")], output_schema=_LifecycleSchemaB)
    await service.run(
        [user_msg(content="q5")],
        output_schema=_LifecycleSchemaB,
        output_schema_name="explicit_override_schema",
    )

    assert runner.calls[0]["task"].output_schema is _LifecycleSchemaA
    assert runner.calls[0]["task"].output_schema_name == "service_default_schema"
    assert runner.calls[1]["task"].output_schema is _LifecycleSchemaA
    assert runner.calls[1]["task"].output_schema_name == "service_default_schema"
    assert runner.calls[2]["task"].output_schema is None
    assert runner.calls[2]["task"].output_schema_name is None
    assert runner.calls[3]["task"].output_schema is _LifecycleSchemaB
    assert runner.calls[3]["task"].output_schema_name is None
    assert runner.calls[4]["task"].output_schema is _LifecycleSchemaB
    assert runner.calls[4]["task"].output_schema_name == "explicit_override_schema"


async def test_output_schema_none_logs_oneshot_warning_when_service_default_configured(
        service_kwargs,
        caplog,
):
    """Explicit output_schema=None on a service with a default schema logs a single WARNING per instance."""
    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        agent_name="structured_agent",
        output_schema=_LifecycleSchemaA,
        output_schema_name="service_default_schema",
    )

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        # Validation failure before acquiring a slot must not burn the one-shot warning flag.
        with pytest.raises(ValueError, match="Messages cannot be empty"):
            await service.run([], output_schema=None)
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

        await service.run([user_msg(content="q1")], output_schema=None)
        await service.run([user_msg(content="q2")], output_schema=None)

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    rec = warnings_logged[0]
    assert rec.error_code == "output_schema_disabled_for_run"
    assert rec.agent == "structured_agent"
    assert rec.rule == "output_schema:service_default_schema"
    assert rec.run_id == runner.calls[0]["trace"].run_id

    # Control: a service without a default output_schema stays silent on output_schema=None.
    caplog.clear()
    plain_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="plain_agent",
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await plain_service.run([user_msg(content="q3")], output_schema=None)
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

    # Without output_schema_name the warning rule falls back to the schema class name.
    caplog.clear()
    unnamed_service = AgentService(
        **{**service_kwargs, "runner": FakeRunner()},
        semaphore=asyncio.Semaphore(1),
        agent_name="unnamed_schema_agent",
        output_schema=_LifecycleSchemaA,
    )
    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await unnamed_service.run([user_msg(content="q4")], output_schema=None)

    unnamed_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(unnamed_warnings) == 1
    assert unnamed_warnings[0].error_code == "output_schema_disabled_for_run"
    assert unnamed_warnings[0].rule == "output_schema:_LifecycleSchemaA"


async def test_stream_output_schema_none_logs_oneshot_warning_when_service_default_configured(
        service_kwargs,
        caplog,
):
    """Explicit output_schema=None on stream() logs a single WARNING per service instance."""
    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        agent_name="stream_structured_agent",
        output_schema=_LifecycleSchemaA,
        output_schema_name="service_default_schema",
    )

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        async with service.stream([user_msg(content="q1")], output_schema=None) as stream1:
            async for _ in stream1:
                pass
        async with service.stream([user_msg(content="q2")], output_schema=None) as stream2:
            async for _ in stream2:
                pass

    assert len(runner.calls) == 2
    assert runner.calls[0]["task"].output_schema is None
    assert runner.calls[0]["task"].output_schema_name is None
    assert runner.calls[1]["task"].output_schema is None
    assert runner.calls[1]["task"].output_schema_name is None

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    rec = warnings_logged[0]
    assert rec.error_code == "output_schema_disabled_for_run"
    assert rec.agent == "stream_structured_agent"
    assert rec.rule == "output_schema:service_default_schema"
    assert rec.run_id == runner.calls[0]["trace"].run_id


async def test_output_schema_and_postcondition_disable_independently(service_kwargs, caplog):
    """Disabling output_schema=None leaves default postcondition intact, and disabling postcondition=None leaves default output_schema intact."""

    def init_verifier(_answer: str) -> tuple[bool, str]:
        return True, "ok"

    runner = FakeRunner()
    service = AgentService(
        **{**service_kwargs, "runner": runner},
        semaphore=asyncio.Semaphore(1),
        agent_name="dual_verified_agent",
        postcondition=init_verifier,
        postcondition_name="service_default_rule",
        output_schema=_LifecycleSchemaA,
        output_schema_name="service_default_schema",
    )

    with caplog.at_level(logging.WARNING, logger="det_spine.service"):
        await service.run([user_msg(content="disable-schema-only")], output_schema=None)
        await service.run([user_msg(content="disable-postcondition-only")], postcondition=None)

    task_no_schema = runner.calls[0]["task"]
    assert task_no_schema.output_schema is None
    assert task_no_schema.output_schema_name is None
    assert task_no_schema.postcondition is init_verifier
    assert task_no_schema.postcondition_name == "service_default_rule"

    task_no_pc = runner.calls[1]["task"]
    assert task_no_pc.postcondition is None
    assert task_no_pc.postcondition_name is None
    assert task_no_pc.output_schema is _LifecycleSchemaA
    assert task_no_pc.output_schema_name == "service_default_schema"

    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.error_code for r in warnings_logged] == [
        "output_schema_disabled_for_run",
        "postcondition_disabled_for_run",
    ]
    assert warnings_logged[0].rule == "output_schema:service_default_schema"
    assert warnings_logged[1].rule == "service_default_rule"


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
