"""Unit and property tests for PydanticAI ModelMessage window trimming, soft-pin, tool pairing, tail observations, and per-tool truncation."""
import json
from dataclasses import dataclass
from typing import Any

import pytest
from _testing import EchoArgs, assistant_resp, collect_tool_ids, echo_tool, make_budget_limits, make_task, user_req
from hypothesis import event, given, settings
from hypothesis import strategies as st
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.context.context_window as cw_mod
import det_spine.runtime.history.adaptation as adaptation_mod
import det_spine.runtime.history.trimming as trimming_mod
from det_spine import (
    AgentPolicy,
    ContextLimits,
    ContextOverflow,
    Finalization,
    TerminationReason,
    Tool,
    Trace,
)
from det_spine.runtime import build_pydantic_runner
from det_spine.runtime.history import (
    messages_to_canonical_history,
    prepare_model_history,
    trim_model_messages,
)
from det_spine.runtime.instrumentation import _discarded_model_response
from det_spine.tools import ToolRegistry

SYSTEM = 'You are a helpful agent.'


# ---------------------------------------------------------------------------
# Indivisibility of ToolCallPart <-> ToolReturnPart (ok & retried)
# and preservation of the active incomplete turn
# ---------------------------------------------------------------------------

def test_multi_tool_calls_and_retries_stay_indivisible_across_non_adjacent_messages() -> None:
    """Multiple ToolCallPart <-> ToolReturnPart (including retried outcomes) sharing tool_call_id are never split."""
    history: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        # Middle turn with multiple tool calls, split across requests with an intervening user message
        user_req('q1-tool-batch'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={'value': '1'}, tool_call_id='call_a'),
            ToolCallPart(tool_name='echo', args={'value': '2'}, tool_call_id='call_b'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='res_a', tool_call_id='call_a'),
        ]),
        user_req('q2-interleaved'),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='fix args', tool_call_id='call_b', outcome='retried'),
        ]),
        ModelResponse(parts=[TextPart(content='done with batch')]),
        # Trailing turn
        user_req('q_last'),
    ]

    # Budget too tight to fit the whole indivisible middle span (6 canonical msgs), so the entire span drops
    trimmed = trim_model_messages(history, system_prompt=SYSTEM, limits=ContextLimits(max_messages=5))
    call_ids, response_ids = collect_tool_ids(trimmed)
    assert call_ids == set()
    assert response_ids == set()
    assert trimmed == [history[0], history[1], history[-1]]

    # With enough budget for all messages, every pair stays intact
    kept_all = trim_model_messages(history, system_prompt=SYSTEM, limits=ContextLimits(max_messages=20))
    call_ids_all, response_ids_all = collect_tool_ids(kept_all)
    assert call_ids_all == {'call_a', 'call_b'}
    assert response_ids_all == {'call_a', 'call_b'}


def test_active_incomplete_tool_turn_is_preserved_when_middle_turns_drop() -> None:
    """An active trailing turn ending in ToolReturnPart (ok or retried) stays pinned and intact."""
    history: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q1-middle'),
        assistant_resp('a1-middle'),
        user_req('q2-middle'),
        assistant_resp('a2-middle'),
        # Active incomplete turn: user -> multi-tool call -> tool return + retried tool return, no final text yet
        user_req('q_active'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={'value': 'x'}, tool_call_id='active_1'),
            ToolCallPart(tool_name='echo', args={'value': 'y'}, tool_call_id='active_2'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='ok_x', tool_call_id='active_1'),
            ToolReturnPart(tool_name='echo', content='retry y', tool_call_id='active_2', outcome='retried'),
        ]),
    ]

    trimmed = trim_model_messages(history, system_prompt=SYSTEM, limits=ContextLimits(max_messages=6))
    assert trimmed == [history[0], history[1], history[6], history[7], history[8]]
    call_ids, response_ids = collect_tool_ids(trimmed)
    assert call_ids == {'active_1', 'active_2'}
    assert response_ids == {'active_1', 'active_2'}


def test_prepare_model_history_tracks_dropped_msgs_across_trimming_cases() -> None:
    """prepare_model_history records exact dropped canonical message counts while trim_model_messages keeps list signature."""
    # (A) Empty history -> dropped_msgs == 0, window_chars == 0, tool_schema_chars == 0, multimodal_parts == 0
    trimmed_empty, win_empty = prepare_model_history([], system_prompt=SYSTEM)
    assert trimmed_empty == []
    assert win_empty.messages == []
    assert win_empty.dropped_msgs == 0
    assert win_empty.window_chars == 0
    assert win_empty.tool_schema_chars == 0
    assert win_empty.multimodal_parts == 0

    # (B) Untrimmed history (even with discarded placeholder filtered out) -> dropped_msgs == 0
    discarded = _discarded_model_response(assistant_resp('ignored'))
    short_history: list[ModelMessage] = [user_req('q0'), discarded, assistant_resp('a0')]
    _, win_short = prepare_model_history(short_history, system_prompt=SYSTEM)
    assert len(win_short.messages) == 2
    assert win_short.dropped_msgs == 0
    assert win_short.multimodal_parts == 0
    assert win_short.window_chars == sum(cw_mod.estimate_message_size(m) for m in win_short.messages)

    # (C) Dropping a middle tool group (4 canonical msgs) + plain middle turn (2 canonical msgs) -> dropped_msgs == 6
    multi_turn: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q1-tools'),
        ModelResponse(parts=[ToolCallPart(tool_name='echo', args={'value': '1'}, tool_call_id='c1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='echo', content='out1', tool_call_id='c1')]),
        assistant_resp('a1-tools'),
        user_req('q2-plain'),
        assistant_resp('a2-plain'),
        user_req('q_last'),
    ]
    limits_drop_mid = ContextLimits(max_messages=4)
    trimmed_mid, win_mid = prepare_model_history(multi_turn, system_prompt=SYSTEM, limits=limits_drop_mid)
    assert trimmed_mid == [multi_turn[0], multi_turn[1], multi_turn[-1]]
    assert win_mid.dropped_msgs == 6
    assert win_mid.window_chars == sum(
        cw_mod.estimate_message_size(m, limits=limits_drop_mid) for m in win_mid.messages)
    assert trim_model_messages(multi_turn, system_prompt=SYSTEM, limits=limits_drop_mid) == trimmed_mid

    # Re-trimming an already-trimmed window reports dropped_msgs == 0
    _, win_idempotent = prepare_model_history(trimmed_mid, system_prompt=SYSTEM, limits=limits_drop_mid)
    assert win_idempotent.dropped_msgs == 0
    assert win_idempotent.window_chars == win_mid.window_chars

    # (D) Soft-pinned group 0 dropped -> dropped_msgs counts group 0's canonical messages (2)
    soft_pin_history: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q_last'),
        assistant_resp('a_last'),
    ]
    trimmed_g0, win_g0 = prepare_model_history(
        soft_pin_history,
        system_prompt=SYSTEM,
        limits=ContextLimits(max_messages=3),
    )
    assert trimmed_g0 == [soft_pin_history[2], soft_pin_history[3]]
    assert win_g0.dropped_msgs == 2


def test_prepare_model_history_tracks_multimodal_parts_across_eviction_and_system_prompt_dedup() -> None:
    """prepare_model_history counts multimodal_parts across kept groups, eviction, soft-pin drop, and SystemPromptPart dedup."""
    img_a = ImageUrl(url='https://example.test/a.png')
    img_b = ImageUrl(url='https://example.test/b.png')
    bin_a = BinaryContent(data=b'png-a', media_type='image/png')
    bin_b = BinaryContent(data=b'png-b', media_type='image/png')
    bin_c = BinaryContent(data=b'png-c', media_type='image/jpeg')

    history: list[ModelMessage] = [
        # Group 0: 1 multimodal part
        ModelRequest(parts=[UserPromptPart(content=['first', img_a])]),
        assistant_resp('a0'),
        # Group 1 (middle): 2 multimodal parts
        ModelRequest(parts=[UserPromptPart(content=['middle', bin_a, bin_b])]),
        assistant_resp('a1'),
        # Group 2 (active): 2 multimodal parts
        ModelRequest(parts=[UserPromptPart(content=['active', img_b, bin_c])]),
    ]

    # (A) All groups kept -> 1 + 2 + 2 = 5 multimodal parts
    _, win_all = prepare_model_history(history, system_prompt=SYSTEM)
    assert win_all.multimodal_parts == 5
    assert win_all.multimodal_parts == sum(cw_mod.count_message_multimodal_parts(m) for m in win_all.messages)

    # (B) Middle group 1 evicted (max_messages=3 keeps group 0 + active group 2) -> 1 + 2 = 3 multimodal parts
    trimmed_mid, win_mid = prepare_model_history(
        history,
        system_prompt=SYSTEM,
        limits=ContextLimits(max_messages=3),
    )
    assert trimmed_mid == [history[0], history[1], history[4]]
    assert win_mid.multimodal_parts == 3
    assert win_mid.multimodal_parts == sum(cw_mod.count_message_multimodal_parts(m) for m in win_mid.messages)

    # (C) Soft-pinned group 0 also dropped (max_messages=2 keeps only active group 2) -> 2 multimodal parts
    trimmed_active, win_active = prepare_model_history(
        history,
        system_prompt=SYSTEM,
        limits=ContextLimits(max_messages=2),
    )
    assert trimmed_active == [history[4]]
    assert win_active.multimodal_parts == 2
    assert win_active.multimodal_parts == sum(cw_mod.count_message_multimodal_parts(m) for m in win_active.messages)

    # (D) SystemPromptPart deduplication branch (len(preserved) != len(trimmed)) recomputes multimodal_parts accurately
    sys_part = SystemPromptPart(content='base system')
    dup_sys_history: list[ModelMessage] = [
        ModelRequest(parts=[sys_part]),
        ModelRequest(parts=[sys_part, UserPromptPart(content=['look', img_a, bin_a])]),
        assistant_resp('world'),
    ]
    trimmed_sys, win_sys = prepare_model_history(dup_sys_history, system_prompt=SYSTEM)
    assert len(trimmed_sys) == 2
    assert win_sys.multimodal_parts == 2
    assert win_sys.multimodal_parts == sum(cw_mod.count_message_multimodal_parts(m) for m in win_sys.messages)


def test_prepare_model_history_and_trim_account_for_tool_schema_chars_and_window_chars() -> None:
    """tool_schema_chars reduces history headroom consistently across prepare_model_history and trim_model_messages while keeping window_chars exact."""
    limits = ContextLimits(max_estimated_chars=1_000, reserved_output_chars=200)
    # after_system = 800 - len(SYSTEM) = 776 chars
    history: list[ModelMessage] = [
        user_req('0' * 100),
        assistant_resp('a' * 100),
        user_req('m' * 200),
        assistant_resp('b' * 200),
        user_req('L' * 100),
    ]

    # Without tool_schema_chars all 700 chars of history fit
    trimmed_all, win_all = prepare_model_history(history, system_prompt=SYSTEM, limits=limits, tool_schema_chars=0)
    assert trimmed_all == history
    assert win_all.dropped_msgs == 0
    assert win_all.window_chars == 700
    assert win_all.tool_schema_chars == 0

    # With tool_schema_chars=400, history headroom shrinks to 376 chars -> middle turn (400 chars) drops
    trimmed_tight, win_tight = prepare_model_history(
        history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_schema_chars=400,
    )
    assert trimmed_tight == [history[0], history[1], history[4]]
    assert win_tight.dropped_msgs == 2
    assert win_tight.window_chars == 300
    assert win_tight.tool_schema_chars == 400
    assert win_tight.window_chars == sum(cw_mod.estimate_message_size(m, limits=limits) for m in win_tight.messages)
    assert trim_model_messages(
        history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_schema_chars=400,
    ) == trimmed_tight

    # Exhausting headroom via tool_schema_chars raises tool_schemas_too_large in both helpers
    for fn in (prepare_model_history, trim_model_messages):
        with pytest.raises(ContextOverflow) as exc_info:
            fn(history, system_prompt=SYSTEM, limits=limits, tool_schema_chars=800)
        assert exc_info.value.code == 'tool_schemas_too_large'

    # Invalid tool_schema_chars fails fast with ValueError
    for fn in (prepare_model_history, trim_model_messages):
        with pytest.raises(ValueError, match='tool_schema_chars'):
            fn(history, system_prompt=SYSTEM, limits=limits, tool_schema_chars=-1)

    # window_chars stays exact even when _preserve_system_prompt_parts changes message count (len(preserved) != len(trimmed))
    sys_part = SystemPromptPart(content='base system')
    dup_sys_history: list[ModelMessage] = [
        ModelRequest(parts=[sys_part]),
        ModelRequest(parts=[sys_part, UserPromptPart(content='hello')]),
        assistant_resp('world'),
    ]
    trimmed_sys, win_sys = prepare_model_history(dup_sys_history, system_prompt=SYSTEM, limits=limits)
    assert len(trimmed_sys) == 2
    assert win_sys.window_chars == sum(cw_mod.estimate_message_size(m, limits=limits) for m in win_sys.messages)
    assert win_sys.window_chars == len('hello') + len('world')


async def test_prepare_model_history_and_multistep_run_hash_binary_content_once(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_model_history avoids redundant canonical passes and PydanticAgentRunner hashes immutable BinaryContent once per run."""
    payload = b'immutable-image-payload-bytes'
    binary_item = BinaryContent(data=payload, media_type='image/png')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['describe', binary_item])]),
        assistant_resp('looks good'),
        user_req('follow up'),
    ]

    payload_hash_calls = 0
    real_sha256 = adaptation_mod.hashlib.sha256

    def _spy_sha256(data: Any = b'', *args: Any, **kwargs: Any) -> Any:
        nonlocal payload_hash_calls
        if data is payload:
            payload_hash_calls += 1
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(adaptation_mod.hashlib, 'sha256', _spy_sha256)

    # (A) Single prepare_model_history hashes BinaryContent once (no second messages_to_canonical_history pass)
    trimmed, window = prepare_model_history(history, system_prompt=SYSTEM)
    assert payload_hash_calls == 1
    assert window.messages == messages_to_canonical_history(trimmed)

    # (B) Multi-step PydanticAgentRunner.run shares binary_hash_cache across pre-flight, all steps, and final history_len
    payload_hash_calls = 0
    step_calls = 0

    def _two_step_handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step_calls
        del messages, info
        step_calls += 1
        if step_calls == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'v1'}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        return ModelResponse(
            parts=[TextPart(content='done')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    tool = echo_tool()
    runner = build_pydantic_runner(
        model=FunctionModel(_two_step_handler, model_name='fake-hash-cache'),
        tools=[tool],
        registry=ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=1000),
        policy=AgentPolicy(empty_limit=2, repeat_limit=3),
        max_steps=4,
    )
    task = make_task(
        system_prompt=SYSTEM,
        initial_messages=[{'role': 'user', 'content': ['describe', binary_item]}],
        budget_limits=make_budget_limits(max_steps=4),
    )

    with Trace(None) as trace:
        res = await runner.run(task, trace=trace)

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'done'
    assert res.steps == 2
    assert step_calls == 2
    assert payload_hash_calls == 1


# ---------------------------------------------------------------------------
# ContextOverflow on hard-pinned turns, soft-pin of group 0, and tool_calls weight
# ---------------------------------------------------------------------------

def test_context_overflow_on_oversized_last_or_pinned_turn() -> None:
    """Oversized hard-pinned active turn raises ContextOverflow with exact codes."""
    limits_small = ContextLimits(max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + 500)

    oversized_last: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('X' * 600),
    ]
    with pytest.raises(ContextOverflow) as exc_chars:
        prepare_model_history(oversized_last, system_prompt=SYSTEM, limits=limits_small)
    assert exc_chars.value.code == 'pinned_turns_too_large'

    limits_large = ContextLimits(max_messages=3, max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + 10_000)
    many_pinned_active: list[ModelMessage] = [
        user_req('q_active'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={'value': '1'}, tool_call_id='c1'),
            ToolCallPart(tool_name='echo', args={'value': '2'}, tool_call_id='c2'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='ok_1', tool_call_id='c1'),
            ToolReturnPart(tool_name='echo', content='ok_2', tool_call_id='c2'),
        ]),
    ]
    with pytest.raises(ContextOverflow) as exc_msgs:
        prepare_model_history(many_pinned_active, system_prompt=SYSTEM, limits=limits_large)
    assert exc_msgs.value.code == 'pinned_turns_too_many'


def test_soft_pin_drops_group_zero_before_context_overflow_and_stays_idempotent() -> None:
    """Group 0 is retained ahead of middle turns when budget permits, but dropped cleanly before ContextOverflow."""
    # (A) Message limit: group 0 (2 msgs) + active turn (2 msgs) > max_messages=3 -> drop group 0, keep active
    limits_msgs = ContextLimits(max_messages=3, max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + 10_000)
    history_msgs: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q_last'),
        assistant_resp('a_last'),
    ]
    trimmed_msgs = trim_model_messages(history_msgs, system_prompt=SYSTEM, limits=limits_msgs)
    assert trimmed_msgs == [history_msgs[2], history_msgs[3]]
    assert trim_model_messages(trimmed_msgs, system_prompt=SYSTEM, limits=limits_msgs) == trimmed_msgs

    # (B) Char budget: heavy group 0 (with SystemPromptPart) dropped so active turn + recent middle turn fit
    sys_part = SystemPromptPart(content='base system')
    limits_tight = ContextLimits(max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + len(SYSTEM) + 600)
    mid_req = user_req('q1-mid')
    history_chars: list[ModelMessage] = [
        ModelRequest(parts=[sys_part, UserPromptPart(content='0' * 400)]),
        assistant_resp('a0'),
        mid_req,
        assistant_resp('a1-mid'),
        user_req('L' * 500),
    ]
    trimmed_chars = trim_model_messages(history_chars, system_prompt=SYSTEM, limits=limits_tight)
    assert len(trimmed_chars) == 3
    first_req = trimmed_chars[0]
    assert isinstance(first_req, ModelRequest)
    assert first_req.parts == [sys_part, *mid_req.parts]
    assert trimmed_chars[1] == history_chars[3]
    assert trimmed_chars[2] == history_chars[4]
    assert trim_model_messages(trimmed_chars, system_prompt=SYSTEM, limits=limits_tight) == trimmed_chars

    # (C) When budget fits group 0 + active turn (but not middle turn), soft-pin keeps group 0 ahead of middle turn
    limits_prefer_g0 = ContextLimits(max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + len(SYSTEM) + 1_000)
    history_prefer_g0: list[ModelMessage] = [
        user_req('0' * 400),
        assistant_resp('a0'),
        user_req('M' * 200),
        assistant_resp('a1'),
        user_req('L' * 500),
    ]
    trimmed_prefer_g0 = trim_model_messages(history_prefer_g0, system_prompt=SYSTEM, limits=limits_prefer_g0)
    assert trimmed_prefer_g0 == [history_prefer_g0[0], history_prefer_g0[1], history_prefer_g0[4]]
    assert trim_model_messages(trimmed_prefer_g0, system_prompt=SYSTEM, limits=limits_prefer_g0) == trimmed_prefer_g0


def test_trim_accounts_for_tool_call_arguments_weight() -> None:
    """Assistant turns with content=None and large ToolCallPart arguments count toward history_budget_chars."""
    limits = ContextLimits(max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + len(SYSTEM) + 400)

    # Middle turn whose canonical assistant message has content=None and a 500+ char JSON argument payload is dropped
    history_middle_heavy: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q1'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='write_doc', args={'body': 'x' * 500}, tool_call_id='tc_big'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='write_doc', content='ok', tool_call_id='tc_big'),
        ]),
        user_req('q_last'),
    ]
    trimmed = trim_model_messages(history_middle_heavy, system_prompt=SYSTEM, limits=limits)
    assert trimmed == [history_middle_heavy[0], history_middle_heavy[1], history_middle_heavy[-1]]
    assert trim_model_messages(trimmed, system_prompt=SYSTEM, limits=limits) == trimmed

    # Active turn with oversized ToolCallPart arguments exceeds budget and triggers pinned_turns_too_large
    history_active_heavy: list[ModelMessage] = [
        user_req('q_active'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='write_doc', args={'body': 'x' * 500}, tool_call_id='tc_active'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='write_doc', content='ok', tool_call_id='tc_active'),
        ]),
    ]
    with pytest.raises(ContextOverflow) as exc_info:
        prepare_model_history(history_active_heavy, system_prompt=SYSTEM, limits=limits)
    assert exc_info.value.code == 'pinned_turns_too_large'


def test_tail_observation_attaches_to_active_group_without_mutating_and_stays_idempotent() -> None:
    """tail_observation appends a UserPromptPart to the active group without mutating input or breaking tool pairs."""
    obs = '[observation] WARNING: more than 80% of the run budget has been used.'

    # (A) History ending in ModelRequest(ToolReturnPart) keeps tool return ahead of trailing UserPromptPart
    orig_tool_req = ModelRequest(parts=[
        ToolReturnPart(tool_name='echo', content='ok_1', tool_call_id='c1'),
    ])
    history_tool: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        user_req('q_active'),
        ModelResponse(parts=[ToolCallPart(tool_name='echo', args={'value': '1'}, tool_call_id='c1')]),
        orig_tool_req,
    ]
    limits_tight = ContextLimits(max_messages=5)
    trimmed_tool, window_tool = prepare_model_history(
        history_tool,
        system_prompt=SYSTEM,
        tail_observation=obs,
        limits=limits_tight,
    )

    # Original input message is never mutated
    assert len(orig_tool_req.parts) == 1
    assert window_tool.system == SYSTEM
    assert 'WARNING: more than 80%' not in window_tool.system

    # Active tool turn + trailing observation = 4 canonical msgs -> group 0 (2 msgs) dropped via soft-pin, tool pair intact
    assert len(trimmed_tool) == 3
    assert window_tool.dropped_msgs == 2
    last_req = trimmed_tool[-1]
    assert isinstance(last_req, ModelRequest)
    assert isinstance(last_req.parts[0], ToolReturnPart)
    assert isinstance(last_req.parts[-1], UserPromptPart)
    assert last_req.parts[-1].content == obs
    assert window_tool.messages[-1] == {'role': 'user', 'content': obs}
    assert collect_tool_ids(trimmed_tool) == ({'c1'}, {'c1'})

    # Idempotent both with and without passing tail_observation again
    assert trim_model_messages(trimmed_tool, system_prompt=SYSTEM, tail_observation=obs,
                               limits=limits_tight) == trimmed_tool
    assert trim_model_messages(trimmed_tool, system_prompt=SYSTEM, limits=limits_tight) == trimmed_tool

    # (B) History ending in ModelResponse appends a trailing ModelRequest carrying the observation
    history_resp: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
    ]
    trimmed_resp, window_resp = prepare_model_history(
        history_resp,
        system_prompt=SYSTEM,
        tail_observation=obs,
    )
    assert len(trimmed_resp) == 3
    assert window_resp.dropped_msgs == 0
    tail_req = trimmed_resp[-1]
    assert isinstance(tail_req, ModelRequest)
    assert len(tail_req.parts) == 1
    assert isinstance(tail_req.parts[0], UserPromptPart)
    assert tail_req.parts[0].content == obs
    assert window_resp.messages[-1] == {'role': 'user', 'content': obs}
    assert trim_model_messages(trimmed_resp, system_prompt=SYSTEM, tail_observation=obs) == trimmed_resp


# ---------------------------------------------------------------------------
# Idempotence after tool steps & Hypothesis property test
# ---------------------------------------------------------------------------

def test_trim_is_idempotent_after_tool_steps() -> None:
    """Running trim_model_messages twice after tool steps produces an identical ModelMessage list."""
    limits = ContextLimits(max_messages=10, max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + 2_500)

    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content=SYSTEM), UserPromptPart(content='q0')]),
        assistant_resp('a0'),
    ]
    for i in range(1, 8):
        history.extend([
            user_req(f'q{i}-' + 'x' * 250),
            ModelResponse(parts=[
                ToolCallPart(tool_name='echo', args={'value': f'v{i}'}, tool_call_id=f'c_{i}'),
            ]),
            ModelRequest(parts=[
                ToolReturnPart(tool_name='echo', content=f'out_{i}-' + 'y' * 250, tool_call_id=f'c_{i}'),
            ]),
            assistant_resp(f'a{i}'),
        ])
    history.extend([
        user_req('q_active'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={'value': 'live'}, tool_call_id='c_live'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='live_out', tool_call_id='c_live'),
        ]),
    ])

    once = trim_model_messages(history, system_prompt=SYSTEM, limits=limits)
    twice = trim_model_messages(once, system_prompt=SYSTEM, limits=limits)

    assert len(once) < len(history)
    assert twice == once


@st.composite
def _pydantic_tool_histories(draw: st.DrawFn) -> list[ModelMessage]:
    """Generate valid PydanticAI ModelMessage histories with multi-tool cycles and optional active tail."""
    num_turns = draw(st.integers(min_value=1, max_value=6))
    messages: list[ModelMessage] = []
    call_counter = 0

    for turn_idx in range(num_turns):
        user_text = draw(st.text(max_size=80))
        if turn_idx == 0 and draw(st.booleans()):
            messages.append(ModelRequest(parts=[SystemPromptPart(content=SYSTEM), UserPromptPart(content=user_text)]))
        else:
            messages.append(user_req(user_text))

        is_last = turn_idx == num_turns - 1
        kind = draw(st.sampled_from(['user_only', 'text', 'tools_done', 'tools_active']))

        if kind == 'text':
            messages.append(assistant_resp(draw(st.text(max_size=80))))
        elif kind in ('tools_done', 'tools_active'):
            num_calls = draw(st.integers(min_value=1, max_value=3))
            call_parts: list[Any] = []
            return_parts: list[Any] = []
            for _ in range(num_calls):
                call_counter += 1
                cid = f'c_{turn_idx}_{call_counter}'
                call_parts.append(ToolCallPart(tool_name='echo', args={'v': cid}, tool_call_id=cid))
                if draw(st.booleans()):
                    return_parts.append(
                        ToolReturnPart(tool_name='echo', content=draw(st.text(max_size=60)), tool_call_id=cid)
                    )
                else:
                    return_parts.append(
                        ToolReturnPart(
                            tool_name='echo',
                            content=draw(st.text(max_size=60)),
                            tool_call_id=cid,
                            outcome='retried',
                        )
                    )
            messages.append(ModelResponse(parts=call_parts))
            if not (is_last and kind == 'tools_active' and draw(st.booleans())):
                messages.append(ModelRequest(parts=return_parts))
                if kind == 'tools_done':
                    messages.append(assistant_resp(draw(st.text(max_size=80))))

    return messages


@pytest.mark.invariant
@settings(max_examples=120, deadline=500)
@given(
    history=_pydantic_tool_histories(),
    limits=st.builds(
        ContextLimits,
        max_messages=st.integers(min_value=1, max_value=24),
        max_estimated_chars=st.integers(min_value=1_200, max_value=4_000),
        reserved_output_chars=st.just(400),
    ),
    tool_schema_chars=st.integers(min_value=0, max_value=1_000),
)
def test_property_trim_preserves_tool_pairing_active_tail_and_idempotence(
        history: list[ModelMessage],
        limits: ContextLimits,
        tool_schema_chars: int,
) -> None:
    """Trimmed PydanticAI histories stay paired by tool_call_id, preserve the active tail, count dropped_msgs and window_chars, and are idempotent."""
    orig_calls, orig_returns = collect_tool_ids(history)
    completed_orig_ids = orig_calls & orig_returns
    orig_canonical_count = len(messages_to_canonical_history(history))
    history_budget_chars = (
            limits.max_estimated_chars - limits.reserved_output_chars - len(SYSTEM) - tool_schema_chars
    )

    try:
        trimmed, window = prepare_model_history(
            history,
            system_prompt=SYSTEM,
            limits=limits,
            tool_schema_chars=tool_schema_chars,
        )
    except ContextOverflow as exc:
        event(f'overflow:{exc.code}')
        if history_budget_chars <= 0:
            assert exc.code == 'tool_schemas_too_large'
        else:
            assert exc.code in {'pinned_turns_too_many', 'pinned_turns_too_large'}
        return

    event('trimmed' if window.dropped_msgs > 0 else 'untrimmed')
    assert history_budget_chars > 0
    assert len(window.messages) <= limits.max_messages
    assert window.window_chars <= history_budget_chars
    assert window.messages == messages_to_canonical_history(trimmed)
    assert window.window_chars == sum(cw_mod.estimate_message_size(m, limits=limits) for m in window.messages)
    assert window.multimodal_parts == sum(cw_mod.count_message_multimodal_parts(m) for m in window.messages)
    assert window.tool_schema_chars == tool_schema_chars
    assert window.dropped_msgs >= 0
    assert len(window.messages) + window.dropped_msgs == orig_canonical_count
    if isinstance(history[-1], ModelRequest) and isinstance(trimmed[-1], ModelRequest):
        assert [p for p in trimmed[-1].parts if not isinstance(p, SystemPromptPart)] == [
            p for p in history[-1].parts if not isinstance(p, SystemPromptPart)
        ]
    else:
        assert trimmed[-1] == history[-1]

    trimmed_calls, trimmed_returns = collect_tool_ids(trimmed)
    # Every returned/retried tool call must have its originating ToolCallPart
    assert trimmed_returns.issubset(trimmed_calls)
    # Every kept ToolCallPart that was completed in the original history must keep its return/retry
    assert (trimmed_calls & completed_orig_ids).issubset(trimmed_returns)

    # Idempotence: trimming an already-trimmed history yields the exact same list with dropped_msgs == 0
    re_trimmed, re_window = prepare_model_history(
        trimmed,
        system_prompt=SYSTEM,
        limits=limits,
        tool_schema_chars=tool_schema_chars,
    )
    assert re_trimmed == trimmed
    assert re_window.dropped_msgs == 0
    assert re_window.window_chars == window.window_chars
    assert re_window.multimodal_parts == window.multimodal_parts
    assert re_window.tool_schema_chars == tool_schema_chars


# ---------------------------------------------------------------------------
# Preservation of SystemPromptPart
# ---------------------------------------------------------------------------

def test_system_prompt_parts_are_preserved_without_multiplying_copies() -> None:
    """Duplicate SystemPromptParts are deduplicated to the latest copy, and dropped-turn prompts are reattached once."""
    sys_a = SystemPromptPart(content='base system')
    sys_b = SystemPromptPart(content='dynamic system', dynamic_ref='dyn_1')

    # (A) Duplicate copies across kept turns collapse to a single copy per key
    duplicated: list[ModelMessage] = [
        ModelRequest(parts=[sys_a, UserPromptPart(content='q0')]),
        assistant_resp('a0'),
        ModelRequest(parts=[sys_a, sys_b, UserPromptPart(content='q1')]),
        assistant_resp('a1'),
    ]
    limits_10 = ContextLimits(max_messages=10)
    trimmed_dup = trim_model_messages(duplicated, system_prompt=SYSTEM, limits=limits_10)
    sys_parts = [
        part
        for msg in trimmed_dup
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, SystemPromptPart)
    ]
    assert sys_parts == [sys_a, sys_b]
    assert trim_model_messages(trimmed_dup, system_prompt=SYSTEM, limits=limits_10) == trimmed_dup

    # (B) SystemPromptPart living only in a dropped middle turn is attached once to the first kept ModelRequest
    middle_only: list[ModelMessage] = [
        user_req('q0'),
        assistant_resp('a0'),
        ModelRequest(parts=[sys_a, UserPromptPart(content='q1-dropped')]),
        assistant_resp('a1-dropped'),
        user_req('q_last'),
    ]
    limits_3 = ContextLimits(max_messages=3)
    trimmed_mid = trim_model_messages(middle_only, system_prompt=SYSTEM, limits=limits_3)
    assert len(trimmed_mid) == 3
    first_req = trimmed_mid[0]
    assert isinstance(first_req, ModelRequest)
    assert first_req.parts[0] == sys_a
    assert trim_model_messages(trimmed_mid, system_prompt=SYSTEM, limits=limits_3) == trimmed_mid


# ---------------------------------------------------------------------------
# Per-tool message truncation (PER_TOOL_MSG_LIMIT)
# ---------------------------------------------------------------------------

def test_tool_return_part_truncates_oversized_string_without_mutating_input() -> None:
    """Oversized string and dict/list ToolReturnParts are capped at PER_TOOL_MSG_LIMIT idempotently without mutating input."""
    limit = cw_mod.PER_TOOL_MSG_LIMIT
    oversized_payload = 'START-' + ('x' * (limit + 1_500)) + '-END'
    exact_payload = 'y' * limit
    small_dict = {'ok': True, 'count': 3}
    small_list = [1, 2, 3]
    oversized_dict = {'items': ['z' * 500 for _ in range(20)]}
    oversized_list = ['w' * 500 for _ in range(20)]
    long_user = 'U' * (limit + 500)
    long_assistant = 'A' * (limit + 500)

    orig_tool_req = ModelRequest(parts=[
        ToolReturnPart(tool_name='echo', content=oversized_payload, tool_call_id='c_over'),
        ToolReturnPart(tool_name='echo', content=exact_payload, tool_call_id='c_exact'),
        ToolReturnPart(tool_name='echo', content=small_dict, tool_call_id='c_small_dict'),
        ToolReturnPart(tool_name='echo', content=small_list, tool_call_id='c_small_list'),
        ToolReturnPart(tool_name='echo', content=oversized_dict, tool_call_id='c_over_dict'),
        ToolReturnPart(tool_name='echo', content=oversized_list, tool_call_id='c_over_list'),
    ])
    history: list[ModelMessage] = [
        user_req(long_user),
        assistant_resp(long_assistant),
        user_req('run tools'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_over'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_exact'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_small_dict'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_small_list'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_over_dict'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c_over_list'),
        ]),
        orig_tool_req,
    ]

    trimmed = trim_model_messages(history, system_prompt=SYSTEM)

    # Original input message and parts must not be mutated
    orig_over_part = orig_tool_req.parts[0]
    orig_over_dict_part = orig_tool_req.parts[4]
    orig_over_list_part = orig_tool_req.parts[5]
    assert isinstance(orig_over_part, ToolReturnPart) and orig_over_part.content == oversized_payload
    assert isinstance(orig_over_dict_part, ToolReturnPart) and orig_over_dict_part.content == oversized_dict
    assert isinstance(orig_over_list_part, ToolReturnPart) and orig_over_list_part.content == oversized_list

    # Non-tool messages (user and assistant) stay untouched even when longer than PER_TOOL_MSG_LIMIT
    assert trimmed[0] == history[0]
    assert trimmed[1] == history[1]

    trimmed_tool_req = trimmed[-1]
    assert isinstance(trimmed_tool_req, ModelRequest)
    part_over, part_exact, part_small_dict, part_small_list, part_over_dict, part_over_list = trimmed_tool_req.parts

    assert isinstance(part_over, ToolReturnPart) and isinstance(part_over.content, str)
    assert len(part_over.content) <= limit
    assert part_over.content.startswith('START-')
    assert part_over.content.endswith('-END')
    assert '…[truncated ' in part_over.content

    assert isinstance(part_exact, ToolReturnPart) and part_exact.content == exact_payload
    assert isinstance(part_small_dict, ToolReturnPart) and part_small_dict.content == small_dict
    assert isinstance(part_small_list, ToolReturnPart) and part_small_list.content == small_list

    assert isinstance(part_over_dict, ToolReturnPart) and isinstance(part_over_dict.content, str)
    assert len(part_over_dict.content) <= limit
    assert isinstance(json.loads(part_over_dict.content), dict)

    assert isinstance(part_over_list, ToolReturnPart) and isinstance(part_over_list.content, str)
    assert len(part_over_list.content) <= limit
    assert isinstance(json.loads(part_over_list.content), list)

    assert trim_model_messages(trimmed, system_prompt=SYSTEM) == trimmed


async def test_tool_return_part_preserves_valid_json_when_truncating_serialized_json_strings(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serialized JSON object/array strings (including ToolRegistry output and leading whitespace) truncate structurally while invalid or RecursionError-raising bracketed text falls back to truncate_text."""
    limit = 300
    limits = ContextLimits(per_tool_msg_limit=limit)

    async def _catalog_fn(value: str = 'ok') -> dict[str, Any]:
        del value
        return {
            'sku': 'SKU-100',
            'rows': [{'code': f'R-{i}', 'spec': 's' * 60} for i in range(25)],
        }

    catalog_tool = Tool(
        name='catalog',
        description='Return structured catalog rows',
        fn=_catalog_fn,
        args_model=EchoArgs,
        max_output_chars=15_000,
    )
    registry = ToolRegistry([catalog_tool], default_timeout_seconds=5.0, max_output_chars=15_000)
    registry_res = await registry.invoke({'name': 'catalog', 'arguments': {'value': 'go'}})
    assert isinstance(registry_res.content, str)
    assert len(registry_res.content) > limit

    ws_json_array = '  \n\t' + json.dumps([{'id': i, 'text': 'v' * 40} for i in range(20)])
    invalid_brace_text = '{not valid json: ' + ('a' * (limit + 200)) + ' tail}'
    invalid_bracket_text = '[INFO] log entry: ' + ('b' * (limit + 200)) + ' end'
    deeply_nested_json = '[' * 2000 + ']' * 2000

    orig_req = ModelRequest(parts=[
        ToolReturnPart(tool_name='catalog', content=registry_res.content, tool_call_id='c_dict_str'),
        ToolReturnPart(tool_name='catalog', content=ws_json_array, tool_call_id='c_list_ws'),
        ToolReturnPart(tool_name='catalog', content=invalid_brace_text, tool_call_id='c_bad_brace'),
        ToolReturnPart(tool_name='catalog', content=invalid_bracket_text, tool_call_id='c_bad_bracket'),
        ToolReturnPart(tool_name='catalog', content=deeply_nested_json, tool_call_id='c_deep_json'),
    ])
    history: list[ModelMessage] = [
        user_req('inspect catalog'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_dict_str'),
            ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_list_ws'),
            ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_bad_brace'),
            ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_bad_bracket'),
            ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_deep_json'),
        ]),
        orig_req,
    ]

    trimmed, window = prepare_model_history(history, system_prompt=SYSTEM, limits=limits)

    # Original ModelRequest must stay untouched
    assert orig_req.parts[0].content == registry_res.content
    assert orig_req.parts[1].content == ws_json_array
    assert orig_req.parts[4].content == deeply_nested_json

    trimmed_req = trimmed[-1]
    assert isinstance(trimmed_req, ModelRequest)
    part_dict, part_list, part_bad_brace, part_bad_bracket, part_deep_json = trimmed_req.parts

    # Serialized JSON dict from ToolRegistry stays valid JSON with preserved outer dict type
    assert isinstance(part_dict, ToolReturnPart) and isinstance(part_dict.content, str)
    assert len(part_dict.content) <= limit
    parsed_dict = json.loads(part_dict.content)
    assert isinstance(parsed_dict, dict)
    assert parsed_dict['sku'] == 'SKU-100'
    assert isinstance(parsed_dict['rows'], list)
    assert parsed_dict['rows'][-1]['_truncated'] is True

    # Leading-whitespace JSON array string stays valid JSON with preserved outer list type
    assert isinstance(part_list, ToolReturnPart) and isinstance(part_list.content, str)
    assert len(part_list.content) <= limit
    parsed_list = json.loads(part_list.content)
    assert isinstance(parsed_list, list)
    assert parsed_list[-1]['_truncated'] is True

    # Non-JSON strings starting with '{' or '[' fall back to plain truncate_text
    assert isinstance(part_bad_brace, ToolReturnPart) and isinstance(part_bad_brace.content, str)
    assert len(part_bad_brace.content) <= limit
    assert '…[truncated ' in part_bad_brace.content

    assert isinstance(part_bad_bracket, ToolReturnPart) and isinstance(part_bad_bracket.content, str)
    assert len(part_bad_bracket.content) <= limit
    assert '…[truncated ' in part_bad_bracket.content

    # Deeply nested JSON is bounded deterministically based on whether json.loads parses it on this platform
    assert isinstance(part_deep_json, ToolReturnPart) and isinstance(part_deep_json.content, str)
    assert len(part_deep_json.content) <= limit
    try:
        json.loads(deeply_nested_json)
    except RecursionError:
        deep_json_parses = False
    else:
        deep_json_parses = True

    if deep_json_parses:
        assert isinstance(json.loads(part_deep_json.content), list)
        assert '"<max-depth>"' in part_deep_json.content
    else:
        assert '…[truncated ' in part_deep_json.content

    # Context window mirrors trimmed payloads and re-trimming is strictly idempotent
    tool_msgs = [m for m in window.messages if m.get('role') == 'tool']
    assert [m['content'] for m in tool_msgs] == [
        part_dict.content,
        part_list.content,
        part_bad_brace.content,
        part_bad_bracket.content,
        part_deep_json.content,
    ]
    assert trim_model_messages(trimmed, system_prompt=SYSTEM, limits=limits) == trimmed

    # Deterministic RecursionError from json.loads falls back safely to truncate_text
    real_json_loads = trimming_mod.json.loads
    recursion_calls = 0

    def _raise_recursion_on_deep(raw: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal recursion_calls
        if raw == deeply_nested_json:
            recursion_calls += 1
            raise RecursionError('maximum recursion depth exceeded')
        return real_json_loads(raw, *args, **kwargs)

    monkeypatch.setattr(trimming_mod.json, 'loads', _raise_recursion_on_deep)
    recursion_history: list[ModelMessage] = [
        user_req('inspect deeply nested json'),
        ModelResponse(parts=[ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_recursion')]),
        ModelRequest(
            parts=[ToolReturnPart(tool_name='catalog', content=deeply_nested_json, tool_call_id='c_recursion')]),
    ]
    trimmed_rec, window_rec = prepare_model_history(recursion_history, system_prompt=SYSTEM, limits=limits)
    assert recursion_calls == 1
    rec_req = trimmed_rec[-1]
    assert isinstance(rec_req, ModelRequest)
    part_rec = rec_req.parts[0]
    assert isinstance(part_rec, ToolReturnPart) and isinstance(part_rec.content, str)
    assert len(part_rec.content) <= limit
    assert '…[truncated ' in part_rec.content
    rec_tool_msgs = [m for m in window_rec.messages if m.get('role') == 'tool']
    assert [m['content'] for m in rec_tool_msgs] == [part_rec.content]
    assert trim_model_messages(trimmed_rec, system_prompt=SYSTEM, limits=limits) == trimmed_rec


def test_prepare_model_history_tool_trim_cache_parses_long_json_once_across_repeated_calls(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated prepare_model_history calls sharing tool_trim_cache invoke json.loads once per oversized JSON tool return."""
    limit = 300
    limits = ContextLimits(per_tool_msg_limit=limit)
    long_json = json.dumps({'items': [{'id': i, 'text': 'v' * 50} for i in range(25)]})
    assert len(long_json) > limit

    loads_calls = 0
    real_json_loads = trimming_mod.json.loads

    def _spy_json_loads(raw: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        if raw is long_json:
            loads_calls += 1
        return real_json_loads(raw, *args, **kwargs)

    monkeypatch.setattr(trimming_mod.json, 'loads', _spy_json_loads)

    history: list[ModelMessage] = [
        user_req('inspect catalog'),
        ModelResponse(parts=[ToolCallPart(tool_name='catalog', args={}, tool_call_id='c1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='catalog', content=long_json, tool_call_id='c1')]),
    ]
    tool_trim_cache: dict[tuple[int, int], tuple[str, str]] = {}

    trimmed_1, win_1 = prepare_model_history(
        history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )
    trimmed_2, win_2 = prepare_model_history(
        [*history, assistant_resp('checking next'), user_req('continue')],
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )
    trimmed_3, win_3 = prepare_model_history(
        history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )

    assert loads_calls == 1
    assert len(tool_trim_cache) == 1
    assert (id(long_json), limit) in tool_trim_cache

    req_1 = trimmed_1[2]
    req_2 = trimmed_2[2]
    req_3 = trimmed_3[2]
    assert isinstance(req_1, ModelRequest)
    assert isinstance(req_2, ModelRequest)
    assert isinstance(req_3, ModelRequest)
    part_1 = req_1.parts[0]
    part_2 = req_2.parts[0]
    part_3 = req_3.parts[0]
    assert isinstance(part_1, ToolReturnPart) and isinstance(part_1.content, str)
    assert isinstance(part_2, ToolReturnPart) and isinstance(part_2.content, str)
    assert isinstance(part_3, ToolReturnPart) and isinstance(part_3.content, str)
    assert len(part_1.content) <= limit
    assert isinstance(real_json_loads(part_1.content), dict)
    assert part_1.content == part_2.content == part_3.content
    assert win_1.messages == win_3.messages
    assert win_2.messages[2] == win_1.messages[2]


def test_prepare_model_history_tool_trim_cache_skips_str_subclasses_and_checks_identity(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tool_trim_cache skips str subclasses and re-parses when a slot holds a different str object (id() reuse guard)."""

    class _StrSubclass(str):
        pass

    limit = 300
    limits = ContextLimits(per_tool_msg_limit=limit)
    long_json = json.dumps({'items': [{'id': i, 'text': 'v' * 50} for i in range(25)]})
    sub_json = _StrSubclass(long_json)
    assert len(long_json) > limit
    assert type(sub_json) is not str

    loads_calls = 0
    real_json_loads = trimming_mod.json.loads

    def _spy_json_loads(raw: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        if raw == long_json:
            loads_calls += 1
        return real_json_loads(raw, *args, **kwargs)

    monkeypatch.setattr(trimming_mod.json, 'loads', _spy_json_loads)

    # (A) str subclass is truncated structurally but never stored in tool_trim_cache
    sub_history: list[ModelMessage] = [
        user_req('inspect subclass catalog'),
        ModelResponse(parts=[ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_sub')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='catalog', content=sub_json, tool_call_id='c_sub')]),
    ]
    tool_trim_cache: dict[tuple[int, int], tuple[str, str]] = {}

    trimmed_sub_1, _ = prepare_model_history(
        sub_history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )
    trimmed_sub_2, _ = prepare_model_history(
        sub_history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )

    assert loads_calls == 2
    assert tool_trim_cache == {}
    sub_req = trimmed_sub_1[2]
    assert isinstance(sub_req, ModelRequest)
    sub_part = sub_req.parts[0]
    assert isinstance(sub_part, ToolReturnPart) and isinstance(sub_part.content, str)
    assert len(sub_part.content) <= limit
    assert isinstance(real_json_loads(sub_part.content), dict)
    assert trimmed_sub_2[2] == trimmed_sub_1[2]

    # (B) Identity mismatch at the same (id(raw_str), limit) key triggers a miss and overwrites the stale entry
    loads_calls = 0
    other_str = '{"different": 1}'
    stale_trimmed = '{"stale": true}'
    assert other_str is not long_json
    tool_trim_cache[(id(long_json), limit)] = (other_str, stale_trimmed)

    plain_history: list[ModelMessage] = [
        user_req('inspect plain catalog'),
        ModelResponse(parts=[ToolCallPart(tool_name='catalog', args={}, tool_call_id='c_plain')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='catalog', content=long_json, tool_call_id='c_plain')]),
    ]
    trimmed_plain, _ = prepare_model_history(
        plain_history,
        system_prompt=SYSTEM,
        limits=limits,
        tool_trim_cache=tool_trim_cache,
    )

    assert loads_calls == 1
    plain_req = trimmed_plain[2]
    assert isinstance(plain_req, ModelRequest)
    plain_part = plain_req.parts[0]
    assert isinstance(plain_part, ToolReturnPart) and isinstance(plain_part.content, str)
    assert plain_part.content != stale_trimmed
    assert len(plain_part.content) <= limit
    assert isinstance(real_json_loads(plain_part.content), dict)

    cached_entry = tool_trim_cache[(id(long_json), limit)]
    assert cached_entry[0] is long_json
    assert cached_entry[1] == plain_part.content


async def test_pydantic_runner_wires_and_isolates_tool_trim_cache_across_steps_and_finalizer(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PydanticAgentRunner reuses deps.tool_trim_cache across steps and finalize_after_max_steps(), isolated per run."""
    limit = 300
    long_json = json.dumps({'sku': 'SKU-TRIM-CACHE', 'rows': [{'id': i, 'spec': 's' * 50} for i in range(25)]})
    assert len(long_json) > limit

    loads_calls = 0
    real_json_loads = trimming_mod.json.loads

    def _spy_json_loads(raw: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        if raw == long_json:
            loads_calls += 1
        return real_json_loads(raw, *args, **kwargs)

    monkeypatch.setattr(trimming_mod.json, 'loads', _spy_json_loads)

    async def _catalog_fn(value: str = 'ok') -> str:
        del value
        return long_json

    catalog_tool = Tool(
        name='catalog',
        description='Return oversized JSON catalog string',
        fn=_catalog_fn,
        args_model=EchoArgs,
        max_output_chars=15_000,
    )
    small_echo = echo_tool()
    registry = ToolRegistry([catalog_tool, small_echo], default_timeout_seconds=5.0, max_output_chars=15_000)

    run_state = {'step': 0}
    finalizer_messages: list[list[ModelMessage]] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not info.function_tools:
            finalizer_messages.append(list(messages))
            return ModelResponse(
                parts=[TextPart(content='Final synthesized summary')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        run_state['step'] += 1
        if run_state['step'] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='catalog', args={'value': 'go'}, tool_call_id='c1')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        if run_state['step'] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='echo', args={'value': 'step2'}, tool_call_id='c2')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='echo', args={'value': 'step3'}, tool_call_id='c3')],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    runner = build_pydantic_runner(
        model=FunctionModel(_handler, model_name='fake-trim-cache-e2e'),
        tools=[catalog_tool, small_echo],
        registry=registry,
        policy=AgentPolicy(empty_limit=2, repeat_limit=3, finalize_on_max_steps=True),
        max_steps=3,
        context_limits=ContextLimits(per_tool_msg_limit=limit),
    )
    task = make_task(
        system_prompt=SYSTEM,
        initial_messages=[{'role': 'user', 'content': 'inspect catalog and summarize'}],
        budget_limits=make_budget_limits(max_steps=3),
    )

    # Run 1: step 2 parses long_json once; step 3 and finalize_after_max_steps() both hit deps.tool_trim_cache
    with Trace(None) as trace_1:
        res_1 = await runner.run(task, trace=trace_1)

    assert res_1.reason is TerminationReason.BUDGET_STEPS
    assert res_1.finalization is Finalization.LLM
    assert res_1.answer == 'Final synthesized summary'
    assert res_1.steps == 3
    assert loads_calls == 1
    assert len(finalizer_messages) == 1

    catalog_returns = [
        part
        for msg in finalizer_messages[0]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'catalog'
    ]
    assert len(catalog_returns) == 1
    assert isinstance(catalog_returns[0].content, str)
    assert len(catalog_returns[0].content) <= limit
    assert isinstance(real_json_loads(catalog_returns[0].content), dict)

    # Run 2: fresh per-run tool_trim_cache re-parses the exact same long_json object once
    run_state['step'] = 0
    with Trace(None) as trace_2:
        res_2 = await runner.run(task, trace=trace_2)

    assert res_2.reason is TerminationReason.BUDGET_STEPS
    assert res_2.finalization is Finalization.LLM
    assert res_2.answer == 'Final synthesized summary'
    assert res_2.steps == 3
    assert loads_calls == 2


def test_tool_return_truncation_is_idempotent_and_matches_context_window() -> None:
    """prepare_model_history reflects truncated ToolReturnPart in AgentContextWindow and re-trimming is idempotent."""
    oversized_payload = 'HEAD-' + ('m' * (cw_mod.PER_TOOL_MSG_LIMIT + 2_000)) + '-TAIL'
    history: list[ModelMessage] = [
        user_req('q0'),
        ModelResponse(parts=[ToolCallPart(tool_name='echo', args={}, tool_call_id='c1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='echo', content=oversized_payload, tool_call_id='c1')]),
    ]

    trimmed, window = prepare_model_history(history, system_prompt=SYSTEM)
    twice = trim_model_messages(trimmed, system_prompt=SYSTEM)

    assert twice == trimmed

    trimmed_req = trimmed[-1]
    assert isinstance(trimmed_req, ModelRequest)
    trimmed_part = trimmed_req.parts[0]
    assert isinstance(trimmed_part, ToolReturnPart) and isinstance(trimmed_part.content, str)
    assert trimmed_part.content.count('[truncated ') == 1
    assert len(trimmed_part.content) <= cw_mod.PER_TOOL_MSG_LIMIT

    tool_canonical = [m for m in window.messages if m.get('role') == 'tool']
    assert len(tool_canonical) == 1
    assert tool_canonical[0]['content'] == trimmed_part.content


def test_tool_return_truncation_prevents_false_pinned_turn_context_overflow() -> None:
    """Active pinned turn with multiple large tool outputs fits budget after PER_TOOL_MSG_LIMIT truncation."""
    limit = cw_mod.PER_TOOL_MSG_LIMIT
    # Raw tool payloads total 20_000 chars (> budget 10_000), but after PER_TOOL_MSG_LIMIT (~8_000 chars) they fit
    limits = ContextLimits(max_estimated_chars=cw_mod.RESERVED_OUTPUT_CHARS + len(SYSTEM) + limit * 2 + 500)

    history: list[ModelMessage] = [
        user_req('q_active'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c1'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='c2'),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name='echo', content='A' * 10_000, tool_call_id='c1'),
            ToolReturnPart(tool_name='echo', content='B' * 10_000, tool_call_id='c2'),
        ]),
    ]

    trimmed, window = prepare_model_history(history, system_prompt=SYSTEM, limits=limits)

    call_ids, return_ids = collect_tool_ids(trimmed)
    assert call_ids == {'c1', 'c2'}
    assert return_ids == {'c1', 'c2'}
    tool_msgs = [m for m in window.messages if m.get('role') == 'tool']
    assert len(tool_msgs) == 2
    assert all(len(str(m['content'])) <= limit for m in tool_msgs)


def test_tool_return_part_subclass_truncates_str_and_structured_payloads() -> None:
    """ToolReturnPart subclasses are truncated like ToolReturnPart while preserving subclass type and extra fields."""

    @dataclass
    class _CustomToolReturnPart(ToolReturnPart):
        extra_tag: str = 'custom'

    limit = cw_mod.PER_TOOL_MSG_LIMIT
    oversized_str = 'SUB-HEAD-' + ('s' * (limit + 1_000)) + '-SUB-TAIL'
    oversized_dict = {'records': ['d' * 500 for _ in range(20)]}

    orig_str_part = _CustomToolReturnPart(
        tool_name='echo',
        content=oversized_str,
        tool_call_id='sub_str',
        extra_tag='tag_str',
    )
    orig_dict_part = _CustomToolReturnPart(
        tool_name='echo',
        content=oversized_dict,
        tool_call_id='sub_dict',
        extra_tag='tag_dict',
    )
    history: list[ModelMessage] = [
        user_req('run subclass tools'),
        ModelResponse(parts=[
            ToolCallPart(tool_name='echo', args={}, tool_call_id='sub_str'),
            ToolCallPart(tool_name='echo', args={}, tool_call_id='sub_dict'),
        ]),
        ModelRequest(parts=[orig_str_part, orig_dict_part]),
    ]

    trimmed, window = prepare_model_history(history, system_prompt=SYSTEM)

    # Original parts are not mutated
    assert orig_str_part.content == oversized_str
    assert orig_dict_part.content == oversized_dict

    trimmed_req = trimmed[-1]
    assert isinstance(trimmed_req, ModelRequest)
    trimmed_str_part, trimmed_dict_part = trimmed_req.parts

    assert isinstance(trimmed_str_part, _CustomToolReturnPart)
    assert trimmed_str_part.extra_tag == 'tag_str'
    assert isinstance(trimmed_str_part.content, str)
    assert len(trimmed_str_part.content) <= limit
    assert trimmed_str_part.content.startswith('SUB-HEAD-')
    assert trimmed_str_part.content.endswith('-SUB-TAIL')
    assert '…[truncated ' in trimmed_str_part.content

    assert isinstance(trimmed_dict_part, _CustomToolReturnPart)
    assert trimmed_dict_part.extra_tag == 'tag_dict'
    assert isinstance(trimmed_dict_part.content, str)
    assert len(trimmed_dict_part.content) <= limit
    assert isinstance(json.loads(trimmed_dict_part.content), dict)

    tool_msgs = [m for m in window.messages if m.get('role') == 'tool']
    assert len(tool_msgs) == 2
    assert all(len(str(m['content'])) <= limit for m in tool_msgs)
    assert trim_model_messages(trimmed, system_prompt=SYSTEM) == trimmed
