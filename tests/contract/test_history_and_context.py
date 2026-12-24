"""Contract tests for multi-turn history, context window overflow/trimming, multimodal weights, and YAML ContextLimits."""
from pathlib import Path
from typing import Any

from _testing import (
    EchoArgs,
    assert_no_resource_warnings,
    echo_tool,
    make_agent_config,
    make_tool,
    read_jsonl,
    user_msg,
    write_agents_yaml,
)
from contract._driver import (
    ScriptStep,
    assert_zero_pii,
    extract_pydantic_instructions,
    extract_user_prompts,
    run_contract_scenario,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.context.context_window as cw_mod
from det_spine import (
    Finalization,
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
    build_agent_services_from_yaml,
)
from det_spine._utils import stable_hash
from det_spine.runtime.finalizer import FINALIZE_ANCHOR
from det_spine.runtime.history import messages_to_canonical_history

# ---------------------------------------------------------------------------
# Multi-turn history preservation & assistant-terminated dialogs
# ---------------------------------------------------------------------------

async def test_multi_turn_dialog_preserves_turns_and_system_prompt(
        tmp_path: Path,
) -> None:
    """Multi-turn user/assistant history preserves exact turn order without duplicating the trailing user prompt."""
    cfg = make_agent_config(
        system_prompt='You are a precise assistant.\n\n1. ANSWERING\n- Keep answers concise.',
        tools=[],
    )
    dialog = [
        user_msg('Capital of France?', role='user'),
        user_msg('Paris.', role='assistant'),
        user_msg('And Germany?', role='user'),
    ]

    res, _, raw_trace, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='Berlin.')],
        config=cfg,
        tools=[],
        dialog=dialog,
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'Berlin.'
    assert_zero_pii(raw_trace, ['Capital of France?', 'Paris.', 'And Germany?', 'Berlin.'])

    first_messages = spy.messages[0]
    instructions = extract_pydantic_instructions(first_messages)
    assert any('ANSWERING' in inst for inst in instructions)
    assert extract_user_prompts(first_messages) == ['Capital of France?', 'And Germany?']


async def test_dialog_ending_with_assistant_message_succeeds(
        tmp_path: Path,
) -> None:
    """A dialog ending with an assistant turn (user_prompt=None in PydanticAI) executes cleanly."""
    cfg = make_agent_config(tools=[])
    dialog = [
        user_msg('Start a count from 1.', role='user'),
        user_msg('1, 2, 3', role='assistant'),
    ]

    res, _, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='4, 5, 6')],
        config=cfg,
        tools=[],
        dialog=dialog,
    )

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == '4, 5, 6'
    assert spy.call_count == 1


# ---------------------------------------------------------------------------
# Context overflow, history trimming, multimodal weight, and YAML ContextLimits
# ---------------------------------------------------------------------------

async def test_context_overflow_aborts_before_llm_call(
        tmp_path: Path,
) -> None:
    """Oversized prompt/history returns CONTEXT_OVERFLOW with steps=0 and zero LLM calls."""
    cfg = make_agent_config(
        context={'max_estimated_chars': 100, 'reserved_output_chars': 90},
        tools=[],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='never called')],
        config=cfg,
        tools=[],
    )

    assert res.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res.answer is None
    assert res.steps == 0
    assert res.history_len == 1
    assert spy.call_count == 0
    assert any(r.get('kind') == 'context_overflow' for r in records)


async def test_tool_schemas_too_large_triggers_context_overflow_before_llm_call(
        tmp_path: Path,
) -> None:
    """Visible tool JSON schemas exhausting remaining context headroom trigger CONTEXT_OVERFLOW('tool_schemas_too_large') with zero LLM calls."""
    heavy_tool = make_tool('heavy_schema_tool', description='S' * 600)
    cfg = make_agent_config(
        system_prompt='sys',
        context={'max_estimated_chars': 500, 'reserved_output_chars': 200},
        tools=['heavy_schema_tool'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[ScriptStep(text='never called')],
        config=cfg,
        tools=[heavy_tool],
        dialog=[user_msg('hi')],
    )

    assert res.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res.answer is None
    assert res.steps == 0
    assert spy.call_count == 0
    overflow_errors = [r for r in records if r.get('kind') == 'context_overflow']
    assert len(overflow_errors) == 1
    assert overflow_errors[0]['step'] == 0
    assert overflow_errors[0]['message'] == 'tool_schemas_too_large'


async def test_context_overflow_mid_run_preserves_prior_step_usage(
        tmp_path: Path,
) -> None:
    """ContextOverflow triggered before step 2 preserves step 1 accounting and records step=1 in trace."""

    async def _large_echo_fn(value: str = 'ok') -> str:
        del value
        return 'D' * 800

    large_tool = Tool(
        name='large_echo',
        description='Returns 800-char payload',
        fn=_large_echo_fn,
        args_model=EchoArgs,
        max_output_chars=2000,
    )
    cfg = make_agent_config(
        model={'tariff': {'input_cost_per_million': 10.0, 'output_cost_per_million': 20.0}},
        budget={'max_steps': 4, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        context={'max_estimated_chars': cw_mod.RESERVED_OUTPUT_CHARS + 600},
        tools=['large_echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'large_echo', 'arguments': {'value': 'x'}}],
                in_tokens=100,
                out_tokens=50,
            ),
            ScriptStep(text='never reached'),
        ],
        config=cfg,
        tools=[large_tool],
    )

    assert res.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res.answer is None
    assert res.steps == 1
    assert res.tokens == 150
    assert res.cost == round((100 * 10.0 + 50 * 20.0) / 1_000_000.0, 6)
    assert spy.call_count == 1

    overflow_errors = [r for r in records if r.get('kind') == 'context_overflow']
    assert len(overflow_errors) == 1
    assert overflow_errors[0]['step'] == 1


async def test_multimodal_weight_threshold_and_finalization_system_isolation(
        tmp_path: Path,
) -> None:
    """Enforces MULTIMODAL_PART_WEIGHT overflow bounds and keeps system prompt isolated in finalization."""
    system_prompt = 'SYS-ISOLATION-MARKER'
    boundary = len(system_prompt) + cw_mod.RESERVED_OUTPUT_CHARS + cw_mod.MULTIMODAL_PART_WEIGHT

    one_image = [{'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}}]
    two_images = [
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}},
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/2.png'}},
    ]

    cfg_mm = make_agent_config(
        system_prompt=system_prompt,
        context={'max_estimated_chars': boundary},
        tools=[],
    )

    # (A) Exactly one image part fits within the boundary.
    res_fit, _, _, spy_fit = await run_contract_scenario(
        tmp_path=tmp_path / 'one_image',
        steps=[ScriptStep(text='one image ok')],
        config=cfg_mm,
        tools=[],
        dialog=[user_msg(one_image, role='user')],  # type: ignore[arg-type]
    )
    assert res_fit.reason is TerminationReason.DONE_UNVERIFIED
    assert res_fit.answer == 'one image ok'
    assert spy_fit.call_count == 1

    # (B) Two image parts exceed the boundary by MULTIMODAL_PART_WEIGHT -> CONTEXT_OVERFLOW.
    res_over, rec_over, _, spy_over = await run_contract_scenario(
        tmp_path=tmp_path / 'two_images',
        steps=[ScriptStep(text='never called')],
        config=cfg_mm,
        tools=[],
        dialog=[user_msg(two_images, role='user')],  # type: ignore[arg-type]
    )
    assert res_over.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res_over.answer is None
    assert res_over.steps == 0
    assert spy_over.call_count == 0
    assert any(r.get('kind') == 'context_overflow' for r in rec_over)

    # (C) Finalization window carries system prompt only on the dedicated channel without role='system' messages.
    cfg_fin = make_agent_config(
        system_prompt=system_prompt,
        budget={'max_steps': 1, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        context={'max_estimated_chars': cw_mod.RESERVED_OUTPUT_CHARS + 10_000},
        tools=['echo'],
    )
    res_fin, _, _, spy_fin = await run_contract_scenario(
        tmp_path=tmp_path / 'finalize_sys',
        steps=[ScriptStep(tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'ok'}}])],
        finalize_step=ScriptStep(text='synthesized'),
        config=cfg_fin,
        tools=[echo_tool()],
    )
    assert res_fin.reason is TerminationReason.BUDGET_STEPS
    assert res_fin.finalization is Finalization.LLM

    final_messages = spy_fin.messages[-1]
    instructions = extract_pydantic_instructions(final_messages)
    system_parts = [
        part.content
        for msg in final_messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, SystemPromptPart)
    ]
    assert any(system_prompt in inst for inst in instructions)
    assert not system_parts
    assert all(system_prompt not in text for text in extract_user_prompts(final_messages))


async def test_system_prompt_and_soft_warning_present_once_on_active_request(
        tmp_path: Path,
) -> None:
    """Regular steps keep instructions/system_hash invariant while injecting 80% soft_warning once as a trailing [observation]."""
    system_prompt = 'SYS-UNIQUE-PROMPT'
    cfg = make_agent_config(
        system_prompt=system_prompt,
        budget={'max_steps': 3, 'max_seconds': 30, 'max_tokens': 3000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        tools=['echo'],
    )

    res, records, _, spy = await run_contract_scenario(
        tmp_path=tmp_path,
        steps=[
            ScriptStep(
                tool_calls=[{'id': 'c1', 'name': 'echo', 'arguments': {'value': 'v1'}}],
                in_tokens=2000,
                out_tokens=400,
            ),
            ScriptStep(
                tool_calls=[{'id': 'c2', 'name': 'echo', 'arguments': {'value': 'v2'}}],
                in_tokens=20,
                out_tokens=10,
            ),
            ScriptStep(
                tool_calls=[{'id': 'c3', 'name': 'echo', 'arguments': {'value': 'v3'}}],
                in_tokens=20,
                out_tokens=10,
            ),
        ],
        finalize_step=ScriptStep(text='Final synthesized answer', in_tokens=20, out_tokens=10),
        config=cfg,
        tools=[echo_tool()],
    )

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert spy.call_count == 4

    active_instructions: list[str] = []
    active_requests: list[ModelRequest] = []
    for idx in range(4):
        msgs = spy.messages[idx]
        sys_parts = [
            part
            for msg in msgs
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, SystemPromptPart)
        ]
        assert len(sys_parts) == 0

        active_req = msgs[-1]
        assert isinstance(active_req, ModelRequest)
        assert active_req.instructions is not None
        assert active_req.instructions.count(system_prompt) == 1
        active_instructions.append(active_req.instructions)
        active_requests.append(active_req)

    # Regular steps 1..3 keep system instructions identical (no soft warning in system prompt).
    for idx in range(3):
        assert active_instructions[idx] == system_prompt
        assert 'WARNING: more than 80%' not in active_instructions[idx]

    # Step 1: no soft warning anywhere in parts.
    assert not any('WARNING: more than 80%' in text for text in extract_user_prompts(spy.messages[0]))

    # Step 2 (after crossing 80% budget): single trailing [observation] UserPromptPart after ToolReturnPart.
    step2_req = active_requests[1]
    assert isinstance(step2_req.parts[0], ToolReturnPart)
    assert isinstance(step2_req.parts[-1], UserPromptPart)
    assert str(step2_req.parts[-1].content).startswith('[observation] WARNING: more than 80%')
    step2_warning_parts = [text for text in extract_user_prompts(spy.messages[1]) if 'WARNING: more than 80%' in text]
    assert len(step2_warning_parts) == 1

    # Step 3: one-shot policy (ephemeral observation is not re-injected or persisted into history).
    assert not any('WARNING: more than 80%' in text for text in extract_user_prompts(spy.messages[2]))

    # Finalizer: Task.system_prompt + single FINALIZE_ANCHOR in instructions, without soft warning.
    assert active_instructions[3].count(FINALIZE_ANCHOR) == 1
    assert 'WARNING: more than 80%' not in active_instructions[3]
    assert not any(
        'WARNING: more than 80%' in text or FINALIZE_ANCHOR in text
        for text in extract_user_prompts(spy.messages[3])
    )

    step_records = [r for r in records if r['t'] == 'step']
    assert len(step_records) == 3
    assert step_records[1]['system_hash'] == step_records[0]['system_hash']
    assert step_records[2]['system_hash'] == step_records[0]['system_hash']
    assert step_records[1]['window_hash'] == stable_hash(messages_to_canonical_history(spy.messages[1]))


async def test_yaml_custom_context_limits_flow_to_preflight_step_and_finalizer(
        tmp_path: Path,
) -> None:
    """YAML ContextLimits (multimodal_part_weight, per_tool_msg_limit, max_messages) apply across pre-flight, steps, and finalizer."""
    # (A) Pre-flight: custom multimodal_part_weight=400 allows 1 image (400 <= 588) and rejects 2 images (800 > 588).
    #     With default multimodal_part_weight=1000, even 1 image would overflow the 588-char history budget.
    mm_yaml = write_agents_yaml(
        tmp_path,
        filename='mm_limits.yaml',
        system_prompt='SYS-CTX-YAML',
        context={
            'max_estimated_chars': 700,
            'reserved_output_chars': 100,
            'multimodal_part_weight': 400,
        },
        tools=[],
    )
    mm_calls = 0

    def _mm_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal mm_calls
            del messages, info
            mm_calls += 1
            return ModelResponse(
                parts=[TextPart(content='mm-ok')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    one_img = [{'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}}]
    two_imgs = [
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/1.png'}},
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/2.png'}},
    ]

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_yaml_mm') as writer:
            mm_services = build_agent_services_from_yaml(
                mm_yaml,
                model_factory=_mm_model_factory,
                trace_writer=writer,
                tools=[],
                max_concurrent_runs=1,
            )
            res_one = await mm_services['default_agent'].run([user_msg(one_img, role='user')])  # type: ignore[arg-type]
            res_two = await mm_services['default_agent'].run(
                [user_msg(two_imgs, role='user')])  # type: ignore[arg-type]
            assert writer.flush()

    assert res_one.reason is TerminationReason.DONE_UNVERIFIED
    assert res_one.answer == 'mm-ok'
    assert res_two.reason is TerminationReason.CONTEXT_OVERFLOW
    assert res_two.steps == 0
    assert mm_calls == 1

    # (B) Main step & finalizer: custom per_tool_msg_limit=120 and max_messages=7 from YAML.
    step_yaml = write_agents_yaml(
        tmp_path,
        filename='step_limits.yaml',
        system_prompt='SYS-CTX-YAML',
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        context={
            'max_messages': 7,
            'max_estimated_chars': 4_000,
            'reserved_output_chars': 500,
            'per_tool_msg_limit': 120,
            'multimodal_part_weight': 400,
        },
        tools=['echo'],
    )
    captured_requests: list[list[ModelMessage]] = []
    call_idx = 0

    def _step_model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal call_idx
            del info
            call_idx += 1
            captured_requests.append(list(messages))
            if call_idx == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'v1'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if call_idx == 2:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'v2'}, tool_call_id='c2')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='Finalized with custom limits')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    async def _long_echo_fn(value: str = 'ok') -> str:
        return f'HEAD-{value}-' + ('x' * 500) + '-TAIL'

    long_echo = Tool(name='echo', description='Returns 500+ char output', fn=_long_echo_fn, args_model=EchoArgs)
    dialog = [
        user_msg('q0', role='user'),
        user_msg('a0', role='assistant'),
        user_msg('q1', role='user'),
        user_msg('a1', role='assistant'),
        user_msg('q2', role='user'),
        user_msg('a2', role='assistant'),
        user_msg('q3', role='user'),
        user_msg('a3', role='assistant'),
        user_msg('q_active', role='user'),
    ]

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_yaml_steps') as writer:
            step_services = build_agent_services_from_yaml(
                step_yaml,
                model_factory=_step_model_factory,
                trace_writer=writer,
                tools=[long_echo],
                max_concurrent_runs=1,
            )
            res_steps = await step_services['default_agent'].run(dialog)
            assert writer.flush()

    assert res_steps.reason is TerminationReason.BUDGET_STEPS
    assert res_steps.finalization is Finalization.LLM
    assert res_steps.answer == 'Finalized with custom limits'
    assert len(captured_requests) == 3

    # Every call obeys max_messages=7 (9 initial messages trimmed on step 1; middle turns dropped on step 2 & finalizer).
    for req_msgs in captured_requests:
        assert len(messages_to_canonical_history(req_msgs)) <= 7

    # Step 2 receives c1 tool return truncated to per_tool_msg_limit=120.
    step2_tool_returns = [
        part
        for msg in captured_requests[1]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(step2_tool_returns) == 1
    assert isinstance(step2_tool_returns[0].content, str)
    assert len(step2_tool_returns[0].content) <= 120
    assert '…[truncated ' in step2_tool_returns[0].content

    # Finalizer receives both c1 and c2 tool returns truncated to per_tool_msg_limit=120.
    fin_tool_returns = [
        part
        for msg in captured_requests[2]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(fin_tool_returns) == 2
    for part in fin_tool_returns:
        assert isinstance(part.content, str)
        assert len(part.content) <= 120
        assert '…[truncated ' in part.content


async def test_model_receives_trimmed_messages_and_trace_step_matches_window(
        tmp_path: Path,
) -> None:
    """Model receives trimmed ModelMessage list and trace.step() window_hash/window_msgs/window_chars/tool_schema_chars/dropped_msgs match it exactly."""
    system_prompt = 'You are a helpful agent.'
    captured_requests: list[list[ModelMessage]] = []

    def _model_factory(model_settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del info
            captured_requests.append(list(messages))
            return ModelResponse(
                parts=[TextPart(content='trimmed-ok')],
                usage=RequestUsage(input_tokens=40, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=model_settings.model_name)

    dialog: list[Any] = []
    for i in range(15):
        dialog.append(user_msg(f'q{i}-' + 'x' * 300, role='user'))
        dialog.append(user_msg(f'a{i}-' + 'y' * 300, role='assistant'))
    dialog.append(user_msg('q_final', role='user'))

    cfg = make_agent_config(
        system_prompt=system_prompt,
        context={'max_estimated_chars': cw_mod.RESERVED_OUTPUT_CHARS + 3_000},
        tools=[],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_trimmed_step') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                max_concurrent_runs=1,
            )
            res = await services['agent'].run(dialog)
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'trimmed-ok'
    assert len(captured_requests) == 1

    sent_canonical = messages_to_canonical_history(captured_requests[0])
    assert len(sent_canonical) < len(dialog)
    assert sent_canonical[0]['content'].startswith('q0-')
    assert sent_canonical[-1]['content'] == 'q_final'

    assert res.trace_path is not None
    step_records = [r for r in read_jsonl(res.trace_path) if r['t'] == 'step']
    assert len(step_records) == 1
    assert step_records[0]['window_msgs'] == len(sent_canonical)
    assert step_records[0]['window_chars'] == sum(cw_mod.estimate_message_size(m) for m in sent_canonical)
    assert step_records[0]['tool_schema_chars'] == 0
    assert step_records[0]['dropped_msgs'] == len(dialog) - len(sent_canonical)
    assert step_records[0]['dropped_msgs'] > 0
    assert step_records[0]['visible_tools'] == []
    assert step_records[0]['window_hash'] == stable_hash(sent_canonical)


async def test_finalize_after_max_steps_trims_history_and_includes_anchor_and_postcondition_observation(
        tmp_path: Path,
) -> None:
    """finalize_after_max_steps trims long history, preserves FINALIZE_ANCHOR and pending_postcondition_observation, and traces the exact window."""
    system_prompt = 'You are a helpful agent.'
    captured_requests: list[list[ModelMessage]] = []
    call_idx = 0

    def _model_factory(model_settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal call_idx
            del info
            call_idx += 1
            captured_requests.append(list(messages))
            if call_idx == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='echo', args={'value': 'collected'}, tool_call_id='c1')],
                    usage=RequestUsage(input_tokens=30, output_tokens=10),
                )
            if call_idx == 2:
                return ModelResponse(
                    parts=[TextPart(content='draft without required prefix')],
                    usage=RequestUsage(input_tokens=30, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='OK: synthesized final answer')],
                usage=RequestUsage(input_tokens=30, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=model_settings.model_name)

    cfg = make_agent_config(
        system_prompt=system_prompt,
        budget={'max_steps': 2, 'max_seconds': 30, 'max_tokens': 10_000, 'max_cost': 0.5},
        policy={'empty_limit': 2, 'repeat_limit': 3, 'finalize_on_max_steps': True},
        context={'max_estimated_chars': cw_mod.RESERVED_OUTPUT_CHARS + 3_500},
        tools=['echo'],
    )

    dialog: list[Any] = []
    for i in range(12):
        dialog.append(user_msg(f'q{i}-' + 'x' * 300, role='user'))
        dialog.append(user_msg(f'a{i}-' + 'y' * 300, role='assistant'))
    dialog.append(user_msg('summarize collected data', role='user'))

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_finalize') as writer:
            services = build_agent_services(
                {'agent': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[echo_tool('TOOL')],
                max_concurrent_runs=1,
            )
            res = await services['agent'].run(
                dialog,
                postcondition=lambda ans: (ans.startswith('OK:'), 'must start with OK:'),
                postcondition_name='ok_prefix_rule',
            )
            assert writer.flush()

    assert res.reason is TerminationReason.BUDGET_STEPS
    assert res.finalization is Finalization.LLM
    assert res.answer == 'OK: synthesized final answer'
    assert len(captured_requests) == 3

    finalize_msgs = captured_requests[-1]
    finalize_canonical = messages_to_canonical_history(finalize_msgs)
    assert len(finalize_canonical) < len(dialog)
    assert finalize_canonical[0]['content'].startswith('q0-')

    last_req = finalize_msgs[-1]
    assert isinstance(last_req, ModelRequest)
    assert last_req.instructions is not None
    assert FINALIZE_ANCHOR in last_req.instructions
    retry_texts = [str(part.content) for part in last_req.parts if isinstance(part, RetryFeedbackPart)]
    assert any('Postcondition not satisfied: must start with OK:' in text for text in retry_texts)
    assert not any(FINALIZE_ANCHOR in text for text in extract_user_prompts(finalize_msgs))

    assert res.trace_path is not None
    all_records = read_jsonl(res.trace_path)
    step_records = [r for r in all_records if r['t'] == 'step']
    assert len(step_records) == 2
    assert step_records[0]['tool_schema_chars'] > 0
    assert step_records[1]['tool_schema_chars'] == step_records[0]['tool_schema_chars']
    assert step_records[0]['window_chars'] == sum(
        cw_mod.estimate_message_size(m) for m in messages_to_canonical_history(captured_requests[0])
    )
    assert step_records[1]['window_chars'] == sum(
        cw_mod.estimate_message_size(m) for m in messages_to_canonical_history(captured_requests[1])
    )

    finalize_records = [r for r in all_records if r['t'] == 'finalize']
    assert len(finalize_records) == 1
    assert finalize_records[0]['window_msgs'] == len(finalize_canonical)
    assert finalize_records[0]['window_chars'] == sum(cw_mod.estimate_message_size(m) for m in finalize_canonical)
    assert finalize_records[0]['tool_schema_chars'] == 0
    assert finalize_records[0]['dropped_msgs'] > 0
    assert finalize_records[0]['visible_tools'] == []
    assert finalize_records[0]['window_hash'] == stable_hash(finalize_canonical)
    assert finalize_records[0]['system_hash'] == stable_hash(f'{system_prompt}\n\n{FINALIZE_ANCHOR}')
