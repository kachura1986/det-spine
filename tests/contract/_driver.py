"""Shared scripted driver and trace helpers for PydanticAgentRunner contract tests."""
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from _testing import assert_no_resource_warnings, make_agent_config, read_jsonl, user_msg
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    DEFAULT_RETRY_SETTINGS,
    UNSET,
    AgentConfig,
    AgentResult,
    IncompleteReason,
    ModelSettings,
    RetrySettings,
    Tool,
    TraceWriter,
    Unset,
    build_agent_services,
)
from det_spine.domain import PostconditionInput, PostconditionSpec
from det_spine.runtime.finalizer import FINALIZE_ANCHOR

_FAST_RETRY_SETTINGS = RetrySettings(backoff_seconds=0.01, min_timeout_seconds=0.01)


@dataclass(frozen=True)
class ScriptStep:
    """Scripted LLM step translated to FunctionModel responses or errors."""

    text: str = ''
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    in_tokens: int = 10
    out_tokens: int = 5
    reasoning_tokens: int = 0
    incomplete_reason: (
            IncompleteReason | Literal['max_output_tokens', 'content_filter', 'error', 'unknown'] | None
    ) = None
    error: Exception | None = None
    delay: float = 0.0


@dataclass
class EngineSpy:
    """Captured per-run call metadata collected from the scripted model backend."""

    call_count: int = 0
    messages: list[list[ModelMessage]] = field(default_factory=list)
    infos: list[AgentInfo] = field(default_factory=list)


def _wire_payload(
        *,
        output: list[dict[str, Any]] | None = None,
        text: str = 'hello wire',
        status: str = 'completed',
        incomplete_details: dict[str, Any] | None = None,
        in_tokens: int = 20,
        out_tokens: int = 10,
        reasoning_tokens: int = 0,
) -> dict[str, Any]:
    """Build a schema-complete OpenAI Responses API payload validated against openai.types.responses.Response."""
    resolved_output = (
        output
        if output is not None
        else [
            {
                'type': 'message',
                'id': 'msg_1',
                'role': 'assistant',
                'status': status,
                'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
            },
        ]
    )
    payload: dict[str, Any] = {
        'id': 'res_wire_1',
        'object': 'response',
        'created_at': 1700000000,
        'model': 'gpt-6-luna',
        'status': status,
        'error': None,
        'incomplete_details': incomplete_details,
        'instructions': None,
        'metadata': None,
        'temperature': None,
        'top_p': 1.0,
        'max_output_tokens': 256,
        'previous_response_id': None,
        'reasoning': None,
        'service_tier': 'default',
        'store': False,
        'truncation': 'disabled',
        'text': {'format': {'type': 'text'}},
        'tool_choice': 'auto',
        'tools': [],
        'parallel_tool_calls': True,
        'user': None,
        'usage': {
            'input_tokens': in_tokens,
            'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
            'output_tokens': out_tokens,
            'output_tokens_details': {'reasoning_tokens': reasoning_tokens},
            'total_tokens': in_tokens + out_tokens,
        },
        'output': resolved_output,
    }
    Response.model_validate(payload)
    return payload


def _chat_wire_payload(
        *,
        content: str | None = 'hello chat wire',
        tool_calls: list[dict[str, Any]] | None = None,
        finish_reason: Literal['stop', 'length', 'tool_calls', 'content_filter'] | None = None,
        in_tokens: int = 20,
        out_tokens: int = 10,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
) -> dict[str, Any]:
    """Build a schema-complete OpenAI Chat Completions payload validated against openai.types.chat.ChatCompletion."""
    message: dict[str, Any] = {
        'role': 'assistant',
        'content': content,
        'refusal': None,
    }
    if tool_calls is not None:
        message['tool_calls'] = tool_calls

    resolved_finish = finish_reason if finish_reason is not None else ('tool_calls' if tool_calls else 'stop')
    payload: dict[str, Any] = {
        'id': 'chatcmpl_wire_1',
        'object': 'chat.completion',
        'created': 1700000000,
        'model': 'gpt-6-luna',
        'choices': [
            {
                'index': 0,
                'message': message,
                'finish_reason': resolved_finish,
                'logprobs': None,
            },
        ],
        'usage': {
            'prompt_tokens': in_tokens,
            'completion_tokens': out_tokens,
            'total_tokens': in_tokens + out_tokens,
            'prompt_tokens_details': {'cached_tokens': cached_tokens},
            'completion_tokens_details': {'reasoning_tokens': reasoning_tokens},
        },
    }
    ChatCompletion.model_validate(payload)
    return payload


def _make_scripted_pydantic_model(
        settings: ModelSettings,
        steps: Sequence[ScriptStep],
        *,
        finalize_steps: Sequence[ScriptStep] | None = None,
        spy: EngineSpy,
) -> FunctionModel:
    """Build a FunctionModel executing the provided ScriptStep sequence."""
    queue = list(steps)
    finalize_queue = list(finalize_steps) if finalize_steps is not None else []

    async def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        spy.call_count += 1
        spy.messages.append(list(messages))
        spy.infos.append(info)

        has_finalize_anchor = any(
            msg.instructions is not None and FINALIZE_ANCHOR in msg.instructions
            for msg in messages
            if isinstance(msg, ModelRequest)
        )
        if finalize_queue and has_finalize_anchor:
            step = finalize_queue.pop(0)
        else:
            step = queue.pop(0)

        if step.delay > 0:
            await asyncio.sleep(step.delay)
        if step.error is not None:
            raise step.error

        parts: list[Any] = [
            ToolCallPart(
                tool_name=call['name'],
                args=call.get('arguments', {}),
                tool_call_id=call['id'],
            )
            for call in step.tool_calls
        ]
        if step.text or not parts:
            parts.insert(0, TextPart(content=step.text))

        finish_reason: Literal['length', 'content_filter', 'error'] | None
        provider_details: dict[str, Any] | None = None
        if step.incomplete_reason == 'max_output_tokens':
            finish_reason = 'length'
        elif step.incomplete_reason == 'content_filter':
            finish_reason = 'content_filter'
        elif step.incomplete_reason == 'error':
            finish_reason = 'error'
        elif step.incomplete_reason == 'unknown':
            finish_reason = None
            provider_details = {'finish_reason': 'incomplete'}
        else:
            finish_reason = None

        usage_kwargs: dict[str, Any] = {
            'input_tokens': step.in_tokens,
            'output_tokens': step.out_tokens,
        }
        if step.reasoning_tokens > 0:
            usage_kwargs['details'] = {'reasoning_tokens': step.reasoning_tokens}

        return ModelResponse(
            parts=parts,
            finish_reason=finish_reason,
            provider_details=provider_details,
            usage=RequestUsage(**usage_kwargs),
        )

    return FunctionModel(_handler, model_name=settings.model_name)


def extract_pydantic_instructions(messages: Sequence[ModelMessage]) -> list[str]:
    """Return all non-empty ``instructions`` strings present on ``ModelRequest`` items."""
    return [
        msg.instructions
        for msg in messages
        if isinstance(msg, ModelRequest) and msg.instructions
    ]


def assert_zero_pii(raw_trace: str, secrets: Sequence[str]) -> None:
    """Assert that none of the sensitive strings appear anywhere in the serialized JSONL trace."""
    for secret in secrets:
        assert secret not in raw_trace, f"Secret leaked into JSONL trace: {secret!r}"


async def run_contract_scenario(
        *,
        tmp_path: Path,
        steps: Sequence[ScriptStep],
        finalize_step: ScriptStep | None = None,
        finalize_steps: Sequence[ScriptStep] | None = None,
        config: AgentConfig | None = None,
        retry: RetrySettings | None = None,
        tools: Sequence[Tool] | None = None,
        dialog: Sequence[Any] | None = None,
        service_postcondition: PostconditionInput | None = None,
        service_postcondition_name: str | None = None,
        run_postcondition: PostconditionInput | None | Unset = UNSET,
        run_postcondition_name: str | None = None,
        semaphore: asyncio.Semaphore | None = None,
        queue_timeout_seconds: float | None = None,
        trace_enabled: bool = True,
        provider: str | None = 'openai',
) -> tuple[AgentResult, list[dict[str, Any]], str, EngineSpy]:
    """Execute a scripted scenario on PydanticAgentRunner and return ``(result, records, raw_jsonl, spy)``."""
    if finalize_step is not None and finalize_steps is not None:
        raise ValueError("Pass either 'finalize_step' or 'finalize_steps', not both.")

    resolved_finalize = [finalize_step] if finalize_step is not None else finalize_steps
    cfg = config if config is not None else make_agent_config()
    if retry is not None:
        cfg = cfg.model_copy(update={'retry': retry})
    elif cfg.retry == DEFAULT_RETRY_SETTINGS:
        cfg = cfg.model_copy(update={'retry': _FAST_RETRY_SETTINGS})

    spy = EngineSpy()

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        return _make_scripted_pydantic_model(settings, steps, finalize_steps=resolved_finalize, spy=spy)

    postconditions_catalog: dict[str, PostconditionInput] | None = None
    if service_postcondition is not None:
        if service_postcondition_name is not None:
            rule_key = service_postcondition_name
        elif isinstance(service_postcondition, PostconditionSpec) and service_postcondition.name is not None:
            rule_key = service_postcondition.name
        else:
            rule_key = 'default_rule'
        postconditions_catalog = {rule_key: service_postcondition}
        cfg = cfg.model_copy(update={'postcondition': rule_key})

    def _build_services(writer: TraceWriter | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            'model_factory': _model_factory,
            'provider': provider,
            'trace_writer': writer,
            'tools': tools,
            'postconditions': postconditions_catalog,
            'queue_timeout_seconds': queue_timeout_seconds,
        }
        if semaphore is not None:
            kwargs['semaphore'] = semaphore
        else:
            kwargs['max_concurrent_runs'] = 1

        return build_agent_services({'agent': cfg}, **kwargs)

    messages = dialog if dialog is not None else [user_msg('ping')]

    if not trace_enabled:
        with assert_no_resource_warnings():
            services = _build_services(None)
            result = await services['agent'].run(
                messages,
                postcondition=run_postcondition,
                postcondition_name=run_postcondition_name,
            )
        return result, [], '', spy

    runs_dir = tmp_path / 'runs'
    with assert_no_resource_warnings():
        with TraceWriter(runs_dir) as writer:
            services = _build_services(writer)
            result = await services['agent'].run(
                messages,
                postcondition=run_postcondition,
                postcondition_name=run_postcondition_name,
            )
            assert writer.flush()

    assert result.trace_path is not None
    raw_trace = Path(result.trace_path).read_text(encoding='utf-8')
    records = read_jsonl(result.trace_path)
    return result, records, raw_trace, spy
