"""Shared HTTP wire payload builders and dialect adapters for OpenAI Responses and Chat Completions contract tests."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from openai.types.chat import ChatCompletion
from openai.types.responses import Response

from det_spine import create_openai_chat_model, create_openai_responses_model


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


def _text_output(text: str, *, status: str = 'completed') -> dict[str, Any]:
    """Build a Responses API assistant text output item."""
    return {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': status,
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    }


def _refusal_output(refusal: str = 'Content blocked', *, status: str = 'completed') -> dict[str, Any]:
    """Build a Responses API assistant refusal output item."""
    return {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': status,
        'content': [{'type': 'refusal', 'refusal': refusal}],
    }


def _function_call_output(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """Build a Responses API function_call output item."""
    return {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': name,
        'arguments': arguments,
    }


def _chat_tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """Build a Chat Completions tool_call entry."""
    return {
        'id': call_id,
        'type': 'function',
        'function': {
            'name': name,
            'arguments': arguments,
        },
    }


@dataclass(frozen=True)
class WireDialect:
    """Protocol adapter unifying OpenAI Responses API and Chat Completions API wire assertions."""

    name: Literal['responses', 'chat']
    path: str
    max_tokens_key: str
    build_model: Callable[..., Any]

    def text_payload(
            self,
            text: str,
            *,
            in_tokens: int = 20,
            out_tokens: int = 10,
            cached_tokens: int = 0,
            reasoning_tokens: int = 0,
    ) -> dict[str, Any]:
        if self.name == 'responses':
            payload = _wire_payload(
                output=[_text_output(text)],
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                reasoning_tokens=reasoning_tokens,
            )
            payload['usage']['input_tokens_details']['cached_tokens'] = cached_tokens
            return payload

        return _chat_wire_payload(
            content=text,
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def tool_calls_payload(
            self,
            calls: list[tuple[str, str, str]],
            *,
            in_tokens: int = 20,
            out_tokens: int = 10,
            cached_tokens: int = 0,
            reasoning_tokens: int = 0,
            include_reasoning_item: bool = False,
    ) -> dict[str, Any]:
        if self.name == 'responses':
            output: list[dict[str, Any]] = []
            if include_reasoning_item:
                output.append({'type': 'reasoning', 'id': 'rs_1', 'summary': []})
            output.extend(
                _function_call_output(call_id, name, arguments)
                for call_id, name, arguments in calls
            )
            payload = _wire_payload(
                output=output,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                reasoning_tokens=reasoning_tokens,
            )
            payload['usage']['input_tokens_details']['cached_tokens'] = cached_tokens
            return payload

        return _chat_wire_payload(
            content=None,
            tool_calls=[
                _chat_tool_call(call_id, name, arguments)
                for call_id, name, arguments in calls
            ],
            in_tokens=in_tokens,
            out_tokens=out_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    def assert_store_contract(self, body: dict[str, Any]) -> None:
        if self.name == 'responses':
            assert body['store'] is False
        else:
            assert 'store' not in body

    def assert_reasoning_effort(self, body: dict[str, Any], expected: str | None) -> None:
        if self.name == 'responses':
            if expected is None:
                assert 'effort' not in (body.get('reasoning') or {})
            else:
                assert body['reasoning']['effort'] == expected
        else:
            if expected is None:
                assert 'reasoning_effort' not in body
            else:
                assert body['reasoning_effort'] == expected

    def extract_tool_outputs(self, body: dict[str, Any]) -> list[tuple[str, str]]:
        if self.name == 'responses':
            return [
                (item['call_id'], item['output'])
                for item in body['input']
                if item.get('type') == 'function_call_output'
            ]
        return [
            (msg['tool_call_id'], msg['content'])
            for msg in body['messages']
            if msg.get('role') == 'tool'
        ]

    def extract_paired_tool_ids(self, body: dict[str, Any]) -> tuple[list[str], list[str]]:
        if self.name == 'responses':
            items = body['input']
            call_ids = [item['call_id'] for item in items if item.get('type') == 'function_call']
            output_ids = [item['call_id'] for item in items if item.get('type') == 'function_call_output']
            return call_ids, output_ids

        messages = body['messages']
        call_ids = [
            tc['id']
            for msg in messages
            if msg.get('role') == 'assistant'
            for tc in (msg.get('tool_calls') or [])
        ]
        output_ids = [msg['tool_call_id'] for msg in messages if msg.get('role') == 'tool']
        return call_ids, output_ids

    def extract_tool_defs(self, body: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if self.name == 'responses':
            return {t['name']: t for t in body['tools']}
        return {t['function']['name']: t['function'] for t in body['tools']}


RESPONSES_DIALECT = WireDialect(
    name='responses',
    path='/v1/responses',
    max_tokens_key='max_output_tokens',
    build_model=create_openai_responses_model,
)
CHAT_DIALECT = WireDialect(
    name='chat',
    path='/v1/chat/completions',
    max_tokens_key='max_completion_tokens',
    build_model=create_openai_chat_model,
)
DIALECTS = (RESPONSES_DIALECT, CHAT_DIALECT)
