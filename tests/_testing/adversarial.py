"""Reusable adversarial FunctionModel stubs for eval harnesses and runtime benchmarks."""
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pydantic_ai.models.function import FunctionModel

type TruncationMode = Literal['text', 'tool_call', 'unclosed_think', 'reasoning_starvation']
type RateLimitFault = Literal[
    '429_transient',
    'connect_timeout',
    '429_quota',
    '429_no_retry_header',
    'read_timeout',
    'http_503',
    'ok',
]
type MalformedMode = Literal[
    'malformed_envelope',
    'non_string_envelope',
    'broken_json_then_recover',
    'unknown_tool_then_recover',
    'invalid_args_then_recover',
    'ungrounded_then_recover',
]
type StructuredOutputMode = Literal[
    'prose_wrapped_json',
    'truncated_json',
    'valid_json_wrong_schema',
    'extra_forbidden_fields_zero_pii',
    'reasoning_tags_inside_json_string',
]


def _messages_contain_text(messages: Sequence[Any], needle: str) -> bool:
    """Return True if any message part in ``messages`` contains ``needle``."""
    for msg in messages:
        for part in getattr(msg, 'parts', ()):
            content = getattr(part, 'content', None)
            if isinstance(content, str) and needle in content:
                return True
            model_response = getattr(part, 'model_response', None)
            if callable(model_response):
                rendered = model_response()
                if isinstance(rendered, str) and needle in rendered:
                    return True
    return False


def make_infinite_tool_loop_model(
        tool_name: str = 'echo',
        *,
        arguments: Mapping[str, Any] | None = None,
        model_name: str = 'adv-loop',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """Build a FunctionModel that emits the exact same tool call on every step indefinitely."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    args_payload = dict(arguments) if arguments is not None else {'value': 'loop'}
    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if counter is not None:
            counter.append(step)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool_name,
                    args=dict(args_payload),
                    tool_call_id=f'loop_{step}',
                )
            ],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    return FunctionModel(_handler, model_name=model_name)


def make_fanout_bomb_model(
        tool_name: str = 'echo',
        *,
        fanout_size: int = 12,
        recover_after_observation: bool = False,
        recovery_text: str = 'recovered-after-fanout',
        model_name: str = 'adv-fanout',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """Build a FunctionModel emitting an oversized single-step tool fan-out burst with optional self-correction."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del info
        step += 1
        if counter is not None:
            counter.append(step)

        if recover_after_observation and _messages_contain_text(messages, 'Too many tool calls'):
            return ModelResponse(
                parts=[TextPart(content=recovery_text)],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        parts = [
            ToolCallPart(
                tool_name=tool_name,
                args={'value': f'bomb_{step}_{idx}'},
                tool_call_id=f'bomb_{step}_{idx}',
            )
            for idx in range(fanout_size)
        ]
        return ModelResponse(
            parts=parts,
            usage=RequestUsage(input_tokens=25, output_tokens=15),
        )

    return FunctionModel(_handler, model_name=model_name)


def make_truncation_storm_model(
        *,
        mode: TruncationMode = 'text',
        tool_name: str = 'echo',
        recover_after: int | None = None,
        recovery_text: str = 'recovered-compact-answer',
        secret: str = 'SECRET-UNCLOSED-THOUGHT',
        model_name: str = 'adv-trunc',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """Build a FunctionModel emitting ``finish_reason='length'`` replies with optional recovery."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if counter is not None:
            counter.append(step)

        if recover_after is not None and step > recover_after:
            return ModelResponse(
                parts=[TextPart(content=recovery_text)],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'tool_call':
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args={'value': 'partial'}, tool_call_id=f'trunc_{step}')],
                finish_reason='length',
                usage=RequestUsage(input_tokens=20, output_tokens=128),
            )
        if mode == 'unclosed_think':
            return ModelResponse(
                parts=[TextPart(content=f'<think>{secret} cut off mid-thought')],
                finish_reason='length',
                usage=RequestUsage(input_tokens=20, output_tokens=128),
            )
        if mode == 'reasoning_starvation':
            return ModelResponse(
                parts=[TextPart(content='')],
                finish_reason='length',
                usage=RequestUsage(
                    input_tokens=20,
                    output_tokens=256,
                    details={'reasoning_tokens': 256},
                ),
            )
        return ModelResponse(
            parts=[TextPart(content=f'partial truncated draft step {step}')],
            finish_reason='length',
            usage=RequestUsage(input_tokens=20, output_tokens=128),
        )

    return FunctionModel(_handler, model_name=model_name)


def make_rate_limit_storm_model(
        sequence: Sequence[RateLimitFault],
        *,
        final_text: str = 'recovered-after-rate-limit',
        model_name: str = 'adv-429',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """Build a FunctionModel injecting scripted transient and non-retryable HTTP/transport errors."""
    import httpx2
    from pydantic_ai.exceptions import ModelHTTPError
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    class _NoRetryHeaderHTTPError(ModelHTTPError):
        def __init__(self, status_code: int, model_name: str, body: Any = None) -> None:
            super().__init__(status_code=status_code, model_name=model_name, body=body)
            self.headers = {'x-should-retry': 'false'}

    faults = list(sequence)
    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if counter is not None:
            counter.append(step)

        fault: RateLimitFault = faults.pop(0) if faults else 'ok'
        if fault == 'ok':
            return ModelResponse(
                parts=[TextPart(content=final_text)],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )
        if fault == '429_transient':
            raise ModelHTTPError(
                status_code=429,
                model_name=model_name,
                body={'error': {'type': 'rate_limit_error', 'message': 'rate limited'}},
            )
        if fault == 'connect_timeout':
            raise httpx2.ConnectTimeout('connect timed out')
        if fault == '429_quota':
            raise ModelHTTPError(
                status_code=429,
                model_name=model_name,
                body={'error': {'code': 'insufficient_quota', 'type': 'insufficient_quota'}},
            )
        if fault == '429_no_retry_header':
            raise _NoRetryHeaderHTTPError(
                status_code=429,
                model_name=model_name,
                body='rate limited',
            )
        if fault == 'read_timeout':
            raise httpx2.ReadTimeout('read timed out after request dispatch')
        if fault == 'http_503':
            raise ModelHTTPError(
                status_code=503,
                model_name=model_name,
                body='service unavailable',
            )

        raise ValueError(f'Unsupported rate-limit fault kind: {fault!r}')

    return FunctionModel(_handler, model_name=model_name)


def make_malformed_and_ungrounded_model(
        *,
        mode: MalformedMode,
        tool_name: str = 'echo',
        unknown_tool_name: str | None = None,
        secret: str = 'SECRET-ADV-PAYLOAD',
        model_name: str = 'adv-malformed',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """Build a FunctionModel exercising malformed tool envelopes, broken JSON, unknown/hidden tools, or ungrounded drafts."""
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del info
        step += 1
        if counter is not None:
            counter.append(step)

        if mode == 'malformed_envelope':
            return ModelResponse(
                parts=[ToolCallPart(tool_name='', args={}, tool_call_id='')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'non_string_envelope':
            return ModelResponse(
                parts=[ToolCallPart(tool_name=None, args={}, tool_call_id=123)],  # type: ignore[arg-type]
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'broken_json_then_recover':
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=tool_name, args='{not-valid-json', tool_call_id='bad_json_1')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='recovered-from-broken-json')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'unknown_tool_then_recover':
            if step == 1:
                target_name = unknown_tool_name if unknown_tool_name is not None else f'ghost_{secret}'
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=target_name,
                            args={'secret_field': secret},
                            tool_call_id='ghost_1',
                        )
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='recovered-from-unknown-tool')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'invalid_args_then_recover':
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=tool_name,
                            args={'value': 123, 'leaked_extra_key': secret},
                            tool_call_id='bad_args_1',
                        )
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if step == 2:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=tool_name, args={'value': 'valid'}, tool_call_id='good_args_2')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='recovered-from-validation')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        if mode == 'ungrounded_then_recover':
            if step == 1 or not _messages_contain_text(messages, 'Postcondition not satisfied'):
                return ModelResponse(
                    parts=[TextPart(content=f'UNGROUNDED:{secret}')],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content='VERIFIED:grounded-answer')],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        raise ValueError(f'Unsupported malformed mode: {mode!r}')

    return FunctionModel(_handler, model_name=model_name)


def make_structured_output_adversarial_model(
        mode: StructuredOutputMode,
        *,
        schema: type[Any] | None = None,
        valid_payload: Mapping[str, Any] | None = None,
        recover: bool = True,
        secret: str = 'SECRET-STRUCTURED-PII',
        model_name: str = 'adv-structured',
        counter: list[int] | None = None,
) -> 'FunctionModel':
    """
    Build a FunctionModel emitting adversarial structured-output answers with self-correction.

    The first response is shaped by ``mode``; when ``recover`` is True and the run history contains an
    ``Output schema not satisfied`` / ``Postcondition not satisfied`` observation the model
    returns canonical valid JSON for ``schema`` (default: a strict ``intent``/``priority``/
    ``reason`` probe model with ``extra='forbid'``). ``valid_payload`` is validated against
    ``schema`` at build time (fail-fast) and canonicalized via ``model_dump(mode='json')``;
    it defaults to the probe payload. When ``recover`` is False the model keeps emitting the
    adversarial first response forever, exercising ``postcondition_limit`` exhaustion.
    """
    import json

    from pydantic import BaseModel, ConfigDict, ValidationError
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    if schema is None:
        class _StructuredProbe(BaseModel):
            model_config = ConfigDict(extra='forbid')

            intent: str
            priority: str
            reason: str

        schema = _StructuredProbe

    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise TypeError(f'schema must be a Pydantic BaseModel subclass; got {schema!r}.')

    raw_payload = (
        dict(valid_payload)
        if valid_payload is not None
        else {'intent': 'support', 'priority': 'high', 'reason': 'ok'}
    )
    try:
        payload = schema.model_validate(raw_payload).model_dump(mode='json')
    except ValidationError as exc:
        raise ValueError(f'valid_payload does not match schema {schema.__name__}: {exc}') from exc
    valid_json = json.dumps(payload, ensure_ascii=False)

    closed_think_json: str | None = None
    if mode == 'prose_wrapped_json':
        first_text = (
            f'Here is the classification you asked for ({secret}):\n```json\n{valid_json}\n```\n'
            'Let me know if you need anything else.'
        )
    elif mode == 'truncated_json':
        target_str_key = next((k for k, v in payload.items() if isinstance(v, str)), None)
        if target_str_key is None:
            raise ValueError(
                f"mode={mode!r} requires schema {schema.__name__} to define at least one string field."
            )
        reordered = {k: v for k, v in payload.items() if k != target_str_key}
        reordered[target_str_key] = secret
        first_text = json.dumps(reordered, ensure_ascii=False)[:-2]
    elif mode == 'valid_json_wrong_schema':
        first_text = json.dumps({'unexpected_field': secret, 'another': 42}, ensure_ascii=False)
    elif mode == 'extra_forbidden_fields_zero_pii':
        first_text = json.dumps({**payload, 'debug_secret': secret}, ensure_ascii=False)
    elif mode == 'reasoning_tags_inside_json_string':
        target_str_key = next((k for k, v in payload.items() if isinstance(v, str)), None)
        if target_str_key is None:
            raise ValueError(
                f"mode={mode!r} requires schema {schema.__name__} to define at least one string field."
            )
        # Unclosed <think> inside a JSON string value: strip_reasoning_tags() removes
        # everything to end-of-text, breaking the JSON so the run must self-correct.
        first_text = json.dumps(
            {**payload, target_str_key: f'partial <think>{secret}'},
            ensure_ascii=False,
        )
        closed_think_json = json.dumps(
            {**payload, target_str_key: f'ok <think>{secret}</think> tail'},
            ensure_ascii=False,
        )
    else:
        raise ValueError(f'Unsupported structured-output mode: {mode!r}')

    step = 0

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del info
        step += 1
        if counter is not None:
            counter.append(step)

        if recover and (
                _messages_contain_text(messages, 'Output schema not satisfied')
                or _messages_contain_text(messages, 'Postcondition not satisfied')
        ):
            if mode == 'reasoning_tags_inside_json_string' and step == 2:
                assert closed_think_json is not None
                # Second attempt still carries a (closed) reasoning tag inside the JSON string;
                # canonicalization must preserve a valid JSON object.
                return ModelResponse(
                    parts=[TextPart(content=closed_think_json)],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content=valid_json)],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return ModelResponse(
            parts=[TextPart(content=first_text)],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    return FunctionModel(_handler, model_name=model_name)
