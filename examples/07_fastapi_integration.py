"""
Example 07: FastAPI integration with lifespan management, SSE streaming, run_id correlation, and queue backpressure.

Demonstrates:
  1. Lifespan resource management: initializes AsyncOpenAI(timeout=None, max_retries=0),
     TraceWriter, and build_agent_services() once at startup and closes them cleanly on shutdown.
  2. End-to-end run_id correlation: attaches RunIdLogFilter to a logging.Handler so internal
     det_spine and tool logs automatically include [run_id=...], reads get_current_run_id() inside
     a tool, and returns run_id in both the JSON response and the X-Run-ID header.
  3. Per-request metadata isolation: forwards X-Tenant-ID via agent_service.run(..., metadata=...)
     into a takes_context=True tool without exposing it in the LLM schema or JSONL trace.
  4. Outcome handling & backpressure: exposes result.verified alongside termination_reason and
     maps AgentQueueTimeoutError to HTTP 503 Service Unavailable with Retry-After.
  5. Lifecycle SSE streaming (/chat/stream): streams structured AgentEvent frames over
     `async with agent_service.stream(...) as events:` and cancels the in-flight run cleanly
     (releasing concurrency semaphores and Trace) when the client disconnects.

Additional dependencies (not bundled with det_spine):
  fastapi, uvicorn (loaded on demand via `uv run --with fastapi --with uvicorn ...` or installed in your environment)

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)
  TRACES_DIR       - optional directory for JSONL traces (default: .runs/fastapi_example)

Run:
  uv run --with fastapi --with uvicorn python examples/07_fastapi_integration.py

Example requests:
  curl -X POST http://127.0.0.1:8000/chat \
    -H "Content-Type: application/json" \
    -H "X-Tenant-ID: acme-corp" \
    -d '{"messages": [{"role": "user", "content": "Check my API quota and current UTC time."}]}'

  curl -N -X POST http://127.0.0.1:8000/chat/stream \
    -H "Content-Type: application/json" \
    -H "X-Tenant-ID: acme-corp" \
    -d '{"messages": [{"role": "user", "content": "Check my API quota and current UTC time."}]}'
"""

import dataclasses
import json
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from det_spine import (
    AgentConfig,
    AgentEvent,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentService,
    BudgetLimits,
    Finalization,
    FinishedEvent,
    ModelSettings,
    RunIdLogFilter,
    TariffRates,
    TerminationReason,
    Tool,
    ToolContext,
    ToolSettings,
    TraceWriter,
    build_agent_services,
    create_base_tools,
    create_openai_responses_model,
    get_current_run_id,
)

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Attach RunIdLogFilter to a root Handler so all propagated det_spine and app logs carry run_id."""
    root = logging.getLogger()
    if any(getattr(h, "_det_spine_example_handler", False) for h in root.handlers):
        return

    handler = logging.StreamHandler()
    # Attach to the Handler (not Logger) so records propagated from det_spine.* loggers are enriched.
    handler.addFilter(RunIdLogFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [run_id=%(run_id)s] %(name)s: %(message)s")
    )
    setattr(handler, "_det_spine_example_handler", True)

    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# --- Domain tool & postcondition ------------------------------------------
TENANT_QUOTAS: dict[str, dict[str, Any]] = {
    "acme-corp": {"plan": "enterprise", "daily_limit": 10_000, "used_today": 1_420},
    "demo-tenant": {"plan": "starter", "daily_limit": 500, "used_today": 85},
}


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


async def get_tenant_quota(ctx: ToolContext) -> dict[str, Any]:
    """Read tenant_id from trace-excluded run metadata; log carries run_id via RunIdLogFilter."""
    tenant_id = str(ctx.metadata.get("tenant_id", "demo-tenant"))
    logger.info(
        "Looking up quota for tenant=%s | step=%s | active_run_id=%s",
        tenant_id,
        ctx.step,
        get_current_run_id(),
    )
    quota = TENANT_QUOTAS.get(tenant_id, TENANT_QUOTAS["demo-tenant"])
    return {"tenant_id": tenant_id, **quota}


def check_non_empty(answer: str) -> tuple[bool, str]:
    """Synchronous postcondition verifying the assistant produced a non-empty answer."""
    if not answer.strip():
        return False, "Provide a non-empty answer."
    return True, "ok"


ASSISTANT_PROMPT = (
    "You are a concise API support assistant. "
    "Use get_tenant_quota for tenant quota questions and get_datetime for current time questions."
)


# --- HTTP & SSE schemas ---------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)


class ChatUsage(BaseModel):
    steps: int
    tokens: int
    in_tokens: int = 0
    out_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float
    seconds: float


class ChatResponse(BaseModel):
    run_id: str
    role: Literal["assistant"] = "assistant"
    # Note: on budget_*, postcondition_failed, or postcondition_error, content may hold an
    # unverified candidate; always check `verified` before trusting the answer automatically.
    content: str | None
    data: dict[str, Any] | None = None
    termination_reason: TerminationReason
    verified: bool
    finalization: Finalization
    usage: ChatUsage


def format_sse_frame(event_name: str, data: dict[str, Any]) -> str:
    """Encode a single Server-Sent Events (SSE) frame."""
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def serialize_agent_event(event: AgentEvent) -> dict[str, Any]:
    """Serialize a lifecycle AgentEvent into a JSON-compatible dictionary without server file paths."""
    if isinstance(event, FinishedEvent):
        response_payload: dict[str, Any] | None = None
        if event.result is not None:
            res = event.result
            response_payload = ChatResponse(
                run_id=res.run_id,
                content=res.answer,
                data=res.data,
                termination_reason=res.reason,
                verified=res.verified,
                finalization=res.finalization,
                usage=ChatUsage(
                    steps=res.steps,
                    tokens=res.tokens,
                    in_tokens=res.in_tokens,
                    out_tokens=res.out_tokens,
                    cached_tokens=res.cached_tokens,
                    cache_write_tokens=res.cache_write_tokens,
                    reasoning_tokens=res.reasoning_tokens,
                    cost=res.cost,
                    seconds=res.seconds,
                ),
            ).model_dump(mode="json")
        return {
            "kind": event.kind,
            "schema_version": event.schema_version,
            "run_id": event.run_id,
            "agent_name": event.agent_name,
            "status": event.status,
            "error_code": event.error_code,
            "response": response_payload,
        }

    return {field.name: getattr(event, field.name) for field in dataclasses.fields(event)}


async def stream_chat_sse(
        agent_service: AgentService,
        messages: Sequence[ChatMessage],
        *,
        tenant_id: str = "demo-tenant",
        request: Request | None = None,
) -> AsyncGenerator[str, None]:
    """Stream lifecycle SSE frames over ``async with agent_service.stream(...) as events:``."""
    saw_finished = False
    try:
        async with agent_service.stream(
                messages,
                metadata={"tenant_id": tenant_id},
        ) as events:
            async for event in events:
                if request is not None and await request.is_disconnected():
                    logger.info(
                        "SSE client disconnected; cancelling run",
                        extra={"run_id": event.run_id},
                    )
                    break
                if isinstance(event, FinishedEvent):
                    saw_finished = True
                yield format_sse_frame(event.kind, serialize_agent_event(event))

            if events.result is not None:
                res = events.result
                logger.info(
                    "Chat stream completed | reason=%s | verified=%s | steps=%s | cost=%.6f",
                    res.reason.value,
                    res.verified,
                    res.steps,
                    res.cost,
                    extra={"run_id": res.run_id},
                )
    except AgentQueueTimeoutError as exc:
        logger.warning("Agent queue timeout on /chat/stream: %s", exc)
        yield format_sse_frame(
            "error",
            {
                "kind": "error",
                "error_code": "queue_timeout",
                "detail": "Agent is currently busy; please retry shortly.",
            },
        )
    except Exception:
        logger.exception("Unhandled error during /chat/stream")
        if not saw_finished:
            yield format_sse_frame(
                "error",
                {
                    "kind": "error",
                    "error_code": "internal_error",
                    "detail": "Internal server error.",
                },
            )


# --- FastAPI lifecycle & DI -----------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build shared OpenAI client, TraceWriter, and AgentService once per worker process."""
    setup_logging()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the OPENAI_API_KEY environment variable before starting the server.")

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise RuntimeError("Set the MODEL_NAME environment variable before starting the server.")

    base_url = os.getenv("OPENAI_BASE_URL") or None
    traces_dir = Path(os.getenv("TRACES_DIR", ".runs/fastapi_example"))

    config = AgentConfig(
        model=ModelSettings(
            model_name=model_name,
            temperature=0.0,
            reasoning_effort=None,
            max_tokens=1024,
            tariff=TariffRates(
                input_cost_per_million=0.15,
                output_cost_per_million=0.60,
            ),
        ),
        policy=AgentPolicy(
            empty_limit=2,
            repeat_limit=3,
            finalize_on_max_steps=True,
        ),
        budget=BudgetLimits(
            max_steps=6,
            max_seconds=30.0,
            max_tokens=20_000,
            max_cost=0.10,
        ),
        tool_defaults=ToolSettings(timeout_seconds=10.0, max_output_chars=8_000),
        system_prompt=ASSISTANT_PROMPT,
        tools=("get_datetime", "get_tenant_quota"),
        postcondition="non_empty",
    )

    tools = [
        *create_base_tools(),
        Tool(
            name="get_tenant_quota",
            description="Return the current tenant's API plan and daily request quota.",
            fn=get_tenant_quota,
            args_model=EmptyArgs,
            concurrency_safe=True,
            takes_context=True,
            strict=True,
        ),
    ]

    with TraceWriter(traces_dir) as trace_writer:
        async with AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=None,
                max_retries=0,
        ) as client:
            services = build_agent_services(
                {"assistant": config},
                model_factory=lambda m: create_openai_responses_model(m, client=client),
                trace_writer=trace_writer,
                tools=tools,
                postconditions={"non_empty": check_non_empty},
                max_concurrent_runs=4,
                queue_timeout_seconds=5.0,
            )
            app.state.agent_service = services["assistant"]
            logger.info("Agent service initialized; JSONL traces dir: %s", traces_dir)
            yield


app = FastAPI(title="det_spine FastAPI Example", lifespan=lifespan)


def get_agent_service(request: Request) -> AgentService:
    service: AgentService = request.app.state.agent_service
    return service


@app.exception_handler(AgentQueueTimeoutError)
async def handle_queue_timeout(request: Request, exc: AgentQueueTimeoutError) -> JSONResponse:
    """Return HTTP 503 with Retry-After when all concurrency slots are busy."""
    logger.warning("Agent queue timeout on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Agent is currently busy; please retry shortly."},
        headers={"Retry-After": "1"},
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
        payload: ChatRequest,
        response: Response,
        tenant_id: str = Header(default="demo-tenant", alias="X-Tenant-ID"),
        agent_service: AgentService = Depends(get_agent_service),
) -> ChatResponse:
    result = await agent_service.run(
        payload.messages,
        metadata={"tenant_id": tenant_id},
    )

    # Expose run_id to HTTP clients for support and trace correlation.
    response.headers["X-Run-ID"] = result.run_id

    # After agent_service.run() exits, contextvars run_id is reset to None; pass it explicitly via extra.
    logger.info(
        "Chat completed | reason=%s | verified=%s | steps=%s | cost=%.6f",
        result.reason.value,
        result.verified,
        result.steps,
        result.cost,
        extra={"run_id": result.run_id},
    )

    return ChatResponse(
        run_id=result.run_id,
        content=result.answer,
        data=result.data,
        termination_reason=result.reason,
        verified=result.verified,
        finalization=result.finalization,
        usage=ChatUsage(
            steps=result.steps,
            tokens=result.tokens,
            in_tokens=result.in_tokens,
            out_tokens=result.out_tokens,
            cached_tokens=result.cached_tokens,
            cache_write_tokens=result.cache_write_tokens,
            reasoning_tokens=result.reasoning_tokens,
            cost=result.cost,
            seconds=result.seconds,
        ),
    )


@app.post("/chat/stream")
async def chat_stream(
        payload: ChatRequest,
        request: Request,
        background_tasks: BackgroundTasks,
        tenant_id: str = Header(default="demo-tenant", alias="X-Tenant-ID"),
        agent_service: AgentService = Depends(get_agent_service),
) -> StreamingResponse:
    sse_iterator = stream_chat_sse(
        agent_service,
        payload.messages,
        tenant_id=tenant_id,
        request=request,
    )

    async def close_sse_iterator() -> None:
        await sse_iterator.aclose()

    # Guarantee async generator closure on the event loop even if client disconnect cancels between yields.
    background_tasks.add_task(close_sse_iterator)
    return StreamingResponse(
        sse_iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        background=background_tasks,
    )


def main() -> None:
    import uvicorn

    setup_logging()
    # Pass log_config=None so uvicorn does not overwrite the RunIdLogFilter handler.
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        log_config=None,
    )


if __name__ == "__main__":
    main()
