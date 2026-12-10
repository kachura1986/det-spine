"""
Example 07: FastAPI integration with lifespan management, run_id correlation, and queue backpressure.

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

Example request:
  curl -X POST http://127.0.0.1:8000/chat \
    -H "Content-Type: application/json" \
    -H "X-Tenant-ID: acme-corp" \
    -d '{"messages": [{"role": "user", "content": "Check my API quota and current UTC time."}]}'
"""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from det_spine import (
    AgentConfig,
    AgentPolicy,
    AgentQueueTimeoutError,
    AgentService,
    BudgetLimits,
    Finalization,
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


# --- HTTP schemas ---------------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)


class ChatUsage(BaseModel):
    steps: int
    tokens: int
    cost: float
    seconds: float


class ChatResponse(BaseModel):
    run_id: str
    role: Literal["assistant"] = "assistant"
    # Note: on budget_*, postcondition_failed, or postcondition_error, content may hold an
    # unverified candidate; always check `verified` before trusting the answer automatically.
    content: str | None
    termination_reason: TerminationReason
    verified: bool
    finalization: Finalization
    usage: ChatUsage


# --- FastAPI lifecycle & DI -----------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build shared OpenAI client, TraceWriter, and AgentService once per worker process."""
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


setup_logging()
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
        termination_reason=result.reason,
        verified=result.verified,
        finalization=result.finalization,
        usage=ChatUsage(
            steps=result.steps,
            tokens=result.tokens,
            cost=result.cost,
            seconds=result.seconds,
        ),
    )


if __name__ == "__main__":
    # Pass log_config=None so uvicorn does not overwrite the RunIdLogFilter handler.
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        log_config=None,
    )
