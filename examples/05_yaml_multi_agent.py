"""
Example 05: Multi-agent composition from YAML and multi-turn conversation history.

Demonstrates:
  1. Loading multiple immutable AgentConfig definitions from 05_agents.yaml via
     build_agent_services_from_yaml (tool-less agent + tool-enabled agent).
  2. Sharing a single AsyncOpenAI client, semaphore, and postcondition catalog across agents.
  3. Passing multi-turn conversation history (alternating 'user' and 'assistant' messages)
     to AgentService.run().

Environment variables:
  OPENAI_API_KEY   - required API key
  MODEL_NAME       - required model name (overrides model_name from 05_agents.yaml)
  OPENAI_BASE_URL  - optional base URL for Responses API-compatible endpoints (for
                     /v1/chat/completions-only gateways like vLLM, Ollama, TGI, or Mistral,
                     swap create_openai_responses_model to create_openai_chat_model)

Run:
  uv run python examples/05_yaml_multi_agent.py
"""

import asyncio
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from openai import AsyncOpenAI
from pydantic_ai.models import Model

from det_spine import (
    AgentResult,
    ModelSettings,
    build_agent_services_from_yaml,
    create_openai_responses_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def check_non_empty(answer: str) -> tuple[bool, str]:
    """Synchronous postcondition ensuring the final answer is non-empty."""
    if not answer.strip():
        return False, "Provide a non-empty answer."
    return True, "ok"


def print_result(title: str, result: AgentResult) -> None:
    print("-" * 72)
    print(f"Scenario: {title}")
    print(
        f"Status:   agent={result.agent_name} | reason={result.reason.value} | "
        f"verified={result.verified} | steps={result.steps} | tokens={result.tokens} | "
        f"history_len={result.history_len} | time={result.seconds:.2f}s | cost=${result.cost:.5f}"
    )
    print(f"Answer:\n{(result.answer or '<None>').strip()}")


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        print("Example: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
        raise SystemExit(1)

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        print("Example: export MODEL_NAME='gpt-4o-mini'", file=sys.stderr)
        raise SystemExit(1)

    base_url = os.getenv("OPENAI_BASE_URL") or None
    config_path = Path(__file__).with_name("05_agents.yaml")

    async with AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=None,
            max_retries=0,
    ) as client:
        # Override model_name from MODEL_NAME so the same YAML works across any OpenAI-compatible endpoint.
        def model_factory(settings: ModelSettings) -> Model:
            return create_openai_responses_model(
                settings.model_copy(update={"model_name": model_name}),
                client=client,
            )

        print("Note: tracing is disabled (trace_writer=None); expected startup WARNING below:")
        services = build_agent_services_from_yaml(
            config_path,
            model_factory=model_factory,
            trace_writer=None,  # Or `with TraceWriter(Path(".runs")) as trace_writer:` for JSONL traces.
            postconditions={"non_empty": check_non_empty},
            max_concurrent_runs=2,
            queue_timeout_seconds=15.0,
        )

        # 1. Single-turn triage using the tool-less agent from 05_agents.yaml.
        triage_result = await services["triage"].run(
            [SimpleNamespace(role="user", content="Can we schedule a standup in Tokyo for tomorrow morning?")]
        )
        print_result("1. YAML tool-less agent (triage)", triage_result)

        # 2. Multi-turn conversation history with the tool-enabled assistant agent.
        conversation = [
            SimpleNamespace(role="user", content="Hi! I am coordinating a release with our Tokyo office."),
            SimpleNamespace(
                role="assistant",
                content="Sure, I can help coordinate with Tokyo. What would you like to check?",
            ),
            SimpleNamespace(
                role="user",
                content="What is the current local date and time in Tokyo right now?",
            ),
        ]
        assistant_result = await services["assistant"].run(conversation)
        print_result("2. YAML tool-enabled agent with multi-turn history (assistant)", assistant_result)

        total_cost = triage_result.cost + assistant_result.cost
        print("=" * 72)
        print(f"Config: {config_path.name} | Total cost: ${total_cost:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
