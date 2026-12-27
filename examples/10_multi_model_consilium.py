"""
Example 10: Cascading multi-model consilium with YAML config, prefix routing, RUB tariffs, and traffic-light verdict.

Demonstrates:
  1. Loading a multi-family consilium (primary_extractor, secondary_extractor, arbiter) from
     examples/10_consilium.yaml via build_agent_services_from_yaml().
  2. Prefix-based model routing (`<route>::<model>`) inside model_factory using
     create_openai_chat_model(..., profile=...) while omitting `provider` in YAML so
     infer_provider() recognizes OpenAIChatModel as 'openai' and preserves HTTP 429 retries
     (the model suffix after `<route>::` in YAML is illustrative and is overridden in
     model_factory by MODEL_NAME / SECONDARY_MODEL_NAME / ARBITER_MODEL_NAME).
  3. Per-family concurrency isolation via `agent_semaphores` (distinct from global `semaphore`),
     fail-closed token accounting (`strict_usage=True`), and RUB-denominated TariffRates / BudgetLimits.
  4. Deterministic convergence scoring and traffic-light routing:
     - GREEN  (unanimous primary + secondary, verified): auto-publish and skip the expensive arbiter.
     - YELLOW (primary vs. secondary disagreement resolved by arbiter): route to sampled QA.
     - RED    (no consensus across all three models or unverified failure): escalate to manual review.

Environment variables:
  OPENAI_API_KEY                - required default API key
  MODEL_NAME                    - required default model name (used as fallback across all routes)
  OPENAI_BASE_URL               - optional default Chat Completions-compatible base URL
  SECONDARY_MODEL_NAME          - optional dedicated model for the secondary family route
  SECONDARY_API_KEY             - optional dedicated API key for the secondary family route
  SECONDARY_BASE_URL            - optional dedicated base URL for the secondary family route
  SECONDARY_LEGACY_MAX_TOKENS   - optional ('1'/'true'/'yes') to send legacy max_tokens via OpenAIModelProfile
                                  (also enabled automatically whenever SECONDARY_BASE_URL is set)
  ARBITER_MODEL_NAME            - optional dedicated model for the arbiter route
  ARBITER_API_KEY               - optional dedicated API key for the arbiter route
  ARBITER_BASE_URL              - optional dedicated base URL for the arbiter route

Run:
  uv run python examples/10_multi_model_consilium.py
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.settings import ModelSettings as PydanticModelSettings

from det_spine import (
    AgentResult,
    AgentService,
    ModelSettings,
    TraceWriter,
    build_agent_services_from_yaml,
    create_openai_chat_model,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


class TrafficLight(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class ExtractedSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voltage_v: int = Field(gt=0)
    power_w: int = Field(gt=0)
    ip_rating: str = Field(pattern=r"^IP\d{2}$")
    material: str = Field(min_length=2)

    def canonical_tuple(self) -> tuple[int, int, str, str]:
        """Return a normalized comparison key for deterministic convergence checks."""
        return (
            self.voltage_v,
            self.power_w,
            self.ip_rating.strip().upper(),
            self.material.strip().lower(),
        )


@dataclass(frozen=True, slots=True)
class RouteTarget:
    """Resolved client, wire model name, and gateway compatibility profile for one consilium route."""

    client: AsyncOpenAI
    model_name: str
    profile: OpenAIModelProfile | None


@dataclass(frozen=True, slots=True)
class ConsiliumVerdict:
    sku_id: str
    color: TrafficLight
    convergence: float
    arbiter_invoked: bool
    accepted_spec: ExtractedSpec | None
    total_cost_rub: float
    action: str
    notes: str


class OverrideTextForMarkerModel(WrapperModel):
    """
    WrapperModel preserving real API usage while substituting a controlled JSON answer when a marker matches.

    Used strictly to demonstrate deterministic YELLOW (2-of-3 consensus) and RED (0-of-3 split)
    consilium branches without breaking `strict_usage=True`.
    """

    def __init__(self, wrapped: Model, *, marker: str, override_payload: dict[str, Any]) -> None:
        super().__init__(wrapped)
        self._marker = marker
        self._override_json = json.dumps(override_payload, ensure_ascii=False)

    async def request(
            self,
            messages: list[ModelMessage],
            model_settings: PydanticModelSettings | None,
            model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        if any(self._marker in str(msg) for msg in messages):
            return replace(response, parts=[TextPart(content=self._override_json)])
        return response


def check_strict_spec_json(answer: str) -> tuple[bool, str]:
    """Synchronous postcondition ensuring each consilium member outputs strict valid JSON."""
    try:
        ExtractedSpec.model_validate_json(answer)
    except ValidationError as exc:
        return False, (
            "Return strictly a raw JSON object with voltage_v (int), power_w (int), "
            f"ip_rating ('IPXX'), and material (lowercase string). Error: {exc.errors(include_url=False)}"
        )
    return True, "ok"


def parse_model_route(prefixed_model_name: str) -> tuple[str, str]:
    """
    Split '<route>::<model>' from 10_consilium.yaml into (route_key, model_suffix).

    The model suffix after '<route>::' in YAML is illustrative and is overridden in model_factory
    by MODEL_NAME / SECONDARY_MODEL_NAME / ARBITER_MODEL_NAME.
    """
    if "::" not in prefixed_model_name:
        raise ValueError(
            f"Expected prefixed model_name '<route>::<model>' in 10_consilium.yaml, got {prefixed_model_name!r}."
        )
    route_key, wire_model = prefixed_model_name.split("::", 1)
    return route_key.strip(), wire_model.strip()


def _parse_verified_spec(result: AgentResult) -> ExtractedSpec | None:
    """Accept an extractor output only when the AgentResult invariant guarantees verified=True."""
    if not result.verified or not result.answer:
        return None
    return ExtractedSpec.model_validate_json(result.answer)


def compute_traffic_light(
        *,
        sku_id: str,
        primary_res: AgentResult,
        secondary_res: AgentResult,
        arbiter_res: AgentResult | None,
) -> ConsiliumVerdict:
    """Deterministically evaluate convergence across verified consilium votes and assign traffic-light color."""
    primary_spec = _parse_verified_spec(primary_res)
    secondary_spec = _parse_verified_spec(secondary_res)
    arbiter_spec = _parse_verified_spec(arbiter_res) if arbiter_res is not None else None

    total_cost_rub = round(
        primary_res.cost + secondary_res.cost + (arbiter_res.cost if arbiter_res is not None else 0.0),
        6,
    )

    if primary_spec is not None and secondary_spec is not None:
        if primary_spec.canonical_tuple() == secondary_spec.canonical_tuple():
            return ConsiliumVerdict(
                sku_id=sku_id,
                color=TrafficLight.GREEN,
                convergence=1.0,
                arbiter_invoked=False,
                accepted_spec=primary_spec,
                total_cost_rub=total_cost_rub,
                action="auto_publish",
                notes="Primary and secondary models agreed unanimously; arbiter skipped.",
            )

    votes: list[ExtractedSpec] = [
        spec for spec in (primary_spec, secondary_spec, arbiter_spec) if spec is not None
    ]
    if arbiter_spec is not None:
        matching_votes = [
            spec for spec in votes if spec.canonical_tuple() == arbiter_spec.canonical_tuple()
        ]
        if len(matching_votes) >= 2:
            convergence = round(len(matching_votes) / 3.0, 2)
            return ConsiliumVerdict(
                sku_id=sku_id,
                color=TrafficLight.YELLOW,
                convergence=convergence,
                arbiter_invoked=True,
                accepted_spec=arbiter_spec,
                total_cost_rub=total_cost_rub,
                action="sampled_qa",
                notes="Primary/secondary disagreement resolved by arbiter (2/3 majority).",
            )

    # No verified majority or unverified/failed model responses
    return ConsiliumVerdict(
        sku_id=sku_id,
        color=TrafficLight.RED,
        convergence=round(1.0 / max(len(votes), 1), 2) if votes else 0.0,
        arbiter_invoked=arbiter_res is not None,
        accepted_spec=None,
        total_cost_rub=total_cost_rub,
        action="manual_review",
        notes=(
            f"No consensus (primary={primary_res.reason.value}, "
            f"secondary={secondary_res.reason.value}, "
            f"arbiter={arbiter_res.reason.value if arbiter_res else 'skipped'})."
        ),
    )


async def run_consilium_for_sku(
        *,
        sku_id: str,
        product_card: str,
        services: dict[str, AgentService],
) -> ConsiliumVerdict:
    """Run Stage 1 (primary + secondary in parallel) and cascade to Stage 2 (arbiter) only on disagreement."""
    prompt = [
        SimpleNamespace(
            role="user",
            content=f"SKU: {sku_id}\nProduct card:\n{product_card}",
        )
    ]

    primary_res, secondary_res = await asyncio.gather(
        services["primary_extractor"].run(prompt),
        services["secondary_extractor"].run(prompt),
    )

    primary_spec = _parse_verified_spec(primary_res)
    secondary_spec = _parse_verified_spec(secondary_res)
    unanimous = (
            primary_spec is not None
            and secondary_spec is not None
            and primary_spec.canonical_tuple() == secondary_spec.canonical_tuple()
    )

    arbiter_res: AgentResult | None = None
    if not unanimous:
        arbiter_prompt = [
            SimpleNamespace(
                role="user",
                content=(
                    f"SKU: {sku_id}\n"
                    f"Product card:\n{product_card}\n\n"
                    f"Primary candidate: {primary_res.answer or '<failed>'}\n"
                    f"Secondary candidate: {secondary_res.answer or '<failed>'}\n"
                    "Determine the true specification strictly from the product card."
                ),
            )
        ]
        arbiter_res = await services["arbiter"].run(arbiter_prompt)

    return compute_traffic_light(
        sku_id=sku_id,
        primary_res=primary_res,
        secondary_res=secondary_res,
        arbiter_res=arbiter_res,
    )


PRODUCT_CARDS: list[tuple[str, str]] = [
    (
        "SKU-LED-01",
        "Industrial floodlight PRO-50: rated voltage 220 V, power consumption 50 W, "
        "enclosure protection IP65, housing material aluminum.",
    ),
    (
        "SKU-LED-02",
        "Warehouse luminaire MAX-120: nominal voltage 230 V, active power 120 W, "
        "dust and water protection IP66, housing material steel.",
    ),
    (
        "SKU-LED-03",
        "Compact workshop lamp MINI-30: operating voltage 24 V, power 30 W, "
        "protection rating IP54, body material polycarbonate.",
    ),
]


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


def print_verdict(verdict: ConsiliumVerdict) -> None:
    print("-" * 76)
    print(
        f"SKU: {verdict.sku_id} | LIGHT: {verdict.color.value.upper()} | "
        f"convergence={verdict.convergence:.2f} | arbiter_invoked={verdict.arbiter_invoked} | "
        f"cost={verdict.total_cost_rub:.6f} RUB | action={verdict.action}"
    )
    print(f"Notes: {verdict.notes}")
    if verdict.accepted_spec is not None:
        print(f"Spec:  {verdict.accepted_spec.model_dump()}")


async def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set the OPENAI_API_KEY environment variable.", file=sys.stderr)
        raise SystemExit(1)

    default_model_name = os.getenv("MODEL_NAME")
    if not default_model_name:
        print("Error: set the MODEL_NAME environment variable.", file=sys.stderr)
        raise SystemExit(1)

    default_base_url = os.getenv("OPENAI_BASE_URL") or None
    secondary_base_url = os.getenv("SECONDARY_BASE_URL") or default_base_url
    secondary_api_key = os.getenv("SECONDARY_API_KEY") or api_key
    secondary_model_name = os.getenv("SECONDARY_MODEL_NAME") or default_model_name

    arbiter_base_url = os.getenv("ARBITER_BASE_URL") or default_base_url
    arbiter_api_key = os.getenv("ARBITER_API_KEY") or api_key
    arbiter_model_name = os.getenv("ARBITER_MODEL_NAME") or default_model_name

    # OpenAI-compatible open-weight gateways (vLLM/Ollama/TGI) often expect legacy `max_tokens`.
    use_legacy_max_tokens = _env_flag("SECONDARY_LEGACY_MAX_TOKENS") or (
            os.getenv("SECONDARY_BASE_URL") is not None
    )
    secondary_profile = (
        OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False)
        if use_legacy_max_tokens
        else OpenAIModelProfile()
    )

    config_path = Path(__file__).with_name("10_consilium.yaml")

    with tempfile.TemporaryDirectory(prefix="det_spine_consilium_") as tmp_dir:
        with TraceWriter(Path(tmp_dir)) as trace_writer:
            async with AsyncExitStack() as stack:
                # Each family can own an isolated AsyncOpenAI client (all with max_retries=0, timeout=None).
                primary_client = await stack.enter_async_context(
                    AsyncOpenAI(
                        api_key=api_key,
                        base_url=default_base_url,
                        timeout=None,
                        max_retries=0,
                    )
                )
                secondary_client = await stack.enter_async_context(
                    AsyncOpenAI(
                        api_key=secondary_api_key,
                        base_url=secondary_base_url,
                        timeout=None,
                        max_retries=0,
                    )
                )
                arbiter_client = await stack.enter_async_context(
                    AsyncOpenAI(
                        api_key=arbiter_api_key,
                        base_url=arbiter_base_url,
                        timeout=None,
                        max_retries=0,
                    )
                )

                routes: dict[str, RouteTarget] = {
                    "primary": RouteTarget(
                        client=primary_client,
                        model_name=default_model_name,
                        profile=None,
                    ),
                    "secondary": RouteTarget(
                        client=secondary_client,
                        model_name=secondary_model_name,
                        profile=secondary_profile,
                    ),
                    "arbiter": RouteTarget(
                        client=arbiter_client,
                        model_name=arbiter_model_name,
                        profile=None,
                    ),
                }

                def model_factory(settings: ModelSettings) -> Model:
                    route_key, _ = parse_model_route(settings.model_name)
                    target = routes.get(route_key)
                    if target is None:
                        raise ValueError(f"Unknown model route prefix {route_key!r}; expected {sorted(routes)}.")

                    routed_settings = settings.model_copy(update={"model_name": target.model_name})
                    # create_openai_chat_model preserves infer_provider() == 'openai' -> HTTP 429 retries active.
                    chat_model: Model = create_openai_chat_model(
                        routed_settings,
                        client=target.client,
                        profile=target.profile,
                    )

                    # Deterministic fault-free disagreement injection for SKU-LED-02 (YELLOW) and SKU-LED-03 (RED).
                    if route_key == "secondary":
                        chat_model = OverrideTextForMarkerModel(
                            chat_model,
                            marker="SKU-LED-02",
                            override_payload={
                                "voltage_v": 230,
                                "power_w": 150,  # disagrees with card (120 W)
                                "ip_rating": "IP66",
                                "material": "steel",
                            },
                        )
                        chat_model = OverrideTextForMarkerModel(
                            chat_model,
                            marker="SKU-LED-03",
                            override_payload={
                                "voltage_v": 12,  # disagrees with primary (24 V)
                                "power_w": 30,
                                "ip_rating": "IP54",
                                "material": "polycarbonate",
                            },
                        )
                    elif route_key == "arbiter":
                        chat_model = OverrideTextForMarkerModel(
                            chat_model,
                            marker="SKU-LED-03",
                            override_payload={
                                "voltage_v": 36,  # 3-way split -> deterministic RED
                                "power_w": 30,
                                "ip_rating": "IP54",
                                "material": "polycarbonate",
                            },
                        )

                    return chat_model

                # Two-level concurrency isolation: per-family caps prevent one slow provider from starving others.
                global_semaphore = asyncio.Semaphore(6)
                agent_semaphores = {
                    "primary_extractor": asyncio.Semaphore(3),
                    "secondary_extractor": asyncio.Semaphore(2),
                    "arbiter": asyncio.Semaphore(1),
                }

                services = build_agent_services_from_yaml(
                    config_path,
                    model_factory=model_factory,
                    trace_writer=trace_writer,
                    postconditions={"strict_spec_json": check_strict_spec_json},
                    semaphore=global_semaphore,
                    agent_semaphores=agent_semaphores,
                    queue_timeout_seconds=15.0,
                )

                verdicts = [
                    await run_consilium_for_sku(
                        sku_id=sku_id,
                        product_card=card,
                        services=services,
                    )
                    for sku_id, card in PRODUCT_CARDS
                ]

            assert trace_writer.flush()

        for verdict in verdicts:
            print_verdict(verdict)

        assert verdicts[0].color is TrafficLight.GREEN
        assert verdicts[0].arbiter_invoked is False
        assert verdicts[1].color is TrafficLight.YELLOW
        assert verdicts[1].arbiter_invoked is True
        assert verdicts[2].color is TrafficLight.RED
        assert verdicts[2].arbiter_invoked is True

        grand_total_rub = sum(v.total_cost_rub for v in verdicts)
        print("=" * 76)
        print(f"Consilium completed ({len(verdicts)} SKUs) | Total cost: {grand_total_rub:.6f} RUB")


if __name__ == "__main__":
    asyncio.run(main())
