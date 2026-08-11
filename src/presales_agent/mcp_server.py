from __future__ import annotations

import os
from typing import Any, Literal, cast

from mcp.server.mcpserver import MCPServer

from .config import get_settings
from .retrieval import LocalHybridRetriever
from .schemas import CustomerBrief, ReadinessInput, TCOInput
from .tools import assess_readiness, calculate_tco, select_model_strategy

mcp = MCPServer("AI Presales Solution Tools")


@mcp.tool()
def calculate_solution_tco(
    monthly_requests: int,
    input_tokens_per_request: int,
    output_tokens_per_request: int,
    input_per_million_tokens: float,
    output_per_million_tokens: float,
    fixed_infrastructure_monthly: float = 0,
    operations_monthly: float = 0,
    currency: str = "CNY",
) -> dict[str, Any]:
    """Calculate a transparent monthly and 12-month AI solution TCO from explicit prices."""

    return calculate_tco(
        TCOInput(
            monthly_requests=monthly_requests,
            input_tokens_per_request=input_tokens_per_request,
            output_tokens_per_request=output_tokens_per_request,
            input_per_million_tokens=input_per_million_tokens,
            output_per_million_tokens=output_per_million_tokens,
            fixed_infrastructure_monthly=fixed_infrastructure_monthly,
            operations_monthly=operations_monthly,
            currency=currency,
        )
    ).model_dump()


@mcp.tool()
def assess_ai_readiness(
    business_goal: int,
    data_quality: int,
    platform_engineering: int,
    governance_security: int,
    operating_model: int,
) -> dict[str, Any]:
    """Score five AI readiness dimensions from 1 to 5 and recommend next actions."""

    return assess_readiness(
        ReadinessInput(
            business_goal=business_goal,
            data_quality=data_quality,
            platform_engineering=platform_engineering,
            governance_security=governance_security,
            operating_model=operating_model,
        )
    ).model_dump()


@mcp.tool()
def recommend_model_route(
    scenario: str,
    requirements: list[str],
    latency_target_ms: int = 4_000,
    monthly_budget: float = 30_000,
    queries_per_day: int = 1_000,
) -> dict[str, Any]:
    """Recommend a model profile and fallback route from SLA, volume, budget and compliance."""

    brief = CustomerBrief(
        scenario=scenario,
        requirements=requirements,
        latency_target_ms=latency_target_ms,
        monthly_budget=monthly_budget,
        queries_per_day=queries_per_day,
    )
    return select_model_strategy(brief).model_dump()


@mcp.tool()
def search_presales_knowledge(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Search the local presales playbook with hybrid retrieval and return cited chunks."""

    settings = get_settings()
    retriever = LocalHybridRetriever(
        settings.knowledge_dir,
        settings.sparse_weight,
        settings.dense_weight,
    )
    return [
        {
            "source": item.chunk.source,
            "heading": item.chunk.heading,
            "score": item.final_score,
            "text": item.chunk.text,
        }
        for item in retriever.retrieve(query, min(max(top_k, 1), 10))
    ]


@mcp.prompt()
def discovery_workshop_prompt(industry: str, scenario: str) -> str:
    """Create a reusable prompt for an enterprise AI discovery workshop."""

    return (
        f"你正在为{industry}客户规划“{scenario}”。请按业务价值、用户旅程、数据、集成、"
        "SLA、安全合规、预算、决策链和 POC 退出标准十个方面逐项提问；未知信息不得假设。"
    )


def main() -> None:
    transport_value = os.getenv("MCP_TRANSPORT", "stdio")
    if transport_value not in {"stdio", "sse", "streamable-http"}:
        raise ValueError("MCP_TRANSPORT must be stdio, sse, or streamable-http")
    transport = cast(Literal["stdio", "sse", "streamable-http"], transport_value)
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
