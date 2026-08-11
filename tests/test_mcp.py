import pytest

from presales_agent.mcp_server import (
    calculate_solution_tco,
    mcp,
    search_presales_knowledge,
)


@pytest.mark.asyncio
async def test_mcp_server_registers_expected_tools() -> None:
    tools = await mcp.list_tools()
    assert {tool.name for tool in tools} == {
        "calculate_solution_tco",
        "assess_ai_readiness",
        "recommend_model_route",
        "search_presales_knowledge",
    }


def test_mcp_functions_share_domain_logic() -> None:
    result = calculate_solution_tco(
        monthly_requests=1_000,
        input_tokens_per_request=100,
        output_tokens_per_request=20,
        input_per_million_tokens=2,
        output_per_million_tokens=8,
    )
    assert result["monthly_model_cost"] > 0
    sources = search_presales_knowledge("POC 验收", top_k=2)
    assert sources
    assert all("source" in item for item in sources)
