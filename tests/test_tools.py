import pytest

from presales_agent.schemas import CustomerBrief, ReadinessInput, TCOInput
from presales_agent.tools import (
    ToolRegistry,
    assess_readiness,
    calculate_tco,
    select_model_strategy,
)


def test_calculate_tco_is_transparent_and_deterministic() -> None:
    result = calculate_tco(
        TCOInput(
            monthly_requests=1_000_000,
            input_tokens_per_request=1_000,
            output_tokens_per_request=200,
            input_per_million_tokens=2,
            output_per_million_tokens=10,
            fixed_infrastructure_monthly=1_000,
            operations_monthly=2_000,
        )
    )
    assert result.monthly_input_cost == 2_000
    assert result.monthly_output_cost == 2_000
    assert result.monthly_total == 7_000
    assert result.period_total == 84_000


def test_readiness_surfaces_low_dimensions() -> None:
    result = assess_readiness(
        ReadinessInput(
            business_goal=4,
            data_quality=2,
            platform_engineering=3,
            governance_security=1,
            operating_model=2,
        )
    )
    assert result.score < 65
    assert any("安全治理" in gap for gap in result.gaps)


def test_private_deployment_changes_model_route() -> None:
    result = select_model_strategy(
        CustomerBrief(scenario="内部知识助手", requirements=["必须私有化部署"])
    )
    assert "私有" in result.primary_profile


def test_registry_validates_unknown_tool() -> None:
    registry = ToolRegistry()
    assert {spec.name for spec in registry.specs()} == {
        "calculate_tco",
        "assess_readiness",
        "select_model_strategy",
    }
    with pytest.raises(KeyError):
        registry.call("does_not_exist", {})
