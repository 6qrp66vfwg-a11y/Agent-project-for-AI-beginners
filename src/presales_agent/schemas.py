from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CustomerBrief(BaseModel):
    """Structured discovery information collected during a presales workshop."""

    customer_name: str = Field(default="示例客户", max_length=100)
    industry: str = Field(default="通用行业", max_length=100)
    scenario: str = Field(..., min_length=2, max_length=1000)
    expected_outcomes: list[str] = Field(default_factory=list, max_length=20)
    requirements: list[str] = Field(default_factory=list, max_length=30)
    current_stack: list[str] = Field(default_factory=list, max_length=30)
    compliance_regions: list[str] = Field(default_factory=list, max_length=20)
    users: int = Field(default=100, ge=1, le=10_000_000)
    queries_per_day: int = Field(default=1_000, ge=1, le=1_000_000_000)
    avg_input_tokens: int = Field(default=1_500, ge=1, le=1_000_000)
    avg_output_tokens: int = Field(default=500, ge=1, le=1_000_000)
    latency_target_ms: int = Field(default=4_000, ge=100, le=600_000)
    monthly_budget: float = Field(default=30_000, ge=0)
    currency: str = Field(default="CNY", pattern=r"^[A-Z]{3}$")


class PricingAssumptions(BaseModel):
    """User-controlled prices; the project never pretends example prices are live quotes."""

    input_per_million_tokens: float = Field(default=2.0, ge=0)
    output_per_million_tokens: float = Field(default=8.0, ge=0)
    fixed_infrastructure_monthly: float = Field(default=2_000, ge=0)
    operations_monthly: float = Field(default=3_000, ge=0)
    currency: str = Field(default="CNY", pattern=r"^[A-Z]{3}$")


class SolutionRequest(BaseModel):
    brief: CustomerBrief
    question: str = Field(default="请给出一份端到端 AI 解决方案与 POC 计划", max_length=12_000)
    pricing: PricingAssumptions = Field(default_factory=PricingAssumptions)
    prompt_variant: Literal["concise", "detailed"] = "detailed"
    top_k: int = Field(default=5, ge=1, le=10)


class TCOInput(BaseModel):
    monthly_requests: int = Field(ge=1)
    input_tokens_per_request: int = Field(ge=0)
    output_tokens_per_request: int = Field(ge=0)
    input_per_million_tokens: float = Field(ge=0)
    output_per_million_tokens: float = Field(ge=0)
    fixed_infrastructure_monthly: float = Field(default=0, ge=0)
    operations_monthly: float = Field(default=0, ge=0)
    currency: str = Field(default="CNY", pattern=r"^[A-Z]{3}$")
    months: int = Field(default=12, ge=1, le=60)


class TCOResult(BaseModel):
    monthly_input_cost: float
    monthly_output_cost: float
    monthly_model_cost: float
    monthly_platform_cost: float
    monthly_total: float
    period_total: float
    cost_per_request: float
    currency: str
    months: int
    assumptions: list[str]


class ReadinessInput(BaseModel):
    business_goal: int = Field(default=3, ge=1, le=5)
    data_quality: int = Field(default=3, ge=1, le=5)
    platform_engineering: int = Field(default=3, ge=1, le=5)
    governance_security: int = Field(default=3, ge=1, le=5)
    operating_model: int = Field(default=3, ge=1, le=5)


class ReadinessResult(BaseModel):
    score: float
    maturity: Literal["探索期", "验证期", "规模化准备期", "规模化运营期"]
    gaps: list[str]
    next_actions: list[str]


class SourceCitation(BaseModel):
    source: str
    heading: str
    score: float
    excerpt: str


class ModelRecommendation(BaseModel):
    strategy: str
    primary_profile: str
    fallback_profile: str
    deployment: str
    reasoning: list[str]
    evaluation_dimensions: list[str]


class POCPlan(BaseModel):
    scope: list[str]
    acceptance_criteria: list[str]
    test_sets: list[str]
    timeline: list[str]
    exit_criteria: list[str]


class SolutionResponse(BaseModel):
    trace_id: str
    status: Literal["completed", "blocked", "degraded"]
    mode: str
    requirement_summary: list[str] = Field(default_factory=list)
    architecture: dict[str, Any] = Field(default_factory=dict)
    model_recommendation: ModelRecommendation | None = None
    retrieved_sources: list[SourceCitation] = Field(default_factory=list)
    tco: TCOResult | None = None
    poc_plan: POCPlan | None = None
    risks: list[dict[str, str]] = Field(default_factory=list)
    readiness: ReadinessResult | None = None
    proposal_markdown: str
    warnings: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12_000)
    brief: CustomerBrief | None = None

    @model_validator(mode="after")
    def fill_brief(self) -> ChatRequest:
        if self.brief is None:
            self.brief = CustomerBrief(scenario=self.message)
        return self
