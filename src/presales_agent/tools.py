from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from .schemas import (
    CustomerBrief,
    ModelRecommendation,
    ReadinessInput,
    ReadinessResult,
    TCOInput,
    TCOResult,
)


def calculate_tco(data: TCOInput) -> TCOResult:
    monthly_input = (
        data.monthly_requests
        * data.input_tokens_per_request
        * data.input_per_million_tokens
        / 1_000_000
    )
    monthly_output = (
        data.monthly_requests
        * data.output_tokens_per_request
        * data.output_per_million_tokens
        / 1_000_000
    )
    model_cost = monthly_input + monthly_output
    platform_cost = data.fixed_infrastructure_monthly + data.operations_monthly
    monthly_total = model_cost + platform_cost
    return TCOResult(
        monthly_input_cost=round(monthly_input, 2),
        monthly_output_cost=round(monthly_output, 2),
        monthly_model_cost=round(model_cost, 2),
        monthly_platform_cost=round(platform_cost, 2),
        monthly_total=round(monthly_total, 2),
        period_total=round(monthly_total * data.months, 2),
        cost_per_request=round(monthly_total / data.monthly_requests, 6),
        currency=data.currency,
        months=data.months,
        assumptions=[
            "按请求量与平均输入/输出 Token 线性估算，未计缓存折扣、批处理折扣与峰值预留。",
            "模型价格由请求方显式输入，仅用于方案比较，不代表任何供应商实时报价。",
            "平台成本包含固定基础设施与运维预算，不含一次性迁移和组织培训成本。",
        ],
    )


def assess_readiness(data: ReadinessInput) -> ReadinessResult:
    dimensions = {
        "业务目标": data.business_goal,
        "数据质量": data.data_quality,
        "平台工程": data.platform_engineering,
        "安全治理": data.governance_security,
        "运营机制": data.operating_model,
    }
    weights = {
        "业务目标": 0.25,
        "数据质量": 0.25,
        "平台工程": 0.2,
        "安全治理": 0.2,
        "运营机制": 0.1,
    }
    score = sum(dimensions[name] * weights[name] for name in dimensions) * 20
    if score < 45:
        maturity = "探索期"
    elif score < 65:
        maturity = "验证期"
    elif score < 82:
        maturity = "规模化准备期"
    else:
        maturity = "规模化运营期"
    gaps = [
        f"{name}能力需优先补齐（当前 {value}/5）"
        for name, value in dimensions.items()
        if value <= 2
    ]
    if not gaps:
        gaps = ["未发现低于 3 分的明显短板，仍需用 POC 数据验证主观评分"]
    lowest = sorted(dimensions, key=dimensions.get)[:2]  # type: ignore[arg-type]
    actions = [f"为{item}建立负责人、基线指标与 30 天改进任务" for item in lowest]
    actions.append("完成安全评审、数据授权和 POC 成功标准签字")
    return ReadinessResult(
        score=round(score, 1),
        maturity=maturity,  # type: ignore[arg-type]
        gaps=gaps,
        next_actions=actions,
    )


def select_model_strategy(brief: CustomerBrief) -> ModelRecommendation:
    requirements = " ".join(brief.requirements + brief.compliance_regions).lower()
    if any(term in requirements for term in ("私有化", "本地", "离线", "data residency")):
        primary = "可私有部署的开放权重模型（先以 Qwen 等候选做实测）"
        fallback = "托管式平衡型模型，仅处理脱敏或非敏感请求"
        deployment = "本地/专有云主路由 + 托管模型受控回退"
    elif any(term in brief.scenario.lower() for term in ("图片", "视觉", "语音", "多模态")):
        primary = "支持多模态与工具调用的平衡型托管模型"
        fallback = "低成本文本模型处理分类、抽取和摘要"
        deployment = "多模型网关按模态、难度与 SLA 路由"
    elif brief.monthly_budget < 10_000 or brief.queries_per_day > 100_000:
        primary = "成本优化的小型模型"
        fallback = "复杂请求升级到推理型模型"
        deployment = "小模型主路由 + 置信度门控升级"
    else:
        primary = "质量/成本平衡的通用推理模型"
        fallback = "低延迟小模型或可私有部署模型"
        deployment = "统一模型网关 + 策略路由 + 熔断回退"
    return ModelRecommendation(
        strategy="以任务分层和代表性评测选型，避免只按公开榜单决定",
        primary_profile=primary,
        fallback_profile=fallback,
        deployment=deployment,
        reasoning=[
            f"目标时延：P95 不高于 {brief.latency_target_ms} ms",
            f"预算边界：每月不高于 {brief.monthly_budget:.0f} {brief.currency}",
            "用真实业务测试集比较质量、延迟、吞吐、稳定性和单位任务成本",
            "对高风险操作增加规则校验与人工审批，不把安全责任交给模型自行判断",
        ],
        evaluation_dimensions=[
            "任务成功率/答案完整性",
            "事实一致性与引用正确率",
            "P50/P95 延迟和超时率",
            "每个成功任务成本",
            "工具调用成功率",
            "安全越权与提示注入防护率",
        ],
    )


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolRegistry:
    """A provider-neutral tool registry used by LangGraph nodes and exposed via MCP."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel], str]] = {
            "calculate_tco": (TCOInput, calculate_tco, "按显式价格假设计算模型、平台和运维 TCO"),
            "assess_readiness": (
                ReadinessInput,
                assess_readiness,
                "评估 AI 项目的组织与技术成熟度",
            ),
            "select_model_strategy": (
                CustomerBrief,
                select_model_strategy,
                "根据场景、SLA、合规和预算生成模型选型策略",
            ),
        }

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(name=name, description=description, input_schema=model.model_json_schema())
            for name, (model, _, description) in self._tools.items()
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> BaseModel:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        model, handler, _ = self._tools[name]
        return handler(model.model_validate(arguments))
