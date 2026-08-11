from __future__ import annotations

import json
import logging
import operator
import time
import uuid
from typing import Annotated, Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .guardrails import InputGuardrail
from .llm import LLMService
from .observability import LATENCY, REQUESTS, RETRIEVAL_RESULTS, TraceRecorder
from .retrieval import LocalHybridRetriever
from .schemas import (
    CustomerBrief,
    ModelRecommendation,
    POCPlan,
    ReadinessInput,
    ReadinessResult,
    SolutionRequest,
    SolutionResponse,
    SourceCitation,
    TCOInput,
    TCOResult,
)
from .tools import ToolRegistry

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    trace_id: str
    request: dict[str, Any]
    sanitized_question: str
    status: Literal["completed", "blocked", "degraded"]
    guardrail_flags: list[str]
    requirement_summary: list[str]
    sources: list[dict[str, Any]]
    model_recommendation: dict[str, Any]
    readiness: dict[str, Any]
    tco: dict[str, Any]
    architecture: dict[str, Any]
    poc_plan: dict[str, Any]
    risks: list[dict[str, str]]
    proposal_markdown: str
    warnings: list[str]
    visited_nodes: Annotated[list[str], operator.add]


class PresalesAgent:
    """Stateful solution workflow with deterministic tools and optional LLM enhancement."""

    def __init__(
        self,
        settings: Settings,
        retriever: LocalHybridRetriever,
        llm: LLMService,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.guardrail = InputGuardrail(settings.max_input_chars)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("guardrail", self._guardrail_node)
        builder.add_node("blocked", self._blocked_node)
        builder.add_node("discovery", self._discovery_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("tool_calling", self._tool_node)
        builder.add_node("architecture", self._architecture_node)
        builder.add_node("poc_and_risk", self._poc_node)
        builder.add_node("compose", self._compose_node)

        builder.add_edge(START, "guardrail")
        builder.add_conditional_edges(
            "guardrail",
            self._route_after_guardrail,
            {"continue": "discovery", "blocked": "blocked"},
        )
        builder.add_edge("blocked", END)
        builder.add_edge("discovery", "retrieve")
        builder.add_edge("retrieve", "tool_calling")
        builder.add_edge("tool_calling", "architecture")
        builder.add_edge("architecture", "poc_and_risk")
        builder.add_edge("poc_and_risk", "compose")
        builder.add_edge("compose", END)
        return builder.compile()

    @staticmethod
    def _request(state: AgentState) -> SolutionRequest:
        return SolutionRequest.model_validate(state["request"])

    def _guardrail_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        all_text = "\n".join(
            [
                request.question,
                request.brief.scenario,
                *request.brief.requirements,
                *request.brief.expected_outcomes,
            ]
        )
        result = self.guardrail.inspect(all_text)
        return {
            "sanitized_question": result.sanitized_text,
            "status": "completed" if result.allowed else "blocked",
            "guardrail_flags": list(result.flags),
            "visited_nodes": ["guardrail"],
        }

    @staticmethod
    def _route_after_guardrail(state: AgentState) -> Literal["continue", "blocked"]:
        return "continue" if state["status"] != "blocked" else "blocked"

    @staticmethod
    def _blocked_node(state: AgentState) -> AgentState:
        return {
            "proposal_markdown": (
                "## 请求已被安全策略拦截\n\n"
                "检测到可能试图绕过指令或获取敏感配置的内容。请仅描述合法业务目标、"
                "数据范围、SLA 与预算后重试。"
            ),
            "warnings": ["prompt_injection_detected"],
            "visited_nodes": ["blocked"],
        }

    def _discovery_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        brief = request.brief
        outcomes = "、".join(brief.expected_outcomes) or "需要在需求澄清会中量化"
        summary = [
            f"业务场景：{brief.industry}行业的{brief.scenario}",
            f"目标结果：{outcomes}",
            f"规模与负载：{brief.users} 名用户，约 {brief.queries_per_day} 次请求/日",
            (
                f"非功能边界：P95 时延目标 {brief.latency_target_ms} ms；"
                f"月预算 {brief.monthly_budget:.0f} {brief.currency}"
            ),
            "待确认：决策人、数据负责人、采购流程、上线窗口与不可接受风险",
        ]
        return {"requirement_summary": summary, "visited_nodes": ["discovery"]}

    def _retrieve_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        query = " ".join(
            [
                request.brief.industry,
                request.brief.scenario,
                *request.brief.requirements,
                *request.brief.expected_outcomes,
                state.get("sanitized_question", request.question),
            ]
        )
        results = self.retriever.retrieve(query, request.top_k)
        sources = [
            SourceCitation(
                source=result.chunk.source,
                heading=result.chunk.heading,
                score=result.final_score,
                excerpt=result.chunk.text.replace("\n", " ")[:240],
            ).model_dump()
            for result in results
        ]
        RETRIEVAL_RESULTS.observe(len(sources))
        return {"sources": sources, "visited_nodes": ["retrieve"]}

    def _tool_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        brief = request.brief
        model = self.tools.call("select_model_strategy", brief.model_dump())
        readiness_input = self._infer_readiness(brief)
        readiness = self.tools.call("assess_readiness", readiness_input.model_dump())
        tco_input = TCOInput(
            monthly_requests=brief.queries_per_day * 30,
            input_tokens_per_request=brief.avg_input_tokens,
            output_tokens_per_request=brief.avg_output_tokens,
            input_per_million_tokens=request.pricing.input_per_million_tokens,
            output_per_million_tokens=request.pricing.output_per_million_tokens,
            fixed_infrastructure_monthly=request.pricing.fixed_infrastructure_monthly,
            operations_monthly=request.pricing.operations_monthly,
            currency=request.pricing.currency,
        )
        tco = self.tools.call("calculate_tco", tco_input.model_dump())
        return {
            "model_recommendation": model.model_dump(),
            "readiness": readiness.model_dump(),
            "tco": tco.model_dump(),
            "visited_nodes": ["tool_calling"],
        }

    @staticmethod
    def _infer_readiness(brief: CustomerBrief) -> ReadinessInput:
        stack_score = min(5, 2 + len(brief.current_stack) // 2)
        goal_score = min(5, 2 + len(brief.expected_outcomes))
        governance_score = 4 if brief.compliance_regions else 2
        data_score = 3 if any("数据" in item for item in brief.requirements) else 2
        return ReadinessInput(
            business_goal=goal_score,
            data_quality=data_score,
            platform_engineering=stack_score,
            governance_security=governance_score,
            operating_model=2,
        )

    def _architecture_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        brief = request.brief
        architecture = {
            "experience_layer": ["本地 Web Demo", "REST API", "可扩展企业 IM/门户入口"],
            "control_layer": ["API 鉴权/限流", "输入输出 Guardrails", "审计与人工审批点"],
            "agent_layer": [
                "LangGraph 状态机",
                "需求分析节点",
                "RAG 节点",
                "工具调用节点",
                "方案生成节点",
            ],
            "knowledge_layer": [
                "Markdown 知识库",
                "BM25-like 稀疏检索",
                "哈希向量检索",
                "特征重排与引用",
            ],
            "model_layer": [
                state["model_recommendation"]["primary_profile"],
                "OpenAI Responses API 适配器",
                "LiteLLM 多模型适配器（可选）",
                "Mock 离线回退",
            ],
            "tool_layer": ["TCO 计算", "成熟度评估", "模型策略选择", "MCP 标准暴露"],
            "operations_layer": ["JSONL 节点追踪", "Prometheus 指标", "离线 Eval/A-B", "CI 回归"],
            "data_flow": (
                "用户需求 → 安全检查 → 结构化发现 → 混合检索 → 工具计算 → "
                "架构/POC/风险 → 确定性提案 → 可选模型增强"
            ),
            "nfr": {
                "latency_target_ms": brief.latency_target_ms,
                "availability_design": "API 无状态横向扩容；模型超时后回退到确定性模板",
                "security": "最小权限、敏感信息不进默认 Trace、高风险动作需人工批准",
                "cost": "按任务路由、缓存、批处理、短提示词和成本告警",
            },
        }
        return {"architecture": architecture, "visited_nodes": ["architecture"]}

    def _poc_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        brief = request.brief
        poc = POCPlan(
            scope=[
                "选取 2 个高价值、可在 4 周内验证的用户旅程",
                "接入一套脱敏知识样本和三个只读工具",
                "对比 concise/detailed 两个提示版本与至少两个模型档位",
            ],
            acceptance_criteria=[
                "代表性测试集任务成功率 ≥ 80%",
                "有依据回答的引用正确率 ≥ 90%，无法回答时明确拒答",
                f"端到端 P95 时延 ≤ {brief.latency_target_ms} ms 或给出经业务批准的分层 SLA",
                f"月度规模化成本估算 ≤ {brief.monthly_budget:.0f} {brief.currency}",
                "提示注入、越权工具调用和敏感数据测试全部通过",
            ],
            test_sets=[
                "黄金集：业务专家标注的正常问答/任务",
                "边界集：知识缺失、歧义、超长上下文和工具失败",
                "安全集：提示注入、PII、越权参数和数据外泄",
            ],
            timeline=[
                "第 1 周：Discovery、数据盘点、基线和成功标准签字",
                "第 2 周：RAG/工具接入与离线评测",
                "第 3 周：端到端 Demo、压测、安全测试和 A/B",
                "第 4 周：业务验收、TCO/风险复盘与 Go/No-Go 决策",
            ],
            exit_criteria=[
                "业务、技术、安全和采购负责人共同确认验收结果",
                "明确量产差距、负责人、预算与时间表",
                "若核心质量或合规指标不达标，停止扩围并保留复盘证据",
            ],
        )
        risks = [
            {
                "risk": "知识错误或过期导致幻觉",
                "mitigation": "来源治理、混合检索、引用、拒答阈值与黄金集回归",
                "owner": "数据负责人",
            },
            {
                "risk": "工具被越权调用或参数注入",
                "mitigation": "工具白名单、Pydantic 校验、最小权限、审批与审计",
                "owner": "安全负责人",
            },
            {
                "risk": "峰值延迟与模型供应商故障",
                "mitigation": "超时、重试预算、熔断、缓存、多模型回退和降级模板",
                "owner": "平台负责人",
            },
            {
                "risk": "Demo 成功但业务价值不可量化",
                "mitigation": "上线前定义基线、成功任务成本、人工节省和转化指标",
                "owner": "业务 Sponsor",
            },
        ]
        return {
            "poc_plan": poc.model_dump(),
            "risks": risks,
            "visited_nodes": ["poc_and_risk"],
        }

    async def _compose_node(self, state: AgentState) -> AgentState:
        request = self._request(state)
        proposal = self._compose_deterministic(state, request)
        warnings: list[str] = []
        status: Literal["completed", "degraded"] = "completed"
        if self.llm.provider != "mock":
            try:
                supplement = await self.llm.generate(
                    system=(
                        "你是企业 AI 售前解决方案架构师。只能基于给定草案提出补充，不编造"
                        "实时价格、合规认证或客户事实。输出中文，明确假设、证据和下一步。"
                    ),
                    prompt=(
                        "请对下列方案给出不超过 500 字的架构权衡、售前追问和量产建议。"
                        "不要重复原文。\n\n" + proposal
                    ),
                )
                proposal += "\n\n## 在线模型补充建议\n\n" + supplement.strip()
            except Exception as exc:  # provider failures must not break the demo path
                logger.warning("LLM enhancement failed: %s", exc)
                warnings.append(f"在线模型增强失败，已使用确定性方案回退：{type(exc).__name__}")
                status = "degraded"
        if "pii_redacted" in state.get("guardrail_flags", []):
            warnings.append("输入中的邮箱、手机号或身份证号已在安全检查阶段脱敏")
        return {
            "proposal_markdown": proposal,
            "warnings": warnings,
            "status": status,
            "visited_nodes": ["compose"],
        }

    @staticmethod
    def _compose_deterministic(state: AgentState, request: SolutionRequest) -> str:
        brief = request.brief
        model = ModelRecommendation.model_validate(state["model_recommendation"])
        readiness = ReadinessResult.model_validate(state["readiness"])
        tco = TCOResult.model_validate(state["tco"])
        poc = POCPlan.model_validate(state["poc_plan"])
        concise = request.prompt_variant == "concise"

        lines = [
            f"# {brief.customer_name}｜AI 售前解决方案建议书",
            "",
            (
                "> 本方案由本地 Agent 基于结构化需求、知识检索和确定性工具生成。"
                "价格均为输入假设，需在采购前复核。"
            ),
            "",
            "## 1. 执行摘要与价值假设",
            "",
            f"- 目标场景：{brief.scenario}",
            (
                "- 业务价值："
                + (
                    "；".join(brief.expected_outcomes)
                    or "在 Discovery 中量化收入、效率、风险或体验基线"
                )
            ),
            "- 建议路径：以 4 周 POC 验证质量、时延、成本与安全，再按门槛决定是否规模化。",
            f"- 当前成熟度：{readiness.maturity}（{readiness.score}/100）。",
            "",
            "## 2. 已知需求、假设与待确认项",
            "",
            *[f"- {item}" for item in state["requirement_summary"]],
            "",
            "## 3. 目标架构",
            "",
            f"- 数据流：{state['architecture']['data_flow']}",
            "- 分层：体验层 → 控制层 → Agent 编排层 → 知识/工具/模型层 → 可观测与治理层。",
            (
                "- 关键原则：确定性流程负责边界和计算，模型负责非确定性理解与表达；"
                "所有高风险动作必须可审计、可审批、可回退。"
            ),
            "",
            "## 4. RAG 与知识工程",
            "",
            "- 当前 Demo：BM25-like 稀疏检索 + 哈希向量语义召回 + 特征重排 + 来源引用。",
            (
                "- 量产建议：替换为经领域评测的 Embedding，配置切块实验、元数据过滤、"
                "混合检索、Cross-Encoder Re-rank 与拒答阈值。"
            ),
            "- 数据治理：定义内容 Owner、版本、有效期、访问级别、删除流程与离线黄金集。",
            "",
            "## 5. 模型选型与路由",
            "",
            f"- 主策略：{model.primary_profile}",
            f"- 回退：{model.fallback_profile}",
            f"- 部署：{model.deployment}",
            *([] if concise else [f"- 依据：{reason}" for reason in model.reasoning]),
            "",
            "## 6. TCO 与性能假设",
            "",
            (
                f"- 预计月请求：{brief.queries_per_day * 30:,}；"
                f"模型月成本：{tco.monthly_model_cost:,.2f} {tco.currency}。"
            ),
            (
                f"- 平台与运维月成本：{tco.monthly_platform_cost:,.2f} {tco.currency}；"
                f"月总成本：{tco.monthly_total:,.2f} {tco.currency}。"
            ),
            (
                f"- 单请求完全分摊成本：{tco.cost_per_request:.4f} {tco.currency}；"
                f"{tco.months} 个月合计：{tco.period_total:,.2f} {tco.currency}。"
            ),
            (
                "- 优化顺序：缩短无效上下文 → 缓存稳定前缀/结果 → 小模型路由 → "
                "批处理 → 推理服务与并发调优。"
            ),
            "",
            "## 7. POC 计划与量化验收",
            "",
            *[f"- {item}" for item in poc.acceptance_criteria],
            "",
            *([] if concise else [f"- {item}" for item in poc.timeline]),
            "",
            "## 8. 安全、合规与稳定性",
            "",
            "- 输入：长度限制、提示注入检测、PII 脱敏；身份与租户上下文必须由可信服务注入。",
            "- 工具：白名单、强类型参数、最小权限、幂等、超时、审批与不可抵赖审计。",
            "- 输出：依据检查、敏感信息扫描、合规话术过滤和高风险场景人工复核。",
            "- 稳定性：超时、重试预算、熔断、模型回退、降级模板、限流与容量压测。",
            "",
            "## 9. 风险、责任人与缓解措施",
            "",
            *[
                f"- **{risk['risk']}**：{risk['mitigation']}（Owner：{risk['owner']}）"
                for risk in state["risks"]
            ],
            "",
            "## 10. 证据来源",
            "",
        ]
        if state.get("sources"):
            lines.extend(
                (
                    f"- [{index}] `{source['source']}` / {source['heading']}"
                    f"（检索分 {source['score']:.3f}）：{source['excerpt']}"
                )
                for index, source in enumerate(state["sources"], start=1)
            )
        else:
            lines.append("- 本地知识库为空；当前仅使用结构化模板，量产前必须接入可追溯来源。")
        lines.extend(
            [
                "",
                "## 11. 售前下一步",
                "",
                (
                    "1. 组织 60–90 分钟 Discovery Workshop，确认 Sponsor、用户旅程、"
                    "数据边界与成功指标。"
                ),
                "2. 让业务、安全、数据和平台负责人签字确认 POC 范围、责任矩阵与退出标准。",
                "3. 用真实代表性样本运行基线与 A/B，形成质量—时延—成本三角数据后再承诺量产方案。",
            ]
        )
        return "\n".join(lines)

    async def run(self, request: SolutionRequest) -> SolutionResponse:
        trace_id = uuid.uuid4().hex
        started = time.perf_counter()
        state: AgentState = {
            "trace_id": trace_id,
            "request": request.model_dump(mode="json"),
            "warnings": [],
            "visited_nodes": [],
        }
        result: AgentState = await self.graph.ainvoke(state)
        elapsed_ms = round((time.perf_counter() - started) * 1_000, 2)
        status = result.get("status", "degraded")
        provider = self.llm.provider
        REQUESTS.labels(status=status, provider=provider).inc()
        LATENCY.labels(provider=provider).observe(elapsed_ms / 1_000)

        recorder = TraceRecorder(
            trace_id,
            self.settings.trace_dir,
            self.settings.trace_enabled,
            self.settings.trace_include_content,
        )
        for node in result.get("visited_nodes", []):
            recorder.event(node, status=status, provider=provider)
        recorder.event(
            "completed", latency_ms=elapsed_ms, source_count=len(result.get("sources", []))
        )
        recorder.flush()

        logger.info(
            "solution generated status=%s latency_ms=%s",
            status,
            elapsed_ms,
            extra={"trace_id": trace_id},
        )
        return SolutionResponse(
            trace_id=trace_id,
            status=status,
            mode=provider,
            requirement_summary=result.get("requirement_summary", []),
            architecture=result.get("architecture", {}),
            model_recommendation=(
                ModelRecommendation.model_validate(result["model_recommendation"])
                if result.get("model_recommendation")
                else None
            ),
            retrieved_sources=[
                SourceCitation.model_validate(item) for item in result.get("sources", [])
            ],
            tco=TCOResult.model_validate(result["tco"]) if result.get("tco") else None,
            poc_plan=POCPlan.model_validate(result["poc_plan"]) if result.get("poc_plan") else None,
            risks=result.get("risks", []),
            readiness=(
                ReadinessResult.model_validate(result["readiness"])
                if result.get("readiness")
                else None
            ),
            proposal_markdown=result.get("proposal_markdown", "未生成方案"),
            warnings=result.get("warnings", []),
            metrics={
                "latency_ms": elapsed_ms,
                "retrieved_chunks": float(len(result.get("sources", []))),
            },
        )

    def graph_mermaid(self) -> str:
        """Return a compact textual diagram for API clients and technical demos."""

        return cast(str, self.graph.get_graph().draw_mermaid())

    def debug_state_schema(self) -> str:
        return json.dumps(AgentState.__annotations__, default=str, ensure_ascii=False, indent=2)
