# AI 售前解决方案 Agent

一个面向 AI 初学者、可在本地完整运行的企业 AI 售前方案项目。它把一段客户场景转成结构化需求、目标架构、RAG 设计、模型策略、TCO、POC 验收、安全风险与下一步行动，并保留来源引用和运行 Trace。

默认 `mock` 模式**不需要 API Key**，适合面试演示、学习和离线开发；配置后可使用 OpenAI Responses API，或通过可选 LiteLLM 适配多个模型供应商。

> 这个项目是学习型参考实现，不是对模型价格、合规认证或量产 SLA 的承诺。TCO 使用调用方显式输入的价格假设。

## 为什么做这个项目

目标岗位要求不仅是“会调模型”，还要把客户的模糊问题变成可落地、可验证、可运营的 AI Native 方案。对应能力包括：

- 客户成功与业务场景洞察：从业务结果、用户旅程、基线和决策链开始。
- 端到端方案架构：覆盖模型、RAG、Agent、工具、MCP、安全、稳定性、成本和运维。
- POC 与 Benchmark：定义测试集、量化阈值、A/B、退出标准和 Go/No-Go 决策。
- 模型技术体系：展示多模型路由、SFT/LoRA/RLHF/DPO 的选型边界，以及质量—时延—成本权衡。
- RAG 与 Agent 工程：实现混合检索、重排、引用、LangGraph 状态机和 Tool Calling。
- LLMOps：Trace、Prometheus 指标、离线评测、CI 回归、降级和风险登记。
- 售前基本功：Discovery、价值假设、TCO/ROI、异议处理、Demo 叙事、RACI、安全问卷和量产移交。

详细的逐项岗位映射见 [docs/JOB_REQUIREMENTS_MAPPING.md](docs/JOB_REQUIREMENTS_MAPPING.md)，完整技术说明见 [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)。

## 已实现功能

1. **LangGraph 方案工作流**：安全检查 → Discovery → 混合检索 → 三类工具调用 → 架构 → POC/风险 → 提案。
2. **本地混合 RAG**：BM25-like 稀疏召回 + 哈希向量语义召回 + 特征重排 + 来源引用；无模型下载。
3. **透明工具调用**：TCO 计算、AI 成熟度评估、模型策略选择均有 Pydantic JSON Schema。
4. **MCP Server**：通过官方 Python SDK 暴露四个工具和一个 Discovery Prompt，可供 MCP Host 复用。
5. **多模型适配**：`mock`、OpenAI Responses API 和可选 LiteLLM；模型失败时回退确定性方案。
6. **FastAPI + Web UI**：本地表单生成完整中文方案；自动提供 OpenAPI 文档。
7. **安全与治理**：输入长度、提示注入检测、PII 脱敏、强类型参数、敏感 Trace 默认关闭。
8. **LLMOps**：每次运行生成 Trace ID 和 JSONL 节点记录，暴露 Prometheus 指标。
9. **Eval 与 A/B**：四类代表性用例，对 `concise` / `detailed` 版本比较通过率、章节覆盖、延迟和长度。
10. **工程化交付**：pytest、Ruff、Docker、Compose、GitHub Actions、环境配置和售前模板。

## 架构

```mermaid
flowchart LR
    U["客户/售前顾问"] --> UI["Web UI / REST API / CLI"]
    UI --> G["输入 Guardrail"]
    G -->|安全| D["Discovery 节点"]
    G -->|风险请求| B["安全拦截"]
    D --> R["Hybrid RAG"]
    R --> T["Tool Calling"]
    T --> A["架构设计"]
    A --> P["POC 与风险"]
    P --> C["确定性提案"]
    C --> L["可选 LLM 增强"]
    L --> O["方案 + 引用 + TCO + Trace"]

    R --> K["Markdown 知识库"]
    T --> TC["TCO"]
    T --> RE["Readiness"]
    T --> MR["Model Route"]
    TC -. MCP .-> H["外部 Agent Host"]
    RE -. MCP .-> H
    MR -. MCP .-> H
    O --> M["Prometheus / JSONL / Eval"]
```

### 为什么选择这些技术

| 技术 | 在项目中的作用 | 展示的能力 |
|---|---|---|
| Python 3.11+ / Pydantic v2 | 类型、配置、输入输出契约 | AI 应用工程化、强类型 Tool Schema |
| LangGraph | 显式状态、条件路由和节点编排 | 可控 Agent、错误隔离、可演进工作流 |
| FastAPI | REST、OpenAPI、本地 Web 服务 | 后端工程、集成与 Demo 能力 |
| OpenAI Responses API | 可选在线模型增强 | 当前 API 形态、模型调用与回退 |
| LiteLLM（可选） | 多供应商适配 | Qwen/Claude/Gemini/OpenAI 等候选的统一接入思路 |
| MCP Python SDK | 工具与 Prompt 标准化暴露 | MCP Server、跨 Host 复用 |
| Hybrid RAG | 本地稀疏/语义召回和重排 | Embedding、Re-rank、引用与检索评测 |
| Prometheus + JSONL | 指标和节点 Trace | LLMOps、隐私友好的可观测性 |
| pytest / Ruff / GitHub Actions | 自动回归与质量门禁 | 可维护性、CI 和评测驱动迭代 |
| Docker / Compose | 一致运行环境 | 交付、部署与本地 POC |

LangGraph 当前官方文档将 `StateGraph` 定义为节点读写共享状态、编译后执行的图；MCP 官方 Python SDK 支持工具、资源、Prompt 及 stdio/Streamable HTTP 等传输。本项目分别采用这两种稳定抽象。OpenAI 在线模式按官方建议使用 Responses API，并把代表性评测、工具边界和回退写进工程流程：

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/)
- [OpenAI model guidance](https://developers.openai.com/api/docs/guides/latest-model)

## 5 分钟本地运行

### 方式一：uv（推荐）

```bash
git clone https://github.com/6qrp66vfwg-a11y/Agent-project-for-AI-beginners.git
cd Agent-project-for-AI-beginners
uv sync --extra dev
uv run presales-agent demo
```

启动 Web UI：

```bash
cp .env.example .env
uv run presales-agent serve
```

浏览器访问：

- Web UI：<http://127.0.0.1:8000>
- OpenAPI：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/healthz>
- Prometheus：<http://127.0.0.1:8000/metrics>

### 方式二：Docker

```bash
docker compose up --build
```

### 不安装 dev 依赖

```bash
uv sync
uv run presales-agent demo
```

## 使用在线模型

默认配置：

```dotenv
LLM_PROVIDER=mock
```

切换 OpenAI Responses API：

```dotenv
LLM_PROVIDER=openai
MODEL_NAME=gpt-5.6-terra
OPENAI_API_KEY=your-key
```

安装并切换 LiteLLM：

```bash
uv sync --extra multi-provider
```

```dotenv
LLM_PROVIDER=litellm
MODEL_NAME=your-provider/your-model
```

模型名、权限、价格和数据处理条款会变化；生产选型前应查供应商官方文档，并用本项目的代表性 Eval 比较实际任务，而不是照抄默认值。

## API 示例

```bash
curl -X POST http://127.0.0.1:8000/api/v1/solution \
  -H 'Content-Type: application/json' \
  -d '{
    "brief": {
      "customer_name": "示例制造",
      "industry": "制造",
      "scenario": "维修手册问答与工单建议",
      "expected_outcomes": ["减少平均维修时间"],
      "requirements": ["私有化部署", "答案带引用", "只读工具"],
      "queries_per_day": 4000,
      "monthly_budget": 30000
    }
  }'
```

主要端点：

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/healthz` / `/readyz` | 存活与知识库就绪检查 |
| GET | `/api/v1/capabilities` | 模式、模型、工具 Schema 和工作流图 |
| POST | `/api/v1/solution` | 生成完整售前方案 |
| POST | `/api/v1/chat` | 用最少字段快速生成方案 |
| POST | `/api/v1/tools/tco` | 独立调用透明 TCO 工具 |
| POST | `/api/v1/tools/readiness` | 独立调用成熟度评估 |
| GET | `/metrics` | Prometheus 指标 |

## MCP Server

stdio 模式：

```bash
uv run presales-mcp
```

暴露能力：

- `calculate_solution_tco`
- `assess_ai_readiness`
- `recommend_model_route`
- `search_presales_knowledge`
- `discovery_workshop_prompt`

一个通用 MCP Host 配置示意：

```json
{
  "mcpServers": {
    "ai-presales": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/repo", "run", "presales-mcp"]
    }
  }
}
```

量产时需要在 MCP 外层补充认证、租户隔离、网络策略、限流和审批；本地 stdio Demo 不等于生产安全边界。

## 评测、测试与 A/B

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run presales-agent eval --output artifacts/eval-local.json
```

评测集包含零售、制造、金融和提示注入场景。报告对两个版本输出：

- 安全拦截是否正确；
- 必需方案章节覆盖率；
- 是否带检索来源；
- 端到端延迟；
- 输出字符数。

这些是工程回归指标，不替代专家评审。生产评测还应加入检索 Recall@K、引用正确率、任务成功率、工具成功率、人工盲评、红队、安全越权率和单位成功任务成本。

## 可观测性与隐私

每次运行返回 `trace_id`，本地 Trace 写入 `artifacts/traces/<trace_id>.jsonl`。默认 `TRACE_INCLUDE_CONTENT=false`，只记录节点名、状态、耗时和来源数量，不记录客户原文。Prometheus 提供请求数、端到端延迟和检索结果数。

生产环境建议把 Trace 接入企业批准的平台，增加模型/Prompt/知识版本、Token、工具错误、用户反馈、SLO 告警和成本预算，同时执行数据保留与删除策略。

## 项目结构

```text
.
├── src/presales_agent/
│   ├── workflow.py        # LangGraph 主流程
│   ├── retrieval.py       # 混合 RAG 与重排
│   ├── tools.py           # TCO/Readiness/模型策略工具
│   ├── mcp_server.py      # MCP 工具与 Prompt
│   ├── llm.py             # mock/OpenAI/LiteLLM 适配器
│   ├── guardrails.py      # 输入安全与 PII 脱敏
│   ├── observability.py   # JSONL Trace 与 Prometheus
│   ├── api.py             # FastAPI
│   ├── evaluation.py      # 离线回归与 A/B
│   └── static/index.html  # 无前端构建依赖的 Web UI
├── knowledge/             # 可追溯本地售前知识库
├── evals/cases.json       # 代表性评测用例
├── tests/                 # 单元与端到端测试
├── docs/templates/        # Discovery/POC/安全/提案模板
├── TECHNICAL_DOCUMENTATION.md
├── Dockerfile
└── .github/workflows/ci.yml
```

## 已知边界与量产 Roadmap

- 本地哈希向量是“无需下载”的教学实现；量产需用真实 Embedding、向量库和 Cross-Encoder，并用黄金集选择。
- 注入检测是规则基线；量产需叠加内容分类、权限系统、间接注入隔离、输出 DLP 与人工审批。
- Demo 使用进程内知识索引且无持久会话；量产需增加租户、身份、对话状态、缓存、队列和弹性伸缩。
- 默认价格是示例输入；任何采购建议都应重新获取实时官方报价并做敏感性分析。
- 模型增强只追加补充建议，核心提案由确定性流程生成，因此在线模型故障不会让整个 Demo 失败。

## License

MIT
