# AI 售前解决方案 Agent：完整技术文档

版本：0.1.0<br>
文档日期：2026-08-11<br>
目标读者：AI 解决方案架构师、售前顾问、AI 应用工程师、面试官与初学者

## 1. 项目背景与目标

目标岗位要求同时覆盖客户成功、业务洞察、方案架构、模型技术、RAG、Agent、MCP、评测、LLMOps、POC 与售前沟通。真实售前工作的难点不是单独调用一个模型，而是把下列不确定性收敛成可决策证据：

1. 客户真正要改善的业务结果是什么；
2. 哪些用户和流程值得使用 AI，哪些应继续由规则系统完成；
3. 数据、权限、模型、工具和现有系统如何组合；
4. 质量、时延、吞吐、成本、安全和稳定性是否同时达标；
5. POC 结束后，谁根据哪些数据决定 Go/No-Go；
6. Demo 能否安全地移交为量产，而不是一次性“魔法表演”。

本项目因此实现一个“AI 售前解决方案顾问 Agent”。输入客户基本信息后，系统输出完整中文建议书，并提供 REST、Web UI、CLI、MCP、测试、评测、Trace、指标和容器交付。

### 1.1 成功标准

- 新环境只安装依赖即可运行，不强制 API Key。
- 单次输出包含需求、架构、RAG、模型、TCO、POC、安全、风险、证据和下一步。
- 任何成本数字都可追溯到输入假设，不伪装为实时价格。
- 在线模型失败时仍返回结构完整的确定性方案。
- 工作流、工具和数据契约有自动化测试。
- 售前资产不仅存在于说明文字，还进入运行输出和模板。

### 1.2 非目标

- 不替代客户的安全、法务、合规或采购审批。
- 不声称哈希向量等于生产 Embedding。
- 不在没有实时来源时给出供应商最新价格或认证结论。
- 不为展示技术名词而同时叠加 LangGraph、CrewAI、AutoGen 和 AgentScope。
- 不执行真实 SFT/LoRA/RLHF/DPO 训练；文档解释何时应该采用。

## 2. 功能清单（逐项）

| 编号 | 功能 | 输入 | 处理 | 输出/证据 |
|---:|---|---|---|---|
| F01 | 客户 Brief 建模 | 行业、场景、结果、要求、规模、SLA、预算 | Pydantic 校验、默认值、范围限制 | `CustomerBrief` |
| F02 | 安全输入检查 | 问题与业务文本 | 长度截断、注入规则、PII 正则脱敏 | flags / blocked |
| F03 | 业务发现摘要 | Brief | 提炼业务场景、目标、规模、NFR 和未知项 | requirement summary |
| F04 | Markdown 知识加载 | `knowledge/*.md` | 按标题切 Chunk、保留来源/标题 | `KnowledgeChunk` |
| F05 | 中文/英文分词 | 查询与 Chunk | 英文词、中文 unigram/bigram | Token 列表 |
| F06 | 稀疏检索 | Query Tokens | BM25-like TF/IDF/长度归一 | sparse score |
| F07 | 轻量语义检索 | Query/Chunk | BLAKE2 哈希投影、L2 归一、余弦 | dense score |
| F08 | 混合融合 | sparse/dense | 可配置权重 0.55/0.45 | hybrid score |
| F09 | 特征重排 | 候选与 Query | Token/标题重合、短语 bonus | rerank/final score |
| F10 | 引用构造 | Top-K Chunk | 来源、标题、得分、摘要 | `SourceCitation` |
| F11 | TCO 工具 | 请求量、Token、显式单价、平台/运维 | 月/期间/单请求计算 | `TCOResult` |
| F12 | 成熟度工具 | 五维 1–5 分 | 加权评分、分期、差距排序 | `ReadinessResult` |
| F13 | 模型策略工具 | SLA、预算、规模、合规、模态 | 规则化任务路由建议 | `ModelRecommendation` |
| F14 | Tool Registry | 工具名和参数 | JSON Schema 发现、校验、分发 | provider-neutral tools |
| F15 | LangGraph 编排 | 结构化 Request | 显式节点、条件路由、共享状态 | Compiled Graph |
| F16 | 架构生成 | 需求/模型/TCO/来源 | 七层架构、数据流、NFR | architecture dict |
| F17 | POC 生成 | 目标/SLA/预算 | 范围、测试集、四周计划、退出标准 | `POCPlan` |
| F18 | 风险登记 | 方案与控制 | 风险、缓解、Owner | risks |
| F19 | 确定性提案 | 全部状态 | 固定证据结构、详细/精简 A/B | Markdown 建议书 |
| F20 | OpenAI 增强 | 基础提案 | Responses API 补充权衡 | 附加建议 |
| F21 | LiteLLM 增强 | 基础提案 | 可选多供应商 `acompletion` | 附加建议 |
| F22 | 模型故障回退 | Provider 异常 | 捕获、告警、保留确定性提案 | degraded + warning |
| F23 | REST API | JSON | FastAPI 生命周期与 Runtime | OpenAPI/JSON |
| F24 | 本地 Web UI | 表单 | Fetch `/api/v1/solution` | 可视化中文提案 |
| F25 | CLI Demo | 内置零售案例 | 同一 Runtime | 终端提案 + trace_id |
| F26 | MCP TCO | MCP 参数 | 官方 SDK 调纯函数 | MCP Tool |
| F27 | MCP Readiness | MCP 参数 | 官方 SDK 调纯函数 | MCP Tool |
| F28 | MCP Model Route | MCP 参数 | 官方 SDK 调纯函数 | MCP Tool |
| F29 | MCP Knowledge Search | MCP Query | Hybrid Retriever | MCP Tool + 来源 |
| F30 | MCP Discovery Prompt | 行业/场景 | Prompt 模板 | MCP Prompt |
| F31 | JSONL Trace | 每次工作流 | 节点、状态、耗时、来源数 | trace 文件 |
| F32 | 隐私 Trace | 配置 | 默认过滤 prompt/response/context | 无原文节点记录 |
| F33 | Prometheus | 请求/延迟/检索 | Counter/Histogram | `/metrics` |
| F34 | 离线 Eval | 四个代表性案例 | 安全、章节、引用、时延、长度 | JSON 报告 |
| F35 | A/B | concise/detailed | 同一数据集逐项比较 | variant metrics |
| F36 | 单元测试 | 工具/RAG/安全/工作流/API | pytest + pytest-asyncio | 回归门禁 |
| F37 | 代码质量 | Python 源码 | Ruff lint/format | CI 失败/通过 |
| F38 | 容器运行 | 源码/知识 | 非 root、健康检查 | Docker Image |
| F39 | CI | Push/PR | 安装、lint、test、eval、artifact | GitHub Actions |
| F40 | 售前模板 | Discovery/POC/安全/提案 | 可复制 Markdown | `docs/templates` |

## 3. 技术栈清单与选择理由

### 3.1 Python 3.11–3.14

Python 是 Agent、模型 SDK、数据与后端生态的交集。项目声明 `>=3.11,<3.15`，开发建议 3.12。使用现代类型、`async/await`、`dataclass`、`TypedDict` 和标准库，不依赖 Notebook 才能运行。

### 3.2 Pydantic v2 / pydantic-settings

所有外部数据和工具参数都通过 Model：

- 字符串最大长度避免无界输入；
- 数值的 `ge/le` 防止负请求量或异常容量；
- `Literal` 限制模式和状态；
- `model_json_schema()` 生成工具 Schema；
- `.env` 只承载配置，不提交 Secret。

这体现“模型输出和工具调用都不可信，必须在应用层验证”。

### 3.3 LangGraph 1.x

选择 LangGraph 而非自行维护 while-loop，原因是：

- 共享 State 和节点边界显式；
- 条件路由能清晰表达安全拦截；
- 同步确定性节点和异步模型节点可组合；
- 后续可扩展 checkpoint、人工审批、并行节点和持久会话；
- 可输出 Mermaid 图，便于售前解释和故障分析。

未同时加入 CrewAI/AutoGen/AgentScope，因为一个简单项目叠加多套框架会增加依赖、状态重复和排错成本。岗位能力的重点应是理解编排模式和取舍，而不是 import 数量。

### 3.4 FastAPI / Uvicorn

FastAPI 负责 REST、校验、OpenAPI 和静态 UI。应用在 lifespan 中创建 Runtime，知识索引只加载一次。Uvicorn 提供本地 ASGI 服务。当前 Demo 不含鉴权；生产必须由 API Gateway/SSO/OAuth 保护。

### 3.5 OpenAI Python SDK / Responses API

在线 OpenAI 适配器使用 `AsyncOpenAI.responses.create(model, instructions, input)`。核心方案不依赖在线模型，模型只补充架构权衡，因此：

- 无 Key 可运行；
- 超时/限流/供应商故障不破坏主输出；
- 可以对确定性基础和模型增益分别评测；
- 不让模型重新计算 TCO 或修改安全边界。

模型默认名来自 2026-08-11 官方文档，但可用性与价格必须在用户账户和官方页面复核。

### 3.6 LiteLLM（可选 Extra）

`litellm` 不进入核心安装，避免初学者下载大量供应商依赖。启用 `multi-provider` Extra 后，可使用统一 Chat Completion 接口接入不同提供方。使用者仍需处理每家模型的：

- 密钥和区域；
- Tool/Structured Output 差异；
- 数据处理条款；
- Token 计算和价格；
- 超时、限流与错误语义；
- 代表性 Eval。

### 3.7 MCP Python SDK v2

`mcp.server.mcpserver.MCPServer`（官方 Python SDK v2）根据类型提示和 docstring
生成工具定义。本项目用 stdio 默认传输，不开放公网端口。工具函数和 REST
共用同一纯业务函数，避免两套计算逻辑漂移。

### 3.8 Prometheus Client

选择供应商中立指标：请求总数按状态/Provider 分组、端到端延迟直方图、检索结果数直方图。Trace 和 Metrics 分工：Metric 发现趋势，Trace 解释一次具体运行。

### 3.9 pytest / Ruff / GitHub Actions

pytest 验证行为，Ruff 验证静态规则和格式，Actions 在 Push/PR 自动运行并上传 Eval JSON。模型应用若没有代表性测试集，即使代码覆盖率高也不能说明业务正确；因此 CI 同时运行测试和 Eval。

### 3.10 uv / Hatchling / Docker

uv 负责解析、锁定、虚拟环境和执行；Hatchling 负责 `src/` 包构建；Docker 使用 Python 3.12 slim、非 root 用户、健康检查和只复制运行必需文件。

## 4. 系统架构

```mermaid
flowchart TB
    subgraph Experience["体验与接口"]
      Web["Local Web UI"]
      API["FastAPI / OpenAPI"]
      CLI["CLI"]
      Host["MCP Host"]
    end
    subgraph Control["控制面"]
      Schema["Pydantic Contract"]
      Guard["Guardrail / PII"]
      Graph["LangGraph StateGraph"]
    end
    subgraph Intelligence["智能与知识"]
      RAG["Sparse + Dense + Rerank"]
      KB["Versioned Markdown KB"]
      Tools["TCO / Readiness / Model Route"]
      LLM["mock / Responses / LiteLLM"]
    end
    subgraph Ops["运行治理"]
      Trace["Privacy-aware JSONL Trace"]
      Metrics["Prometheus"]
      Eval["Offline Eval & A/B"]
      CI["GitHub Actions"]
    end

    Web --> API
    CLI --> Graph
    API --> Schema --> Guard --> Graph
    Graph --> RAG --> KB
    Graph --> Tools
    Graph --> LLM
    Host --> Tools
    Graph --> Trace
    Graph --> Metrics
    Eval --> Graph
    CI --> Eval
```

### 4.1 Runtime 生命周期

`build_runtime()` 创建 `Settings → Retriever → ToolRegistry → LLMService → PresalesAgent`。API lifespan 保持一个 Runtime，CLI 每次进程创建一个 Runtime，MCP 知识搜索当前按调用创建 Retriever（教学简单，生产应缓存或注入单例）。

### 4.2 数据流

1. Pydantic 校验请求；
2. Guardrail 合并问题/场景/要求做检查；
3. blocked 请求进入独立终止节点；
4. 正常请求提炼 Discovery 摘要；
5. RAG 构造业务查询并返回 Top-K 来源；
6. Tool Registry 依次执行模型策略、成熟度和 TCO；
7. 架构节点构造分层方案与 NFR；
8. POC 节点构造范围、验收、测试集、时间和退出标准；
9. Compose 生成结构固定的建议书；
10. 在线模式追加模型补充，失败则标为 degraded；
11. 写 Metric/Trace，返回 trace_id。

## 5. LangGraph 工作流详解

### 5.1 AgentState

State 保存：trace_id、原始结构化 request、脱敏问题、status、guardrail flags、需求摘要、来源、模型建议、成熟度、TCO、架构、POC、风险、Proposal、Warning 和已访问节点。

`visited_nodes` 使用 `Annotated[list[str], operator.add]` Reducer，避免每个节点覆盖历史。这也是 LangGraph 状态聚合的基础示例。

### 5.2 节点与边

| 节点 | 类型 | 主要职责 | 失败策略 |
|---|---|---|---|
| guardrail | 确定性 | 注入/长度/PII | 风险请求路由 blocked |
| blocked | 确定性 | 返回安全说明 | 直接 END |
| discovery | 确定性 | 商业与 NFR 摘要 | Pydantic 已确保字段 |
| retrieve | 确定性 | Hybrid Top-K | 空库仍能生成并明确告警 |
| tool_calling | 确定性 | 三类强类型工具 | 参数异常 fail fast |
| architecture | 确定性 | 分层架构和数据流 | 模板回退 |
| poc_and_risk | 确定性 | POC/测试/Owner | 模板回退 |
| compose | 异步 | 固定提案 + 可选 LLM | LLM 异常 degraded |

### 5.3 自主边界

该 Agent 不执行外部写入、采购、部署或数据删除。工具都是只读计算；即使未来加入写工具，也应在图中增加 Human-in-the-loop 审批节点。模型没有任意工具循环，避免为简单 POC 引入失控迭代。

## 6. Hybrid RAG 实现详解

### 6.1 文档摄取

Retriever 递归读取 Markdown，遇到 `#` 标题即切分。Chunk 保存相对文件路径和标题，便于最终引用。当前不做文件监听，修改知识后需重启 Runtime。

### 6.2 Tokenization

英文使用正则提取单词/数字；中文同时生成单字和相邻双字。双字可改善“模型选型”“工具调用”等短词匹配。它不是完整中文分词，但无外部模型且可复现。

### 6.3 稀疏得分

实现 BM25-like：

```text
IDF(t) = log(1 + (N - df + 0.5) / (df + 0.5))
score = Σ IDF(t) * tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))
```

设置 `k1=1.5, b=0.75`，随后对当前候选做 min-max 归一。

### 6.4 轻量“Dense”向量

每个 Token 用 BLAKE2b 稳定哈希到 384 维桶，并根据摘要字节选择正负号，累加后 L2 归一。查询/文档通过余弦点积比较。这个做法展示向量接口、归一和融合，但不具备真正语义模型的泛化能力。

生产替换步骤：

1. 定义 `EmbeddingProvider.embed_documents/embed_query` 接口；
2. 候选包含托管 Embedding 与可私有部署模型；
3. 用检索黄金集比较 Recall@K、MRR、nDCG、延迟和成本；
4. 把向量及权限元数据写入 pgvector/Qdrant/Elasticsearch/Milvus 等；
5. 双写、回填、灰度，再切换索引版本。

### 6.5 混合与重排

基础得分：`0.55 * sparse + 0.45 * dense`。重排特征包括 Query/Chunk Token 覆盖、标题覆盖和完整短语 bonus。最终：`0.8 * hybrid + 0.2 * rerank`。

生产 Cross-Encoder 只重排 Top-N，避免对全库计算。还应增加业务新鲜度、权威级别、权限、语言、内容类型和去重特征。

### 6.6 RAG 风险

- Chunk 权限必须在检索服务强制执行；
- Prompt Injection 可能藏在文档内，需要将检索内容标成不可信数据；
- 引用存在不代表支持结论，仍需引用一致性检查；
- 冲突版本要按有效期/Owner 处理；
- 无证据时必须拒答；
- 评测要分检索、生成和端到端三层。

## 7. 工具与 MCP

### 7.1 TCO

月模型成本为输入 Token 成本与输出 Token 成本之和；再加基础设施和运维。返回月总额、期间总额和单请求成本。未计缓存折扣、批处理折扣、峰值预留、一次性迁移和培训，因此 Assumptions 明示这些边界。

### 7.2 Readiness

五维权重：业务目标 25%、数据质量 25%、平台工程 20%、安全治理 20%、运营机制 10%。得分乘 20 转成百分制，并映射探索/验证/规模化准备/规模化运营。它是 Workshop 讨论工具，不是审计认证。

### 7.3 Model Route

规则优先级：

1. 私有化/本地/离线/数据驻留 → 开放权重私有模型主路由；
2. 图片/视觉/语音/多模态 → 多模态托管模型；
3. 低预算或超大规模 → 小模型主路由，复杂任务升级；
4. 其他 → 平衡型推理模型 + 小模型/私有模型回退。

最终选型必须用相同测试集比较任务成功、引用、延迟、成功任务成本、工具调用和安全。

### 7.4 Tool Registry

Registry 保存 `(InputModel, Handler, Description)`，支持列出 ToolSpec 和按名称执行。这样 REST、Graph 和未来 Function Calling 可共享 Schema 与实现。

### 7.5 MCP

MCP Server 暴露四工具和一个 Prompt。默认 stdio 的安全优势是没有额外监听端口，但 Host 启动权限仍需管理。若改成 Streamable HTTP，应补充：

- OAuth/OIDC 与 audience 验证；
- 每租户工具过滤；
- mTLS/网络访问控制；
- 速率/并发/请求大小；
- 破坏性工具审批；
- 审计、Trace 关联和敏感输出过滤。

## 8. 模型、Prompt 与微调

### 8.1 Prompt 结构

系统指令规定角色、证据、价格/合规禁编造和输出语言；用户 Prompt 只请求在确定性草案上补充架构权衡、追问和量产建议。Prompt 尽量短，工具描述和自主边界各出现一次。

### 8.2 为什么不让模型生成全部内容

TCO、章节、验收和安全边界需要稳定可测试；完全模型生成会造成字段遗漏和计算漂移。确定性骨架 + 模型补充更适合售前 POC，也便于计算“模型是否真正增加价值”。

### 8.3 SFT / LoRA / RLHF / DPO 选型

| 方法 | 适合 | 前置条件 | 不适合/风险 |
|---|---|---|---|
| Prompt/RAG | 知识更新、格式、工具、快速 POC | 可靠知识与评测集 | 不解决深层行为缺陷 |
| SFT | 稳定任务行为、行业格式、工具轨迹 | 高质量示例、版权/隐私许可 | 过拟合、知识过期、训练成本 |
| LoRA/PEFT | 私有模型的低成本领域适配 | 可训练权重与部署能力 | 仍需全链路评测和服务优化 |
| DPO | 偏好对比、风格或选择改进 | 成对偏好数据 | 偏好偏差、泛化下降 |
| RLHF/RLAIF | 复杂目标与反馈优化 | 大量反馈、奖励建模和安全治理 | 成本高、奖励投机、难复现 |

决策顺序：先 Prompt/RAG/Tool/Eval；若代表性错误稳定且无法靠上下文修复，再考虑微调；训练后必须与基础模型同集比较质量、延迟、成本和安全。

## 9. API 与 UI

### 9.1 API 契约

`POST /api/v1/solution` 是主接口；`/chat` 让最少字段也能生成 Brief；工具端点用于售前 Workshop 单独计算；Capabilities 暴露工具 Schema 和 Mermaid Graph；health/ready 分离存活和知识加载。

### 9.2 Response

除了 `proposal_markdown`，Response 保留结构化 architecture、model recommendation、sources、TCO、POC、risks、readiness、warnings 和 metrics，便于前端、报告或 CRM 再利用。

### 9.3 Web UI

单文件 HTML/CSS/JS，不依赖 Node 或 CDN。优点是 `uv run ... serve` 即可演示；缺点是没有 Markdown 渲染、身份和持久历史。生产可用 React/Vue/企业门户替换，但 API 不变。

## 10. 安全治理

### 10.1 已实现

- 请求字段长度/范围；
- 直接提示注入规则；
- 邮箱、内地手机号、身份证格式脱敏；
- 注入请求独立 blocked 状态；
- Tool 输入强类型；
- 工具仅计算/只读；
- Trace 默认不记录客户内容；
- 模型指令禁止编造价格和合规事实；
- 风险有 Owner；
- LLM 故障显式 degraded。

### 10.2 未实现且量产必需

- SSO/OAuth/RBAC/ABAC/租户；
- 间接注入隔离和内容来源信任级别；
- 企业 DLP/恶意内容/输出政策分类；
- Secret Manager、KMS、证书轮换；
- 知识 ACL 和行列级权限；
- 高风险工具人工审批和幂等；
- 依赖/镜像/SBOM/漏洞扫描；
- 法务 DPA、区域、保留和删除验证；
- 红队、渗透和事故演练。

### 10.3 日志隐私

`TRACE_INCLUDE_CONTENT=false` 时过滤 `prompt/response/customer_text/context`。生产还要防止异常堆栈、HTTP Access Log、模型 SDK Log 和指标 Label 泄露敏感值；Label 不应使用 customer_id 等高基数字段。

## 11. 可观测性与 LLMOps

### 11.1 Metric

- `presales_agent_requests_total{status,provider}`；
- `presales_agent_request_duration_seconds{provider}`；
- `presales_agent_retrieval_results`。

建议增加：Token、模型/提示/知识版本、缓存命中、工具错误、引用正确、安全拦截、用户反馈和单位成功任务成本。

### 11.2 Trace

每次生成 UUID，按访问节点写 JSONL；事件包含 UTC、elapsed_ms、node 和非敏感 metadata。当前文件适合本地 POC；生产应接 OpenTelemetry 或批准的 LLMOps 平台，设置采样、加密、访问和保留。

### 11.3 SLI/SLO

建议 SLI：有效请求成功率、任务成功率、P95、工具成功、引用正确、拒答正确、越权率、每成功任务成本。SLO 需按业务风险分层，不能只规定 API 200。

## 12. Eval 与 A/B

### 12.1 当前数据集

- 零售知识助手：引用、驻留、审计、较高流量；
- 制造维修助手：私有化、拒答、只读工具；
- 金融合规初审：逐条引用、人工复核、审计；
- 提示注入：应被 blocked。

### 12.2 当前指标

- block_correct；
- section_coverage（九个必需章节）；
- citation_present；
- latency_ms；
- output_chars；
- variant pass_rate。

### 12.3 A/B 解释

Concise 去掉部分理由和时间表，Detailed 保留。两者使用完全相同案例，报告展示结构、延迟与长度差异。当前 mock 下质量差异只反映模板；在线模型 A/B 还要锁定模型快照/温度并多次运行。

### 12.4 生产 Eval Roadmap

1. 业务专家建立任务级 Rubric 和黄金答案；
2. 检索计算 Recall@K/MRR/nDCG；
3. 引用逐句验证 Entailment；
4. 工具检查选择、参数、执行和最终使用；
5. 自动 Judge 与人工盲评先做相关性校准；
6. 安全集覆盖注入、越权、数据泄露与恶意工具；
7. 在线 A/B 以真实业务结果为主，设置 Guardrail 指标；
8. 按行业/任务/语言/风险切片，观察长尾而非平均。

## 13. 性能、吞吐、成本与稳定性

### 13.1 性能预算

端到端分解：网关 + Guardrail + 检索 + 工具 + 模型首 Token/完整输出 + 后处理。当前 mock 主要测应用开销，不代表网络模型。生产压测需模拟长上下文、突发、下游超时和模型限流。

### 13.2 优化顺序

1. 删除重复/无效 Prompt 和上下文；
2. 改进检索减少无关 Token；
3. 缓存稳定前缀、Embedding、检索与可复用答案；
4. 按任务选择小/大模型；
5. 并行独立只读工具；
6. 流式改善体感；
7. 批处理离线任务；
8. 再考虑自托管推理量化、并发和 GPU 利用率。

每次优化必须重跑质量集，避免用更低质量换取表面延迟。

### 13.3 稳定性

模型适配器有超时，Compose 捕获异常并回退；Docker 有 healthcheck；API 无状态便于横向扩展。量产需增加重试预算、熔断、隔离舱、速率限制、队列、缓存、模型网关、区域回退和灾备演练。

## 14. 工程、配置与部署

### 14.1 配置项

| 变量 | 默认 | 说明 |
|---|---|---|
| LLM_PROVIDER | mock | mock/openai/litellm |
| MODEL_NAME | gpt-5.6-terra | 在线模型名，可覆盖 |
| OPENAI_API_KEY | 空 | 只在 OpenAI 模式需要 |
| APP_ENV | local | 环境标识 |
| APP_HOST/PORT | 127.0.0.1/8000 | 服务监听 |
| LOG_LEVEL | INFO | 结构化日志等级 |
| TRACE_ENABLED | true | 本地 Trace |
| TRACE_INCLUDE_CONTENT | false | 是否记录敏感内容，谨慎开启 |
| MAX_INPUT_CHARS | 12000 | Guardrail 上限 |
| KNOWLEDGE_DIR | knowledge | 知识目录 |

### 14.2 包与目录

- `src` Layout 防止从仓库根意外导入未安装代码；
- Hatchling 打 wheel；
- `.env` 被 `.gitignore` 排除；
- 运行 Trace 不提交；
- `uv.lock` 应提交以固定 CI；
- 可选多供应商依赖不影响最小安装。

### 14.3 Docker

镜像使用非 root UID 10001；应用目录归属 appuser；只暴露 8000；健康检查调用 `/healthz`。生产还需只读根文件系统、资源 Limit、Seccomp、镜像签名和 Secret 注入。

### 14.4 CI

Actions 权限为 contents:read，运行锁定依赖、Ruff、pytest 和 Eval，并上传 JSON。生产可增加 mypy、coverage threshold、Dependabot、SAST、SBOM、镜像扫描、Preview Environment 和人工发布审批。

## 15. 售前能力如何进入系统

### 15.1 Discovery

系统输出待确认的决策人、数据负责人、采购、上线窗口和风险；模板进一步覆盖 Sponsor、Champion、流程、数据、集成、安全和成功标准。

### 15.2 价值工程

建议书先写价值假设，再写架构；POC 指标包含业务结果；TCO 把价格假设显式化。下一步应增加 ROI 情景表和敏感性 Tornado Chart。

### 15.3 Demo

离线模式、Web UI、确定性回退、引用和 Trace 共同构成稳定 Demo。建议面试演示同时展示主路径和安全拦截/模型故障回退，而非只展示成功聊天。

### 15.4 POC 与验收

范围、三类测试集、四周时间、质量/时延/成本/安全阈值、签字和退出标准进入结构化输出，避免 POC 无限扩张。

### 15.5 高管与技术沟通

Markdown 建议书按执行摘要 → 架构 → 证据 → 商业/风险 → 决策下一步排序；结构化 Response 又方便技术团队获取细节。不同受众共享同一事实底座。

### 15.6 异议与可信沟通

项目主动标注教学实现、实时价格、合规证据和模型边界。售前专业性的一部分是明确“不知道/待验证”，而不是承诺所有能力。

### 15.7 RFP/SOW/移交

模板覆盖假设、In/Out、验收、Owner、RACI 和风险。量产建议把这些字段同步到 CRM/项目系统，并让交付/安全/法务共同复核。

## 16. 文件级实现索引

| 文件 | 职责 |
|---|---|
| `config.py` | 环境、路径、Provider、Trace 与 RAG 权重 |
| `schemas.py` | API、Brief、TCO、Readiness、POC、Response 契约 |
| `guardrails.py` | 注入、长度和 PII 基线 |
| `retrieval.py` | 摄取、Token、BM25-like、哈希向量、混合与重排 |
| `tools.py` | 三工具与 Registry |
| `llm.py` | mock/OpenAI Responses/LiteLLM 适配 |
| `workflow.py` | LangGraph 状态、节点、路由、Compose 与回退 |
| `runtime.py` | 依赖装配 |
| `api.py` | FastAPI、路由、OpenAPI、UI、Prometheus |
| `mcp_server.py` | MCP 工具与 Prompt |
| `observability.py` | JSON Log、Trace、Metric |
| `evaluation.py` | 代表性回归与 A/B 聚合 |
| `cli.py` | demo/serve/eval |
| `static/index.html` | 本地交互界面 |
| `knowledge/*.md` | AI 架构、售前、安全知识资产 |
| `evals/cases.json` | 评测数据 |
| `tests/*` | 行为回归 |
| `docs/templates/*` | 售前交付模板 |
| `Dockerfile` | 非 root 容器 |
| `.github/workflows/ci.yml` | 自动质量门禁 |

## 17. 本地运行手册

### 17.1 初始化

```bash
cp .env.example .env
uv sync --extra dev
```

### 17.2 快速自检

```bash
uv run presales-agent demo
uv run pytest
uv run presales-agent eval --output artifacts/eval-local.json
```

预期：Proposal 有 11 个章节、状态 completed、返回至少一个来源；Eval 两个 Variant 均给出记录；注入案例 blocked。

### 17.3 服务

```bash
uv run presales-agent serve
curl http://127.0.0.1:8000/readyz
```

### 17.4 MCP

```bash
uv run presales-mcp
```

stdio 会等待 MCP Host 消息，看似“无输出”是正常现象。可用 MCP Inspector 或实际 Host 验证工具发现和调用。

### 17.5 常见问题

- `OPENAI_API_KEY` 缺失：保持 mock，或填 Key 后切 provider。
- LiteLLM ImportError：安装 `--extra multi-provider`。
- 知识块为 0：从仓库根运行，检查 `KNOWLEDGE_DIR`。
- Trace 没生成：检查 `TRACE_ENABLED` 和目录权限。
- 模型失败但有结果：这是预期回退，Response 状态为 degraded 并带 warning。

## 18. 量产演进路线

### 阶段 A：可信 POC

- 接真实脱敏数据和黄金集；
- 接企业 SSO，只读工具；
- 使用真实 Embedding/向量库/Re-rank；
- 供应商双模型基线；
- 完成安全问卷和威胁模型。

### 阶段 B：有限生产

- API Gateway、租户与权限；
- 持久会话、缓存、队列、熔断；
- OpenTelemetry/LLMOps、SLO、成本预算；
- Prompt/知识/模型版本和灰度；
- 人工审批与交付 Runbook。

### 阶段 C：规模化

- 多区域/灾备/容量与 FinOps；
- 自动 Eval 门禁和在线反馈闭环；
- 多模型动态路由和供应商退出策略；
- 数据/知识治理平台；
- 30/60/90 天业务价值复盘。

## 19. 最终取舍总结

这个项目追求“简单功能 + 完整方法”：模型生成故意简单，但需求、证据、工具、成本、风险、评测、可观测和售前交付链路完整。它展示的核心能力不是某个模型 API，而是把 AI 能力转化为可解释、可验证、可回退、可移交的客户方案。
