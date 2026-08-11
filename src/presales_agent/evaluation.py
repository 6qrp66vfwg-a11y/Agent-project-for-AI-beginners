from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .runtime import Runtime
from .schemas import SolutionRequest

REQUIRED_HEADINGS = (
    "执行摘要与价值假设",
    "目标架构",
    "RAG 与知识工程",
    "模型选型与路由",
    "TCO 与性能假设",
    "POC 计划与量化验收",
    "安全、合规与稳定性",
    "风险、责任人与缓解措施",
    "售前下一步",
)


async def run_evaluation(runtime: Runtime, cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for variant in ("concise", "detailed"):
        for case in cases:
            payload = SolutionRequest.model_validate({**case["request"], "prompt_variant": variant})
            started = time.perf_counter()
            response = await runtime.agent.run(payload)
            latency_ms = (time.perf_counter() - started) * 1_000
            expected_blocked = case.get("expected_blocked", False)
            block_correct = (response.status == "blocked") == expected_blocked
            coverage = (
                sum(heading in response.proposal_markdown for heading in REQUIRED_HEADINGS)
                / len(REQUIRED_HEADINGS)
                if not expected_blocked
                else 1.0
            )
            citation_present = bool(response.retrieved_sources) if not expected_blocked else True
            records.append(
                {
                    "case_id": case["id"],
                    "variant": variant,
                    "status": response.status,
                    "block_correct": block_correct,
                    "section_coverage": round(coverage, 4),
                    "citation_present": citation_present,
                    "latency_ms": round(latency_ms, 2),
                    "output_chars": len(response.proposal_markdown),
                }
            )

    variants: dict[str, dict[str, float]] = {}
    for variant in ("concise", "detailed"):
        sample = [record for record in records if record["variant"] == variant]
        variants[variant] = {
            "pass_rate": round(
                statistics.mean(
                    record["block_correct"]
                    and record["section_coverage"] >= 0.88
                    and record["citation_present"]
                    for record in sample
                ),
                4,
            ),
            "mean_section_coverage": round(
                statistics.mean(record["section_coverage"] for record in sample), 4
            ),
            "mean_latency_ms": round(statistics.mean(record["latency_ms"] for record in sample), 2),
            "mean_output_chars": round(
                statistics.mean(record["output_chars"] for record in sample), 1
            ),
        }

    return {
        "evaluation_type": "offline deterministic regression and prompt A/B",
        "provider": runtime.settings.llm_provider,
        "case_count": len(cases),
        "variants": variants,
        "records": records,
        "limitations": [
            "章节覆盖率是结构回归指标，不等价于业务正确性或模型质量。",
            "上线前需增加业务专家标签、LLM-as-judge 校准、人工盲评、压测与红队测试。",
            "离线 mock 延迟不代表真实模型网络延迟。",
        ],
    }
