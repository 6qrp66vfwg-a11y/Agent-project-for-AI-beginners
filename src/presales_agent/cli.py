from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn

from .api import create_app
from .config import PROJECT_ROOT, get_settings
from .evaluation import run_evaluation
from .runtime import build_runtime
from .schemas import CustomerBrief, SolutionRequest


def demo_request() -> SolutionRequest:
    return SolutionRequest(
        brief=CustomerBrief(
            customer_name="远航零售",
            industry="零售",
            scenario="为门店运营和客服团队提供带引用的企业知识助手，并能计算活动 ROI",
            expected_outcomes=["客服平均处理时长降低 25%", "新员工知识查找时间降低 40%"],
            requirements=["数据留在中国区域", "答案必须带来源", "支持工具调用", "需要安全审计"],
            current_stack=["Python", "Kubernetes", "PostgreSQL", "企业 SSO"],
            compliance_regions=["中国数据驻留", "个人信息保护"],
            users=1_200,
            queries_per_day=20_000,
            latency_target_ms=3_500,
            monthly_budget=50_000,
        )
    )


async def _demo() -> None:
    response = await build_runtime().agent.run(demo_request())
    print(response.proposal_markdown)
    print(f"\ntrace_id={response.trace_id} status={response.status} mode={response.mode}")


async def _eval(output: Path | None) -> None:
    report = await run_evaluation(build_runtime(), PROJECT_ROOT / "evals" / "cases.json")
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"evaluation report: {output}")
    print(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI 售前解决方案 Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="运行无需 API Key 的端到端示例")
    subparsers.add_parser("serve", help="启动 FastAPI 和本地 Web UI")
    eval_parser = subparsers.add_parser("eval", help="运行离线回归和 concise/detailed A/B")
    eval_parser.add_argument("--output", type=Path, help="可选 JSON 报告路径")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    if args.command == "demo":
        asyncio.run(_demo())
    elif args.command == "eval":
        asyncio.run(_eval(args.output))
    else:
        uvicorn.run(
            create_app(settings),
            host=settings.app_host,
            port=settings.app_port,
            log_level=settings.log_level.lower(),
        )


if __name__ == "__main__":
    main()
