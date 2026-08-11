from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .observability import configure_logging, prometheus_payload
from .runtime import Runtime, build_runtime
from .schemas import (
    ChatRequest,
    ReadinessInput,
    ReadinessResult,
    SolutionRequest,
    SolutionResponse,
    TCOInput,
    TCOResult,
)
from .tools import assess_readiness, calculate_tco

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = build_runtime(resolved)
        yield

    app = FastAPI(
        title=resolved.app_name,
        version="0.1.0",
        description="可离线运行的 AI 售前解决方案 Agent",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def runtime(request: Request) -> Runtime:
        return cast(Runtime, request.app.state.runtime)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict[str, int | str]:
        current = runtime(request)
        return {"status": "ready", "knowledge_chunks": len(current.retriever.chunks)}

    @app.get("/api/v1/capabilities")
    async def capabilities(request: Request) -> dict[str, object]:
        current = runtime(request)
        return {
            "mode": current.settings.llm_provider,
            "model": current.settings.model_name,
            "knowledge_chunks": len(current.retriever.chunks),
            "tools": [spec.model_dump() for spec in current.tools.specs()],
            "workflow_mermaid": current.agent.graph_mermaid(),
        }

    @app.post("/api/v1/solution", response_model=SolutionResponse)
    async def generate_solution(payload: SolutionRequest, request: Request) -> SolutionResponse:
        return await runtime(request).agent.run(payload)

    @app.post("/api/v1/chat", response_model=SolutionResponse)
    async def chat(payload: ChatRequest, request: Request) -> SolutionResponse:
        assert payload.brief is not None
        solution_request = SolutionRequest(brief=payload.brief, question=payload.message)
        return await runtime(request).agent.run(solution_request)

    @app.post("/api/v1/tools/tco", response_model=TCOResult)
    async def tco(payload: TCOInput) -> TCOResult:
        return calculate_tco(payload)

    @app.post("/api/v1/tools/readiness", response_model=ReadinessResult)
    async def readiness(payload: ReadinessInput) -> ReadinessResult:
        return assess_readiness(payload)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        content, media_type = prometheus_payload()
        return Response(content=content, media_type=media_type)

    return app


app = create_app()
