from pathlib import Path

from fastapi.testclient import TestClient

from presales_agent.api import create_app
from presales_agent.config import PROJECT_ROOT, Settings


def test_api_health_capabilities_and_solution(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            app_env="test",
            llm_provider="mock",
            knowledge_dir=PROJECT_ROOT / "knowledge",
            trace_dir=tmp_path / "traces",
        )
    )
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        capabilities = client.get("/api/v1/capabilities")
        assert capabilities.status_code == 200
        assert len(capabilities.json()["tools"]) == 3

        response = client.post(
            "/api/v1/solution",
            json={
                "brief": {
                    "customer_name": "API 测试客户",
                    "industry": "零售",
                    "scenario": "知识助手",
                    "requirements": ["答案带引用"],
                }
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "completed"
        assert body["retrieved_sources"]
        assert body["trace_id"]
