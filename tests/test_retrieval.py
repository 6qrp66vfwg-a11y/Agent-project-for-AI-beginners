from pathlib import Path

from presales_agent.retrieval import LocalHybridRetriever, tokenize


def test_tokenize_supports_chinese_bigrams() -> None:
    tokens = tokenize("模型选型 RAG")
    assert "模型" in tokens
    assert "rag" in tokens


def test_hybrid_retrieval_returns_source_and_scores(tmp_path: Path) -> None:
    (tmp_path / "playbook.md").write_text(
        "# 模型选型\n需要比较质量、时延和成本。\n\n# 安全\n工具必须最小权限。",
        encoding="utf-8",
    )
    retriever = LocalHybridRetriever(tmp_path)
    results = retriever.retrieve("如何进行模型选型和成本评测", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.heading == "模型选型"
    assert results[0].chunk.source == "playbook.md"
    assert 0 <= results[0].final_score <= 1


def test_empty_knowledge_directory_is_safe(tmp_path: Path) -> None:
    retriever = LocalHybridRetriever(tmp_path)
    assert retriever.retrieve("任何问题") == []
