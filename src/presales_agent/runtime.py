from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, get_settings
from .llm import build_llm
from .retrieval import LocalHybridRetriever
from .tools import ToolRegistry
from .workflow import PresalesAgent


@dataclass(frozen=True)
class Runtime:
    settings: Settings
    retriever: LocalHybridRetriever
    tools: ToolRegistry
    agent: PresalesAgent


def build_runtime(settings: Settings | None = None) -> Runtime:
    resolved = settings or get_settings()
    retriever = LocalHybridRetriever(
        knowledge_dir=resolved.knowledge_dir,
        sparse_weight=resolved.sparse_weight,
        dense_weight=resolved.dense_weight,
    )
    tools = ToolRegistry()
    agent = PresalesAgent(resolved, retriever, build_llm(resolved), tools)
    return Runtime(resolved, retriever, tools, agent)
