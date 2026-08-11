from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def tokenize(text: str) -> list[str]:
    """Tokenize English words plus Chinese unigrams/bigrams without model downloads."""

    lowered = text.lower()
    latin = re.findall(r"[a-z0-9][a-z0-9_.+-]*", lowered)
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    chinese: list[str] = []
    for run in chinese_runs:
        chinese.extend(run)
        chinese.extend(run[index : index + 2] for index in range(len(run) - 1))
    return latin + chinese


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    heading: str
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: KnowledgeChunk
    sparse_score: float
    dense_score: float
    rerank_score: float
    final_score: float


class LocalHybridRetriever:
    """Offline hybrid RAG: BM25-like sparse retrieval + hashed dense retrieval + rerank.

    The hashed vector is deliberately lightweight so the demo works without downloading an
    embedding model. The ``embed`` method is the seam for replacing it with a production
    embedding service or local sentence-transformer.
    """

    def __init__(
        self,
        knowledge_dir: Path,
        sparse_weight: float = 0.55,
        dense_weight: float = 0.45,
        dimensions: int = 384,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self.dimensions = dimensions
        self.chunks = self._load_chunks()
        self._document_frequency = self._build_document_frequency()
        self._average_length = (
            sum(len(chunk.tokens) for chunk in self.chunks) / len(self.chunks)
            if self.chunks
            else 1.0
        )
        self._vectors = [self.embed(chunk.text) for chunk in self.chunks]

    def _load_chunks(self) -> list[KnowledgeChunk]:
        chunks: list[KnowledgeChunk] = []
        if not self.knowledge_dir.exists():
            return chunks
        for path in sorted(self.knowledge_dir.rglob("*.md")):
            heading = path.stem
            body: list[str] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("#"):
                    if body:
                        text = "\n".join(body).strip()
                        if text:
                            chunks.append(
                                KnowledgeChunk(
                                    source=str(path.relative_to(self.knowledge_dir)),
                                    heading=heading,
                                    text=text,
                                    tokens=tuple(tokenize(f"{heading} {text}")),
                                )
                            )
                    heading = line.lstrip("#").strip() or heading
                    body = []
                else:
                    body.append(line)
            if body:
                text = "\n".join(body).strip()
                if text:
                    chunks.append(
                        KnowledgeChunk(
                            source=str(path.relative_to(self.knowledge_dir)),
                            heading=heading,
                            text=text,
                            tokens=tuple(tokenize(f"{heading} {text}")),
                        )
                    )
        return chunks

    def _build_document_frequency(self) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for chunk in self.chunks:
            frequencies.update(set(chunk.tokens))
        return frequencies

    def embed(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return tuple(value / norm for value in vector)

    def _bm25(self, query_tokens: list[str], chunk: KnowledgeChunk) -> float:
        if not query_tokens or not chunk.tokens:
            return 0.0
        frequencies = Counter(chunk.tokens)
        score = 0.0
        total = max(len(self.chunks), 1)
        k1, b = 1.5, 0.75
        for token in set(query_tokens):
            df = self._document_frequency.get(token, 0)
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            frequency = frequencies.get(token, 0)
            denominator = frequency + k1 * (1 - b + b * len(chunk.tokens) / self._average_length)
            if denominator:
                score += idf * frequency * (k1 + 1) / denominator
        return score

    @staticmethod
    def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        return sum(a * b for a, b in zip(left, right, strict=True))

    @staticmethod
    def _normalize(values: list[float]) -> list[float]:
        if not values:
            return values
        low, high = min(values), max(values)
        if math.isclose(low, high):
            return [1.0 if high > 0 else 0.0 for _ in values]
        return [(value - low) / (high - low) for value in values]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        query_vector = self.embed(query)
        sparse_raw = [self._bm25(query_tokens, chunk) for chunk in self.chunks]
        dense_raw = [max(0.0, self._cosine(query_vector, vector)) for vector in self._vectors]
        sparse = self._normalize(sparse_raw)
        dense = self._normalize(dense_raw)
        query_set = set(query_tokens)

        results: list[RetrievedChunk] = []
        for index, chunk in enumerate(self.chunks):
            chunk_set = set(chunk.tokens)
            overlap = len(query_set & chunk_set) / max(len(query_set), 1)
            heading_tokens = set(tokenize(chunk.heading))
            heading_overlap = len(query_set & heading_tokens) / max(len(heading_tokens), 1)
            phrase_bonus = 0.15 if query.lower() in chunk.text.lower() else 0.0
            rerank = min(1.0, 0.65 * overlap + 0.2 * heading_overlap + phrase_bonus)
            hybrid = self.sparse_weight * sparse[index] + self.dense_weight * dense[index]
            final = 0.8 * hybrid + 0.2 * rerank
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    sparse_score=round(sparse[index], 4),
                    dense_score=round(dense[index], 4),
                    rerank_score=round(rerank, 4),
                    final_score=round(final, 4),
                )
            )
        results.sort(key=lambda item: item.final_score, reverse=True)
        return results[:top_k]
