"""Cross-encoder reranking for fused retrieval candidates (Spec 03 §3.5)."""

from __future__ import annotations

from typing import Protocol

from knowledge_assistant.ingestion.parser import build_heading_path
from knowledge_assistant.retrieval.errors import RankingError


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one score per passage, higher is more relevant."""
        ...


def build_rerank_passage(
    title: str,
    chapter_heading: str,
    section_heading: str,
    body: str,
) -> str:
    # Reranker text is title + heading path + body (no ``search_document:`` ingest prefix).
    heading_path = build_heading_path(chapter_heading, section_heading)
    return f"{title}\n{heading_path}\n{body}"


def truncate_passage_for_scoring(
    query: str,
    passage: str,
    *,
    max_length: int,
    tokenizer,
) -> str:
    query_tokens = tokenizer.encode(query, add_special_tokens=False, truncation=False)
    passage_tokens = tokenizer.encode(passage, add_special_tokens=False, truncation=False)
    # Reserve query tokens and cross-encoder pair separators; only the scoring copy is truncated.
    reserved = len(query_tokens) + 3
    allowance = max(max_length - reserved, 8)
    if len(passage_tokens) <= allowance:
        return passage
    truncated = passage_tokens[:allowance]
    return tokenizer.decode(truncated, skip_special_tokens=True)


class CrossEncoderReranker:
    """Lazy ``sentence_transformers`` load on first ``score`` (ingestion/API skip HF downloads)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RankingError("reranker", "reranker dependency is not installed") from exc
        try:
            self._model = CrossEncoder(self._model_name)
        except Exception as exc:
            raise RankingError("reranker", "reranker model failed to load") from exc

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        self._ensure_model()
        assert self._model is not None
        tokenizer = self._model.tokenizer
        raw_max = getattr(self._model, "max_length", None)
        if raw_max is None:
            raw_max = getattr(tokenizer, "model_max_length", 512)
        max_length = int(raw_max) if raw_max and raw_max < 100_000 else 512
        scoring_passages = [
            truncate_passage_for_scoring(
                query,
                passage,
                max_length=max_length,
                tokenizer=tokenizer,
            )
            for passage in passages
        ]
        pairs = [[query, passage] for passage in scoring_passages]
        try:
            raw = self._model.predict(pairs)
        except Exception as exc:
            raise RankingError("reranker", "reranker scoring failed") from exc
        return [float(value) for value in raw]


class FakeReranker:
    """RET-06 double: default scores preserve fused order (higher index → lower score)."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._scores is not None:
            if len(self._scores) != len(passages):
                raise RankingError("reranker", "fake scorer length mismatch")
            return list(self._scores)
        return [float(len(passages) - index) for index in range(len(passages))]


class FailingReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        raise RankingError("reranker", "injected reranker failure")


class RecordingReranker:
    """RET-04 spy: records query/passage batches to assert unauthorized sections never rerank."""

    def __init__(self, inner: Reranker) -> None:
        self.inner = inner
        self.queries: list[str] = []
        self.passages: list[list[str]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.queries.append(query)
        self.passages.append(list(passages))
        return self.inner.score(query, passages)