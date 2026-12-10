from __future__ import annotations


class InvalidRetrievalRequestError(ValueError):
    """Caller team, question length, or limit failed validation before embedder/SQL."""


class RetrievalError(RuntimeError):
    """Operational failure surfaced to callers without query text or section bodies.

    ``stage`` names the pipeline step for structured logging: ``index`` (metadata or
    compatibility), ``embedding`` (query vector from the provider), ``reranker`` (local
    cross-encoder), or a provider-specific stage when re-wrapped from ``EmbeddingError``.
    """

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(message)


class RankingError(RetrievalError):
    """Reranker load/score failure; always uses ``stage='reranker'``."""