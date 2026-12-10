from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import httpx

from knowledge_assistant.config import EMBED_BATCH_SIZE, EMBEDDING_DIMENSION
from knowledge_assistant.ingestion.parser import build_query_embed_text


class EmbeddingError(RuntimeError):
    def __init__(self, stage: str, message: str, *, section_ref: str | None = None) -> None:
        self.stage = stage
        self.section_ref = section_ref
        super().__init__(message)


class Embedder(ABC):
    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    async def get_model_identity(self) -> tuple[str, str]:
        """Return (model_tag, digest)."""
        raise NotImplementedError

    async def embed_query(self, query: str) -> list[float]:
        # Exactly one ``search_query:`` prefix per request (Spec 03 / RET-02).
        vectors = await self.embed_documents([build_query_embed_text(query)])
        validate_vectors(vectors)
        return vectors[0]


def _ollama_model_names_match(requested: str, listed: str) -> bool:
    if requested == listed:
        return True
    requested_base, _, requested_tag = requested.partition(":")
    listed_base, _, listed_tag = listed.partition(":")
    if requested_base != listed_base:
        return False
    if not requested_tag or requested_tag == "latest":
        return not listed_tag or listed_tag == "latest"
    return requested_tag == listed_tag


def embedding_index_identity_matches(
    index_model: str,
    index_digest: str,
    embedder_model: str,
    embedder_digest: str,
) -> bool:
    """Digest equality plus Ollama tag names (``:latest`` allowed when base model matches)."""
    names_match = _ollama_model_names_match(index_model, embedder_model)
    return names_match and index_digest == embedder_digest


def validate_vectors(vectors: list[list[float]], *, section_refs: list[str] | None = None) -> None:
    if section_refs and len(section_refs) != len(vectors):
        raise EmbeddingError("embedding", "vector count mismatch")

    for index, vector in enumerate(vectors):
        ref = section_refs[index] if section_refs else f"batch_index_{index}"
        if len(vector) != EMBEDDING_DIMENSION:
            raise EmbeddingError(
                "embedding",
                f"expected dimension {EMBEDDING_DIMENSION}, got {len(vector)}",
                section_ref=ref,
            )
        if not all(math.isfinite(value) for value in vector):
            raise EmbeddingError("embedding", "non-finite vector value", section_ref=ref)
        if all(value == 0.0 for value in vector):
            raise EmbeddingError("embedding", "zero vector", section_ref=ref)


class OllamaEmbedder(Embedder):
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> OllamaEmbedder:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    async def get_model_identity(self) -> tuple[str, str]:
        client = self._require_client()
        response = await client.post(
            f"{self._base_url}/api/show",
            json={"name": self._model},
        )
        response.raise_for_status()
        payload = response.json()
        digest = payload.get("digest")
        if not digest:
            digest = await self._digest_from_tags(client)
        if not digest:
            raise EmbeddingError("model", "ollama model digest missing")
        return self._model, str(digest)

    async def _digest_from_tags(self, client: httpx.AsyncClient) -> str | None:
        response = await client.get(f"{self._base_url}/api/tags")
        response.raise_for_status()
        models = response.json().get("models")
        if not isinstance(models, list):
            return None
        for entry in models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", ""))
            if not _ollama_model_names_match(self._model, name):
                continue
            digest = entry.get("digest")
            if digest:
                return str(digest)
        return None

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > EMBED_BATCH_SIZE:
            raise EmbeddingError("embedding", f"batch size exceeds {EMBED_BATCH_SIZE}")

        client = self._require_client()
        try:
            response = await client.post(
                f"{self._base_url}/api/embed",
                json={"model": self._model, "input": texts, "truncate": False},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError("embedding", "ollama embed request failed") from exc

        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list):
            raise EmbeddingError("embedding", "ollama embed response missing embeddings array")
        if len(embeddings) != len(texts):
            raise EmbeddingError("embedding", "ollama embed count mismatch")

        vectors: list[list[float]] = []
        for item in embeddings:
            if not isinstance(item, list):
                raise EmbeddingError("embedding", "invalid embedding item")
            vectors.append([float(value) for value in item])
        return vectors

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("OllamaEmbedder client not initialized; use async with")
        return self._client


class DeterministicEmbedder(Embedder):
    """Hash-based nonzero vectors for deterministic tests (not a live model)."""

    def __init__(
        self,
        model_tag: str = "deterministic-test",
        digest: str = "sha256:deterministic",
    ) -> None:
        self._model_tag = model_tag
        self._digest = digest

    async def get_model_identity(self) -> tuple[str, str]:
        return self._model_tag, self._digest

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import hashlib

        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [
                (digest[i % len(digest)] / 255.0) * 2.0 - 1.0 for i in range(EMBEDDING_DIMENSION)
            ]
            norm = math.sqrt(sum(value * value for value in raw)) or 1.0
            vectors.append([value / norm for value in raw])
        return vectors


class FailingEmbedder(Embedder):
    def __init__(self, fail_after_batches: int, inner: Embedder) -> None:
        self._fail_after = fail_after_batches
        self._batches = 0
        self._inner = inner

    async def get_model_identity(self) -> tuple[str, str]:
        return await self._inner.get_model_identity()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._batches += 1
        if self._batches > self._fail_after:
            raise EmbeddingError("embedding", "injected batch failure")
        return await self._inner.embed_documents(texts)


class MalformedEmbedder(Embedder):
    """Test double for dimension/count/NaN/zero-vector failures."""

    def __init__(self, mode: str) -> None:
        self._mode = mode

    async def get_model_identity(self) -> tuple[str, str]:
        return "malformed", "sha256:malformed"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._mode == "short":
            return [[0.1] * EMBEDDING_DIMENSION]
        if self._mode == "wrong_dim":
            return [[0.1] * (EMBEDDING_DIMENSION - 1)]
        if self._mode == "nan":
            vector = [0.1] * EMBEDDING_DIMENSION
            vector[0] = float("nan")
            return [vector]
        if self._mode == "zero":
            return [[0.0] * EMBEDDING_DIMENSION]
        raise EmbeddingError("embedding", f"unknown malformed mode {self._mode}")


async def embed_in_batches(
    embedder: Embedder,
    texts: list[str],
    section_refs: list[str],
) -> list[list[float]]:
    if len(texts) != len(section_refs):
        raise EmbeddingError("embedding", "section reference count mismatch")
    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        end = start + EMBED_BATCH_SIZE
        batch_texts = texts[start:end]
        batch_refs = section_refs[start:end]
        try:
            batch_vectors = await embedder.embed_documents(batch_texts)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("embedding", "embed batch failed") from exc
        if len(batch_vectors) != len(batch_texts):
            raise EmbeddingError(
                "embedding",
                "embed batch returned wrong count",
                section_ref=batch_refs[0],
            )
        validate_vectors(batch_vectors, section_refs=batch_refs)
        all_vectors.extend(batch_vectors)
    return all_vectors


def format_probe_summary(probe: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value}" for key, value in probe.items())