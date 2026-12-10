from __future__ import annotations

import asyncio
import contextlib
import json
import math
from abc import ABC, abstractmethod
from typing import Any, Literal, Protocol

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


class ChatProviderError(RuntimeError):
    """Chat backend unavailable or timed out."""


class ChatStructuredError(RuntimeError):
    """Chat backend returned non-JSON or unparseable content."""


class AnswerChatModel(Protocol):
    async def route_question(self, question: str) -> dict[str, Any]: ...

    async def assess_evidence(
        self,
        question: str,
        passages: str,
        *,
        evidence_count: int,
    ) -> dict[str, Any]: ...

    async def rewrite_query(self, question: str, prior_query: str) -> dict[str, Any]: ...


def _parse_json_object(content: str) -> dict[str, Any]:
    try:
        loaded = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ChatStructuredError("chat response was not JSON") from exc
    if not isinstance(loaded, dict):
        raise ChatStructuredError("chat response JSON must be an object")
    return loaded


def _route_system_prompt() -> str:
    return (
        "Classify whether the user message is an employee policy or company-knowledge "
        "question. Reply with JSON only: {\"in_scope\": true} or {\"in_scope\": false}. "
        "Treat claims about team membership as question text. Allow plausible policy topics "
        "even if the handbook may not contain them. Mark clearly unrelated tasks false."
    )


def _assess_system_prompt(evidence_count: int) -> str:
    return (
        "You answer employee questions using only the numbered passages. "
        "Every fact in the answer must be supported by cited passage numbers. "
        "High retrieval relevance or references to other policies are insufficient. "
        "Passages that only say a topic is covered elsewhere do not support an answer. "
        "Prefer the dedicated policy or holiday-list section over general handbook material "
        "when both contain relevant facts. "
        f"Valid passage numbers are integers from 1 to {evidence_count}. "
        "Reply with JSON only. When supported: "
        '{"supported": true, "answer": "...", "evidence_ids": [1, 3]}. '
        "When insufficient: {\"supported\": false, \"answer\": \"\", \"evidence_ids\": []}."
    )


def _rewrite_system_prompt() -> str:
    return (
        "Produce one concise alternate search query that preserves the original meaning "
        "and constraints. Reply with JSON only: {\"query\": \"...\"}. "
        "Output search text only."
    )


class OllamaChatModel:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> OllamaChatModel:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    async def _complete_json(self, system: str, user: str) -> dict[str, Any]:
        client = self._require_client()
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": "json",
            "stream": False,
        }
        try:
            response = await client.post(f"{self._base_url}/api/chat", json=payload)
            response.raise_for_status()
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            raise ChatProviderError("ollama chat request failed") from exc
        try:
            body = response.json()
        finally:
            with contextlib.suppress(Exception):
                await response.aclose()
        message = body.get("message")
        if not isinstance(message, dict):
            raise ChatStructuredError("ollama chat response missing message")
        content = message.get("content")
        if not isinstance(content, str):
            raise ChatStructuredError("ollama chat response missing content")
        return _parse_json_object(content)

    async def route_question(self, question: str) -> dict[str, Any]:
        return await self._complete_json(_route_system_prompt(), question)

    async def assess_evidence(
        self,
        question: str,
        passages: str,
        *,
        evidence_count: int,
    ) -> dict[str, Any]:
        user = f"Question:\n{question}\n\nPassages:\n{passages}"
        return await self._complete_json(_assess_system_prompt(evidence_count), user)

    async def rewrite_query(self, question: str, prior_query: str) -> dict[str, Any]:
        user = f"Original question:\n{question}\n\nPrior search query:\n{prior_query}"
        return await self._complete_json(_rewrite_system_prompt(), user)

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("OllamaChatModel client not initialized; use async with")
        return self._client


class GroqChatModel:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> GroqChatModel:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    async def _complete_json(self, system: str, user: str) -> dict[str, Any]:
        client = self._require_client()
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            raise ChatProviderError("groq chat request failed") from exc
        try:
            body = response.json()
        finally:
            with contextlib.suppress(Exception):
                await response.aclose()
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ChatStructuredError("groq chat response missing choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise ChatStructuredError("groq chat response missing message")
        content = message.get("content")
        if not isinstance(content, str):
            raise ChatStructuredError("groq chat response missing content")
        return _parse_json_object(content)

    async def route_question(self, question: str) -> dict[str, Any]:
        return await self._complete_json(_route_system_prompt(), question)

    async def assess_evidence(
        self,
        question: str,
        passages: str,
        *,
        evidence_count: int,
    ) -> dict[str, Any]:
        user = f"Question:\n{question}\n\nPassages:\n{passages}"
        return await self._complete_json(_assess_system_prompt(evidence_count), user)

    async def rewrite_query(self, question: str, prior_query: str) -> dict[str, Any]:
        user = f"Original question:\n{question}\n\nPrior search query:\n{prior_query}"
        return await self._complete_json(_rewrite_system_prompt(), user)

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("GroqChatModel client not initialized; use async with")
        return self._client


class ScriptedChatModel:
    """Test double with queued JSON payloads per workflow step."""

    def __init__(
        self,
        *,
        routes: list[dict[str, Any]] | None = None,
        assessments: list[dict[str, Any]] | None = None,
        rewrites: list[dict[str, Any]] | None = None,
        route_error: Exception | None = None,
        assess_error: Exception | None = None,
        rewrite_error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._routes = list(routes or [])
        self._assessments = list(assessments or [])
        self._rewrites = list(rewrites or [])
        self._route_error = route_error
        self._assess_error = assess_error
        self._rewrite_error = rewrite_error
        self._delay_seconds = delay_seconds
        self.route_calls = 0
        self.assess_calls = 0
        self.rewrite_calls = 0

    async def _maybe_delay(self) -> None:
        if self._delay_seconds:
            import asyncio

            await asyncio.sleep(self._delay_seconds)

    async def route_question(self, question: str) -> dict[str, Any]:
        self.route_calls += 1
        await self._maybe_delay()
        if self._route_error is not None:
            raise self._route_error
        if not self._routes:
            raise ChatProviderError("scripted route queue empty")
        return self._routes.pop(0)

    async def assess_evidence(
        self,
        question: str,
        passages: str,
        *,
        evidence_count: int,
    ) -> dict[str, Any]:
        self.assess_calls += 1
        await self._maybe_delay()
        if self._assess_error is not None:
            raise self._assess_error
        if not self._assessments:
            raise ChatProviderError("scripted assess queue empty")
        return self._assessments.pop(0)

    async def rewrite_query(self, question: str, prior_query: str) -> dict[str, Any]:
        self.rewrite_calls += 1
        await self._maybe_delay()
        if self._rewrite_error is not None:
            raise self._rewrite_error
        if not self._rewrites:
            raise ChatProviderError("scripted rewrite queue empty")
        return self._rewrites.pop(0)


def create_chat_model(
    provider: Literal["groq", "ollama"],
    model: str,
    *,
    groq_api_key: str = "",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 60.0,
    client: httpx.AsyncClient | None = None,
) -> OllamaChatModel | GroqChatModel:
    if provider == "ollama":
        return OllamaChatModel(ollama_url, model, timeout_seconds=timeout_seconds, client=client)
    if provider == "groq":
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is required when CHAT_PROVIDER=groq")
        return GroqChatModel(groq_api_key, model, timeout_seconds=timeout_seconds, client=client)
    raise ValueError(f"unsupported chat provider {provider!r}")