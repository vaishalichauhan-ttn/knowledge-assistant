"""Authorized hybrid retrieval (Spec 03).

``search`` embeds the trimmed question once, verifies index metadata against the
configured embedder, reads keyword and vector candidates under a single repeatable-read
snapshot, fuses with RRF, hydrates section bodies, reranks with a cross-encoder, and
returns up to five evidence rows. ``get_section`` and ``list_sources`` apply the same
team predicate without embedding or reranking.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg

from knowledge_assistant.auth.policy import (
    CallerTeam,
    UnauthorizedCallerError,
    authorized_teams_for_caller,
)
from knowledge_assistant.config import EMBEDDING_DIMENSION
from knowledge_assistant.providers import (
    Embedder,
    EmbeddingError,
    embedding_index_identity_matches,
)
from knowledge_assistant.retrieval import store
from knowledge_assistant.retrieval.errors import InvalidRetrievalRequestError, RetrievalError
from knowledge_assistant.retrieval.ranking import Reranker, build_rerank_passage
from knowledge_assistant.retrieval.types import (
    Evidence,
    HydratedCandidate,
    SearchResult,
    SourceSummary,
)

if TYPE_CHECKING:
    from knowledge_assistant.retrieval.types import SearchSnapshot

MIN_QUESTION_LENGTH = 1
MAX_QUESTION_LENGTH = 2000
MIN_SEARCH_LIMIT = 1
MAX_SEARCH_LIMIT = 5
DEFAULT_BRANCH_LIMIT = 20


def normalize_question(question: str) -> str:
    trimmed = question.strip()
    if len(trimmed) < MIN_QUESTION_LENGTH or len(trimmed) > MAX_QUESTION_LENGTH:
        raise InvalidRetrievalRequestError("question must be between 1 and 2000 characters")
    return trimmed


def normalize_search_limit(limit: int) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise InvalidRetrievalRequestError("limit must be an integer")
    if limit < MIN_SEARCH_LIMIT or limit > MAX_SEARCH_LIMIT:
        raise InvalidRetrievalRequestError("limit must be between 1 and 5")
    return limit


def validate_caller(caller: str) -> CallerTeam:
    try:
        authorized_teams_for_caller(caller)
    except UnauthorizedCallerError as exc:
        raise InvalidRetrievalRequestError(str(exc)) from exc
    return caller  # type: ignore[return-value]


class RetrievalService:
    def __init__(
        self,
        database_url: str,
        embedder: Embedder,
        reranker: Reranker,
        *,
        branch_limit: int = DEFAULT_BRANCH_LIMIT,
    ) -> None:
        self._database_url = database_url
        self._embedder = embedder
        self._reranker = reranker
        self._branch_limit = branch_limit

    async def search(
        self,
        caller: str,
        question: str,
        *,
        limit: int = 5,
    ) -> list[Evidence]:
        result = await self.search_with_build(caller, question, limit=limit)
        return result.evidence

    async def search_with_build(
        self,
        caller: str,
        question: str,
        *,
        limit: int = 5,
    ) -> SearchResult:
        caller_team = validate_caller(caller)
        trimmed = normalize_question(question)
        search_limit = normalize_search_limit(limit)

        await self._check_cancelled()
        try:
            query_vector = await self._embedder.embed_query(trimmed)
        except EmbeddingError as exc:
            raise RetrievalError(exc.stage, "query embedding failed") from exc

        await self._check_cancelled()
        await self._assert_index_compatible()

        snapshot = await asyncio.to_thread(
            self._read_search_snapshot,
            caller_team,
            trimmed,
            query_vector,
        )

        build_id = _coerce_build_id(snapshot.build_id)
        if not snapshot.candidates:
            return SearchResult(build_id=build_id, evidence=[])

        await self._check_cancelled()
        passages = [
            build_rerank_passage(
                candidate.title,
                candidate.chapter_heading,
                candidate.section_heading,
                candidate.body,
            )
            for candidate in snapshot.candidates
        ]
        try:
            scores = await asyncio.to_thread(self._reranker.score, trimmed, passages)
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError("reranker", "reranker scoring failed") from exc

        if len(scores) != len(snapshot.candidates):
            raise RetrievalError("reranker", "reranker returned unexpected score count")

        ranked = _sort_reranked(snapshot.candidates, scores)
        evidence = [candidate.to_evidence() for candidate in ranked[:search_limit]]
        return SearchResult(build_id=build_id, evidence=evidence)

    async def get_section(
        self,
        caller: str,
        doc_id: str,
        section_id: str,
    ) -> Evidence | None:
        caller_team = validate_caller(caller)
        return await asyncio.to_thread(self._get_section_sync, caller_team, doc_id, section_id)

    async def list_sources(self, caller: str) -> list[SourceSummary]:
        caller_team = validate_caller(caller)
        return await asyncio.to_thread(self._list_sources_sync, caller_team)

    async def search_snapshot_for_eval(
        self,
        caller: str,
        question: str,
    ) -> SearchSnapshot:
        """Expose post-RRF ``SearchSnapshot`` for Hit@5 before reranking in evaluation."""
        caller_team = validate_caller(caller)
        trimmed = normalize_question(question)
        query_vector = await self._embedder.embed_query(trimmed)
        await self._assert_index_compatible()
        return await asyncio.to_thread(
            self._read_search_snapshot,
            caller_team,
            trimmed,
            query_vector,
        )

    async def _assert_index_compatible(self) -> None:
        model_tag, digest = await self._embedder.get_model_identity()

        def load_metadata() -> store.IndexMetadata | None:
            conn = store.connect(self._database_url)
            try:
                return store.fetch_metadata(conn)
            finally:
                conn.close()

        metadata = await asyncio.to_thread(load_metadata)
        if metadata is None:
            raise RetrievalError("index", "no published index")
        if metadata.embedding_dim != EMBEDDING_DIMENSION:
            raise RetrievalError("index", "published index embedding dimension mismatch")
        if not embedding_index_identity_matches(
            metadata.embedding_model,
            metadata.model_digest,
            model_tag,
            digest,
        ):
            raise RetrievalError(
                "index",
                "published index embedding identity does not match the configured embedder "
                f"(index model {metadata.embedding_model!r}, embedder model {model_tag!r}); "
                "re-ingest without --deterministic when using live Ollama retrieval",
            )

    def _read_search_snapshot(
        self,
        caller: CallerTeam,
        question: str,
        query_vector: list[float],
    ) -> SearchSnapshot:
        conn = store.connect(self._database_url)
        try:

            def operation(active: psycopg.Connection) -> SearchSnapshot:
                return store.read_authorized_search_snapshot(
                    active,
                    caller,
                    question,
                    query_vector,
                    branch_limit=self._branch_limit,
                )

            return store.repeatable_read_snapshot(conn, operation)
        finally:
            conn.close()

    def _get_section_sync(
        self,
        caller: CallerTeam,
        doc_id: str,
        section_id: str,
    ) -> Evidence | None:
        conn = store.connect(self._database_url)
        try:
            return store.fetch_authorized_section(conn, caller, doc_id, section_id)
        finally:
            conn.close()

    def _list_sources_sync(self, caller: CallerTeam) -> list[SourceSummary]:
        conn = store.connect(self._database_url)
        try:
            return store.list_authorized_sources(conn, caller)
        finally:
            conn.close()

    @staticmethod
    async def _check_cancelled() -> None:
        current = asyncio.current_task()
        if current is not None and current.cancelling() > 0:
            raise asyncio.CancelledError


def _coerce_build_id(value: object) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    return uuid.UUID(str(value))


def _sort_reranked(
    candidates: list[HydratedCandidate],
    scores: list[float],
) -> list[HydratedCandidate]:
    ranked = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: (
            -item[1],
            item[0].fused_rank,
            item[0].doc_id,
            item[0].section_id,
        ),
    )
    return [candidate for candidate, _score in ranked]