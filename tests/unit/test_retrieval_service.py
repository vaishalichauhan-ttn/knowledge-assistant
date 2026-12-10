from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from knowledge_assistant.auth.policy import authorized_teams_for_caller
from knowledge_assistant.providers import DeterministicEmbedder, MalformedEmbedder
from knowledge_assistant.retrieval.errors import InvalidRetrievalRequestError, RetrievalError
from knowledge_assistant.retrieval.ranking import FailingReranker, FakeReranker
from knowledge_assistant.retrieval.service import RetrievalService
from knowledge_assistant.retrieval.types import HydratedCandidate


@pytest.fixture
def service() -> RetrievalService:
    return RetrievalService(
        "postgresql://example.invalid/knowledge",
        DeterministicEmbedder(),
        FakeReranker(),
    )


@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        ("general", ("all",)),
        ("hr", ("all", "hr")),
        ("finance", ("all", "finance")),
    ],
)
def test_ret01_team_mappings(caller: str, expected: tuple[str, ...]) -> None:
    assert authorized_teams_for_caller(caller) == expected


@pytest.mark.asyncio
async def test_ret01_rejects_invalid_inputs_before_external_work(
    service: RetrievalService,
) -> None:
    with pytest.raises(InvalidRetrievalRequestError):
        await service.search("contractor", "hello")
    with pytest.raises(InvalidRetrievalRequestError):
        await service.search("general", "   ")
    with pytest.raises(InvalidRetrievalRequestError):
        await service.search("general", "x" * 2001)
    with pytest.raises(InvalidRetrievalRequestError):
        await service.search("general", "policy", limit=0)
    with pytest.raises(InvalidRetrievalRequestError):
        await service.search("general", "policy", limit=6)


@pytest.mark.asyncio
async def test_ret02_query_embedding_uses_search_query_prefix(database_url: str) -> None:
    embedder = DeterministicEmbedder()
    calls: list[list[str]] = []
    original = embedder.embed_documents

    async def spy(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        return await original(texts)

    embedder.embed_documents = spy  # type: ignore[method-assign]
    service = RetrievalService(database_url, embedder, FakeReranker())

    with (
        patch.object(service, "_assert_index_compatible", new=AsyncMock()),
        patch.object(service, "_read_search_snapshot", return_value=_empty_snapshot()),
    ):
        await service.search("general", "  badge readers  ")

    assert len(calls) == 1
    assert len(calls[0]) == 1
    assert calls[0][0].startswith("search_query: ")
    assert "search_document:" not in calls[0][0]


@pytest.mark.asyncio
async def test_ret02_missing_index_is_operational_error(database_url: str, db_conn) -> None:
    with db_conn.cursor() as cur:
        cur.execute("DELETE FROM documents")
        cur.execute("DELETE FROM index_metadata")
    db_conn.commit()
    service = RetrievalService(database_url, DeterministicEmbedder(), FakeReranker())
    with pytest.raises(RetrievalError, match="no published index"):
        await service.search("general", "office hours")


@pytest.mark.asyncio
async def test_ret02_index_mismatch_is_operational_error(
    database_url: str,
    db_conn,
) -> None:
    await _publish_deterministic_fixture(db_conn)

    class WrongDigestEmbedder(DeterministicEmbedder):
        async def get_model_identity(self) -> tuple[str, str]:
            return "deterministic-test", "sha256:wrong"

    service = RetrievalService(database_url, WrongDigestEmbedder(), FakeReranker())
    with pytest.raises(RetrievalError, match="does not match"):
        await service.search("general", "office hours")


@pytest.mark.asyncio
async def test_ret02_zero_vector_is_operational_error(database_url: str) -> None:
    embedder = MalformedEmbedder("zero")
    service = RetrievalService(database_url, embedder, FakeReranker())
    with pytest.raises(RetrievalError, match="embedding"):
        await service.search("general", "policy")


@pytest.mark.asyncio
async def test_ret06_fake_reranker_can_promote_lower_fused_candidate(database_url: str) -> None:
    candidates = [
        _candidate("doc-a", "s1", rank=1),
        _candidate("doc-b", "s2", rank=2),
        _candidate("doc-c", "s3", rank=3),
        _candidate("doc-d", "s4", rank=4),
        _candidate("doc-e", "s5", rank=5),
        _candidate("doc-f", "s6", rank=6),
    ]
    reranker = FakeReranker(scores=[0.1, 0.2, 0.3, 0.4, 0.5, 9.0])
    service = RetrievalService(database_url, DeterministicEmbedder(), reranker)

    with (
        patch.object(service, "_assert_index_compatible", new=AsyncMock()),
        patch.object(service, "_read_search_snapshot", return_value=_snapshot(candidates)),
    ):
        evidence = await service.search("general", "policy", limit=5)

    assert any(item.section_id == "s6" for item in evidence)
    assert len(evidence) == 5
    assert all(len(item.body) > 0 for item in evidence)


@pytest.mark.asyncio
async def test_ret06_reranker_failure_is_not_empty_result() -> None:
    service = RetrievalService(
        "postgresql://example.invalid/knowledge",
        DeterministicEmbedder(),
        FailingReranker(),
    )
    with (
        patch.object(service, "_assert_index_compatible", new=AsyncMock()),
        patch.object(
            service,
            "_read_search_snapshot",
            return_value=_snapshot([_candidate("doc-a", "s1", rank=1)]),
        ),
    ):
        with pytest.raises(RetrievalError, match="reranker"):
            await service.search("general", "policy")


def _candidate(doc_id: str, section_id: str, *, rank: int) -> HydratedCandidate:
    from datetime import date

    return HydratedCandidate(
        doc_id=doc_id,
        section_id=section_id,
        title="Title",
        version="1.0",
        source_date=date(2025, 1, 1),
        chapter_heading="Chapter",
        section_heading="Section",
        body="Body text preserved in full.",
        fused_score=1 / (60 + rank),
        fused_rank=rank,
    )


def _snapshot(candidates: list[HydratedCandidate]):
    from knowledge_assistant.retrieval.types import SearchSnapshot

    return SearchSnapshot(
        build_id="00000000-0000-0000-0000-000000000001",
        keyword_hits=[],
        vector_hits=[],
        candidates=candidates,
    )


def _empty_snapshot():
    return _snapshot([])


async def _publish_deterministic_fixture(db_conn) -> None:
    import uuid
    from pathlib import Path

    from knowledge_assistant.ingestion.parser import select_current_documents
    from knowledge_assistant.providers import embed_in_batches
    from knowledge_assistant.retrieval import store

    fixture = Path(__file__).parent.parent / "fixtures" / "corpus"
    selection = select_current_documents(fixture, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = DeterministicEmbedder()
    vectors = await embed_in_batches(embedder, texts, refs)
    store.publish_snapshot(
        db_conn,
        selection.documents,
        vectors,
        model_tag="deterministic-test",
        model_digest="sha256:deterministic",
        chunking_mode="subsection",
        build_id=uuid.uuid4(),
    )