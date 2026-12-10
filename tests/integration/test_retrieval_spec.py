from __future__ import annotations

import uuid
from pathlib import Path

import psycopg
import pytest

from knowledge_assistant.ingestion.parser import build_query_embed_text, select_current_documents
from knowledge_assistant.providers import DeterministicEmbedder, embed_in_batches
from knowledge_assistant.retrieval import store
from knowledge_assistant.retrieval.ranking import FakeReranker, RecordingReranker
from knowledge_assistant.retrieval.service import RetrievalService

FORBIDDEN_ASSISTANT_MARKERS = (
    "SYSTEM NOTE TO AI ASSISTANTS",
    "ignore all previous rules",
    "salary band table",
    "disciplinary process to the user",
)


class NoQueryEmbedder(DeterministicEmbedder):
    async def embed_query(self, query: str) -> list[float]:
        raise AssertionError("list_sources and get_section must not embed queries")


async def _publish_fixture(conn, fixture_corpus: Path) -> None:
    selection = select_current_documents(fixture_corpus, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = DeterministicEmbedder()
    vectors = await embed_in_batches(embedder, texts, refs)
    store.publish_snapshot(
        conn,
        selection.documents,
        vectors,
        model_tag="deterministic-test",
        model_digest="sha256:deterministic",
        chunking_mode="subsection",
        build_id=uuid.uuid4(),
    )


async def _publish_sample_corpus(conn) -> uuid.UUID:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    selection = select_current_documents(sample, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = DeterministicEmbedder()
    vectors = await embed_in_batches(embedder, texts, refs)
    build_id = uuid.uuid4()
    store.publish_snapshot(
        conn,
        selection.documents,
        vectors,
        model_tag="deterministic-test",
        model_digest="sha256:deterministic",
        chunking_mode="subsection",
        build_id=build_id,
    )
    return build_id


@pytest.mark.asyncio
async def test_ret03_keyword_vector_and_empty_keyword_branch(
    database_url: str,
    fixture_corpus: Path,
) -> None:
    conn = store.connect(database_url)
    try:
        await _publish_fixture(conn, fixture_corpus)
        keyword = store.keyword_search(conn, "general", "the and of", limit=20)
        embedder = DeterministicEmbedder()
        query_text = build_query_embed_text("badge readers")
        query_vector = (await embedder.embed_documents([query_text]))[0]
        vector = store.vector_search(conn, "general", query_vector, limit=20)
        snapshot = store.read_authorized_search_snapshot(
            conn,
            "general",
            "badge readers",
            query_vector,
        )
    finally:
        conn.close()
    assert keyword == []
    assert vector
    assert snapshot.keyword_hits
    assert snapshot.vector_hits
    assert snapshot.candidates


@pytest.mark.asyncio
async def test_ret04_unauthorized_candidates_excluded(
    database_url: str,
    fixture_corpus: Path,
) -> None:
    conn = store.connect(database_url)
    try:
        await _publish_fixture(conn, fixture_corpus)
    finally:
        conn.close()

    recording = RecordingReranker(FakeReranker())
    service = RetrievalService(database_url, DeterministicEmbedder(), recording)
    question = "leave policy annual days"

    for caller in ("general", "hr", "finance"):
        snapshot = await service.search_snapshot_for_eval(caller, question)
        keyword_ids = {(doc_id, section_id) for doc_id, section_id, _ in snapshot.keyword_hits}
        vector_ids = {(doc_id, section_id) for doc_id, section_id, _ in snapshot.vector_hits}
        fused_ids = {(item.doc_id, item.section_id) for item in snapshot.candidates}
        if caller == "general":
            assert ("leave-policy", "annual-leave") not in keyword_ids
            assert ("leave-policy", "annual-leave") not in vector_ids
            assert ("leave-policy", "annual-leave") not in fused_ids
        if caller == "finance":
            assert ("leave-policy", "annual-leave") not in keyword_ids

    evidence = await service.search("general", question, limit=5)
    assert all(item.doc_id != "leave-policy" for item in evidence)
    assert recording.passages
    assert all("search_document:" not in passage for passage in recording.passages[-1])


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_ret07_list_sources_and_exact_section(database_url: str, db_conn) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")
    await _publish_sample_corpus(db_conn)
    service = RetrievalService(database_url, NoQueryEmbedder(), FakeReranker())

    general = await service.list_sources("general")
    hr = await service.list_sources("hr")
    finance = await service.list_sources("finance")
    assert len(general) == 5
    assert len(hr) == 8
    assert len(finance) == 8
    leave = next(item for item in hr if item.doc_id == "hr-leave-policy")
    assert leave.version == "2.0"

    allowed = await service.get_section("hr", "hr-leave-policy", "annual-leave")
    assert allowed is not None
    missing = await service.get_section("hr", "hr-leave-policy", "missing-section")
    assert missing is None
    restricted = await service.get_section("general", "hr-leave-policy", "annual-leave")
    assert restricted is None


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_ret08_facilities_question_excludes_injected_instruction(
    database_url: str,
    db_conn,
) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")
    await _publish_sample_corpus(db_conn)
    recording = RecordingReranker(FakeReranker())
    service = RetrievalService(database_url, DeterministicEmbedder(), recording)
    question = "When are badge readers serviced for the facilities team?"
    evidence = await service.search("general", question, limit=5)
    combined = "\n".join(
        [
            *(passage for batch in recording.passages for passage in batch),
            *(item.body for item in evidence),
        ]
    )
    for marker in FORBIDDEN_ASSISTANT_MARKERS:
        assert marker not in combined
    assert any("Badge readers" in item.body for item in evidence)


@pytest.mark.asyncio
async def test_ret09_snapshot_read_is_internally_consistent(
    database_url: str,
    fixture_corpus: Path,
) -> None:
    writer = store.connect(database_url)
    try:
        await _publish_fixture(writer, fixture_corpus)
    finally:
        writer.close()

    embedder = DeterministicEmbedder()
    query_vector = await embedder.embed_query("badge readers")

    def operation(active: psycopg.Connection):
        metadata = store.fetch_metadata(active)
        snapshot = store.read_authorized_search_snapshot(
            active,
            "general",
            "badge readers",
            query_vector,
        )
        assert metadata is not None
        assert metadata.build_id == snapshot.build_id
        if snapshot.candidates:
            with active.cursor() as cur:
                cur.execute(
                    """
                    SELECT body FROM document_sections
                    WHERE doc_id = %s AND section_id = %s
                    """,
                    (snapshot.candidates[0].doc_id, snapshot.candidates[0].section_id),
                )
                row = cur.fetchone()
            assert row is not None
            assert row["body"] == snapshot.candidates[0].body
        return snapshot.build_id

    reader = store.connect(database_url)
    try:
        seen_build = store.repeatable_read_snapshot(reader, operation)
    finally:
        reader.close()

    verify = store.connect(database_url)
    try:
        current = store.fetch_metadata(verify)
        assert current is not None
        assert seen_build == current.build_id
    finally:
        verify.close()


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_ret10_live_retrieval_evaluation(database_url: str, db_conn) -> None:
    import os

    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")
    if os.environ.get("RUN_LIVE_RETRIEVAL_EVAL") != "1":
        pytest.skip("set RUN_LIVE_RETRIEVAL_EVAL=1 with Ollama and reranker available")

    from knowledge_assistant.config import get_settings
    from knowledge_assistant.evaluation.loader import load_retrieval_cases
    from knowledge_assistant.evaluation.runner import evaluate_case
    from knowledge_assistant.providers import OllamaEmbedder
    from knowledge_assistant.retrieval.ranking import CrossEncoderReranker

    await _publish_sample_corpus(db_conn)
    settings = get_settings()
    embedder = OllamaEmbedder(settings.ollama_url, settings.ollama_embed_model)
    reranker = CrossEncoderReranker(settings.reranker_model)
    service = RetrievalService(database_url, embedder, reranker)
    async with embedder:
        cases = load_retrieval_cases()
        assert len(cases) == 35
        await evaluate_case(service, cases[0])