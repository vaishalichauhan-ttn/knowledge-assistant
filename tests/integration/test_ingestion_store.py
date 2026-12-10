import uuid
from pathlib import Path

import pytest

from knowledge_assistant.ingestion.parser import select_current_documents
from knowledge_assistant.providers import DeterministicEmbedder, embed_in_batches
from knowledge_assistant.retrieval import store


async def _publish_fixture_corpus(conn, fixture_corpus: Path, chunking: str = "subsection"):
    selection = select_current_documents(fixture_corpus, chunking)  # type: ignore[arg-type]
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = DeterministicEmbedder()
    vectors = await embed_in_batches(embedder, texts, refs)
    store.publish_snapshot(
        conn,
        selection.documents,
        vectors,
        model_tag="deterministic-test",
        model_digest="sha256:deterministic",
        chunking_mode=chunking,  # type: ignore[arg-type]
        build_id=uuid.uuid4(),
    )
    return selection, vectors


@pytest.mark.asyncio
async def test_publish_and_keyword_probe(db_conn, fixture_corpus: Path) -> None:
    selection, _ = await _publish_fixture_corpus(db_conn, fixture_corpus)
    metadata = store.fetch_metadata(db_conn)
    assert metadata is not None
    assert metadata.section_count == sum(len(doc.sections) for doc in selection.documents)

    hits = store.keyword_search(db_conn, "general", "badge readers", limit=5)
    assert hits
    assert store.index_has_gin_keyword_index(db_conn)


@pytest.mark.asyncio
async def test_self_vector_distance_near_zero(db_conn, fixture_corpus: Path) -> None:
    selection, _ = await _publish_fixture_corpus(db_conn, fixture_corpus)
    doc = selection.documents[0]
    section = doc.sections[0]
    stored = store.fetch_section_embedding(db_conn, doc.meta.doc_id, section.section_id)
    hits = store.vector_search(db_conn, "general", stored, limit=1)
    assert hits[0][:2] == (doc.meta.doc_id, section.section_id)
    assert hits[0][2] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.asyncio
async def test_team_authorization_on_candidates(db_conn, fixture_corpus: Path) -> None:
    await _publish_fixture_corpus(db_conn, fixture_corpus)
    with db_conn.cursor() as cur:
        cur.execute("SELECT doc_id, team FROM documents")
        teams_by_doc = {row["doc_id"]: row["team"] for row in cur.fetchall()}

    general_hits = store.keyword_search(db_conn, "general", "leave policy", limit=20)
    hr_hits = store.keyword_search(db_conn, "hr", "leave policy", limit=20)

    for doc_id, _, _ in general_hits:
        assert teams_by_doc[doc_id] == "all"
    for doc_id, _, _ in general_hits:
        assert teams_by_doc[doc_id] != "finance"
    assert any(teams_by_doc[doc_id] == "hr" for doc_id, _, _ in hr_hits)


@pytest.mark.asyncio
async def test_failed_publish_keeps_prior_snapshot(db_conn, fixture_corpus: Path) -> None:
    selection, vectors = await _publish_fixture_corpus(db_conn, fixture_corpus)
    first_id = store.fetch_metadata(db_conn).build_id

    bad_vectors = list(vectors)
    if bad_vectors:
        bad_vectors[0] = bad_vectors[0][:-1]

    with pytest.raises(store.StoreError):
        store.publish_snapshot(
            db_conn,
            selection.documents,
            bad_vectors,
            model_tag="deterministic-test",
            model_digest="sha256:deterministic",
            chunking_mode="subsection",
            build_id=uuid.uuid4(),
        )

    metadata = store.fetch_metadata(db_conn)
    assert metadata.build_id == first_id
    assert metadata.section_count == sum(len(doc.sections) for doc in selection.documents)


@pytest.mark.asyncio
async def test_cosine_when_keyword_branch_empty(db_conn, fixture_corpus: Path) -> None:
    _selection, vectors = await _publish_fixture_corpus(db_conn, fixture_corpus)
    keyword_hits = store.keyword_search(db_conn, "general", "the and of", limit=5)
    vector_hits = store.vector_search(db_conn, "general", vectors[0], limit=5)
    assert len(keyword_hits) == 0
    assert len(vector_hits) > 0