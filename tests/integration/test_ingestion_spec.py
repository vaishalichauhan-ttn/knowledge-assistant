import threading
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from knowledge_assistant.ingestion.parser import (
    ParsedDocument,
    build_query_embed_text,
    parse_document,
    select_current_documents,
)
from knowledge_assistant.providers import (
    DeterministicEmbedder,
    EmbeddingError,
    FailingEmbedder,
    MalformedEmbedder,
    embed_in_batches,
)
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
async def test_ing03_rebuild_same_keys_new_build_id(db_conn, fixture_corpus: Path) -> None:
    first_selection, _ = await _publish_fixture_corpus(db_conn, fixture_corpus)
    first_meta = store.fetch_metadata(db_conn)
    first_keys = {
        (doc.meta.doc_id, section.section_id)
        for doc in first_selection.documents
        for section in doc.sections
    }

    second_selection, _ = await _publish_fixture_corpus(db_conn, fixture_corpus)
    second_meta = store.fetch_metadata(db_conn)
    second_keys = {
        (doc.meta.doc_id, section.section_id)
        for doc in second_selection.documents
        for section in doc.sections
    }

    assert first_keys == second_keys
    assert second_meta is not None and first_meta is not None
    assert second_meta.build_id != first_meta.build_id


@pytest.mark.asyncio
async def test_ing05_embedding_failure_preserves_prior_build(db_conn, fixture_corpus: Path) -> None:
    await _publish_fixture_corpus(db_conn, fixture_corpus)
    before = store.fetch_metadata(db_conn)

    selection = select_current_documents(fixture_corpus, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = FailingEmbedder(fail_after_batches=0, inner=DeterministicEmbedder())
    with pytest.raises(EmbeddingError):
        await embed_in_batches(embedder, texts, refs)

    after = store.fetch_metadata(db_conn)
    assert after is not None and before is not None
    assert after.build_id == before.build_id


def test_ing06_second_writer_gets_busy(database_url: str) -> None:
    conn1 = store.connect(database_url)
    conn2 = store.connect(database_url)
    lock1 = store.IngestionLock(conn1)
    lock2 = store.IngestionLock(conn2)
    barrier = threading.Barrier(2)

    errors: list[Exception] = []

    def hold_lock() -> None:
        try:
            lock1.acquire()
            barrier.wait(timeout=5)
        except Exception as exc:
            errors.append(exc)

    def try_lock() -> None:
        try:
            barrier.wait(timeout=5)
            lock2.acquire()
            errors.append(RuntimeError("second writer acquired lock unexpectedly"))
        except store.IngestionBusyError:
            pass
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=hold_lock)
    t2 = threading.Thread(target=try_lock)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    lock1.release()
    conn1.close()
    conn2.close()
    assert not errors


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["short", "wrong_dim", "nan", "zero"])
async def test_ing11_malformed_vectors_fail_before_publish(
    db_conn,
    fixture_corpus: Path,
    mode: str,
) -> None:
    await _publish_fixture_corpus(db_conn, fixture_corpus)
    before = store.fetch_metadata(db_conn)

    selection = select_current_documents(fixture_corpus, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = MalformedEmbedder(mode)
    with pytest.raises(EmbeddingError):
        await embed_in_batches(embedder, texts, refs)

    after = store.fetch_metadata(db_conn)
    assert after is not None and before is not None
    assert after.build_id == before.build_id


@pytest.mark.asyncio
async def test_hybrid_rrf_smoke(db_conn, fixture_corpus: Path) -> None:
    await _publish_fixture_corpus(db_conn, fixture_corpus)
    embedder = DeterministicEmbedder()
    query_vector = (await embedder.embed_documents([build_query_embed_text("badge readers")]))[0]
    fused = store.hybrid_search_smoke(
        db_conn,
        "general",
        "badge readers",
        query_vector,
        limit=20,
    )
    assert fused
    assert any(
        doc_id == "holiday-list" and section_id == "facilities-access-on-holidays"
        for doc_id, section_id, _score in fused
    )


def _documents_with_duplicate_section(
    documents: tuple[ParsedDocument, ...],
) -> tuple[ParsedDocument, ...]:
    doc = documents[0]
    duplicate = doc.sections[0]
    extra = replace(duplicate, ordinal=len(doc.sections) + 1)
    patched = replace(doc, sections=doc.sections + (extra,))
    return (patched,) + documents[1:]


@pytest.mark.asyncio
async def test_ing05_publish_insert_failure_rolls_back(
    db_conn,
    database_url: str,
    fixture_corpus: Path,
) -> None:
    selection, vectors = await _publish_fixture_corpus(db_conn, fixture_corpus)
    baseline_meta = store.fetch_metadata(db_conn)
    assert baseline_meta is not None
    baseline_keys = {
        (doc.meta.doc_id, section.section_id)
        for doc in selection.documents
        for section in doc.sections
    }
    holiday = next(doc for doc in selection.documents if doc.meta.doc_id == "holiday-list")
    facilities = next(
        section
        for section in holiday.sections
        if section.section_id == "facilities-access-on-holidays"
    )
    baseline_body = facilities.body

    bad_documents = _documents_with_duplicate_section(selection.documents)
    bad_vectors = list(vectors) + [vectors[0]]

    with pytest.raises(store.StoreError, match="publication failed"):
        store.publish_snapshot(
            db_conn,
            bad_documents,
            bad_vectors,
            model_tag="deterministic-test",
            model_digest="sha256:deterministic",
            chunking_mode="subsection",
            build_id=uuid.uuid4(),
        )

    verify_conn = store.connect(database_url)
    try:
        after_meta = store.fetch_metadata(verify_conn)
        assert after_meta is not None
        assert after_meta.build_id == baseline_meta.build_id
        with verify_conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, section_id
                FROM document_sections
                ORDER BY doc_id, section_id
                """
            )
            persisted_keys = {(row["doc_id"], row["section_id"]) for row in cur.fetchall()}
            cur.execute(
                """
                SELECT body
                FROM document_sections
                WHERE doc_id = %s AND section_id = %s
                """,
                ("holiday-list", "facilities-access-on-holidays"),
            )
            row = cur.fetchone()
    finally:
        verify_conn.close()

    assert persisted_keys == baseline_keys
    assert row is not None
    assert row["body"] == baseline_body


def test_chapter_chunking_fixture(fixture_corpus: Path) -> None:
    doc = parse_document(fixture_corpus / "handbook-excerpt.md", "chapter")
    assert len(doc.sections) == 1
    assert "### 5.1 Professional behavior" in doc.sections[0].body