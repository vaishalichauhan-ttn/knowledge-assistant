import threading
import uuid
from pathlib import Path

import pytest

from knowledge_assistant.ingestion.parser import parse_document, select_current_documents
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
    _selection, vectors = await _publish_fixture_corpus(db_conn, fixture_corpus)
    fused = store.hybrid_search_smoke(db_conn, "general", "badge readers", vectors[0], limit=20)
    assert fused


def test_chapter_chunking_fixture(fixture_corpus: Path) -> None:
    doc = parse_document(fixture_corpus / "handbook-excerpt.md", "chapter")
    assert len(doc.sections) == 1
    assert "### 5.1 Professional behavior" in doc.sections[0].body