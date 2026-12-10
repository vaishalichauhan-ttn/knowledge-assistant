from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from pathlib import Path

from knowledge_assistant.config import get_settings
from knowledge_assistant.ingestion.parser import (
    ChunkingMode,
    ParseError,
    collect_sanitization_events,
    select_current_documents,
)
from knowledge_assistant.ingestion.sanitizer import SanitizationEvent
from knowledge_assistant.providers import (
    DeterministicEmbedder,
    Embedder,
    EmbeddingError,
    OllamaEmbedder,
    embed_in_batches,
)
from knowledge_assistant.retrieval import store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(message)


def _log_sanitization_events(events: list[SanitizationEvent]) -> None:
    for event in events:
        logger.info(
            "sanitization_detected doc_id=%s section_id=%s kind=%s",
            event.doc_id,
            event.section_id,
            event.kind,
        )


def _build_embedder(use_deterministic: bool, settings) -> Embedder:
    if use_deterministic:
        return DeterministicEmbedder()
    return OllamaEmbedder(settings.ollama_url, settings.ollama_embed_model)


async def _run_ingestion(
    *,
    corpus: Path,
    chunking: ChunkingMode,
    database_url: str,
    embedder: Embedder,
) -> dict[str, object]:
    if not corpus.is_dir():
        raise PipelineError("inputs", f"corpus directory not found: {corpus}")

    lock_conn = store.connect(database_url, register_pgvector=False)
    lock = store.IngestionLock(lock_conn)
    lock.acquire()
    try:
        store.bootstrap_schema(lock_conn)

        selection = select_current_documents(corpus, chunking)
        sanitization_events = collect_sanitization_events(selection.documents)
        sections_sanitized = len({(e.doc_id, e.section_id) for e in sanitization_events})
        _log_sanitization_events(sanitization_events)

        texts, section_refs = store.prepare_embedding_jobs(selection.documents)

        model_tag, digest_at_start = await embedder.get_model_identity()
        vectors = await embed_in_batches(embedder, texts, section_refs)
        model_tag_end, digest_at_end = await embedder.get_model_identity()
        if digest_at_start != digest_at_end:
            raise PipelineError("verify", "model digest changed during embedding")
        if model_tag != model_tag_end:
            raise PipelineError("verify", "model tag changed during embedding")

        build_id = uuid.uuid4()
        store.publish_snapshot(
            lock_conn,
            selection.documents,
            vectors,
            model_tag=model_tag,
            model_digest=digest_at_end,
            chunking_mode=chunking,
            build_id=build_id,
        )

        metadata = store.fetch_metadata(lock_conn)
        if metadata is None:
            raise PipelineError("verify", "metadata row missing after publish")
        expected_docs = len(selection.documents)
        expected_sections = sum(len(doc.sections) for doc in selection.documents)
        if metadata.document_count != expected_docs or metadata.section_count != expected_sections:
            raise PipelineError("verify", "metadata counts do not match published snapshot")
        if metadata.model_digest != digest_at_end:
            raise PipelineError("verify", "metadata digest does not match model")

        probes = _run_probes(lock_conn, selection.documents, vectors)
        team_counts = store.team_document_counts(lock_conn)

        return {
            "files_read": selection.files_read,
            "versions_skipped": selection.versions_skipped,
            "documents": expected_docs,
            "sections_published": expected_sections,
            "sections_sanitized": sections_sanitized,
            "build_id": str(build_id),
            "embedding_model": model_tag,
            "model_digest": digest_at_end,
            "embedding_dim": metadata.embedding_dim,
            "chunking_mode": chunking,
            "team_counts": team_counts,
            "probes": probes,
        }
    finally:
        lock.release()
        lock_conn.close()


def _authorized_teams_for_hits(
    conn,
    hits: list[tuple[str, str, float]],
) -> list[str]:
    doc_ids = [doc_id for doc_id, _, _ in hits]
    teams_by_doc = store.document_teams_for_ids(conn, doc_ids)
    return [teams_by_doc[doc_id] for doc_id in doc_ids if doc_id in teams_by_doc]


def _run_probes(
    conn,
    documents,
    vectors: list[list[float]],
) -> dict[str, object]:
    keyword_hits = store.keyword_search(conn, "general", "badge readers", limit=5)
    probe: dict[str, object] = {
        "gin_index": store.index_has_gin_keyword_index(conn),
        "keyword_badge_readers_hits": len(keyword_hits),
    }

    if not documents or not vectors:
        return probe

    doc_id = documents[0].meta.doc_id
    section_id = documents[0].sections[0].section_id
    stored = store.fetch_section_embedding(conn, doc_id, section_id)
    distance_hits = store.vector_search(conn, "general", stored, limit=1)
    if distance_hits:
        probe["self_cosine_distance"] = distance_hits[0][2]

    keyword_stop = store.keyword_search(conn, "general", "the and of", limit=5)
    vector_stop = store.vector_search(conn, "general", vectors[0], limit=5)
    probe["keyword_stop_hits"] = len(keyword_stop)
    probe["vector_stop_hits"] = len(vector_stop)

    hr_keyword = store.keyword_search(conn, "hr", "policy", limit=20)
    general_keyword = store.keyword_search(conn, "general", "policy", limit=20)
    general_teams = set(_authorized_teams_for_hits(conn, general_keyword))
    hr_teams = set(_authorized_teams_for_hits(conn, hr_keyword))
    probe["general_policy_hits"] = len(general_keyword)
    probe["hr_policy_hits"] = len(hr_keyword)
    probe["general_only_shared_teams"] = general_teams <= {"all"}
    probe["hr_includes_restricted"] = bool(hr_teams & {"hr", "finance"} or "all" in hr_teams)

    fused = store.hybrid_search_smoke(conn, "general", "badge readers", vectors[0], limit=5)
    probe["rrf_candidates"] = len(fused)

    return probe


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    embedder = _build_embedder(args.deterministic, settings)
    if isinstance(embedder, OllamaEmbedder):
        async with embedder:
            summary = await _run_ingestion(
                corpus=args.corpus,
                chunking=args.chunking,
                database_url=settings.database_url,
                embedder=embedder,
            )
    else:
        summary = await _run_ingestion(
            corpus=args.corpus,
            chunking=args.chunking,
            database_url=settings.database_url,
            embedder=embedder,
        )

    label = "deterministic" if args.deterministic else "live_model"
    probes = summary.pop("probes", {})
    team_counts = summary.pop("team_counts", {})
    logger.info(
        "ingestion_summary mode=%s files_read=%s versions_skipped=%s documents=%s "
        "sections_published=%s sections_sanitized=%s build_id=%s embedding_model=%s "
        "model_digest=%s embedding_dim=%s chunking_mode=%s team_counts=%s",
        label,
        summary["files_read"],
        summary["versions_skipped"],
        summary["documents"],
        summary["sections_published"],
        summary["sections_sanitized"],
        summary["build_id"],
        summary["embedding_model"],
        summary["model_digest"],
        summary["embedding_dim"],
        summary["chunking_mode"],
        team_counts,
    )
    logger.info("ingestion_probes mode=%s %s", label, probes)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Offline ingestion for hybrid retrieval index")
    parser.add_argument("--corpus", type=Path, default=Path("/corpus"))
    parser.add_argument(
        "--chunking",
        choices=("subsection", "chapter"),
        default="subsection",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use hash embedder for tests (not a live Ollama model).",
    )
    args = parser.parse_args(argv)

    try:
        exit_code = asyncio.run(_async_main(args))
    except store.IngestionBusyError as exc:
        logger.error("ingestion_failed stage=%s reason=%s", exc.stage, exc)
        sys.exit(2)
    except ParseError as exc:
        logger.error("ingestion_failed stage=parse reason=%s", exc)
        sys.exit(1)
    except EmbeddingError as exc:
        ref = f" section={exc.section_ref}" if exc.section_ref else ""
        logger.error("ingestion_failed stage=%s reason=%s%s", exc.stage, exc, ref)
        sys.exit(1)
    except (PipelineError, store.StoreError) as exc:
        stage = getattr(exc, "stage", "pipeline")
        logger.error("ingestion_failed stage=%s reason=%s", stage, exc)
        sys.exit(1)
    except Exception:
        logger.exception("ingestion_failed stage=unknown reason=unexpected error")
        sys.exit(1)
    else:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()