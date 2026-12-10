from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from knowledge_assistant.auth.policy import CallerTeam, authorized_teams_for_caller
from knowledge_assistant.config import EMBEDDING_DIMENSION, INGESTION_ADVISORY_LOCK_KEY
from knowledge_assistant.ingestion.parser import (
    ChunkingMode,
    ParsedDocument,
    build_document_embed_text,
    build_heading_path,
)
from knowledge_assistant.retrieval.errors import RetrievalError
from knowledge_assistant.retrieval.types import (
    Evidence,
    HydratedCandidate,
    SearchSnapshot,
    SourceSummary,
)

logger = logging.getLogger(__name__)


class StoreError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(message)


class IngestionBusyError(StoreError):
    pass


def _vector_row_to_list(value: object) -> list[float]:
    to_list = getattr(value, "to_list", None)
    if callable(to_list):
        return [float(x) for x in to_list()]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [float(x) for x in value]
    raise StoreError("probe", "unexpected embedding type")


@dataclass(frozen=True, slots=True)
class IndexMetadata:
    build_id: uuid.UUID
    published_at: datetime
    embedding_model: str
    model_digest: str
    embedding_dim: int
    chunking_mode: ChunkingMode
    document_count: int
    section_count: int


def migration_sql_path() -> Path:
    return Path(
        resources.files("knowledge_assistant").joinpath("migrations/001_knowledge_index.sql")
    )


def bootstrap_schema(conn: psycopg.Connection) -> None:
    sql_text = migration_sql_path().read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql_text)
    conn.commit()
    register_vector(conn)


class IngestionLock:
    def __init__(self, conn: psycopg.Connection) -> None:
        self._conn = conn
        self._held = False

    def acquire(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT pg_try_advisory_lock(%s) AS acquired",
                (INGESTION_ADVISORY_LOCK_KEY,),
            )
            row = cur.fetchone()
        self._conn.commit()
        if not row or not row["acquired"]:
            raise IngestionBusyError(
                "lock",
                "another ingestion job holds the advisory lock; retry later",
            )
        self._held = True

    def release(self) -> None:
        if not self._held:
            return
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_unlock(%s)",
                (INGESTION_ADVISORY_LOCK_KEY,),
            )
        self._conn.commit()
        self._held = False


def connect(database_url: str, *, register_pgvector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(database_url, row_factory=dict_row)
    if register_pgvector:
        register_vector(conn)
    return conn


def publish_snapshot(
    conn: psycopg.Connection,
    documents: Sequence[ParsedDocument],
    embeddings: Sequence[Sequence[float]],
    *,
    model_tag: str,
    model_digest: str,
    chunking_mode: ChunkingMode,
    build_id: uuid.UUID,
) -> None:
    if len(embeddings) != sum(len(doc.sections) for doc in documents):
        raise StoreError("publish", "embedding count does not match sections")

    document_count = len(documents)
    section_count = sum(len(doc.sections) for doc in documents)
    if document_count == 0 or section_count == 0:
        raise StoreError("publish", "cannot publish empty snapshot")

    embed_index = 0
    try:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents")
                for doc in documents:
                    meta = doc.meta
                    cur.execute(
                        """
                        INSERT INTO documents (
                            doc_id, title, team, source_date, version, source_filename
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            meta.doc_id,
                            meta.title,
                            meta.team,
                            meta.source_date,
                            meta.version,
                            meta.source_filename,
                        ),
                    )
                    for section in doc.sections:
                        heading_path = build_heading_path(
                            section.chapter_heading,
                            section.section_heading,
                        )
                        vector = embeddings[embed_index]
                        embed_index += 1
                        cur.execute(
                            """
                            INSERT INTO document_sections (
                                doc_id, section_id, ordinal, chapter_heading, section_heading,
                                body, keyword_vector, embedding
                            ) VALUES (
                                %s, %s, %s, %s, %s, %s,
                                setweight(to_tsvector('english', %s), 'A')
                                || setweight(to_tsvector('english', %s), 'A')
                                || setweight(to_tsvector('english', %s), 'B'),
                                %s
                            )
                            """,
                            (
                                meta.doc_id,
                                section.section_id,
                                section.ordinal,
                                section.chapter_heading,
                                section.section_heading,
                                section.body,
                                meta.title,
                                heading_path,
                                section.body,
                                vector,
                            ),
                        )

                cur.execute(
                    """
                    INSERT INTO index_metadata (
                        singleton, build_id, published_at, embedding_model, model_digest,
                        embedding_dim, chunking_mode, document_count, section_count
                    ) VALUES (
                        true, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (singleton) DO UPDATE SET
                        build_id = EXCLUDED.build_id,
                        published_at = EXCLUDED.published_at,
                        embedding_model = EXCLUDED.embedding_model,
                        model_digest = EXCLUDED.model_digest,
                        embedding_dim = EXCLUDED.embedding_dim,
                        chunking_mode = EXCLUDED.chunking_mode,
                        document_count = EXCLUDED.document_count,
                        section_count = EXCLUDED.section_count
                    """,
                    (
                        build_id,
                        datetime.now(UTC),
                        model_tag,
                        model_digest,
                        EMBEDDING_DIMENSION,
                        chunking_mode,
                        document_count,
                        section_count,
                    ),
                )

                cur.execute("SELECT COUNT(*) AS count FROM documents")
                actual_docs = int(cur.fetchone()["count"])
                cur.execute("SELECT COUNT(*) AS count FROM document_sections")
                actual_sections = int(cur.fetchone()["count"])
                if actual_docs != document_count or actual_sections != section_count:
                    raise StoreError(
                        "publish",
                        "metadata counts do not match published tables",
                    )
    except StoreError:
        raise
    except Exception as exc:
        raise StoreError("publish", "publication failed") from exc


def fetch_metadata(conn: psycopg.Connection) -> IndexMetadata | None:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT build_id, published_at, embedding_model, model_digest, embedding_dim,
                   chunking_mode, document_count, section_count
            FROM index_metadata
            WHERE singleton = true
            """
        )
        row = cur.fetchone()
    if not row:
        return None
    return IndexMetadata(
        build_id=row["build_id"],
        published_at=row["published_at"],
        embedding_model=row["embedding_model"],
        model_digest=row["model_digest"],
        embedding_dim=row["embedding_dim"],
        chunking_mode=row["chunking_mode"],
        document_count=row["document_count"],
        section_count=row["section_count"],
    )


def team_document_counts(conn: psycopg.Connection) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT team, COUNT(*) AS count
            FROM documents
            GROUP BY team
            ORDER BY team
            """
        )
        rows = cur.fetchall()
    return {row["team"]: int(row["count"]) for row in rows}


def keyword_search(
    conn: psycopg.Connection,
    caller: CallerTeam,
    query: str,
    *,
    limit: int = 20,
) -> list[tuple[str, str, float]]:
    teams = authorized_teams_for_caller(caller)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT s.doc_id, s.section_id,
                   ts_rank_cd(s.keyword_vector, websearch_to_tsquery('english', %s)) AS rank
            FROM document_sections s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.team = ANY(%s)
              AND s.keyword_vector @@ websearch_to_tsquery('english', %s)
            ORDER BY rank DESC, s.doc_id ASC, s.section_id ASC
            LIMIT %s
            """,
            (query, list(teams), query, limit),
        )
        rows = cur.fetchall()
    return [(row["doc_id"], row["section_id"], float(row["rank"])) for row in rows]


def vector_search(
    conn: psycopg.Connection,
    caller: CallerTeam,
    query_embedding: Sequence[float],
    *,
    limit: int = 20,
) -> list[tuple[str, str, float]]:
    teams = authorized_teams_for_caller(caller)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT s.doc_id, s.section_id,
                   (s.embedding <=> %s::vector) AS distance
            FROM document_sections s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.team = ANY(%s)
            ORDER BY distance ASC, s.doc_id ASC, s.section_id ASC
            LIMIT %s
            """,
            (list(query_embedding), list(teams), limit),
        )
        rows = cur.fetchall()
    return [(row["doc_id"], row["section_id"], float(row["distance"])) for row in rows]


def document_teams_for_ids(conn: psycopg.Connection, doc_ids: Sequence[str]) -> dict[str, str]:
    if not doc_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT doc_id, team FROM documents WHERE doc_id = ANY(%s)",
            (list(doc_ids),),
        )
        rows = cur.fetchall()
    return {row["doc_id"]: row["team"] for row in rows}


def hybrid_search_smoke(
    conn: psycopg.Connection,
    caller: CallerTeam,
    query: str,
    query_embedding: Sequence[float],
    *,
    limit: int = 20,
) -> list[tuple[str, str, float]]:
    """Run both branches and fuse ranks (Spec 02 smoke probe; Spec 03 extends)."""
    keyword_hits = keyword_search(conn, caller, query, limit=limit)
    vector_hits = vector_search(conn, caller, query_embedding, limit=limit)
    return reciprocal_rank_fusion(keyword_hits, vector_hits)


def _row_to_hydrated(
    row: dict[str, object],
    *,
    fused_score: float,
    fused_rank: int,
) -> HydratedCandidate:
    return HydratedCandidate(
        doc_id=str(row["doc_id"]),
        section_id=str(row["section_id"]),
        title=str(row["title"]),
        version=str(row["version"]),
        source_date=row["source_date"],  # type: ignore[arg-type]
        chapter_heading=str(row["chapter_heading"]),
        section_heading=str(row["section_heading"]),
        body=str(row["body"]),
        fused_score=fused_score,
        fused_rank=fused_rank,
    )


def hydrate_fused_candidates(
    conn: psycopg.Connection,
    caller: CallerTeam,
    fused: list[tuple[str, str, float]],
) -> list[HydratedCandidate]:
    """Load bodies for fused keys; omit rows filtered out by the caller team predicate."""
    if not fused:
        return []
    teams = authorized_teams_for_caller(caller)
    keys = [(doc_id, section_id) for doc_id, section_id, _score in fused]
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.doc_id, d.title, d.version, d.source_date,
                   s.section_id, s.chapter_heading, s.section_heading, s.body
            FROM document_sections s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.team = ANY(%s)
              AND (s.doc_id, s.section_id) IN (
                  SELECT * FROM unnest(%s::text[], %s::text[]) AS t(doc_id, section_id)
              )
            """,
            (
                list(teams),
                [doc_id for doc_id, _section_id in keys],
                [section_id for _doc_id, section_id in keys],
            ),
        )
        rows = {((row["doc_id"], row["section_id"])): row for row in cur.fetchall()}

    hydrated: list[HydratedCandidate] = []
    for rank, (doc_id, section_id, fused_score) in enumerate(fused, start=1):
        row = rows.get((doc_id, section_id))
        if row is None:
            continue
        hydrated.append(
            _row_to_hydrated(
                row,
                fused_score=fused_score,
                fused_rank=rank,
            )
        )
    return hydrated


def repeatable_read_snapshot[T](
    conn: psycopg.Connection,
    operation: Callable[[psycopg.Connection], T],
) -> T:
    # Spec 03 §3.2: keep metadata, branch ranks, and hydrated bodies on one published build.
    with conn.cursor() as cur:
        cur.execute("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
    try:
        result = operation(conn)
    except Exception:
        with conn.cursor() as cur:
            cur.execute("ROLLBACK")
        raise
    with conn.cursor() as cur:
        cur.execute("COMMIT")
    return result


def read_authorized_search_snapshot(
    conn: psycopg.Connection,
    caller: CallerTeam,
    question: str,
    query_embedding: Sequence[float],
    *,
    branch_limit: int = 20,
) -> SearchSnapshot:
    metadata = fetch_metadata(conn)
    if metadata is None:
        raise RetrievalError("index", "no published index")
    keyword_hits = keyword_search(conn, caller, question, limit=branch_limit)
    vector_hits = vector_search(conn, caller, query_embedding, limit=branch_limit)
    fused = reciprocal_rank_fusion(keyword_hits, vector_hits)
    candidates = hydrate_fused_candidates(conn, caller, fused)
    return SearchSnapshot(
        build_id=metadata.build_id,
        keyword_hits=keyword_hits,
        vector_hits=vector_hits,
        candidates=candidates,
    )


def fetch_authorized_section(
    conn: psycopg.Connection,
    caller: CallerTeam,
    doc_id: str,
    section_id: str,
) -> Evidence | None:
    teams = authorized_teams_for_caller(caller)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.doc_id, d.title, d.version, d.source_date,
                   s.section_id, s.chapter_heading, s.section_heading, s.body
            FROM document_sections s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE s.doc_id = %s
              AND s.section_id = %s
              AND d.team = ANY(%s)
            """,
            (doc_id, section_id, list(teams)),
        )
        row = cur.fetchone()
    if not row:
        return None
    return Evidence(
        doc_id=str(row["doc_id"]),
        section_id=str(row["section_id"]),
        title=str(row["title"]),
        version=str(row["version"]),
        source_date=row["source_date"],  # type: ignore[arg-type]
        chapter_heading=str(row["chapter_heading"]),
        section_heading=str(row["section_heading"]),
        body=str(row["body"]),
    )


def list_authorized_sources(
    conn: psycopg.Connection,
    caller: CallerTeam,
) -> list[SourceSummary]:
    teams = authorized_teams_for_caller(caller)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, title, version, source_date
            FROM documents
            WHERE team = ANY(%s)
            ORDER BY title ASC, doc_id ASC
            """,
            (list(teams),),
        )
        rows = cur.fetchall()
    return [
        SourceSummary(
            doc_id=str(row["doc_id"]),
            title=str(row["title"]),
            version=str(row["version"]),
            source_date=row["source_date"],  # type: ignore[arg-type]
        )
        for row in rows
    ]


def reciprocal_rank_fusion(
    keyword_hits: list[tuple[str, str, float]],
    vector_hits: list[tuple[str, str, float]],
    *,
    k: int = 60,
) -> list[tuple[str, str, float]]:
    scores: dict[tuple[str, str], float] = {}
    for rank, (doc_id, section_id, _score) in enumerate(keyword_hits, start=1):
        key = (doc_id, section_id)
        scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
    for rank, (doc_id, section_id, _score) in enumerate(vector_hits, start=1):
        key = (doc_id, section_id)
        scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
    return sorted(
        ((doc_id, section_id, score) for (doc_id, section_id), score in scores.items()),
        key=lambda item: (-item[2], item[0], item[1]),
    )


def index_has_gin_keyword_index(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT 1
            FROM pg_indexes
            WHERE indexname = 'sections_keyword_gin'
            LIMIT 1
            """
        )
        return cur.fetchone() is not None


def fetch_section_embedding(conn: psycopg.Connection, doc_id: str, section_id: str) -> list[float]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT embedding
            FROM document_sections
            WHERE doc_id = %s AND section_id = %s
            """,
            (doc_id, section_id),
        )
        row = cur.fetchone()
    if not row:
        raise StoreError("probe", "section not found")
    return _vector_row_to_list(row["embedding"])


def prepare_embedding_jobs(documents: Sequence[ParsedDocument]) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    refs: list[str] = []
    for doc in documents:
        for section in doc.sections:
            texts.append(
                build_document_embed_text(
                    doc.meta.title,
                    section.chapter_heading,
                    section.section_heading,
                    section.body,
                )
            )
            refs.append(f"{doc.meta.doc_id}/{section.section_id}")
    return texts, refs