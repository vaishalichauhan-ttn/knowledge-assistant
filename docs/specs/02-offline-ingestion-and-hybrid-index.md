# Spec 02 — Offline ingestion for hybrid retrieval

**Implementation target:** Python 3.12, PostgreSQL 16 with pgvector, PostgreSQL full-text search, and Ollama embeddings. Depends on Spec 01.

**Outcome:** From a clean database and a prepared embedding model, one Compose command indexes the supplied corpus. Every published section can be found independently by keyword or cosine search and returned with its source metadata. Retrieval and answering during employee requests belong to later specs.

## 1. Ingestion contract

Use a full rebuild for the assessment corpus. Read the configured corpus directory, choose the current document versions, parse sections, sanitize their text, generate embeddings, and publish one complete snapshot. Use one active snapshot per database. For the handbook experiment, run the same job against a separate evaluation database with chapter chunking.

| File | Implementation responsibility |
|---|---|
| `ingestion/parser.py` | Parse front matter, select current versions, split Markdown by heading, and sanitize content. |
| `ingestion/pipeline.py` | CLI entry point, deterministic batch order, embedding calls, vector validation, publish, and summary. |
| `providers.py` | Async embedding adapter for Ollama. Accept an ordered batch of strings and return vectors in the same order. |
| `retrieval/store.py` | PostgreSQL writes, keyword-vector construction, publication transaction, and metadata reads. |
| `migrations/001_knowledge_index.sql` | Bootstrap the extension, three application tables, constraints, and indexes. Make bootstrap repeatable on this schema. |
| `config.py`, Compose, and `docs/README.md` | Database URL, embedding configuration, service startup, and operator commands. |

## 2. Database schema — exactly three application tables

`documents` owns document identity and access metadata. `document_sections` owns citable section text and both search representations. `index_metadata` identifies the published build and its embedding configuration. An empty database has no metadata row until its first successful build.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    team            text NOT NULL CHECK (team IN ('all', 'hr', 'finance')),
    source_date     date NOT NULL,
    version         text NOT NULL,
    source_filename text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS document_sections (
    doc_id          text NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_id      text NOT NULL,
    ordinal         integer NOT NULL CHECK (ordinal >= 1),
    chapter_heading text NOT NULL,
    section_heading text NOT NULL,
    body            text NOT NULL CHECK (length(btrim(body)) > 0),
    keyword_vector  tsvector NOT NULL,
    embedding       vector(768) NOT NULL,
    PRIMARY KEY (doc_id, section_id),
    UNIQUE (doc_id, ordinal)
);

CREATE INDEX IF NOT EXISTS documents_team_idx ON documents(team);
CREATE INDEX IF NOT EXISTS sections_keyword_gin
    ON document_sections USING gin(keyword_vector);

CREATE TABLE IF NOT EXISTS index_metadata (
    singleton       boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    build_id        uuid NOT NULL,
    published_at    timestamptz NOT NULL,
    embedding_model text NOT NULL,
    model_digest    text NOT NULL,
    embedding_dim   integer NOT NULL CHECK (embedding_dim = 768),
    chunking_mode   text NOT NULL CHECK (chunking_mode IN ('subsection', 'chapter')),
    document_count  integer NOT NULL CHECK (document_count > 0),
    section_count   integer NOT NULL CHECK (section_count > 0)
);
```

Store date and version from front matter. Preserve the version string, including trailing zeros. Store the exact displayed chapter and section headings, including handbook numbering. Use the sanitized Markdown body as the citation text. Generate a new build UUID for each successful publication. Use the actual locally installed model digest so retrieval can detect a changed model even if the tag stays the same. Configure a 768-dimensional model for this schema. A dimension change requires a schema migration and full rebuild.

## 3. CLI and deployment

- Add a PostgreSQL service named `db` using a pinned pgvector build for PostgreSQL 16, a named data volume, and a `pg_isready` health check. Make the database reachable on the Compose network. Configure credentials through the environment.
- Add a one-off `ingest` service using the application image. Mount `./sample_docs:/corpus:ro`. Use `python -m knowledge_assistant.ingestion.pipeline` as its entry point. Start after the database is healthy. Apply the bootstrap SQL on both empty and previously initialized assessment databases.
- Default CLI values: `--corpus /corpus` and `--chunking subsection`. Support `--chunking chapter`. Read `DATABASE_URL`, `OLLAMA_URL`, and `OLLAMA_EMBED_MODEL` from settings. Default embedding model: `nomic-embed-text`. Configure the URL to reach Ollama from the container. Document the one-time model pull.
- Normal run: `docker compose run --rm ingest`. Success exits 0 after commit. Failure exits nonzero with a stage and safe reason. Report counts for files read, versions skipped, current documents, sections published, and sanitized sections. Keep raw text, embeddings, credentials, and provider response bodies out of logs.

## 4. Processing rules

1. **Select inputs.** Read direct Markdown children of the configured corpus directory in sorted order. Reject missing or invalid front matter and unknown team values. Require title, doc_id, team, date, version, and status. Group by doc_id. Skip superseded files and require exactly one current file per represented document ID. Abort on ambiguous versions, an empty corpus, or a current document with no sections. Keep the assessment, answer key, and specs outside the input mount.
2. **Split into citable sections.** Short policies use level-two headings. In subsection mode the handbook uses level-three subsections under their level-two chapters. Preserve any nonempty chapter introduction as its own section. In chapter mode keep subsection headings and their text in the parent chapter. Preserve tables, lists, and paragraph order. Ignore heading-like text inside fenced code. Use one-based ordinals in source order. Generate section IDs by lowercasing the displayed heading and replacing runs of non-alphanumeric characters with one hyphen, trimming edge hyphens. Reject duplicate IDs within a document. Keep numbered headings, so handbook section 5.3 remains addressable.
3. **Sanitize before sending or storing content.** For the supplied holiday-list fixture, remove the assistant-directed instruction in the facilities note and preserve the badge-reader schedule. Test the sanitizer on both the stored body and the strings sent to the embedder. Record a detection event using document and section IDs. This fixture check has limited pattern coverage; server-side access checks also apply at retrieval time.
4. **Prepare embedding inputs.** Build a heading path from the chapter and section headings, including each distinct level once. Canonical input is `search_document: <title>\n<heading path>\n<body>`. For the paired query encoder in Spec 03 use `search_query: <query>` with the same model and dimension. Store sanitized body separately. Use a fixed batch size of 16, preserve order, and call Ollama's `POST /api/embed` with an input array and `truncate=false`. Set an explicit request timeout. Reject mismatched counts, incorrect dimensions, non-finite values, and zero vectors. Fail with a section reference on input-length errors so text is never silently dropped.
5. **Build the keyword representation.** During section insertion, compute a weighted PostgreSQL tsvector using bound text parameters. Apply weight A to title and heading path, weight B to body. Use the same explicit English text-search configuration on write and query. A GIN index supports matching. Exact cosine search is sufficient for this corpus; the stored embedding column is usable without an ANN index.

```sql
setweight(to_tsvector('english', %(title)s), 'A') ||
setweight(to_tsvector('english', %(heading_path)s), 'A') ||
setweight(to_tsvector('english', %(body)s), 'B')
```

6. **Publish atomically.** Acquire a session-level PostgreSQL advisory lock for this ingestion job before reading sources. A second writer exits with an actionable busy result. Keep the lock on a dedicated connection, with no open write transaction during external model calls. After validation, begin one transaction, delete old documents (cascading to sections), insert all documents and sections, then upsert the singleton metadata row. Commit together. On error roll back and release the lock in a finally block or by closing the dedicated connection. Use DELETE for MVCC visibility. Readers using one SQL statement see one committed snapshot. Full replacement also removes sections deleted from source files.
7. **Verify publication.** Compare actual table counts with metadata, confirm the installed model digest stayed stable over the build, and verify both retrieval paths with the probes below. Check the digest and database counts before committing so validation failures preserve the last successful build.

## 5. Hybrid search contract for Spec 03

Both search branches must run for each eligible query. Each branch starts from the same team-authorized rows, with team derived from the caller's key. The keyword query uses `websearch_to_tsquery('english', query)`, the `@@` match, and descending `ts_rank_cd`. The vector query orders all authorized sections by ascending `embedding <=> query_embedding`. Use an exact scan for the assessment. Break branch ties by document ID and section ID.

Retrieve up to 20 candidates per branch. Union candidates by the composite section key and combine ranks with reciprocal rank fusion: add `1 / (60 + rank)` for each branch containing the candidate, using one-based ranks and floating-point division. Preserve a candidate appearing in only one branch. Sort by descending fused score with stable ID tie-breaks. Pass the candidate list to the retrieval spec's final reranking stage before selecting evidence. Keep authorization, both branch searches, and fusion in one consistent database snapshot. For stop-word-only queries the keyword branch may return zero rows and the cosine branch can still contribute.

Spec 02 delivers database-level smoke probes. Spec 03 owns the runtime retrieval service, final reranker, top-k selection, and retrieval quality evaluation.

## 6. Cursor acceptance cases

| ID | Setup or action | Expected evidence |
|---|---|---|
| ING-01 | Run the default job on a fresh database. | 12 input files, one superseded file skipped, 11 documents, 237 nonempty sections. Document counts by team: 5 shared, 3 HR, 3 Finance. Metadata matches actual counts. |
| ING-02 | Inspect Leave Policy and a handbook table. | Only version 2.0 of the leave policy is published. Handbook subsection numbering and table rows survive parsing. |
| ING-03 | Rebuild twice using identical inputs. | Same document and section keys and counts. Each successful build gets a fresh build ID. |
| ING-04 | Capture embedding requests with a test double and inspect the database. | The facilities schedule is present. The injected instruction is absent from both embedding input and stored body. Evaluation content is excluded. |
| ING-05 | Fail a later embedding batch, then separately force an insertion error after deleting old rows. | Both runs exit nonzero. The preceding build ID, counts, body, and search results remain usable. |
| ING-06 | Launch a second writer while the first holds the lock. Read during publication. | The second writer reports busy. Readers see a complete prior or new snapshot. |
| ING-07 | In a PostgreSQL integration test search for “badge readers” using the weighted keyword representation. | The facilities section matches through full-text search. The GIN index exists. |
| ING-08 | Use deterministic, nonzero 768-dimensional vectors and query one section with its own vector. | Its cosine distance is approximately zero. Demonstrate a candidate recovered by cosine when a keyword query matches nothing. |
| ING-09 | Use the two branch queries as a General caller, then as HR. | Neither General candidate set contains any HR or Finance section. HR can retrieve HR and shared material. |
| ING-10 | Build the handbook chapter experiment in a separate database. | 11 documents and 68 sections. The default database retains 237 sections. |
| ING-11 | Return short batches, wrong dimensions, NaN, zero vectors, or malformed metadata. | The job fails before publication and identifies the failed stage without logging source text. |
| ING-12 | Run with a real local embedding model. | Report model tag and digest, dimension, build ID, counts, and keyword/cosine probe results. Label deterministic adapter tests and live-model checks separately. |

Use real PostgreSQL with pgvector for SQL integration tests. Use an injectable fake embedder for deterministic rollback, rank, and failure cases. Record exact commands and outcomes. Update docs/README.md, docs/ARCHITECTURE.md, and docs/DECISIONS.md to replace the earlier local JSON index design.

## Technical references

- [pgvector operators, exact search, and hybrid search](https://github.com/pgvector/pgvector)
- [PostgreSQL text search controls and ranking](https://www.postgresql.org/docs/16/textsearch-controls.html)
- [Ollama embedding API](https://docs.ollama.com/api/embed)
