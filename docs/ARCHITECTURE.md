# Architecture

## Repository layout

```text
.
├── src/knowledge_assistant/
│   ├── main.py                 # FastAPI app
│   ├── config.py               # DATABASE_URL, OLLAMA_* settings
│   ├── providers.py            # Ollama embedding + chat adapters + test doubles
│   ├── auth/
│   │   ├── keys.py               # Bearer API key registry (SHA-256 digests)
│   │   └── policy.py             # Caller team authorization for retrieval
│   ├── api/
│   │   ├── routes.py             # REST routes (GET /health, POST /ask)
│   │   └── answer.py             # Answer handler contract and citation mapping
│   ├── ingestion/
│   │   ├── parser.py           # Front matter, versioning, section split, sanitize
│   │   ├── sanitizer.py        # Prompt-injection pattern removal (fixture scope)
│   │   └── pipeline.py         # CLI: lock → parse → embed → publish → probes
│   ├── retrieval/
│   │   ├── store.py            # PostgreSQL bootstrap, publish, hybrid search + hydration
│   │   ├── service.py          # Authorized search, section lookup, source listing
│   │   └── ranking.py          # Cross-encoder reranking + test doubles
│   ├── evaluation/             # Retrieval CLI (Spec 03) + suite runner (Spec 09)
│   │   └── EVALUATION/         # test_questions_all.md, grading YAML (outside corpus)
│   ├── migrations/
│   │   └── 001_knowledge_index.sql
│   ├── agent/                  # LangGraph answer workflow (Spec 06)
│   └── mcp/                    # (reserved)
├── sample_docs/                # Assessment Markdown corpus (ingestion input)
├── data/                       # Generated runtime data (ignored by Git)
├── tests/{unit,integration}/
├── evaluation_report/          # Suite run logs: report.md, summary.json (gitignored)
├── docs/
├── pyproject.toml, uv.lock, Dockerfile, compose.yaml
```

## Runtime

| Service | Role |
|---|---|
| `api` | Uvicorn on `127.0.0.1:8000`; public `GET /health`, bearer-protected `POST /ask`. |
| `db` | PostgreSQL 16 + pgvector; named volume `pgdata`. |
| `pgadmin` | Web UI on `127.0.0.1:5050` (`profiles: tools`); pre-registers server `db`. |
| `ingest` | One-off index build (`profiles: ingest`); corpus from image `/app/sample_docs` (see Dockerfile). |

## Index (Spec 02)

Three application tables: `documents`, `document_sections`, `index_metadata` (singleton row per
database). Publication replaces the snapshot inside one transaction after embeddings are validated.
An advisory lock prevents concurrent writers.

Spec 03 retrieval service (`RetrievalService`):

- Validates caller team and question length before embeddings or SQL.
- Embeds `search_query: …` once, checks index metadata digest/dimension, then reads keyword and
  vector candidates inside a repeatable-read snapshot, fuses with RRF, hydrates bodies, reranks with a
  local cross-encoder, and returns up to five `Evidence` rows.

Hybrid retrieval at the database layer:

- **Keyword:** `websearch_to_tsquery('english', …)` on weighted `tsvector` (title/headings A, body B).
- **Vector:** exact cosine distance `embedding <=> query` over authorized teams.
- **Fusion:** reciprocal rank fusion (k=60) with stable ID tie-breaks.

Authorization: General callers match `team = all` only; HR matches `all` + `hr`; Finance matches
`all` + `finance`.