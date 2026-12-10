# Decisions

## Python 3.12 with uv

Python is pinned to 3.12 (`requires-python`). `uv` manages the environment and `uv.lock` is committed
so local and container installs resolve identical versions. The app uses a `src/` layout and is
installed into the project venv in editable mode (`tool.uv.package = true`, hatchling) so
`uv run python -m knowledge_assistant.*` works without setting `PYTHONPATH`. Docker installs with
`uv sync --frozen --no-dev`, which fails if the lockfile is out of date.

## FastAPI and Uvicorn

FastAPI provides async request handling suited to async Ollama embedding calls. Uvicorn serves the
HTTP API.

## PostgreSQL 16 + pgvector hybrid index

The knowledge index lives in PostgreSQL instead of a local JSON vector file:

- **Identity and ACL** metadata on `documents.team` (`all`, `hr`, `finance`).
- **Citable sections** on `document_sections` with sanitized Markdown bodies.
- **Keyword** search via English `tsvector` + GIN (`sections_keyword_gin`).
- **Semantic** search via fixed **768-dimensional** `vector` columns and exact cosine distance for the
  assessment corpus (no ANN index required).

Each successful ingestion publishes a full snapshot (delete + insert) and updates a single
`index_metadata` row with build UUID, model tag, model digest, and counts.

## Ollama embeddings

The default model is `nomic-embed-text`. Ingestion calls `POST /api/embed` with batched inputs
(`truncate=false`), prefixes document text with `search_document:`, and records the model digest from
`POST /api/show` so tag changes without digest bumps are detectable.

## Local cross-encoder reranking (Spec 03)

Retrieval reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers` (optional
`uv sync --group retrieval`). The model loads lazily inside the retrieval process so ingestion and API
health checks do not download weights at startup. Evaluation records the configured reranker id in
`docs/EVALUATION.md`.

## Audit query fingerprints (Spec 05)

Each authenticated, validated `POST /ask` question is logged as a length plus HMAC-SHA256
fingerprint using `AUDIT_HMAC_SECRET`, separate from bearer API keys. The fingerprint supports
correlating repeated questions across requests; it does not allow recovering the original text.
When the secret is unset, the API uses a process-local random secret (fingerprints reset on restart).

## Docker

- `python:3.12-slim` base; `uv` is copied from its official image.
- Dependencies install before application code for layer caching.
- The container runs as a non-root user (UID 10001).
- Compose publishes the API on `127.0.0.1:8000` and PostgreSQL on `127.0.0.1:5432`.
- The `ingest` service uses profile `ingest` so `docker compose up api` does not run indexing.
- `.dockerignore` excludes secrets, caches, tests, and generated `data/` from the build context.