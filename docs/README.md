# Secure Knowledge Assistant

Feature specs live in [`specs/`](specs/). See [ARCHITECTURE.md](ARCHITECTURE.md) for the layout and
[DECISIONS.md](DECISIONS.md) for technology choices.

## Prerequisites

- Docker with Compose v2
- [`uv`](https://docs.astral.sh/uv/) and Python 3.12 (local development)
- For full ingestion: [Ollama](https://ollama.com/) with the embedding model pulled once:

```bash
ollama pull nomic-embed-text
```

Populate `sample_docs/` with the assessment Markdown corpus (direct children only). The Dockerfile
copies it into the image at `/app/sample_docs` for `docker compose run ingest`. After you change
corpus files, **rebuild** (`docker compose build ingest`) before ingesting again. For fast iteration
without rebuild, use host ingest with `--corpus sample_docs` below.

## Run the API with Docker

From the repository root:

```bash
docker compose config
docker compose up api --build -d --wait
curl --fail --silent http://127.0.0.1:8000/health   # {"status":"ok"}
docker compose exec -T api id -u                    # nonzero UID
docker compose down
```

The API is published on `127.0.0.1:8000`. PostgreSQL (`db`) starts when requested by a service that
depends on it (for example ingestion).

## Build the hybrid index (Spec 02)

Start PostgreSQL from the repository root (use the real folder name on disk, e.g.
`Knowledge_assistant` under `Documents/Learning/`).

**Host ingest** (live `sample_docs/`, no image rebuild). Ollama on `127.0.0.1:11434`:

```bash
docker compose up -d db
export DATABASE_URL=postgresql://knowledge:knowledge@127.0.0.1:5432/knowledge
export OLLAMA_URL=http://127.0.0.1:11434
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs
```

Deterministic run (tests, no Ollama):

```bash
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs --deterministic
```

**In-container ingest** (corpus from image; rebuild after editing `sample_docs/`):

```bash
docker compose up -d db
docker compose build ingest
docker compose run --rm ingest
```

(`ingest` uses a Compose profile; `run ingest` activates it.)

Uses `--corpus /app/sample_docs` (from `COPY sample_docs` in the Dockerfile). Chunking default
`subsection`; model `nomic-embed-text`. Environment: `DATABASE_URL`, `OLLAMA_URL`,
`OLLAMA_EMBED_MODEL`.

Deterministic in-container:

```bash
docker compose run --rm ingest \
  python -m knowledge_assistant.ingestion.pipeline --corpus /app/sample_docs --deterministic
```

Optional live mount (when Docker has file-sharing access):

```bash
docker compose run --rm -v "$PWD/sample_docs:/corpus:ro" ingest \
  python -m knowledge_assistant.ingestion.pipeline --corpus /corpus
```

Chapter-level handbook experiment (separate database recommended):

```bash
export DATABASE_URL=postgresql://knowledge:knowledge@127.0.0.1:5432/knowledge_chapter
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs --chunking chapter
```

### Docker error: `mkdir .../Documents/Learning: operation not permitted`

This came from bind-mounting `./sample_docs` on macOS. **Default ingest no longer bind-mounts**; it
uses `/app/sample_docs` from the image. Rebuild after corpus changes, or use **host ingest** /
optional `-v ...:/corpus` in the README above.

## Local development

```bash
uv sync
uv run uvicorn knowledge_assistant.main:app --app-dir src --reload
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

PostgreSQL integration tests need a running database:

```bash
export TEST_DATABASE_URL=postgresql://knowledge:knowledge@127.0.0.1:5432/knowledge
docker compose up -d db
uv run pytest tests/integration -q
```

Browse tables with pgAdmin (local dev only):

```bash
docker compose --profile tools up -d db pgadmin
open http://127.0.0.1:5050
```

Sign in with `admin@local.dev` / `knowledge`. Open **Knowledge (db)** and enter the database password
`knowledge` when prompted. Tables live under **Schemas → public**.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.