# Secure Knowledge Assistant

Feature specs live in [`docs/specs/`](docs/specs/) (through Spec 08 — streaming). See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the layout and [docs/DECISIONS.md](docs/DECISIONS.md) for
technology choices.

Stack definition: [`compose.yaml`](compose.yaml) (use `docker compose`, Compose v2).

## Quick start (Docker)

From the repository root, with [Docker](#prerequisites) and [Ollama](#prerequisites) on the host
(Ollama listening on `127.0.0.1:11434` before ingest):

```bash
cp .env.example .env
ollama pull nomic-embed-text
docker compose up --build -d --wait
docker compose --profile ingest run --rm ingest
```

`docker compose up` builds and starts the **default** services: `db` and `api` (no service name
required). Optional services use [profiles](https://docs.docker.com/compose/profiles/): `ingest`
(`--profile ingest`, one-off index job) and `pgadmin` (`--profile tools`). Ingest is not part of a
plain `up` so a restart of the API does not re-run the full embedding pipeline.

Build every service image without starting containers: `docker compose build`.

The API listens on `127.0.0.1:8000`. Ingest containers reach host Ollama via `OLLAMA_URL_DOCKER`
(`host.docker.internal`).
After you edit files under `sample_docs/`, run `docker compose build` once before ingest so the image
copy stays current (skip that step if you use host ingest).

Optional: set `CHAT_PROVIDER`, `CHAT_MODEL`, and provider API keys in `.env` so `POST /ask` runs the
LangGraph workflow instead of `503`.

**Smoke checks:**

```bash
curl --fail --silent http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer general_key" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do full-time employees get?"}'
```

Without chat configuration the ask call returns `{"error":"Knowledge service unavailable"}` (expected).
With index + chat configured you get `answer` and `citations` JSON.

Stop everything: `docker compose down`.

## Environment

Copy the example file and edit credentials if needed (`cp .env.example .env`).

Compose loads variables with `env_file` on each service (`.env.example`, then optional `.env`). The
`api` and `ingest` services set `DATABASE_URL` and `OLLAMA_URL` from `DATABASE_URL_DOCKER` /
`OLLAMA_URL_DOCKER` in that file (Compose substitution). Host-side `uv run` uses `DATABASE_URL` /
`OLLAMA_URL` via `pydantic-settings`.

## Prerequisites

- Docker with Compose v2
- [`uv`](https://docs.astral.sh/uv/) and Python 3.12 (local development)
- [Ollama](https://ollama.com/) on the host for embeddings (`ollama pull nomic-embed-text` is in
  [quick start](#quick-start-docker))

The assessment corpus is in [`sample_docs/`](sample_docs/) (Markdown files as direct children of that
folder). [Quick start](#quick-start-docker) ingests from a copy baked into the image at build time; run
`docker compose build` before ingest again if you change corpus files locally. For iteration without
rebuilding the image, use [host ingest](#build-the-hybrid-index-spec-02) against `./sample_docs`.

## Run the API with Docker

Validate and run (same as [quick start](#quick-start-docker)):

```bash
docker compose config
docker compose up --build -d --wait
curl --fail --silent http://127.0.0.1:8000/health   # {"status":"ok"}
docker compose exec -T api id -u                    # nonzero UID (runs as user `app`)
```

The API is on `127.0.0.1:8000`. The container healthcheck allows up to ~120s on first start while the
cross-encoder reranker warms up. Default `docker compose up` starts `db` and `api` together.

## Build the hybrid index (Spec 02)

Default path: [quick start](#quick-start-docker) (`docker compose --profile ingest run --rm ingest`).

**Host ingest** (reads `./sample_docs` on the host; no image rebuild). Ollama on `127.0.0.1:11434`:

```bash
docker compose up -d db
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs
```

Deterministic run (tests, no Ollama):

```bash
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs --deterministic
```

**In-container ingest** (corpus from image; rebuild after editing `sample_docs/`):

```bash
docker compose up -d db
docker compose build
docker compose --profile ingest run --rm ingest
```

(`ingest` is on the `ingest` profile so it is omitted from a default `docker compose up`.)

Uses `--corpus /app/sample_docs` (from `COPY sample_docs` in the Dockerfile). Chunking default
`subsection`; model `nomic-embed-text`. Environment: `DATABASE_URL`, `OLLAMA_URL`,
`OLLAMA_EMBED_MODEL`.

Deterministic in-container:

```bash
docker compose --profile ingest run --rm ingest \
  python -m knowledge_assistant.ingestion.pipeline --corpus /app/sample_docs --deterministic
```

Optional live mount (when Docker has file-sharing access):

```bash
docker compose --profile ingest run --rm -v "$PWD/sample_docs:/corpus:ro" ingest \
  python -m knowledge_assistant.ingestion.pipeline --corpus /corpus
```

Chapter-level handbook experiment (separate database recommended):

```bash
# Use a separate DB name in `.env` or override for one command:
DATABASE_URL=postgresql://knowledge:knowledge@127.0.0.1:5432/knowledge_chapter \
  uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs --chunking chapter
```

### Docker error: `mkdir .../Documents/Learning: operation not permitted`

This came from bind-mounting `./sample_docs` on macOS. **Default ingest no longer bind-mounts**; it
uses `/app/sample_docs` from the image. Rebuild after corpus changes, or use **host ingest** /
optional `-v ...:/corpus` in the README above.

## Authenticated ask API (Spec 04)

```text
Client ──Bearer──► api/routes.py (POST /ask)
                      │
                      ├─► auth/keys.py     resolve team (before body parse)
                      ├─► validate question JSON
                      └─► injected answer(caller, question) → citations (no bodies)
```

`POST /ask` requires `Authorization: Bearer <api-key>` and a JSON body `{"question":"..."}`.
With `CHAT_PROVIDER`, `CHAT_MODEL`, Ollama embed/rerank deps, and a published index, the API wires
the LangGraph answer workflow automatically at startup. Without chat configuration it returns
`503` with `{"error":"Knowledge service unavailable"}`.

Set team bearer secrets in `.env` (see `.env.example`). For a one-off HR key:

```bash
python - <<'PY'
import secrets
print("API_KEY_HR=", secrets.token_urlsafe(32))
PY
```

Paste the line into `.env`, restart Uvicorn, then:

```bash
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do full-time employees get?"}'
# {"error":"Knowledge service unavailable"}   # expected when CHAT_PROVIDER is unset
```

Spec 06 live smoke (indexed corpus, `CHAT_PROVIDER` + model, assessment keys):

```bash
for key in hr_key general_key; do
  curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/ask \
    -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
    -d '{"question":"What is the salary range for Band C?"}'
done
```

Record provider/model and responses in your run notes; mocked graph tests live in
`tests/unit/test_answer_workflow.py`.

`GET /health` stays public. Revoke a key with `API_KEY_<TEAM>_REVOKED=true` and restart the API
process.

## Streaming ask API (Spec 08)

`POST /ask/stream` uses the same bearer auth and `{"question":"..."}` body as `POST /ask`. Before
streaming starts, errors match Spec 04 (401 / 422 / 503 JSON). After acceptance, the response is
`text/event-stream` with `start`, optional `progress` (`retrieving` / `assessing`), then a single
terminal `result` (same JSON shape as `POST /ask`) or `error`. Audit transport remains `api` with
operation `ask`; disconnected clients get a `cancelled` outcome.

```bash
curl -N http://127.0.0.1:8000/ask/stream \
  -H "Authorization: Bearer hr_key" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{"question":"What is the salary range for Band C?"}'
```

Tests: `tests/unit/test_ask_stream.py`. Contract details: [`specs/08-streaming-and-cancellation.md`](specs/08-streaming-and-cancellation.md).

## Audit logging (Spec 05)

Every external `POST /ask` emits one sanitized JSON line on the API process stdout (credentials,
raw questions, answers, and exception text are never logged). Optional `AUDIT_HMAC_SECRET` stabilizes
query fingerprints across restarts.

Inspect audit lines from Compose:

```bash
docker compose logs api | grep '"transport":"api"'
```

Example local check (no key → `unauthorized`, general key + valid question → `unavailable` before
LangGraph):

```bash
docker compose up --build -d --wait
curl -sS -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question":"test"}'
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'Authorization: Bearer general_key' \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many days of annual leave?"}'
docker compose logs --tail=20 api
```

## MCP server (Spec 07)

Streamable HTTP MCP is mounted on the same FastAPI process at **`http://127.0.0.1:8000/mcp/`**. Every MCP
HTTP request (initialize, discovery, and tool calls) requires the same `Authorization: Bearer <api-key>` as
`POST /ask`. Tools call the shared retrieval service and evidence assessor directly — they do not loop back
through `/ask`.

Start the API (Compose or local Uvicorn). **Cursor:** add an HTTP MCP server in `.cursor/mcp.json` (see the
example in-repo) with `url` `http://127.0.0.1:8000/mcp/` and `Authorization: Bearer <api-key>` in
`headers`. Reload MCP after the API is up; tools are `search_knowledge`, `get_document_section`, and
`list_sources` (indexed DB required; `search_knowledge` also needs chat configuration).

**Other clients (e.g. Claude Desktop):** same URL and bearer header, or a local proxy that injects
`Authorization` if the client cannot set headers.

Automated checks: `uv run pytest tests/unit/test_mcp_server.py` and, with PostgreSQL +
`sample_docs/`, `uv run pytest tests/integration/test_mcp_spec.py`.

Audit lines use `"transport":"mcp"`:

```bash
docker compose logs api | grep '"transport":"mcp"'
```

## Local development

```bash
uv sync
cp .env.example .env
uv run uvicorn knowledge_assistant.main:app --reload
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

PostgreSQL integration tests need a running database:

```bash
docker compose up -d db
uv run pytest tests/integration -q
```

(`TEST_DATABASE_URL` is set in `.env.example`; ensure `.env` exists or export it.)

## Retrieval service (Spec 03)

Install retrieval extras (cross-encoder reranker) once:

```bash
uv sync --group retrieval
```

Single-question probe (live Ollama + PostgreSQL index). Use a **live** ingest (not
`--deterministic`) so index metadata matches `OLLAMA_EMBED_MODEL`:

```bash
docker compose up -d db
ollama pull nomic-embed-text
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs
uv run python -m knowledge_assistant.evaluation \
  --caller general \
  --question "When are badge readers serviced for the facilities team?"
```

Full retrieval assessment (35 cases, writes `docs/EVALUATION.md`):

```bash
uv run python -m knowledge_assistant.evaluation --full
```

## Full assessment suite (Spec 09)

Against a running API with index, chat provider, and assessment keys configured:

```bash
docker compose up --build -d --wait   # wait until /health is OK (reranker can take ~2 min)
uv run python -m knowledge_assistant.evaluation suite \
  --base-url http://127.0.0.1:8000 \
  --ask-delay 3 \
  --output "evaluation_report/$(date +%Y%m%d-%H%M%S)"
```

Writes `summary.json` and `report.md` under `evaluation_report/` (via `--output`). Question and grading
fixtures default to `src/knowledge_assistant/evaluation/test_criteria/`; override with `--questions` or
`--grading` if needed. Chat providers often rate-limit after roughly ten rapid `/ask` calls; use
`--ask-delay 3` (default `2`) and retries on 503:

```bash
uv run python -m knowledge_assistant.evaluation suite \
  --base-url http://127.0.0.1:8000 \
  --ask-delay 3 \
  --retry-count 5 \
  --retry-backoff 20 \
  --output "evaluation_report/$(date +%Y%m%d-%H%M%S)"
```

Validate fixtures only:

```bash
uv run python -m knowledge_assistant.evaluation suite \
  --output evaluation_report/dry-run \
  --dry-run
```

Grading rules: `src/knowledge_assistant/evaluation/test_criteria/suite_grading.yaml` (Q1–35 evidence from
`retrieval_assessment.yaml` in the same folder).

Browse tables with pgAdmin (local dev only):

```bash
docker compose --profile tools up -d db pgadmin
open http://127.0.0.1:5050
```

Sign in with `PGADMIN_DEFAULT_EMAIL` / `PGADMIN_DEFAULT_PASSWORD` from `.env`. Open **Knowledge (db)** and
enter `POSTGRES_PASSWORD` when prompted. Tables live under **Schemas → public**.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.