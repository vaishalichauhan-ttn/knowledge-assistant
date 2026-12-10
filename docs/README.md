# Secure Knowledge Assistant

Feature specs live in [`specs/`](specs/). See [ARCHITECTURE.md](ARCHITECTURE.md) for the layout and
[DECISIONS.md](DECISIONS.md) for technology choices.

## Environment

Copy the example file and edit credentials if needed:

```bash
cp .env.example .env
```

Compose loads variables with `env_file` on each service (`.env.example`, then optional `.env`). Copy the example so container overrides resolve: `cp .env.example .env`. `api` and `ingest` also set `DATABASE_URL` and `OLLAMA_URL` from `DATABASE_URL_DOCKER` / `OLLAMA_URL_DOCKER` in that same `.env` file (Compose substitution). Host-side `uv run` uses `DATABASE_URL` / `OLLAMA_URL` via `pydantic-settings`.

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
docker compose up api --build -d --wait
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

Start the API (Compose or local Uvicorn), then run the SDK smoke from **another shell** (indexed DB plus chat
config required for `search_knowledge`):

```bash
uv run python - <<'PY'
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
import httpx

URL = "http://127.0.0.1:8000/mcp/"
TOKEN = "YOUR_GENERAL_OR_HR_KEY"

async def main() -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with httpx.AsyncClient(headers=headers, timeout=60.0) as http:
        async with streamable_http_client(URL, http_client=http) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print([t.name for t in tools.tools])
                result = await session.call_tool("list_sources", {})
                print(result.structured_content or result.content)

asyncio.run(main())
PY
```

**Claude Desktop:** point an MCP HTTP connector at `http://127.0.0.1:8000/mcp/` and supply the bearer token
in the client’s auth header (or use a small local reverse proxy that injects `Authorization` if the client
cannot set headers). SDK verification: `tests/unit/test_mcp_server.py`. Corpus-backed checks:
`tests/integration/test_mcp_spec.py` (PostgreSQL + `sample_docs/`).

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

Browse tables with pgAdmin (local dev only):

```bash
docker compose --profile tools up -d db pgadmin
open http://127.0.0.1:5050
```

Sign in with `PGADMIN_DEFAULT_EMAIL` / `PGADMIN_DEFAULT_PASSWORD` from `.env`. Open **Knowledge (db)** and
enter `POSTGRES_PASSWORD` when prompted. Tables live under **Schemas → public**.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.