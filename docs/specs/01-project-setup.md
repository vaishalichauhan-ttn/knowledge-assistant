# Spec 01 — Folder structure and Docker setup

Establish the repository layout and start a minimal Python service with Docker Compose. This milestone is complete when a clean checkout starts and responds to a health check.

## Repository layout

```text
secure-knowledge-assistant/
├── src/knowledge_assistant/
│   ├── main.py
│   ├── config.py
│   ├── providers.py
│   ├── security.py
│   ├── api/routes.py
│   ├── ingestion/
│   ├── retrieval/
│   ├── agent/
│   └── mcp/
├── sample_docs/
├── data/
├── tests/
│   ├── unit/
│   └── integration/
├── evaluation_report/
├── docs/
│   ├── README.md
│   ├── ARCHITECTURE.md
│   ├── DECISIONS.md
│   └── specs/
├── .cursor/
├── .gitignore
├── .dockerignore
├── pyproject.toml
├── uv.lock
├── Dockerfile
└── compose.yaml
```

| Location | Purpose |
|---|---|
| `src/knowledge_assistant/` | Python application, configuration, shared providers, and security. |
| `api/` | HTTP endpoints, with all REST routes in `routes.py`. |
| `ingestion/` | Document loading, section parsing, and embedding creation. |
| `retrieval/` | Index storage and authorized document search. |
| `agent/` | LangGraph workflow and its state schema. |
| `mcp/` | MCP server and tool handlers. |
| `sample_docs/` | Source documents used for ingestion. |
| `data/` | Generated index and local runtime data, ignored by Git. |
| `tests/` | Unit and integration tests. |
| `src/knowledge_assistant/evaluation/` | Retrieval CLI, suite runner, and `EVALUATION/` grading fixtures. |
| `evaluation_report/` | Generated suite run reports (local, gitignored). |
| `docs/` | All project documentation, including the README and feature specs. |
| `.cursor/` | Project rules, skills, and commands for Cursor. |

## Implement in this milestone

1. Establish the layout above. Create the application package, `main.py`, and `api/routes.py` for the smoke test. The tree reserves locations for later features. Add their Python modules when their specs begin.
2. Use Python 3.12 and `uv`. Declare FastAPI and Uvicorn in `pyproject.toml` and commit the generated lockfile. Expose `knowledge_assistant.main:app` with a public `GET /health` route returning HTTP 200 and `{"status":"ok"}`.
3. Add a Dockerfile that installs locked runtime dependencies, runs as a non-root user, and starts Uvicorn on `0.0.0.0:8000`. Add a container health check that calls `/health`.
4. Define one Compose service named `api` and publish `127.0.0.1:8000:8000`. Startup must work without a local environment file, provider credentials, or an existing index. Exclude secrets, caches, and generated data from the build context.
5. Put the setup commands in `docs/README.md`, the folder layout in `docs/ARCHITECTURE.md`, and the Python and Docker choices in `docs/DECISIONS.md`.

## Acceptance

Run from the repository root.

| Check | Expected result |
|---|---|
| `docker compose config` | Compose resolves the service configuration. |
| `docker compose up --build -d --wait` | The API container builds and becomes healthy. |
| `curl --fail --silent http://127.0.0.1:8000/health` | The response is `{"status":"ok"}`. |
| `docker compose exec -T api id -u` | The container process has a nonzero UID. |
| `docker compose down` | The local stack shuts down cleanly. |

## Next milestone

**Spec 02 — Document ingestion and embeddings.** Read the supplied Markdown documents, split them into sections, create embeddings, and persist the resulting index. Introduce the embedding adapter as part of that milestone.
