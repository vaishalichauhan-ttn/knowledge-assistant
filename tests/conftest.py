import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.applications import Starlette

from knowledge_assistant.main import create_app
from knowledge_assistant.retrieval import store

FIXTURE_CORPUS = Path(__file__).parent / "fixtures" / "corpus"
SAMPLE_CORPUS = Path(__file__).resolve().parents[1] / "sample_docs"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "corpus: full assessment corpus tests (requires populated sample_docs/)",
    )


@pytest.fixture
def fixture_corpus() -> Path:
    return FIXTURE_CORPUS


@pytest.fixture
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set (start Compose db or export a URL)")
    return url


@pytest.fixture
def db_conn(database_url: str):
    conn = store.connect(database_url, register_pgvector=False)
    store.bootstrap_schema(conn)
    yield conn
    conn.close()


@asynccontextmanager
async def mcp_client_session(
    app: Starlette,
    *,
    api_key: str | None,
    host: str = "test",
) -> AsyncIterator[ClientSession]:
    headers: dict[str, str] = {"Host": host}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url=f"http://{host}",
            timeout=60.0,
            headers=headers,
        ) as http_client:
            mcp_url = f"http://{host}/mcp/"
            async with streamable_http_client(mcp_url, http_client=http_client) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session


def make_mcp_test_app(**kwargs: object):
    defaults = {"mcp_extra_allowed_hosts": ["test", "test:*"]}
    defaults.update(kwargs)
    return create_app(**defaults)  # type: ignore[arg-type]