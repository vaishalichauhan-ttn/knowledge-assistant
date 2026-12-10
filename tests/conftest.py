import os
from pathlib import Path

import pytest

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