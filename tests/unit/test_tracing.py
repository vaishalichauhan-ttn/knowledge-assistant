from __future__ import annotations

import os

from knowledge_assistant.config import Settings
from knowledge_assistant.tracing import configure_langsmith

LANGSMITH_ENV_KEYS = (
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_PROJECT",
)


def test_configure_langsmith_noop_without_api_key(monkeypatch) -> None:
    for key in LANGSMITH_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert configure_langsmith(Settings()) is False
    assert os.environ.get("LANGSMITH_API_KEY") is None


def test_configure_langsmith_exports_env(monkeypatch) -> None:
    for key in LANGSMITH_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    settings = Settings(
        langsmith_api_key="ls-test-key",
        langsmith_tracing=True,
        langsmith_project="my-project",
    )
    assert configure_langsmith(settings) is True
    assert os.environ["LANGSMITH_API_KEY"] == "ls-test-key"
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "my-project"
    assert os.environ["LANGCHAIN_PROJECT"] == "my-project"