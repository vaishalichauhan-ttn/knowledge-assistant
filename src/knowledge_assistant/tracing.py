"""LangSmith tracing configuration for LangGraph runs."""

from __future__ import annotations

import logging
import os

from knowledge_assistant.config import Settings

logger = logging.getLogger(__name__)


def configure_langsmith(settings: Settings) -> bool:
    """Export LangSmith settings to ``os.environ`` for LangChain/LangGraph tracing."""
    api_key = settings.langsmith_api_key.strip()
    if not api_key:
        return False

    os.environ["LANGSMITH_API_KEY"] = api_key
    if settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        # LangChain integrations still honor the legacy flag.
        os.environ["LANGCHAIN_TRACING_V2"] = "true"

    project = settings.langsmith_project.strip()
    if project:
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project

    logger.info("LangSmith tracing enabled (project=%s)", project or "default")
    return True