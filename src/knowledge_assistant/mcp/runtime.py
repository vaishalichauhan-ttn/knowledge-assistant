"""Process wiring for MCP tool handlers."""

from __future__ import annotations

from dataclasses import dataclass

from knowledge_assistant.audit import AuditRecorder
from knowledge_assistant.providers import AnswerChatModel
from knowledge_assistant.retrieval.service import RetrievalService


@dataclass(slots=True)
class McpRuntime:
    retrieval: RetrievalService
    assessor: AnswerChatModel | None
    recorder: AuditRecorder


_runtime: McpRuntime | None = None


def configure_mcp_runtime(runtime: McpRuntime | None) -> None:
    global _runtime
    _runtime = runtime


def get_mcp_runtime() -> McpRuntime | None:
    return _runtime