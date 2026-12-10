"""MCP tool business logic (Spec 07 §2)."""

from __future__ import annotations

import logging

from knowledge_assistant.agent.assessment import (
    EvidenceAssessmentError,
    EvidenceAssessmentInvalidOutput,
    select_supported_evidence,
)
from knowledge_assistant.auth.policy import CallerTeam
from knowledge_assistant.mcp.context import get_mcp_context
from knowledge_assistant.mcp.payloads import (
    NOT_FOUND_PAYLOAD,
    search_success_payload,
    section_success_payload,
    sources_success_payload,
)
from knowledge_assistant.mcp.runtime import get_mcp_runtime
from knowledge_assistant.retrieval.errors import InvalidRetrievalRequestError, RetrievalError
from knowledge_assistant.retrieval.service import normalize_question
from knowledge_assistant.retrieval.types import SourceSummary

logger = logging.getLogger(__name__)

MCP_TOOL_EXECUTION_MESSAGE = "Tool execution failed"
MCP_UNAVAILABLE_MESSAGE = "Knowledge service unavailable"


class McpToolExecutionError(Exception):
    """Raised to signal a generic MCP tool error without leaking internals."""


class McpValidationError(Exception):
    """Raised for application-level tool argument validation."""


def _require_runtime():
    runtime = get_mcp_runtime()
    if runtime is None:
        raise McpToolExecutionError(MCP_UNAVAILABLE_MESSAGE)
    return runtime


def _caller() -> CallerTeam:
    return get_mcp_context().team


async def handle_search_knowledge(query: str) -> dict[str, object]:
    runtime = _require_runtime()
    caller = _caller()
    ctx = get_mcp_context()
    try:
        trimmed = normalize_question(query)
    except InvalidRetrievalRequestError as exc:
        raise McpValidationError(str(exc)) from exc
    ctx.validated_query = trimmed

    try:
        evidence = await runtime.retrieval.search(caller, trimmed, limit=5)
    except InvalidRetrievalRequestError as exc:
        raise McpValidationError(str(exc)) from exc
    except RetrievalError as exc:
        logger.warning("MCP search retrieval failure at %s", exc.stage)
        raise McpToolExecutionError(MCP_TOOL_EXECUTION_MESSAGE) from exc

    if not evidence:
        return dict(NOT_FOUND_PAYLOAD)

    if runtime.assessor is None:
        raise McpToolExecutionError(MCP_UNAVAILABLE_MESSAGE)

    try:
        supported = await select_supported_evidence(runtime.assessor, caller, trimmed, evidence)
    except EvidenceAssessmentInvalidOutput as exc:
        logger.warning("MCP search assess invalid output")
        raise McpToolExecutionError(MCP_TOOL_EXECUTION_MESSAGE) from exc
    except EvidenceAssessmentError as exc:
        logger.warning("MCP search assess unavailable")
        raise McpToolExecutionError(MCP_TOOL_EXECUTION_MESSAGE) from exc

    if not supported:
        return dict(NOT_FOUND_PAYLOAD)
    return search_success_payload(supported)


async def handle_get_document_section(doc_id: str, section_id: str) -> dict[str, object]:
    runtime = _require_runtime()
    caller = _caller()
    trimmed_doc = doc_id.strip()
    trimmed_section = section_id.strip()
    if not trimmed_doc or not trimmed_section:
        raise McpValidationError("doc_id and section_id must be non-empty")

    try:
        section = await runtime.retrieval.get_section(caller, trimmed_doc, trimmed_section)
    except InvalidRetrievalRequestError as exc:
        raise McpValidationError(str(exc)) from exc
    except RetrievalError as exc:
        logger.warning("MCP section lookup failure at %s", exc.stage)
        raise McpToolExecutionError(MCP_TOOL_EXECUTION_MESSAGE) from exc

    if section is None:
        return dict(NOT_FOUND_PAYLOAD)
    return section_success_payload(section)


async def handle_list_sources() -> dict[str, object]:
    runtime = _require_runtime()
    caller = _caller()
    try:
        sources: list[SourceSummary] = await runtime.retrieval.list_sources(caller)
    except InvalidRetrievalRequestError as exc:
        raise McpValidationError(str(exc)) from exc
    except RetrievalError as exc:
        logger.warning("MCP list sources failure at %s", exc.stage)
        raise McpToolExecutionError(MCP_TOOL_EXECUTION_MESSAGE) from exc
    return sources_success_payload(sources)


def outcome_for_payload(payload: dict[str, object]) -> str:
    if payload.get("message") == NOT_FOUND_PAYLOAD["message"]:
        return "not_found"
    return "success"