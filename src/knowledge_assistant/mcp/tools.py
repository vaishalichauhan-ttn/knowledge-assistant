"""Register MCP tools and map service results to documented payloads (Spec 07)."""

from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from knowledge_assistant.audit import AuditOutcome
from knowledge_assistant.mcp.context import get_mcp_context
from knowledge_assistant.mcp.handlers import (
    McpToolExecutionError,
    McpValidationError,
    handle_get_document_section,
    handle_list_sources,
    handle_search_knowledge,
    outcome_for_payload,
)
from knowledge_assistant.mcp.runtime import get_mcp_runtime

KNOWN_OPERATIONS = frozenset({"search_knowledge", "get_document_section", "list_sources"})


def _record_tool_audit(*, operation: str, outcome: AuditOutcome, http_status: int = 200) -> None:
    runtime = get_mcp_runtime()
    ctx = get_mcp_context()
    if runtime is None or ctx.audit_recorded:
        return
    ctx.operation = operation
    runtime.recorder.record_mcp(
        request_id=ctx.request_id,
        operation=operation,
        team=ctx.team,
        validated_query=ctx.validated_query,
        outcome=outcome,
        http_status=http_status,
    )
    ctx.audit_recorded = True


def _record_validation_audit(operation: str) -> None:
    _record_tool_audit(operation=operation, outcome="invalid_request")


def register_mcp_tools(server: MCPServer) -> None:
    @server.tool(
        name="search_knowledge",
        description="Search authorized knowledge sections that directly support a query.",
    )
    async def search_knowledge(query: str) -> dict[str, object]:
        try:
            payload = await handle_search_knowledge(query)
        except McpValidationError as exc:
            _record_validation_audit("search_knowledge")
            raise ToolError("Invalid tool arguments") from exc
        except McpToolExecutionError as exc:
            _record_tool_audit(operation="search_knowledge", outcome="error")
            raise ToolError(str(exc)) from exc
        _record_tool_audit(operation="search_knowledge", outcome=outcome_for_payload(payload))  # type: ignore[arg-type]
        return payload

    @server.tool(
        name="get_document_section",
        description="Return one authorized document section by identifier.",
    )
    async def get_document_section(doc_id: str, section_id: str) -> dict[str, object]:
        try:
            payload = await handle_get_document_section(doc_id, section_id)
        except McpValidationError as exc:
            _record_validation_audit("get_document_section")
            raise ToolError("Invalid tool arguments") from exc
        except McpToolExecutionError as exc:
            _record_tool_audit(operation="get_document_section", outcome="error")
            raise ToolError(str(exc)) from exc
        _record_tool_audit(operation="get_document_section", outcome=outcome_for_payload(payload))  # type: ignore[arg-type]
        return payload

    @server.tool(
        name="list_sources",
        description="List current authorized source documents for the caller.",
    )
    async def list_sources() -> dict[str, object]:
        try:
            payload = await handle_list_sources()
        except McpValidationError as exc:
            _record_validation_audit("list_sources")
            raise ToolError("Invalid tool arguments") from exc
        except McpToolExecutionError as exc:
            _record_tool_audit(operation="list_sources", outcome="error")
            raise ToolError(str(exc)) from exc
        _record_tool_audit(operation="list_sources", outcome="success")
        return payload