"""Request-local MCP caller identity (Spec 07 §1)."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

from knowledge_assistant.auth.policy import CallerTeam


@dataclass(slots=True)
class McpRequestContext:
    request_id: str
    team: CallerTeam
    operation: str | None = None
    validated_query: str | None = None
    audit_recorded: bool = field(default=False)


_mcp_context: ContextVar[McpRequestContext | None] = ContextVar("mcp_request_context", default=None)


def set_mcp_context(ctx: McpRequestContext) -> object:
    return _mcp_context.set(ctx)


def reset_mcp_context(token: object) -> None:
    _mcp_context.reset(token)  # type: ignore[arg-type]


def get_mcp_context() -> McpRequestContext:
    ctx = _mcp_context.get()
    if ctx is None:
        raise RuntimeError("MCP request context is not set")
    return ctx


def try_get_mcp_context() -> McpRequestContext | None:
    return _mcp_context.get()