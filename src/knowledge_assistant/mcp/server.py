"""MCP Streamable HTTP transport, authentication, and lifecycle (Spec 07 §1)."""

from __future__ import annotations

import json
import uuid
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from knowledge_assistant.api.routes import UNAUTHORIZED_BODY
from knowledge_assistant.audit import AuditRecorder
from knowledge_assistant.auth.keys import KeyRegistry
from knowledge_assistant.mcp.context import (
    McpRequestContext,
    get_mcp_context,
    reset_mcp_context,
    set_mcp_context,
)
from knowledge_assistant.mcp.runtime import get_mcp_runtime
from knowledge_assistant.mcp.tools import KNOWN_OPERATIONS, register_mcp_tools

MCP_UNKNOWN_OPERATION = "unknown"
DEFAULT_MCP_ALLOWED_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]


@dataclass(frozen=True, slots=True)
class McpHttpBundle:
    server: MCPServer
    http_app: ASGIApp
    session_manager: Any


def build_transport_security(
    *,
    extra_allowed_hosts: list[str] | None = None,
) -> TransportSecuritySettings:
    hosts = list(DEFAULT_MCP_ALLOWED_HOSTS)
    if extra_allowed_hosts:
        hosts.extend(extra_allowed_hosts)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
        ],
    )


def create_mcp_http_bundle(
    *,
    extra_allowed_hosts: list[str] | None = None,
) -> McpHttpBundle:
    server = MCPServer("Secure Knowledge Assistant")
    register_mcp_tools(server)
    transport_security = build_transport_security(extra_allowed_hosts=extra_allowed_hosts)
    http_app = server.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        transport_security=transport_security,
    )
    return McpHttpBundle(
        server=server,
        http_app=http_app,
        session_manager=server.session_manager,
    )


class McpBearerAuthMiddleware:
    """Reject missing or invalid bearer credentials before MCP dispatch (Spec 04)."""

    def __init__(self, app: ASGIApp, *, registry: KeyRegistry, recorder: AuditRecorder) -> None:
        self.app = app
        self._registry = registry
        self._recorder = recorder

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1") for key, value in raw_headers
        }
        authorization = headers.get("authorization")
        bearer_value = authorization if authorization is not None else None
        team = self._registry.resolve_bearer_token(bearer_value)

        if team is None:
            request_id = str(uuid.uuid4())
            self._recorder.record_mcp(
                request_id=request_id,
                operation=MCP_UNKNOWN_OPERATION,
                team=None,
                validated_query=None,
                outcome="unauthorized",
                http_status=401,
            )
            await _send_json(
                send,
                status=401,
                body=UNAUTHORIZED_BODY,
                extra_headers={"www-authenticate": "Bearer"},
            )
            return

        ctx = McpRequestContext(request_id=str(uuid.uuid4()), team=team)
        token = set_mcp_context(ctx)
        try:
            audit_app = McpToolCallAuditMiddleware(self.app, recorder=self._recorder)
            await audit_app(scope, receive, send)
        finally:
            reset_mcp_context(token)


class McpToolCallAuditMiddleware:
    """Record audit for SDK argument validation failures on tools/call."""

    def __init__(self, app: ASGIApp, *, recorder: AuditRecorder) -> None:
        self.app = app
        self._recorder = recorder

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        body = await _read_body(receive)
        operation, _arguments = _parse_tools_call(body)
        if operation is None or operation not in KNOWN_OPERATIONS:
            await self.app(scope, _replay_receive(body), send)
            return

        ctx = get_mcp_context()
        ctx.operation = operation
        await self.app(
            scope,
            _replay_receive(body),
            _audit_send_wrapper(send, operation=operation),
        )


def wrap_mcp_http_app(
    http_app: ASGIApp,
    *,
    registry: KeyRegistry,
    recorder: AuditRecorder,
) -> ASGIApp:
    return McpBearerAuthMiddleware(http_app, registry=registry, recorder=recorder)


async def _read_body(receive: Receive) -> bytes:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] == "http.request":
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        elif message["type"] == "http.disconnect":
            break
    return b"".join(chunks)


def _replay_receive(body: bytes) -> Receive:
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive


def _parse_tools_call(body: bytes) -> tuple[str | None, dict[str, Any] | None]:
    if not body:
        return None, None
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(payload, dict):
        return None, None

    def _from_message(message: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        if message.get("method") != "tools/call":
            return None, None
        params = message.get("params")
        if not isinstance(params, dict):
            return None, None
        name = params.get("name")
        if not isinstance(name, str):
            return None, None
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return None, None
        return name, arguments

    if payload.get("method") == "tools/call":
        return _from_message(payload)

    messages = payload.get("messages")
    if isinstance(messages, list):
        for item in messages:
            if isinstance(item, dict):
                operation, arguments = _from_message(item)
                if operation is not None:
                    return operation, arguments
    return None, None


def _audit_send_wrapper(send: Send, *, operation: str) -> Send:
    chunks: list[bytes] = []

    async def wrapped(message: Message) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
        await send(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            _maybe_record_sdk_validation_audit(operation=operation, body=b"".join(chunks))

    return wrapped


def _maybe_record_sdk_validation_audit(*, operation: str, body: bytes) -> None:
    ctx = get_mcp_context()
    if ctx.audit_recorded:
        return
    if not body:
        return
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return
    text = json.dumps(payload)
    if "validation error" not in text.lower():
        return
    runtime = get_mcp_runtime()
    if runtime is None:
        return
    runtime.recorder.record_mcp(
        request_id=ctx.request_id,
        operation=operation,
        team=ctx.team,
        validated_query=None,
        outcome="invalid_request",
        http_status=200,
    )
    ctx.audit_recorded = True


async def _send_json(
    send: Send,
    *,
    status: int,
    body: dict[str, str],
    extra_headers: MutableMapping[str, str] | None = None,
) -> None:
    raw = json.dumps(body).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(raw)).encode("ascii")),
    ]
    if extra_headers:
        for key, value in extra_headers.items():
            headers.append((key.lower().encode("latin-1"), value.encode("latin-1")))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": raw, "more_body": False})

