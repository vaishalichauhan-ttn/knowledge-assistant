"""Sanitized JSON audit events for external POST /ask (Spec 05)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from knowledge_assistant.api.answer import ABSTAIN_ANSWER

AuditOutcome = Literal[
    "answered",
    "refused",
    "unauthorized",
    "invalid_request",
    "unavailable",
    "error",
    "cancelled",
    "not_found",
    "success",
]
AuditTransport = Literal["api", "mcp"]
AuditTeam = Literal["general", "hr", "finance"]

_AUDIT_LOGGER_NAME = "knowledge_assistant.audit"
_audit_logger: logging.Logger | None = None
_audit_handler_installed = False

EventSink = Callable[[dict[str, Any]], None]


@dataclass(slots=True)
class AskAuditState:
    """Request-local audit lifecycle for POST /ask."""

    request_id: str
    team: AuditTeam | None = None
    validated_question: str | None = None


def ensure_audit_logger() -> logging.Logger:
    """Return the dedicated audit logger with a single stdout handler."""
    global _audit_logger, _audit_handler_installed
    if _audit_logger is None:
        _audit_logger = logging.getLogger(_AUDIT_LOGGER_NAME)
        _audit_logger.propagate = False
    if not _audit_handler_installed:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        _audit_logger.addHandler(handler)
        _audit_logger.setLevel(logging.INFO)
        _audit_handler_installed = True
    return _audit_logger


def resolve_hmac_secret(configured: str) -> bytes:
    """Use configured secret or a stable process-local random secret for development."""
    if configured:
        return configured.encode("utf-8")
    return _process_local_hmac_secret()


_PROCESS_LOCAL_SECRET: bytes | None = None


def _process_local_hmac_secret() -> bytes:
    global _PROCESS_LOCAL_SECRET
    if _PROCESS_LOCAL_SECRET is None:
        _PROCESS_LOCAL_SECRET = secrets.token_bytes(32)
    return _PROCESS_LOCAL_SECRET


def query_fingerprint(question: str, secret: bytes) -> str:
    digest = hmac.new(secret, question.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest


def query_descriptor(question: str, secret: bytes) -> dict[str, int | str]:
    return {"length": len(question), "fingerprint": query_fingerprint(question, secret)}


def utc_completion_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_audit_event(
    *,
    request_id: str,
    transport: AuditTransport,
    operation: str,
    team: AuditTeam | None,
    query: dict[str, int | str] | None,
    outcome: AuditOutcome,
    http_status: int | None,
) -> dict[str, Any]:
    """Allowlisted audit payload only (no raw credentials, bodies, or answers)."""
    event: dict[str, Any] = {
        "timestamp": utc_completion_timestamp(),
        "request_id": request_id,
        "transport": transport,
        "operation": operation,
        "team": team,
        "query": query,
        "outcome": outcome,
        "http_status": http_status,
    }
    allowed = {
        "timestamp",
        "request_id",
        "transport",
        "operation",
        "team",
        "query",
        "outcome",
        "http_status",
    }
    if set(event) != allowed:
        raise ValueError("audit event contains unexpected fields")
    if query is not None:
        if set(query) != {"length", "fingerprint"}:
            raise ValueError("audit query descriptor contains unexpected fields")
    return event


def serialize_audit_event(event: dict[str, Any]) -> str:
    return json.dumps(event, separators=(",", ":"), sort_keys=True)


def outcome_for_http_response(status_code: int, body: dict[str, Any] | None) -> AuditOutcome:
    if status_code == 401:
        return "unauthorized"
    if status_code == 422:
        return "invalid_request"
    if status_code == 503:
        return "unavailable"
    if status_code == 200 and body is not None:
        if body.get("answer") == ABSTAIN_ANSWER and body.get("citations") == []:
            return "refused"
        return "answered"
    if status_code >= 500:
        return "error"
    return "error"


class AuditRecorder:
    """Emit one JSON audit line per external call."""

    def __init__(self, *, hmac_secret: bytes, sink: EventSink | None = None) -> None:
        self._hmac_secret = hmac_secret
        self._sink = sink or self._log_sink

    @classmethod
    def from_configured_secret(
        cls,
        configured: str,
        *,
        sink: EventSink | None = None,
    ) -> AuditRecorder:
        return cls(hmac_secret=resolve_hmac_secret(configured), sink=sink)

    def record_mcp(
        self,
        *,
        request_id: str,
        operation: str,
        team: AuditTeam | None,
        validated_query: str | None,
        outcome: AuditOutcome,
        http_status: int | None,
    ) -> dict[str, Any]:
        query: dict[str, int | str] | None = None
        if validated_query is not None:
            query = query_descriptor(validated_query, self._hmac_secret)
        event = build_audit_event(
            request_id=request_id,
            transport="mcp",
            operation=operation,
            team=team,
            query=query,
            outcome=outcome,
            http_status=http_status,
        )
        self._sink(event)
        return event

    def record_ask_api(
        self,
        state: AskAuditState,
        *,
        outcome: AuditOutcome,
        http_status: int | None,
    ) -> dict[str, Any]:
        query: dict[str, int | str] | None = None
        if state.validated_question is not None:
            query = query_descriptor(state.validated_question, self._hmac_secret)
        event = build_audit_event(
            request_id=state.request_id,
            transport="api",
            operation="ask",
            team=state.team,
            query=query,
            outcome=outcome,
            http_status=http_status,
        )
        self._sink(event)
        return event

    def _log_sink(self, event: dict[str, Any]) -> None:
        ensure_audit_logger().info(serialize_audit_event(event))


def get_ask_audit_state(request: Request) -> AskAuditState | None:
    return getattr(request.state, "ask_audit", None)


_ASK_AUDIT_PATHS = frozenset({"/ask", "/ask/stream"})


class AskAuditMiddleware(BaseHTTPMiddleware):
    """Record exactly one audit event per POST /ask and POST /ask/stream."""

    def __init__(self, app: Any, *, recorder: AuditRecorder) -> None:
        super().__init__(app)
        self._recorder = recorder

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method != "POST" or request.url.path not in _ASK_AUDIT_PATHS:
            return await call_next(request)

        state = AskAuditState(request_id=str(uuid.uuid4()))
        request.state.ask_audit = state

        try:
            response = await call_next(request)
        except asyncio.CancelledError:
            self._recorder.record_ask_api(state, outcome="cancelled", http_status=None)
            raise
        except Exception:
            self._recorder.record_ask_api(state, outcome="error", http_status=None)
            raise

        if (
            request.url.path == "/ask/stream"
            and response.status_code == 200
            and response.media_type == "text/event-stream"
        ):
            if not getattr(request.state, "ask_audit_finalized", False):
                self._recorder.record_ask_api(
                    state,
                    outcome="error",
                    http_status=response.status_code,
                )
            return response

        body_bytes = b""
        async for chunk in response.body_iterator:
            body_bytes += chunk

        parsed_body: dict[str, Any] | None = None
        if body_bytes:
            try:
                loaded = json.loads(body_bytes)
                if isinstance(loaded, dict):
                    parsed_body = loaded
            except json.JSONDecodeError:
                parsed_body = None

        if getattr(request.state, "ask_audit_finalized", False):
            return Response(
                content=body_bytes,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
                background=response.background,
            )

        outcome = outcome_for_http_response(response.status_code, parsed_body)
        self._recorder.record_ask_api(
            state,
            outcome=outcome,
            http_status=response.status_code,
        )

        return Response(
            content=body_bytes,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
            background=response.background,
        )
