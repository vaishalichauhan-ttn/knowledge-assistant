from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from knowledge_assistant.api.answer import (
    AnswerHandlerTimeoutError,
    AnswerHandlerUnavailableError,
    AnswerResult,
    InvalidAnswerResultError,
    validate_answer_result,
)
from knowledge_assistant.api.errors import (
    AskInvalidQuestion,
    AskServiceUnavailable,
    AskUnauthorized,
)
from knowledge_assistant.api.stream import STREAM_HEADERS, ask_stream_body
from knowledge_assistant.audit import AuditRecorder, get_ask_audit_state
from knowledge_assistant.auth.keys import KeyRegistry
from knowledge_assistant.auth.policy import CallerTeam

router = APIRouter()
bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="bearerAuth",
    description="High-entropy API key issued for exactly one caller team.",
)

MIN_QUESTION_LENGTH = 1
MAX_QUESTION_LENGTH = 2000
ANSWER_HANDLER_TIMEOUT_SECONDS = 30.0

UNAUTHORIZED_BODY = {"error": "Unauthorized"}
INVALID_QUESTION_BODY = {"error": "Invalid question"}
SERVICE_UNAVAILABLE_BODY = {"error": "Knowledge service unavailable"}


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description="Employee policy question (1–2,000 characters after trimming).",
        examples=["How many days of annual leave do full-time employees get?"],
    )

    @field_validator("question", mode="before")
    @classmethod
    def question_must_be_string(cls, value: object) -> object:
        if not isinstance(value, str):
            raise ValueError("question must be a string")
        return value

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        trimmed = value.strip()
        if len(trimmed) < MIN_QUESTION_LENGTH or len(trimmed) > MAX_QUESTION_LENGTH:
            raise ValueError("question length out of range")
        return trimmed


class CitationResponse(BaseModel):
    doc_id: str
    section_id: str
    title: str
    version: str
    source_date: str
    chapter_heading: str
    section_heading: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]


class ErrorResponse(BaseModel):
    error: str


@dataclass(frozen=True, slots=True)
class AskContext:
    caller: CallerTeam
    question: str


@dataclass
class AskRouteState:
    """Mutable wiring set by ``create_app`` for dependency injection."""

    key_registry: KeyRegistry
    answer_handler: Any | None = None
    stream_answer_handler: Any | None = None
    audit_recorder: AuditRecorder | None = None


_route_state = AskRouteState(key_registry=KeyRegistry.from_json("{}"))


def configure_ask_route(
    *,
    key_registry: KeyRegistry,
    answer_handler: Any | None,
    stream_answer_handler: Any | None = None,
    audit_recorder: AuditRecorder | None = None,
) -> None:
    _route_state.key_registry = key_registry
    _route_state.answer_handler = answer_handler
    _route_state.stream_answer_handler = stream_answer_handler
    if audit_recorder is not None:
        _route_state.audit_recorder = audit_recorder


def _attach_audit_team(request: Request, team: CallerTeam) -> None:
    audit = get_ask_audit_state(request)
    if audit is not None:
        audit.team = team


def require_caller_team(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)],
) -> CallerTeam:
    if credentials is None:
        raise AskUnauthorized()
    header_value = f"Bearer {credentials.credentials}"
    team = _route_state.key_registry.resolve_bearer_token(header_value)
    if team is None:
        raise AskUnauthorized()
    _attach_audit_team(request, team)
    return team


async def resolve_ask_context(
    caller: Annotated[CallerTeam, Depends(require_caller_team)],
    request: Request,
) -> AskContext:
    """Authenticate first, then validate the JSON question payload (Spec 04 §2)."""
    try:
        raw = await request.body()
        payload = json.loads(raw) if raw else None
    except json.JSONDecodeError as exc:
        raise AskInvalidQuestion() from exc
    try:
        body = AskRequest.model_validate(payload)
    except ValidationError as exc:
        raise AskInvalidQuestion() from exc
    audit = get_ask_audit_state(request)
    if audit is not None:
        audit.validated_question = body.question
    return AskContext(caller=caller, question=body.question)


@router.get("/health", response_model=dict[str, str])
async def health() -> dict[str, str]:
    """Public liveness check; exposes no data and requires no credentials."""
    return {"status": "ok"}


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        200: {"model": AskResponse, "description": "Answer supported by authorized evidence."},
        401: {"model": ErrorResponse, "description": "Missing or invalid bearer credentials."},
        422: {"model": ErrorResponse, "description": "Malformed or invalid question payload."},
        503: {
            "model": ErrorResponse,
            "description": "Answer handler unavailable or returned an invalid result.",
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": AskRequest.model_json_schema(
                        ref_template="#/components/schemas/{model}"
                    ),
                }
            },
        },
    },
)
async def ask(
    context: Annotated[AskContext, Depends(resolve_ask_context)],
) -> JSONResponse:
    handler = _route_state.answer_handler
    if handler is None:
        raise AskServiceUnavailable()

    try:
        result = await asyncio.wait_for(
            handler(context.caller, context.question),
            timeout=ANSWER_HANDLER_TIMEOUT_SECONDS,
        )
    except (AnswerHandlerUnavailableError, AnswerHandlerTimeoutError) as exc:
        raise AskServiceUnavailable() from exc
    except Exception as exc:
        raise AskServiceUnavailable() from exc

    if not isinstance(result, AnswerResult):
        raise AskServiceUnavailable()

    try:
        validate_answer_result(result)
    except InvalidAnswerResultError as exc:
        raise AskServiceUnavailable() from exc

    return JSONResponse(status_code=200, content=result.to_json_dict())


def _resolve_stream_invoke() -> Any:
    if _route_state.stream_answer_handler is not None:
        return _route_state.stream_answer_handler
    if _route_state.answer_handler is not None:
        return _route_state.answer_handler
    return None


@router.post(
    "/ask/stream",
    responses={
        200: {"description": "Server-Sent Events answer stream."},
        401: {"model": ErrorResponse, "description": "Missing or invalid bearer credentials."},
        422: {"model": ErrorResponse, "description": "Malformed or invalid question payload."},
        503: {
            "model": ErrorResponse,
            "description": "Answer handler unavailable before streaming starts.",
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": AskRequest.model_json_schema(
                        ref_template="#/components/schemas/{model}"
                    ),
                }
            },
        },
    },
)
async def ask_stream(
    request: Request,
    context: Annotated[AskContext, Depends(resolve_ask_context)],
) -> StreamingResponse:
    invoke = _resolve_stream_invoke()
    if invoke is None:
        raise AskServiceUnavailable()

    recorder = _route_state.audit_recorder
    if recorder is None:
        raise AskServiceUnavailable()

    audit = get_ask_audit_state(request)
    if audit is None:
        raise AskServiceUnavailable()

    disconnect_event = asyncio.Event()

    async def watch_disconnect() -> None:
        while not disconnect_event.is_set():
            if await request.is_disconnected():
                disconnect_event.set()
                return
            await asyncio.sleep(0.05)

    disconnect_watcher = asyncio.create_task(watch_disconnect())

    async def stream_with_cleanup() -> AsyncIterator[bytes]:
        try:
            async for chunk in ask_stream_body(
                request,
                recorder,
                audit,
                context.caller,
                context.question,
                invoke=invoke,
                timeout_seconds=ANSWER_HANDLER_TIMEOUT_SECONDS,
                disconnect_event=disconnect_event,
            ):
                yield chunk
        finally:
            disconnect_watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnect_watcher

    return StreamingResponse(
        stream_with_cleanup(),
        status_code=200,
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )