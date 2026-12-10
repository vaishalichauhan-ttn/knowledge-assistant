from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse

from knowledge_assistant.api.answer import AnswerHandlerProtocol, AnswerResult
from knowledge_assistant.api.errors import (
    AskInvalidQuestion,
    AskServiceUnavailable,
    AskUnauthorized,
)
from knowledge_assistant.api.routes import (
    INVALID_QUESTION_BODY,
    SERVICE_UNAVAILABLE_BODY,
    UNAUTHORIZED_BODY,
    configure_ask_route,
    router,
)
from knowledge_assistant.audit import AskAuditMiddleware, AuditRecorder
from knowledge_assistant.auth.keys import KeyRegistry
from knowledge_assistant.config import Settings, get_settings


def _register_ask_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AskUnauthorized)
    async def _unauthorized(_request: Request, _exc: AskUnauthorized) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content=UNAUTHORIZED_BODY,
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(AskInvalidQuestion)
    async def _invalid_question(_request: Request, _exc: AskInvalidQuestion) -> JSONResponse:
        return JSONResponse(status_code=422, content=INVALID_QUESTION_BODY)

    @app.exception_handler(AskServiceUnavailable)
    async def _service_unavailable(
        _request: Request,
        _exc: AskServiceUnavailable,
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content=SERVICE_UNAVAILABLE_BODY)


def create_app(
    *,
    settings: Settings | None = None,
    key_registry: KeyRegistry | None = None,
    answer_handler: AnswerHandlerProtocol | Callable[..., Awaitable[AnswerResult]] | None = None,
    audit_recorder: AuditRecorder | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    registry = key_registry or resolved_settings.api_key_registry()
    configure_ask_route(key_registry=registry, answer_handler=answer_handler)
    recorder = audit_recorder or AuditRecorder.from_configured_secret(
        resolved_settings.audit_hmac_secret
    )

    app = FastAPI(title="Secure Knowledge Assistant")
    _register_ask_exception_handlers(app)
    app.add_middleware(AskAuditMiddleware, recorder=recorder)
    app.include_router(router)
    app.state.settings = resolved_settings
    app.state.key_registry = registry
    app.state.audit_recorder = recorder
    return app


app = create_app()