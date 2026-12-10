from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse

from knowledge_assistant.agent.graph import build_answer_handler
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
from knowledge_assistant.providers import OllamaEmbedder, create_chat_model
from knowledge_assistant.retrieval.ranking import CrossEncoderReranker
from knowledge_assistant.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)

# Ollama embed + first reranker load can exceed chat-only timeouts (Docker cold start).
EMBED_HTTP_TIMEOUT_SECONDS = 120.0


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


def _build_chat_lifespan(
    *,
    settings: Settings,
    registry: KeyRegistry,
    audit_recorder: AuditRecorder,
    injected_handler: AnswerHandlerProtocol | Callable[..., Awaitable[AnswerResult]] | None,
) -> Callable[[FastAPI], AsyncIterator[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if injected_handler is not None or not settings.chat_enabled():
            yield
            return

        async with (
            httpx.AsyncClient(timeout=EMBED_HTTP_TIMEOUT_SECONDS) as embed_client,
            httpx.AsyncClient(timeout=settings.chat_timeout_seconds) as chat_client,
        ):
            embedder = OllamaEmbedder(
                settings.ollama_url,
                settings.ollama_embed_model,
                client=embed_client,
            )
            chat = create_chat_model(
                settings.resolved_chat_provider(),
                settings.chat_model,
                groq_api_key=settings.groq_api_key,
                ollama_url=settings.ollama_url,
                timeout_seconds=settings.chat_timeout_seconds,
                client=chat_client,
            )
            reranker = CrossEncoderReranker(settings.reranker_model)
            await asyncio.to_thread(reranker.score, "startup warmup", ["warmup passage"])
            retrieval = RetrievalService(
                settings.database_url,
                embedder,
                reranker,
            )
            handler = build_answer_handler(retrieval, chat)
            configure_ask_route(key_registry=registry, answer_handler=handler)
            app.state.answer_runtime = {"retrieval": retrieval, "chat": chat}
            logger.info("LangGraph answer handler ready (reranker preloaded)")
            yield

    return lifespan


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

    lifespan = _build_chat_lifespan(
        settings=resolved_settings,
        registry=registry,
        audit_recorder=recorder,
        injected_handler=answer_handler,
    )

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    _register_ask_exception_handlers(app)
    app.add_middleware(AskAuditMiddleware, recorder=recorder)
    app.include_router(router)
    app.state.settings = resolved_settings
    app.state.key_registry = registry
    app.state.audit_recorder = recorder
    return app


app = create_app()