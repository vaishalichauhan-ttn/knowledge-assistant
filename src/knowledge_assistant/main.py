from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse

from knowledge_assistant.agent.graph import build_answer_handler, build_stream_answer_handler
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
from knowledge_assistant.mcp.runtime import McpRuntime, configure_mcp_runtime
from knowledge_assistant.mcp.server import create_mcp_http_bundle, wrap_mcp_http_app
from knowledge_assistant.providers import AnswerChatModel, OllamaEmbedder, create_chat_model
from knowledge_assistant.retrieval.ranking import CrossEncoderReranker
from knowledge_assistant.retrieval.service import RetrievalService
from knowledge_assistant.tracing import configure_langsmith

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


async def _build_retrieval_stack(
    settings: Settings,
    embed_client: httpx.AsyncClient,
) -> RetrievalService:
    embedder = OllamaEmbedder(
        settings.ollama_url,
        settings.ollama_embed_model,
        client=embed_client,
    )
    reranker = CrossEncoderReranker(settings.reranker_model)
    await asyncio.to_thread(reranker.score, "startup warmup", ["warmup passage"])
    return RetrievalService(
        settings.database_url,
        embedder,
        reranker,
    )


def create_app(
    *,
    settings: Settings | None = None,
    key_registry: KeyRegistry | None = None,
    answer_handler: AnswerHandlerProtocol | Callable[..., Awaitable[AnswerResult]] | None = None,
    stream_answer_handler: Callable[..., Awaitable[AnswerResult]] | None = None,
    audit_recorder: AuditRecorder | None = None,
    retrieval_service: RetrievalService | None = None,
    evidence_assessor: AnswerChatModel | None = None,
    mcp_extra_allowed_hosts: list[str] | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    configure_langsmith(resolved_settings)
    registry = key_registry or resolved_settings.api_key_registry()
    recorder = audit_recorder or AuditRecorder.from_configured_secret(
        resolved_settings.audit_hmac_secret
    )
    configure_ask_route(
        key_registry=registry,
        answer_handler=answer_handler,
        stream_answer_handler=stream_answer_handler,
        audit_recorder=recorder,
    )

    mcp_bundle = create_mcp_http_bundle(extra_allowed_hosts=mcp_extra_allowed_hosts)
    mcp_http_app = wrap_mcp_http_app(mcp_bundle.http_app, registry=registry, recorder=recorder)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(mcp_bundle.session_manager.run())

            retrieval = retrieval_service
            chat = evidence_assessor
            should_build_runtime = answer_handler is None and retrieval is None

            if should_build_runtime:
                embed_client = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=EMBED_HTTP_TIMEOUT_SECONDS)
                )
                retrieval = await _build_retrieval_stack(resolved_settings, embed_client)

                if resolved_settings.chat_enabled():
                    chat_client = await stack.enter_async_context(
                        httpx.AsyncClient(timeout=resolved_settings.chat_timeout_seconds)
                    )
                    chat = create_chat_model(
                        resolved_settings.resolved_chat_provider(),
                        resolved_settings.chat_model,
                        groq_api_key=resolved_settings.groq_api_key,
                        ollama_url=resolved_settings.ollama_url,
                        timeout_seconds=resolved_settings.chat_timeout_seconds,
                        client=chat_client,
                    )
                    handler = build_answer_handler(retrieval, chat)
                    stream_handler = build_stream_answer_handler(retrieval, chat)
                    configure_ask_route(
                        key_registry=registry,
                        answer_handler=handler,
                        stream_answer_handler=stream_handler,
                        audit_recorder=recorder,
                    )
                    app.state.answer_runtime = {"retrieval": retrieval, "chat": chat}
                    logger.info("LangGraph answer handler ready (reranker preloaded)")

            if retrieval is not None:
                configure_mcp_runtime(
                    McpRuntime(retrieval=retrieval, assessor=chat, recorder=recorder)
                )
            else:
                configure_mcp_runtime(None)

            yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    _register_ask_exception_handlers(app)
    app.add_middleware(AskAuditMiddleware, recorder=recorder)
    app.include_router(router)
    app.mount("/mcp", mcp_http_app)
    app.state.settings = resolved_settings
    app.state.key_registry = registry
    app.state.audit_recorder = recorder
    return app


app = create_app()