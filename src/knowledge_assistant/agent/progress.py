"""Request-scoped progress callbacks for streaming (Spec 08)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from typing import Literal

ProgressStage = Literal["retrieving", "assessing"]
ProgressCallback = Callable[[ProgressStage], Awaitable[None]]

_progress_callback: ContextVar[ProgressCallback | None] = ContextVar(
    "answer_progress_callback",
    default=None,
)


async def emit_progress(stage: ProgressStage) -> None:
    callback = _progress_callback.get()
    if callback is not None:
        await callback(stage)


@asynccontextmanager
async def progress_callback_scope(callback: ProgressCallback | None):
    token: Token[ProgressCallback | None] = _progress_callback.set(callback)
    try:
        yield
    finally:
        _progress_callback.reset(token)