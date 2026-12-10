"""Server-Sent Events for POST /ask/stream (Spec 08)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

from starlette.requests import Request

from knowledge_assistant.agent.errors import AnswerWorkflowError
from knowledge_assistant.agent.progress import ProgressCallback, ProgressStage
from knowledge_assistant.api.answer import (
    AnswerHandlerTimeoutError,
    AnswerHandlerUnavailableError,
    AnswerResult,
    InvalidAnswerResultError,
    validate_answer_result,
)
from knowledge_assistant.audit import (
    AskAuditState,
    AuditOutcome,
    AuditRecorder,
    outcome_for_http_response,
)
from knowledge_assistant.auth.policy import CallerTeam

SERVICE_UNAVAILABLE_DATA = {"error": "Knowledge service unavailable"}
STREAM_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}

StreamEvent = tuple[Literal["start", "progress", "result", "error"], dict[str, Any]]


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _sse_bytes(event: str, data: dict[str, Any]) -> bytes:
    return format_sse_event(event, data).encode("utf-8")


StreamInvoke = Callable[
    [CallerTeam, str],
    Awaitable[AnswerResult],
]

StreamInvokeWithProgress = Callable[
    [CallerTeam, str, ProgressCallback | None],
    Awaitable[AnswerResult],
]


def outcome_for_stream_result(result: AnswerResult) -> AuditOutcome:
    payload = result.to_json_dict()
    return outcome_for_http_response(200, payload)


def mark_audit_finalized(request: Request) -> None:
    request.state.ask_audit_finalized = True


def finalize_stream_audit(
    request: Request,
    recorder: AuditRecorder,
    state: AskAuditState,
    *,
    outcome: AuditOutcome,
    http_status: int,
) -> None:
    if getattr(request.state, "ask_audit_finalized", False):
        return
    mark_audit_finalized(request)
    recorder.record_ask_api(state, outcome=outcome, http_status=http_status)


async def ask_stream_body(
    request: Request,
    recorder: AuditRecorder,
    state: AskAuditState,
    caller: CallerTeam,
    question: str,
    *,
    invoke: StreamInvokeWithProgress | StreamInvoke,
    timeout_seconds: float,
    disconnect_event: asyncio.Event | None = None,
) -> AsyncIterator[bytes]:
    request_id = state.request_id
    event_queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue(maxsize=16)
    terminal_enqueued = False

    async def on_progress(stage: ProgressStage) -> None:
        try:
            event_queue.put_nowait(("progress", {"stage": stage}))
        except asyncio.QueueFull:
            await event_queue.put(("progress", {"stage": stage}))

    async def _invoke() -> AnswerResult:
        try:
            return await invoke(caller, question, on_progress=on_progress)  # type: ignore[call-arg]
        except TypeError:
            return await invoke(caller, question)  # type: ignore[misc,call-arg]

    async def run_workflow() -> None:
        nonlocal terminal_enqueued
        try:
            async with asyncio.timeout(timeout_seconds):
                result = await _invoke()
        except TimeoutError:
            await event_queue.put(("error", SERVICE_UNAVAILABLE_DATA))
            terminal_enqueued = True
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="unavailable",
                http_status=200,
            )
            return
        except asyncio.CancelledError:
            if not terminal_enqueued:
                finalize_stream_audit(
                    request,
                    recorder,
                    state,
                    outcome="cancelled",
                    http_status=200,
                )
            raise
        except (
            AnswerHandlerUnavailableError,
            AnswerHandlerTimeoutError,
            AnswerWorkflowError,
            InvalidAnswerResultError,
        ):
            await event_queue.put(("error", SERVICE_UNAVAILABLE_DATA))
            terminal_enqueued = True
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="unavailable",
                http_status=200,
            )
            return
        except Exception:
            await event_queue.put(("error", SERVICE_UNAVAILABLE_DATA))
            terminal_enqueued = True
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="error",
                http_status=200,
            )
            return

        if not isinstance(result, AnswerResult):
            await event_queue.put(("error", SERVICE_UNAVAILABLE_DATA))
            terminal_enqueued = True
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="unavailable",
                http_status=200,
            )
            return

        try:
            validate_answer_result(result)
        except InvalidAnswerResultError:
            await event_queue.put(("error", SERVICE_UNAVAILABLE_DATA))
            terminal_enqueued = True
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="unavailable",
                http_status=200,
            )
            return

        await event_queue.put(("result", result.to_json_dict()))
        terminal_enqueued = True
        finalize_stream_audit(
            request,
            recorder,
            state,
            outcome=outcome_for_stream_result(result),
            http_status=200,
        )

    workflow_task = asyncio.create_task(run_workflow())

    try:
        yield _sse_bytes("start", {"request_id": request_id})

        while True:
            try:
                event = event_queue.get_nowait()
            except asyncio.QueueEmpty:
                if disconnect_event is not None and disconnect_event.is_set():
                    workflow_task.cancel()
                    if not getattr(request.state, "ask_audit_finalized", False):
                        finalize_stream_audit(
                            request,
                            recorder,
                            state,
                            outcome="cancelled",
                            http_status=200,
                        )
                    break
                if workflow_task.done():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        while True:
                            pending = event_queue.get_nowait()
                            if pending is None:
                                break
                            name, payload = pending
                            yield _sse_bytes(name, payload)
                            if name in {"result", "error"}:
                                return
                    break
                await asyncio.sleep(0)
                continue
            if event is None:
                break
            name, payload = event
            yield _sse_bytes(name, payload)
            if name in {"result", "error"}:
                break
    finally:
        if not workflow_task.done():
            workflow_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await workflow_task
        if not getattr(request.state, "ask_audit_finalized", False):
            finalize_stream_audit(
                request,
                recorder,
                state,
                outcome="cancelled",
                http_status=200,
            )
        with contextlib.suppress(asyncio.QueueFull):
            event_queue.put_nowait(None)