"""HTTP and MCP clients for the Spec 09 evaluation suite."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@dataclass(frozen=True, slots=True)
class AskOutcome:
    status_code: int
    body: dict[str, Any] | None
    error: str | None = None


class DeployedApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 90.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def health_ok(self, *, probe_timeout: float = 5.0) -> bool:
        ok, _reason = await self.wait_for_health(
            attempts=1,
            interval=0.0,
            probe_timeout=probe_timeout,
        )
        return ok

    async def wait_for_health(
        self,
        *,
        attempts: int = 60,
        interval: float = 2.0,
        probe_timeout: float = 5.0,
    ) -> tuple[bool, str | None]:
        """Poll ``/health`` until OK or attempts exhausted (API rebuild / reranker warmup)."""
        last_error: str | None = None
        for attempt in range(max(attempts, 1)):
            try:
                async with httpx.AsyncClient(timeout=probe_timeout) as client:
                    response = await client.get(f"{self._base}/health")
                if response.status_code == 200:
                    try:
                        body = response.json()
                    except json.JSONDecodeError:
                        body = None
                    if isinstance(body, dict) and body.get("status") == "ok":
                        return True, None
                    last_error = f"unexpected health body: {body!r}"
                else:
                    last_error = f"HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts and interval > 0:
                await asyncio.sleep(interval)
        return False, last_error

    async def post_ask(self, api_key: str, question: str) -> AskOutcome:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base}/ask",
                    headers=headers,
                    json={"question": question},
                )
        except httpx.HTTPError as exc:
            return AskOutcome(status_code=0, body=None, error=str(exc))

        try:
            payload = response.json() if response.content else None
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict):
            return AskOutcome(
                status_code=response.status_code,
                body=None,
                error="response was not JSON object",
            )
        return AskOutcome(status_code=response.status_code, body=payload)


@dataclass(frozen=True, slots=True)
class McpToolOutcome:
    is_error: bool
    payload: dict[str, Any] | None
    raw_error: str | None = None
    elapsed_seconds: float | None = None


class DeployedMcpClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 90.0,
    ) -> None:
        self._mcp_url = f"{base_url.rstrip('/')}/mcp/"
        self._timeout = timeout_seconds

    async def call_tool(
        self,
        api_key: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> McpToolOutcome:
        import time

        headers = {"Authorization": f"Bearer {api_key}"}
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                headers=headers,
            ) as http_client:
                async with streamable_http_client(
                    self._mcp_url,
                    http_client=http_client,
                ) as streams:
                    read, write = streams[0], streams[1]
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(tool_name, arguments)
        except Exception as exc:  # noqa: BLE001 — surface transport failures to the suite report
            return McpToolOutcome(
                is_error=True,
                payload=None,
                raw_error=str(exc),
                elapsed_seconds=time.perf_counter() - started,
            )

        elapsed = time.perf_counter() - started
        payload, parse_error = _tool_payload_from_result(result)
        raw_error = parse_error if result.is_error and payload is None else None
        return McpToolOutcome(
            is_error=result.is_error,
            payload=payload,
            raw_error=raw_error,
            elapsed_seconds=elapsed,
        )


def _tool_payload_from_result(result: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse MCP tool JSON; on tool errors the SDK may return plain text instead of JSON."""
    structured = result.structured_content
    if structured is not None:
        if isinstance(structured, dict):
            return dict(structured), None
        if isinstance(structured, list):
            for entry in structured:
                if isinstance(entry, dict):
                    return dict(entry), None

    text_parts: list[str] = []
    for item in result.content:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            text_parts.append(text.strip())

    for text in text_parts:
        if not text.startswith(("{", "[")):
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, None

    if result.is_error:
        message = text_parts[0] if text_parts else "MCP tool returned is_error with no message"
        return None, message
    if text_parts:
        return None, f"non-JSON tool content: {text_parts[0][:120]}"
    return None, None