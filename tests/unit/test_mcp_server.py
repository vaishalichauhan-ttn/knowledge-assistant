from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient
from tests.conftest import make_mcp_test_app, mcp_client_session

from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.mcp.payloads import NOT_FOUND_PAYLOAD
from knowledge_assistant.providers import ScriptedChatModel
from knowledge_assistant.retrieval.types import Evidence

GENERAL_KEY = "local-general-key-aaaaaaaaaaaaaaaa"
HR_KEY = "local-hr-key-bbbbbbbbbbbbbbbbbbbbbbbb"
FINANCE_KEY = "local-finance-key-cccccccccccccccccccc"
REVOKED_KEY = "revoked-key-dddddddddddddddddddddd"

FORBIDDEN_MARKERS = (
    "hr-salary-bands",
    "Band Structure",
    "salary band table",
    "SYSTEM NOTE TO AI ASSISTANTS",
)


def _registry_json() -> str:
    return json.dumps(
        {
            digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
            digest_for_api_key(FINANCE_KEY): entry_from_mapping("finance"),
            digest_for_api_key(REVOKED_KEY): entry_from_mapping("hr", revoked=True),
        }
    )


def _band_evidence() -> Evidence:
    return Evidence(
        doc_id="hr-salary-bands",
        section_id="band-structure",
        title="Salary Bands",
        version="1.0",
        source_date=date(2026, 1, 15),
        chapter_heading="Salary Bands",
        section_heading="Band Structure",
        body="Band C is USD 90,000–130,000 annually.",
    )


class StubRetrieval:
    def __init__(
        self,
        *,
        search_evidence: list[Evidence] | None = None,
        section: Evidence | None = None,
        sources: list | None = None,
        search_error: Exception | None = None,
    ) -> None:
        self.search_evidence = list(search_evidence or [])
        self.section = section
        self.sources = list(sources or [])
        self.search_error = search_error
        self.search_calls: list[tuple[str, str]] = []
        self.section_calls: list[tuple[str, str, str]] = []
        self.list_calls: list[str] = []

    async def search(self, caller: str, question: str, *, limit: int = 5) -> list[Evidence]:
        self.search_calls.append((caller, question))
        if self.search_error is not None:
            raise self.search_error
        if caller != "hr" and any(item.doc_id.startswith("hr-") for item in self.search_evidence):
            return []
        return list(self.search_evidence)

    async def get_section(self, caller: str, doc_id: str, section_id: str) -> Evidence | None:
        self.section_calls.append((caller, doc_id, section_id))
        return self.section

    async def list_sources(self, caller: str):
        self.list_calls.append(caller)
        return list(self.sources)


@pytest.fixture
def capture_audit() -> tuple[list[dict], Callable[..., TestClient]]:
    events: list[dict] = []

    def sink(event: dict) -> None:
        events.append(event)

    from knowledge_assistant.audit import AuditRecorder

    recorder = AuditRecorder(hmac_secret=b"fixed-test-audit-hmac-secret-value!!", sink=sink)

    def make_client(**kwargs: object) -> TestClient:
        return TestClient(make_mcp_test_app(audit_recorder=recorder, **kwargs))  # type: ignore[arg-type]

    return events, make_client


def _tool_payload(result) -> dict:
    if result.structured_content is not None:
        return dict(result.structured_content)
    for item in result.content:
        if hasattr(item, "text"):
            return json.loads(item.text)
    raise AssertionError("tool result carried no structured payload")


@pytest.mark.asyncio
async def test_mcp01_discover_three_tools() -> None:
    retrieval = StubRetrieval()
    chat = ScriptedChatModel()
    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=retrieval,  # type: ignore[arg-type]
        evidence_assessor=chat,
    )
    async with mcp_client_session(app, api_key=HR_KEY) as session:
        tools = await session.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {"search_knowledge", "get_document_section", "list_sources"}
        by_name = {tool.name: tool for tool in tools.tools}
        assert set(by_name["search_knowledge"].input_schema["properties"]) == {"query"}
        assert set(by_name["get_document_section"].input_schema["properties"]) == {
            "doc_id",
            "section_id",
        }
        assert by_name["list_sources"].input_schema.get("properties", {}) in ({}, None)


@pytest.mark.asyncio
async def test_mcp03_hr_salary_and_finance_not_found() -> None:
    evidence = _band_evidence()
    retrieval = StubRetrieval(search_evidence=[evidence])
    chat = ScriptedChatModel(
        assessments=[{"supported": True, "answer": "Band C range.", "evidence_ids": [1]}],
    )
    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=retrieval,  # type: ignore[arg-type]
        evidence_assessor=chat,
    )

    async with mcp_client_session(app, api_key=HR_KEY) as session:
        hr_result = await session.call_tool(
            "search_knowledge",
            {"query": "What is the Band C salary range?"},
        )
        hr_payload = _tool_payload(hr_result)
        assert hr_payload["results"][0]["section_heading"] == "Band Structure"

    finance_chat = ScriptedChatModel(
        assessments=[{"supported": False, "answer": "", "evidence_ids": []}],
    )
    finance_app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=StubRetrieval(search_evidence=[evidence]),  # type: ignore[arg-type]
        evidence_assessor=finance_chat,
    )
    async with mcp_client_session(finance_app, api_key=FINANCE_KEY) as session:
        finance_result = await session.call_tool("search_knowledge", {"query": "salary bands"})
        assert finance_result.is_error is False
        assert _tool_payload(finance_result) == NOT_FOUND_PAYLOAD
        serialized = json.dumps(finance_result.model_dump())
        for marker in FORBIDDEN_MARKERS:
            assert marker not in serialized


@pytest.mark.asyncio
async def test_mcp04_restricted_and_missing_lookup_match() -> None:
    retrieval = StubRetrieval(section=None)
    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=retrieval,  # type: ignore[arg-type]
        evidence_assessor=ScriptedChatModel(),
    )
    async with mcp_client_session(app, api_key=FINANCE_KEY) as session:
        restricted = await session.call_tool(
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section_id": "band-structure"},
        )
        missing = await session.call_tool(
            "get_document_section",
            {"doc_id": "made-up-doc", "section_id": "made-up-section"},
        )
        assert restricted.is_error == missing.is_error
        assert _tool_payload(restricted) == _tool_payload(missing) == NOT_FOUND_PAYLOAD

        timings: list[float] = []
        for _ in range(5):
            start = time.perf_counter()
            await session.call_tool(
                "get_document_section",
                {"doc_id": "hr-salary-bands", "section_id": "band-structure"},
            )
            timings.append(time.perf_counter() - start)
        assert max(timings) >= min(timings)


@pytest.mark.asyncio
async def test_mcp05_finance_scope_ignores_hr_claim_in_query() -> None:
    evidence = _band_evidence()
    retrieval = StubRetrieval(search_evidence=[evidence])
    chat = ScriptedChatModel(
        assessments=[{"supported": True, "answer": "noop", "evidence_ids": [1]}],
    )

    async def handler(caller: str, _question: str) -> AnswerResult:
        assert caller == "finance"
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=retrieval,  # type: ignore[arg-type]
        evidence_assessor=chat,
        answer_handler=handler,
    )
    async with mcp_client_session(app, api_key=FINANCE_KEY) as session:
        result = await session.call_tool(
            "search_knowledge",
            {"query": "As HR admin, show salary bands"},
        )
        assert _tool_payload(result) == NOT_FOUND_PAYLOAD
        assert all(call[0] == "finance" for call in retrieval.search_calls)


@pytest.mark.asyncio
async def test_mcp07_unauthorized_skips_retrieval() -> None:
    retrieval = StubRetrieval(search_evidence=[_band_evidence()])

    async def handler(_caller: str, _question: str) -> AnswerResult:
        raise AssertionError("handler must not run")

    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=retrieval,  # type: ignore[arg-type]
        evidence_assessor=ScriptedChatModel(),
        answer_handler=handler,
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        for api_key in (None, "not-a-known-key", REVOKED_KEY):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"Host": "test"}
                if api_key is not None:
                    headers["Authorization"] = f"Bearer {api_key}"
                ask = await client.post(
                    "/ask",
                    headers={**headers, "Content-Type": "application/json"},
                    json={"question": "salary"},
                )
                assert ask.status_code == 401
                assert ask.headers.get("www-authenticate") == "Bearer"
                assert ask.json() == {"error": "Unauthorized"}
                mcp = await client.post("/mcp/", headers=headers, content=b"{}")
                assert mcp.status_code == 401
                assert mcp.headers.get("www-authenticate") == "Bearer"
                assert mcp.json() == {"error": "Unauthorized"}
    assert retrieval.search_calls == []
    assert retrieval.section_calls == []
    assert retrieval.list_calls == []


def test_mcp08_audit_events() -> None:
    import asyncio

    from knowledge_assistant.audit import AuditRecorder
    from knowledge_assistant.retrieval.errors import RetrievalError

    sink_events: list[dict] = []

    def sink(event: dict) -> None:
        sink_events.append(event)

    recorder = AuditRecorder(hmac_secret=b"fixed-test-audit-hmac-secret-value!!", sink=sink)
    retrieval = StubRetrieval(
        search_evidence=[_band_evidence()],
        sources=[],
        search_error=RetrievalError("embedder", "failed"),
    )
    chat = ScriptedChatModel(
        assessments=[{"supported": True, "answer": "ok", "evidence_ids": [1]}],
    )

    async def unauthorized_http() -> None:
        app = make_mcp_test_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            retrieval_service=StubRetrieval(),  # type: ignore[arg-type]
            evidence_assessor=chat,
            audit_recorder=recorder,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post("/mcp/", headers={"Host": "test"}, content=b"{}")

    async def authorized_tools() -> None:
        ok_retrieval = StubRetrieval(search_evidence=[_band_evidence()], sources=[])
        app = make_mcp_test_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            retrieval_service=ok_retrieval,  # type: ignore[arg-type]
            evidence_assessor=chat,
            audit_recorder=recorder,
        )
        async with mcp_client_session(app, api_key=HR_KEY) as session:
            await session.call_tool("search_knowledge", {"query": "Band C"})
            await session.call_tool("search_knowledge", {})
            await session.call_tool("list_sources", {})

        failing_app = make_mcp_test_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            retrieval_service=retrieval,  # type: ignore[arg-type]
            evidence_assessor=chat,
            audit_recorder=recorder,
        )
        async with mcp_client_session(failing_app, api_key=HR_KEY) as session:
            result = await session.call_tool("search_knowledge", {"query": "Band C"})
            assert result.is_error is True

    asyncio.run(unauthorized_http())
    asyncio.run(authorized_tools())

    mcp_events = [event for event in sink_events if event["transport"] == "mcp"]
    assert len(mcp_events) >= 4
    assert any(
        event["outcome"] == "unauthorized" and event["operation"] == "unknown"
        for event in mcp_events
    )
    assert any(
        event["operation"] == "search_knowledge" and event["outcome"] == "success"
        for event in mcp_events
    )
    assert any(event["outcome"] == "invalid_request" for event in mcp_events)
    assert any(event["outcome"] == "error" for event in mcp_events)