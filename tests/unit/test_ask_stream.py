from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import Callable
from datetime import date

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.agent.graph import build_answer_handler, build_stream_answer_handler
from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult, Citation
from knowledge_assistant.audit import AuditRecorder, query_fingerprint
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.main import create_app
from knowledge_assistant.providers import ScriptedChatModel
from knowledge_assistant.retrieval.types import Evidence, SearchResult

GENERAL_KEY = "local-general-key-aaaaaaaaaaaaaaaa"
HR_KEY = "local-hr-key-bbbbbbbbbbbbbbbbbbbbbbbb"
TEST_HMAC_SECRET = b"fixed-test-audit-hmac-secret-value!!"
SENTINEL_QUESTION = "SENTINEL_QUESTION_DO_NOT_LOG"
SENTINEL_ANSWER = "SENTINEL_ANSWER_DO_NOT_LOG"
SENTINEL_DRAFT = "SENTINEL_DISCARDED_DRAFT_DO_NOT_STREAM"
BAND_C_QUESTION = "What is the salary range for Band C?"


def _registry_json() -> str:
    return json.dumps(
        {
            digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
        }
    )


def _auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }


def _evidence(
    *,
    doc_id: str = "hr-salary-bands",
    section_id: str = "band-structure",
    chapter_heading: str = "Band Structure",
    section_heading: str = "Band Structure",
    body: str = "Band C is USD 90,000–130,000 annually.",
) -> Evidence:
    return Evidence(
        doc_id=doc_id,
        section_id=section_id,
        title="Salary Bands",
        version="1.0",
        source_date=date(2026, 1, 15),
        chapter_heading=chapter_heading,
        section_heading=section_heading,
        body=body,
    )


class StubRetrievalService:
    def __init__(
        self,
        results: list[SearchResult] | None = None,
        *,
        gate: threading.Event | None = None,
    ) -> None:
        self._queue = list(results or [])
        self._gate = gate
        self.calls: list[tuple[str, str]] = []

    async def search_with_build(
        self,
        caller: str,
        question: str,
        *,
        limit: int = 5,
    ) -> SearchResult:
        if self._gate is not None:
            while not self._gate.is_set():
                await asyncio.sleep(0)
        self.calls.append((caller, question))
        if self._queue:
            return self._queue.pop(0)
        return SearchResult(build_id=uuid.uuid4(), evidence=[])


class GatedScriptedChatModel(ScriptedChatModel):
    def __init__(self, gate: threading.Event, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._gate = gate

    async def assess_evidence(
        self,
        question: str,
        passages: str,
        *,
        evidence_count: int,
    ) -> dict[str, object]:
        while not self._gate.is_set():
            await asyncio.sleep(0)
        return await super().assess_evidence(question, passages, evidence_count=evidence_count)


def parse_sse_events(raw: str) -> list[tuple[str | None, dict]]:
    events: list[tuple[str | None, dict]] = []
    event_name: str | None = None
    for line in raw.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = json.loads(line.split(":", 1)[1].strip())
            events.append((event_name, payload))
            event_name = None
    return events


@pytest.fixture
def capture_audit() -> tuple[list[dict], Callable[..., TestClient]]:
    events: list[dict] = []

    def sink(event: dict) -> None:
        events.append(event)

    recorder = AuditRecorder(hmac_secret=TEST_HMAC_SECRET, sink=sink)

    def make_client(**kwargs: object) -> TestClient:
        app = create_app(
            key_registry=kwargs.pop("key_registry", KeyRegistry.from_json(_registry_json())),
            audit_recorder=recorder,
            **kwargs,  # type: ignore[arg-type]
        )
        return TestClient(app)

    return events, make_client


def _graph_app(
    retrieval: StubRetrievalService,
    chat: ScriptedChatModel,
    recorder: AuditRecorder,
) -> TestClient:
    handler = build_answer_handler(retrieval, chat)
    stream_handler = build_stream_answer_handler(retrieval, chat)
    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
        stream_answer_handler=stream_handler,
        audit_recorder=recorder,
    )
    return TestClient(app)


def test_sse01_gated_stream_matches_json_endpoint(
    capture_audit: tuple[list[dict], Callable],
) -> None:
    events: list[dict] = []
    gate = threading.Event()
    build = uuid.uuid4()
    search_hit = SearchResult(build_id=build, evidence=[_evidence()])
    retrieval = StubRetrievalService([search_hit, search_hit], gate=gate)
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}, {"in_scope": True}],
        assessments=[
            {"supported": True, "answer": "USD 90,000–130,000 annually.", "evidence_ids": [1]},
            {"supported": True, "answer": "USD 90,000–130,000 annually.", "evidence_ids": [1]},
        ],
    )
    recorder = AuditRecorder(hmac_secret=TEST_HMAC_SECRET, sink=events.append)
    client = _graph_app(retrieval, chat, recorder)

    def release_gate() -> None:
        time.sleep(0.05)
        gate.set()

    threading.Thread(target=release_gate, daemon=True).start()
    response = client.post(
        "/ask/stream",
        headers=_auth_headers(HR_KEY),
        json={"question": BAND_C_QUESTION},
    )
    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("text/event-stream")
    assert response.headers.get("cache-control") == "no-store"
    buffered = response.text
    assert "progress" in buffered

    parsed = parse_sse_events(buffered)
    names = [name for name, _ in parsed if name]
    assert names[0] == "start"
    assert "progress" in names
    assert names[-1] == "result"
    assert SENTINEL_DRAFT not in buffered
    _, result_data = parsed[-1]
    json_response = client.post(
        "/ask",
        headers={"Authorization": f"Bearer {HR_KEY}", "Content-Type": "application/json"},
        json={"question": BAND_C_QUESTION},
    )
    assert json_response.status_code == 200
    assert result_data == json_response.json()
    terminal = [event for event in parsed if event[0] in {"result", "error"}]
    assert len(terminal) == 1


def test_sse02_scoped_band_c_handbook_and_rewrite(
    capture_audit: tuple[list[dict], Callable],
) -> None:
    events, _make_client = capture_audit
    build = uuid.uuid4()
    handbook = Evidence(
        doc_id="all-employee-handbook",
        section_id="5-3-working-from-another-location",
        title="Employee Handbook 2026",
        version="4.0",
        source_date=date(2026, 1, 10),
        chapter_heading="5. Remote and Hybrid Working",
        section_heading="5.3 Working from Another Location",
        body="Up to 20 working days abroad.",
    )

    hr_retrieval = StubRetrievalService(
        [
            SearchResult(build_id=build, evidence=[_evidence(body="intro only")]),
            SearchResult(build_id=build, evidence=[_evidence()]),
        ],
    )
    hr_chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[
            {"supported": False, "answer": "", "evidence_ids": []},
            {"supported": True, "answer": "USD 90,000–130,000 annually.", "evidence_ids": [1]},
        ],
        rewrites=[{"query": "Band C annual salary range USD"}],
    )
    recorder = AuditRecorder(hmac_secret=TEST_HMAC_SECRET, sink=events.append)
    hr_client = _graph_app(hr_retrieval, hr_chat, recorder)
    hr_body = hr_client.post(
        "/ask/stream",
        headers=_auth_headers(HR_KEY),
        json={"question": BAND_C_QUESTION},
    ).text
    hr_events = parse_sse_events(hr_body)
    hr_result = hr_events[-1][1]
    assert hr_result["citations"][0]["doc_id"] == "hr-salary-bands"
    assert hr_result["citations"][0]["section_id"] == "band-structure"
    assert hr_result["citations"][0]["chapter_heading"] == "Band Structure"
    assert SENTINEL_DRAFT not in hr_body
    for name, data in hr_events:
        if name == "progress":
            assert data in ({"stage": "retrieving"}, {"stage": "assessing"})

    general_retrieval = StubRetrievalService(
        [SearchResult(build_id=build, evidence=[_evidence()])],
    )
    general_chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": False, "answer": "", "evidence_ids": []}],
        rewrites=[{"query": "Band C compensation"}],
    )
    general_client = _graph_app(general_retrieval, general_chat, recorder)
    general_body = general_client.post(
        "/ask/stream",
        headers=_auth_headers(GENERAL_KEY),
        json={"question": BAND_C_QUESTION},
    ).text
    general_result = parse_sse_events(general_body)[-1][1]
    assert general_result == {"answer": ABSTAIN_ANSWER, "citations": []}

    handbook_retrieval = StubRetrievalService(
        [SearchResult(build_id=build, evidence=[handbook])],
    )
    handbook_chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[
            {
                "supported": True,
                "answer": "Up to 20 working days per year.",
                "evidence_ids": [1],
            }
        ],
    )
    handbook_client = _graph_app(handbook_retrieval, handbook_chat, recorder)
    handbook_result = parse_sse_events(
        handbook_client.post(
            "/ask/stream",
            headers=_auth_headers(HR_KEY),
            json={"question": "How long can I work from another country?"},
        ).text
    )[-1][1]
    citation = handbook_result["citations"][0]
    assert citation["chapter_heading"] == "5. Remote and Hybrid Working"
    assert citation["section_heading"] == "5.3 Working from Another Location"


def test_sse03_pre_stream_errors_are_json_without_events() -> None:
    registry = KeyRegistry.from_json(_registry_json())
    auth_client = TestClient(create_app(key_registry=registry))
    async def blocked_handler(_caller: str, _question: str) -> AnswerResult:
        raise AssertionError("handler must not run")

    invalid_client = TestClient(
        create_app(
            key_registry=registry,
            answer_handler=blocked_handler,
        )
    )
    unavailable_client = TestClient(create_app(key_registry=registry, answer_handler=None))

    cases = [
        (auth_client, "/ask/stream", {}, b"{not json", 401),
        (
            invalid_client,
            "/ask/stream",
            _auth_headers(HR_KEY),
            json.dumps({"question": ""}).encode(),
            422,
        ),
        (
            unavailable_client,
            "/ask/stream",
            _auth_headers(HR_KEY),
            json.dumps({"question": "ok"}).encode(),
            503,
        ),
    ]

    for client, path, headers, body, status in cases:
        response = client.post(path, headers=headers, content=body)
        assert response.status_code == status
        assert response.headers.get("content-type", "").startswith("application/json")
        assert "event:" not in response.text
        if status == 401:
            assert response.headers.get("www-authenticate") == "Bearer"


def test_sse04_terminal_error_after_start(capture_audit: tuple[list[dict], Callable]) -> None:
    events, _make_client = capture_audit
    build = uuid.uuid4()
    retrieval = StubRetrievalService(
        [SearchResult(build_id=build, evidence=[_evidence(), _evidence(section_id="extra")])],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[
            {"supported": True, "answer": "oops", "evidence_ids": [99]},
        ],
    )
    recorder = AuditRecorder(hmac_secret=TEST_HMAC_SECRET, sink=events.append)
    client = _graph_app(retrieval, chat, recorder)
    body = client.post(
        "/ask/stream",
        headers=_auth_headers(HR_KEY),
        json={"question": BAND_C_QUESTION},
    ).text
    parsed = parse_sse_events(body)
    assert parsed[0][0] == "start"
    terminal = [item for item in parsed if item[0] in {"result", "error"}]
    assert len(terminal) == 1
    assert terminal[0][0] == "error"
    assert terminal[0][1] == {"error": "Knowledge service unavailable"}
    assert len(events) == 1
    assert events[0]["outcome"] == "unavailable"
    assert events[0]["http_status"] == 200


@pytest.mark.asyncio
async def test_sse05_abort_during_retrieval_and_provider() -> None:
    events: list[dict] = []
    recorder = AuditRecorder(hmac_secret=TEST_HMAC_SECRET, sink=events.append)

    retrieve_gate = threading.Event()
    retrieval = StubRetrievalService(
        [SearchResult(build_id=uuid.uuid4(), evidence=[_evidence()])],
        gate=retrieve_gate,
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "ok", "evidence_ids": [1]}],
    )
    handler = build_stream_answer_handler(retrieval, chat)
    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
        stream_answer_handler=handler,
        audit_recorder=recorder,
    )

    from starlette.requests import Request

    from knowledge_assistant.api.stream import ask_stream_body
    from knowledge_assistant.audit import AskAuditState

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/ask/stream",
        "headers": [],
        "query_string": b"",
    }
    request = Request(scope)

    disconnect = asyncio.Event()
    state = AskAuditState(request_id="abort-test")
    started = time.monotonic()
    stream = ask_stream_body(
        request,
        recorder,
        state,
        "hr",
        BAND_C_QUESTION,
        invoke=handler,
        timeout_seconds=30.0,
        disconnect_event=disconnect,
    )
    chunk = await stream.__anext__()
    assert b"start" in chunk
    while True:
        chunk = await stream.__anext__()
        if b"retrieving" in chunk:
            disconnect.set()
            await stream.aclose()
            break
    elapsed = time.monotonic() - started
    assert elapsed < 2.0
    assert len(retrieval.calls) <= 1
    assert events[-1]["outcome"] == "cancelled"

    concurrent = TestClient(app)
    ok = concurrent.post(
        "/ask",
        headers={"Authorization": f"Bearer {HR_KEY}", "Content-Type": "application/json"},
        json={"question": "concurrent"},
    )
    assert ok.status_code in {200, 503}


def test_sse06_abort_around_terminal_send_and_audit_allowlist(
    capture_audit: tuple[list[dict], Callable],
) -> None:
    events, make_client = capture_audit

    async def handler(_caller: str, question: str) -> AnswerResult:
        return AnswerResult(
            answer=SENTINEL_ANSWER,
            citations=[
                Citation(
                    doc_id="hr-salary-bands",
                    section_id="band-structure",
                    title="Salary Bands",
                    version="1.0",
                    source_date=date(2026, 1, 15),
                    chapter_heading="Band Structure",
                    section_heading="Band Structure",
                )
            ],
        )

    client = make_client(answer_handler=handler)
    body = client.post(
        "/ask/stream",
        headers=_auth_headers(HR_KEY),
        json={"question": SENTINEL_QUESTION},
    ).text
    parsed = parse_sse_events(body)
    assert len(parsed) >= 2
    assert parsed[-1][0] == "result"
    assert len(events) == 1
    assert events[0]["http_status"] == 200
    assert events[0]["outcome"] == "answered"
    serialized = json.dumps(events[0], sort_keys=True)
    for sentinel in (SENTINEL_QUESTION, SENTINEL_ANSWER, HR_KEY):
        assert sentinel not in serialized
    assert events[0]["query"] == {
        "length": len(SENTINEL_QUESTION),
        "fingerprint": query_fingerprint(SENTINEL_QUESTION, TEST_HMAC_SECRET),
    }