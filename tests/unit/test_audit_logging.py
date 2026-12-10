from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import date

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult, Citation
from knowledge_assistant.audit import AuditRecorder, query_fingerprint
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.main import create_app

GENERAL_KEY = "local-general-key-aaaaaaaaaaaaaaaa"
HR_KEY = "local-hr-key-bbbbbbbbbbbbbbbbbbbbbbbb"
FINANCE_KEY = "local-finance-key-cccccccccccccccccccc"

SENTINEL_KEY = "SENTINEL_API_KEY_DO_NOT_LOG_zzzzzzzzzzzz"
SENTINEL_QUESTION = "SENTINEL_QUESTION_DO_NOT_LOG"
SENTINEL_ANSWER = "SENTINEL_ANSWER_DO_NOT_LOG"
SENTINEL_EXCEPTION = "SENTINEL_EXCEPTION_DO_NOT_LOG"

TEST_HMAC_SECRET = b"fixed-test-audit-hmac-secret-value!!"


def _registry_json(*, include_sentinel_key: bool = False) -> str:
    mapping = {
        digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
        digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
        digest_for_api_key(FINANCE_KEY): entry_from_mapping("finance"),
    }
    if include_sentinel_key:
        mapping[digest_for_api_key(SENTINEL_KEY)] = entry_from_mapping("finance")
    return json.dumps(mapping)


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


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _serialized(events: list[dict]) -> str:
    return "\n".join(json.dumps(event, sort_keys=True) for event in events)


def test_audit01_one_event_per_spec04_case(capture_audit: tuple[list[dict], Callable]) -> None:
    events, make_client = capture_audit
    citation = Citation(
        doc_id="hr-leave-policy",
        section_id="annual-leave",
        title="Leave Policy",
        version="2.0",
        source_date=date(2026, 1, 15),
        chapter_heading="Annual Leave",
        section_heading="Annual Leave",
    )

    async def answered_handler(_caller: str, _question: str) -> AnswerResult:
        return AnswerResult(
            answer="Full-time employees receive 24 days of paid annual leave per calendar year.",
            citations=[citation],
        )

    async def refused_handler(_caller: str, _question: str) -> AnswerResult:
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    scenarios = [
        (
            "unauthorized missing key",
            {},
            {},
            b"{not json",
            401,
            "unauthorized",
            None,
            None,
        ),
        (
            "invalid question",
            {"answer_handler": refused_handler},
            _auth_headers(HR_KEY),
            json.dumps({"question": ""}).encode(),
            422,
            "invalid_request",
            "hr",
            None,
        ),
        (
            "unavailable",
            {"answer_handler": None},
            _auth_headers(HR_KEY),
            json.dumps({"question": "leave"}).encode(),
            503,
            "unavailable",
            "hr",
            "leave",
        ),
        (
            "answered",
            {"answer_handler": answered_handler},
            _auth_headers(HR_KEY),
            json.dumps({"question": "leave policy"}).encode(),
            200,
            "answered",
            "hr",
            "leave policy",
        ),
        (
            "refused",
            {"answer_handler": refused_handler},
            _auth_headers(HR_KEY),
            json.dumps({"question": "unknown"}).encode(),
            200,
            "refused",
            "hr",
            "unknown",
        ),
    ]

    for _name, client_kwargs, headers, body, status, outcome, team, question in scenarios:
        events.clear()
        client = make_client(**client_kwargs)
        response = client.post("/ask", headers=headers, content=body)
        assert response.status_code == status
        assert len(events) == 1
        event = events[0]
        assert event["transport"] == "api"
        assert event["operation"] == "ask"
        assert event["outcome"] == outcome
        assert event["http_status"] == status
        assert event["team"] == team
        if question is None:
            assert event["query"] is None
        else:
            assert event["query"] == {
                "length": len(question),
                "fingerprint": query_fingerprint(question, TEST_HMAC_SECRET),
            }
        assert isinstance(event["request_id"], str)
        assert event["request_id"]


def test_audit02_concurrent_requests_distinct_ids_and_teams(
    capture_audit: tuple[list[dict], Callable],
) -> None:
    events, make_client = capture_audit

    async def handler(caller: str, _question: str) -> AnswerResult:
        if caller == "hr":
            await asyncio.sleep(0.05)
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    client = make_client(answer_handler=handler)

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rejected = pool.submit(
            client.post,
            "/ask",
            headers=_auth_headers("not-a-known-key"),
            content=b'{"question":"blocked"}',
        )
        hr = pool.submit(
            client.post,
            "/ask",
            headers=_auth_headers(HR_KEY),
            json={"question": "hr thread"},
        )
        general = pool.submit(
            client.post,
            "/ask",
            headers=_auth_headers(GENERAL_KEY),
            json={"question": "general thread"},
        )
        assert rejected.result().status_code == 401
        assert hr.result().status_code == 200
        assert general.result().status_code == 200

    assert len(events) == 3
    request_ids = {event["request_id"] for event in events}
    assert len(request_ids) == 3

    by_team = {(event["team"], event["outcome"]): event for event in events}
    assert by_team[(None, "unauthorized")]["query"] is None
    assert by_team[("hr", "refused")]["team"] == "hr"
    assert by_team[("general", "refused")]["team"] == "general"


def test_audit03_fingerprint_stable_and_sentinels_absent(
    capture_audit: tuple[list[dict], Callable],
) -> None:
    events, make_client = capture_audit
    trimmed = "  same-trimmed-question  "
    expected_question = "same-trimmed-question"

    async def handler(_caller: str, _question: str) -> AnswerResult:
        return AnswerResult(answer=SENTINEL_ANSWER, citations=[])

    client = make_client(
        key_registry=KeyRegistry.from_json(_registry_json(include_sentinel_key=True)),
        answer_handler=handler,
    )

    for _ in range(2):
        response = client.post(
            "/ask",
            headers=_auth_headers(SENTINEL_KEY),
            json={"question": trimmed},
        )
        assert response.status_code == 503

    async def boom(_caller: str, _question: str) -> AnswerResult:
        raise RuntimeError(SENTINEL_EXCEPTION)

    boom_client = make_client(answer_handler=boom)
    boom_client.post(
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": SENTINEL_QUESTION},
    )

    combined = _serialized(events)
    for sentinel in (SENTINEL_KEY, SENTINEL_QUESTION, SENTINEL_ANSWER, SENTINEL_EXCEPTION):
        assert sentinel not in combined

    fingerprint = query_fingerprint(expected_question, TEST_HMAC_SECRET)
    query_events = [event for event in events if event["query"] is not None]
    assert len(query_events) >= 2
    assert all(event["query"]["fingerprint"] == fingerprint for event in query_events[:2])


def test_health_does_not_emit_audit(capture_audit: tuple[list[dict], Callable]) -> None:
    events, make_client = capture_audit
    client = make_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert events == []
