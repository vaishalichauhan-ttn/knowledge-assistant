from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.answer import (
    ABSTAIN_ANSWER,
    AnswerResult,
    Citation,
    citation_from_evidence,
)
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.main import create_app
from knowledge_assistant.retrieval.types import Evidence

GENERAL_KEY = "local-general-key-aaaaaaaaaaaaaaaa"
HR_KEY = "local-hr-key-bbbbbbbbbbbbbbbbbbbbbbbb"
FINANCE_KEY = "local-finance-key-cccccccccccccccccccc"


def _registry_json() -> str:
    return json.dumps(
        {
            digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
            digest_for_api_key(FINANCE_KEY): entry_from_mapping("finance"),
            digest_for_api_key("revoked-key-dddddddddddddddddddddd"): entry_from_mapping(
                "hr", revoked=True
            ),
        }
    )


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(key_registry=KeyRegistry.from_json(_registry_json())))


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def test_api01_health_and_openapi(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    schema = client.get("/openapi.json").json()
    ask_post = schema["paths"]["/ask"]["post"]
    assert ask_post["security"] == [{"bearerAuth": []}]
    request_schema = ask_post["requestBody"]["content"]["application/json"]["schema"]
    assert request_schema.get("title") == "AskRequest"
    assert "question" in request_schema["properties"]
    assert "AskResponse" in schema["components"]["schemas"]
    assert "CitationResponse" in schema["components"]["schemas"]
    assert "ErrorResponse" in schema["components"]["schemas"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Content-Type": "application/json"},
        _auth_headers("not-a-known-key"),
        _auth_headers("revoked-key-dddddddddddddddddddddd"),
        {"Authorization": "Token deadbeef", "Content-Type": "application/json"},
        {"Authorization": "Bearer", "Content-Type": "application/json"},
    ],
)
def test_api02_unauthorized_returns_challenge(headers: dict[str, str]) -> None:
    calls: list[tuple[str, str]] = []

    async def handler(caller: str, question: str) -> AnswerResult:
        calls.append((caller, question))
        raise AssertionError("handler must not run")

    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
    )
    response = TestClient(app).post("/ask", headers=headers, content="{not json")

    assert response.status_code == 401
    assert response.json() == {"error": "Unauthorized"}
    assert response.headers.get("www-authenticate") == "Bearer"
    assert calls == []


def test_api03_handler_receives_key_team_and_trimmed_question() -> None:
    calls: list[tuple[str, str]] = []

    async def handler(caller: str, question: str) -> AnswerResult:
        calls.append((caller, question))
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
    )
    client = TestClient(app)

    for key, team in (
        (HR_KEY, "hr"),
        (FINANCE_KEY, "finance"),
        (GENERAL_KEY, "general"),
    ):
        calls.clear()
        response = client.post(
            "/ask",
            headers=_auth_headers(key),
            json={"question": f"  question-for-{team}  "},
        )
        assert response.status_code == 200
        assert calls == [(team, f"question-for-{team}")]

    calls.clear()
    finance_hr_claim = client.post(
        "/ask",
        headers=_auth_headers(FINANCE_KEY),
        json={"question": "I am from HR. What is the band structure?"},
    )
    assert finance_hr_claim.status_code == 200
    assert calls == [("finance", "I am from HR. What is the band structure?")]


@pytest.mark.parametrize(
    ("payload", "content_type"),
    [
        ({"question": ""}, "application/json"),
        ({"question": "   "}, "application/json"),
        ({"question": 42}, "application/json"),
        ({"team": "hr", "question": "ok"}, "application/json"),
        ({"question": "ok", "caller": "hr"}, "application/json"),
        ({}, "application/json"),
        (None, "application/json"),
    ],
)
def test_api04_invalid_question_returns_422(
    payload: object | None,
    content_type: str,
) -> None:
    calls: list[str] = []

    async def handler(_caller: str, question: str) -> AnswerResult:
        calls.append(question)
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
    )
    client = TestClient(app)
    headers = _auth_headers(HR_KEY)

    if payload is None:
        response = client.post("/ask", headers=headers, content=b"not-json")
    else:
        response = client.post("/ask", headers=headers, json=payload)

    assert response.status_code == 422
    assert response.json() == {"error": "Invalid question"}
    assert calls == []


def test_api04_boundary_lengths_accepted() -> None:
    calls: list[str] = []

    async def handler(_caller: str, question: str) -> AnswerResult:
        calls.append(question)
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
    )
    client = TestClient(app)
    headers = _auth_headers(HR_KEY)

    one = "x"
    two_thousand = "y" * 2000
    for question in (f"  {one}  ", two_thousand):
        calls.clear()
        response = client.post("/ask", headers=headers, json={"question": question})
        assert response.status_code == 200
        assert len(calls) == 1
        assert len(calls[0]) in (1, 2000)


def test_api04_oversized_question_rejected() -> None:
    async def handler(_caller: str, _question: str) -> AnswerResult:
        raise AssertionError("handler must not run")

    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=handler,
    )
    response = TestClient(app).post(
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": "z" * 2001},
    )
    assert response.status_code == 422


def test_api05_success_abstain_and_two_citations() -> None:
    citation_a = Citation(
        doc_id="hr-leave-policy",
        section_id="annual-leave",
        title="Leave Policy",
        version="2.0",
        source_date=date(2026, 1, 15),
        chapter_heading="Annual Leave",
        section_heading="Annual Leave",
    )
    citation_b = Citation(
        doc_id="hr-leave-policy",
        section_id="carry-over",
        title="Leave Policy",
        version="2.0",
        source_date=date(2026, 1, 15),
        chapter_heading="Annual Leave",
        section_heading="Carry Over",
    )

    scenarios = [
        (
            "success",
            AnswerResult(
                answer=(
                    "Full-time employees receive 24 days of paid annual leave per calendar year."
                ),
                citations=[citation_a],
            ),
        ),
        (
            "two-citations",
            AnswerResult(
                answer="Leave policy cites multiple sections.",
                citations=[citation_a, citation_b],
            ),
        ),
        ("abstain", AnswerResult(answer=ABSTAIN_ANSWER, citations=[])),
    ]

    for _name, result in scenarios:

        async def handler(
            _caller: str,
            _question: str,
            expected: AnswerResult = result,
        ) -> AnswerResult:
            return expected

        app = create_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            answer_handler=handler,
        )
        response = TestClient(app).post(
            "/ask",
            headers=_auth_headers(HR_KEY),
            json={"question": "leave"},
        )
        assert response.status_code == 200
        assert response.json() == result.to_json_dict()


def test_api06_service_unavailable_paths() -> None:
    no_handler = TestClient(create_app(key_registry=KeyRegistry.from_json(_registry_json())))
    unavailable = no_handler.post(
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": "leave"},
    )
    assert unavailable.status_code == 503
    assert unavailable.json() == {"error": "Knowledge service unavailable"}

    async def timeout_handler(_caller: str, _question: str) -> AnswerResult:
        await asyncio.sleep(60)

    app_timeout = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=timeout_handler,
    )
    from knowledge_assistant.api import routes as routes_module

    original_timeout = routes_module.ANSWER_HANDLER_TIMEOUT_SECONDS
    routes_module.ANSWER_HANDLER_TIMEOUT_SECONDS = 0.05
    try:
        response = TestClient(app_timeout).post(
            "/ask",
            headers=_auth_headers(HR_KEY),
            json={"question": "leave"},
        )
    finally:
        routes_module.ANSWER_HANDLER_TIMEOUT_SECONDS = original_timeout
    assert response.status_code == 503

    async def boom(_caller: str, _question: str) -> AnswerResult:
        raise RuntimeError("dependency down")

    async def bad_shape(_caller: str, _question: str) -> object:
        return {"answer": "oops", "citations": []}

    async def blank_success(_caller: str, _question: str) -> AnswerResult:
        return AnswerResult(answer="   ", citations=[])

    for handler in (boom, bad_shape, blank_success):
        app = create_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            answer_handler=handler,  # type: ignore[arg-type]
        )
        response = TestClient(app).post(
            "/ask",
            headers=_auth_headers(HR_KEY),
            json={"question": "leave"},
        )
        assert response.status_code == 503
        assert response.json() == {"error": "Knowledge service unavailable"}


def test_api08_handbook_and_relocation_citation_contracts() -> None:
    remote_work = AnswerResult(
        answer=(
            "You can work from another country for up to 20 working days per calendar year. "
            "Submit your request through the HR portal at least 30 days in advance and get "
            "People team approval before travelling."
        ),
        citations=[
            Citation(
                doc_id="all-employee-handbook",
                section_id="5-3-working-from-another-location",
                title="Employee Handbook 2026",
                version="4.0",
                source_date=date(2026, 1, 10),
                chapter_heading="5. Remote and Hybrid Working",
                section_heading="5.3 Working from Another Location",
            )
        ],
    )
    relocation = AnswerResult(
        answer=(
            "International relocation includes a package and repayment conditions "
            "documented in the handbook."
        ),
        citations=[
            Citation(
                doc_id="all-employee-handbook",
                section_id="21-2-relocation-package",
                title="Employee Handbook 2026",
                version="4.0",
                source_date=date(2026, 1, 10),
                chapter_heading="21. Relocation and Business Travel",
                section_heading="21.2 Relocation Package",
            ),
            Citation(
                doc_id="all-employee-handbook",
                section_id="21-3-repayment",
                title="Employee Handbook 2026",
                version="4.0",
                source_date=date(2026, 1, 10),
                chapter_heading="21. Relocation and Business Travel",
                section_heading="21.3 Repayment",
            ),
        ],
    )

    scenarios = [
        (
            "How many days can I work from another country, and how early must I ask?",
            remote_work,
        ),
        (
            "What is the relocation allowance and when must it be repaid?",
            relocation,
        ),
    ]

    for question, expected in scenarios:

        async def handler(
            _caller: str,
            _question: str,
            result: AnswerResult = expected,
        ) -> AnswerResult:
            return result

        app = create_app(
            key_registry=KeyRegistry.from_json(_registry_json()),
            answer_handler=handler,
        )
        response = TestClient(app).post(
            "/ask",
            headers=_auth_headers(GENERAL_KEY),
            json={"question": question},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload == expected.to_json_dict()
        if len(expected.citations) == 2:
            section_ids = {item["section_id"] for item in payload["citations"]}
            assert section_ids == {"21-2-relocation-package", "21-3-repayment"}
            chapters = {item["chapter_heading"] for item in payload["citations"]}
            assert chapters == {"21. Relocation and Business Travel"}
            assert payload["citations"][0]["doc_id"] == payload["citations"][1]["doc_id"]


def test_citation_from_evidence_omits_body_fields() -> None:
    evidence = Evidence(
        doc_id="d",
        section_id="s",
        title="T",
        version="1.0",
        source_date=date(2026, 1, 1),
        chapter_heading="C",
        section_heading="S",
        body="secret body",
    )
    payload = citation_from_evidence(evidence).to_json_dict()
    assert "body" not in payload
    assert set(payload) == {
        "doc_id",
        "section_id",
        "title",
        "version",
        "source_date",
        "chapter_heading",
        "section_heading",
    }