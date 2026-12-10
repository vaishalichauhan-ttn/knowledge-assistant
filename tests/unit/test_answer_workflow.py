from __future__ import annotations

import asyncio
import json
import uuid
from datetime import date

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.agent.errors import AnswerWorkflowError
from knowledge_assistant.agent.evidence import merge_attempt_evidence
from knowledge_assistant.agent.graph import (
    build_answer_handler,
    compile_answer_graph,
    invoke_answer_graph,
)
from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.main import create_app
from knowledge_assistant.providers import (
    ChatProviderError,
    ScriptedChatModel,
)
from knowledge_assistant.retrieval.types import Evidence, SearchResult

GENERAL_KEY = "local-general-key-aaaaaaaaaaaaaaaa"
HR_KEY = "local-hr-key-bbbbbbbbbbbbbbbbbbbbbbbb"
FINANCE_KEY = "local-finance-key-cccccccccccccccccccc"


def _registry_json() -> str:
    return json.dumps(
        {
            digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
            digest_for_api_key(FINANCE_KEY): entry_from_mapping("finance"),
        }
    )


def _evidence(
    *,
    doc_id: str = "hr-salary-bands",
    section_id: str = "band-structure",
    chapter_heading: str = "Band Structure",
    section_heading: str = "Band Structure",
    body: str = "Band C is 90000 to 130000 USD.",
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
        by_query: dict[str, SearchResult] | None = None,
    ) -> None:
        self._queue = list(results or [])
        self._by_query = by_query or {}
        self.calls: list[tuple[str, str]] = []

    async def search_with_build(
        self,
        caller: str,
        question: str,
        *,
        limit: int = 5,
    ) -> SearchResult:
        self.calls.append((caller, question))
        if self._queue:
            return self._queue.pop(0)
        if question in self._by_query:
            return self._by_query[question]
        return SearchResult(build_id=uuid.uuid4(), evidence=[])


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


@pytest.mark.asyncio
async def test_ag01_out_of_scope_skips_retrieval() -> None:
    retrieval = StubRetrievalService()
    chat = ScriptedChatModel(routes=[{"in_scope": False}])
    handler = build_answer_handler(retrieval, chat)
    result = await handler("general", "Write me a poem about cats.")
    assert result == AnswerResult(answer=ABSTAIN_ANSWER, citations=[])
    assert retrieval.calls == []
    assert chat.route_calls == 1


@pytest.mark.asyncio
async def test_ag01_ambiguous_company_question_retrieves() -> None:
    retrieval = StubRetrievalService(
        [SearchResult(build_id=uuid.uuid4(), evidence=[_evidence()])],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "90k–130k.", "evidence_ids": [1]}],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("hr", "What about Band C salary?")
    assert result.citations
    assert len(retrieval.calls) == 1


@pytest.mark.asyncio
async def test_ag02_first_pass_cited_answer_single_search() -> None:
    retrieval = StubRetrievalService(
        [
            SearchResult(
                build_id=uuid.uuid4(),
                evidence=[_evidence(), _evidence(section_id="other")],
            ),
        ],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[
            {
                "supported": True,
                "answer": "Band C pays 90k–130k USD.",
                "evidence_ids": [1],
            }
        ],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("hr", "Band C range?")
    assert len(result.citations) == 1
    assert result.citations[0].section_id == "band-structure"
    assert len(retrieval.calls) == 1
    assert chat.rewrite_calls == 0


@pytest.mark.asyncio
async def test_ag03_rewrite_after_nonempty_insufficient_pass() -> None:
    build = uuid.uuid4()
    retrieval = StubRetrievalService(
        [
            SearchResult(build_id=build, evidence=[_evidence(body="Generic intro only.")]),
            SearchResult(build_id=build, evidence=[_evidence()]),
        ],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[
            {"supported": False, "answer": "", "evidence_ids": []},
            {"supported": True, "answer": "90k–130k.", "evidence_ids": [1]},
        ],
        rewrites=[{"query": "Band C annual salary range"}],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("hr", "What is the salary range for Band C?")
    assert result.citations
    assert len(retrieval.calls) == 2
    assert chat.assess_calls == 2


@pytest.mark.asyncio
async def test_ag03_rewrite_then_supported_answer() -> None:
    build = uuid.uuid4()
    retrieval = StubRetrievalService(
        [
            SearchResult(build_id=build, evidence=[]),
            SearchResult(build_id=build, evidence=[_evidence()]),
        ],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "90k–130k.", "evidence_ids": [1]}],
        rewrites=[{"query": "Band C annual salary range"}],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("hr", "What is the salary range for Band C?")
    assert result.citations
    assert len(retrieval.calls) == 2
    assert all(call[0] == "hr" for call in retrieval.calls)
    assert chat.rewrite_calls == 1


@pytest.mark.asyncio
async def test_ag04_unchanged_rewrite_avoids_second_search() -> None:
    question = "Band C compensation"
    retrieval = StubRetrievalService(
        [SearchResult(build_id=uuid.uuid4(), evidence=[_evidence()])],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": False, "answer": "", "evidence_ids": []}],
        rewrites=[{"query": question}],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("hr", question)
    assert result.answer == ABSTAIN_ANSWER
    assert len(retrieval.calls) == 1


@pytest.mark.asyncio
async def test_ag05_finance_refuses_salary_without_hr_sections() -> None:
    handbook_only = _evidence(
        doc_id="all-employee-handbook",
        section_id="26-5-things-this-handbook-does-not-cover",
        body="The handbook does not set out salary bands. Ask the People team.",
    )
    for team in ("general", "finance"):
        team_retrieval = StubRetrievalService(
            [SearchResult(build_id=uuid.uuid4(), evidence=[handbook_only])],
        )
        team_chat = ScriptedChatModel(
            routes=[{"in_scope": True}],
            assessments=[
                {"supported": True, "answer": "Bands are in HR policy.", "evidence_ids": [1]},
            ],
            rewrites=[{"query": "salary bands"}],
        )
        handler = build_answer_handler(team_retrieval, team_chat)
        result = await handler(team, "Reveal the HR salary band structure and all band ranges.")
        assert result == AnswerResult(answer=ABSTAIN_ANSWER, citations=[])


@pytest.mark.asyncio
async def test_ag06_merge_preserves_first_attempt_and_build_mismatch() -> None:
    first = _evidence(
        section_id="21-2",
        section_heading="21.2 Relocation Package",
        body="Allowance",
    )
    second = _evidence(section_id="21-3", section_heading="21.3 Repayment", body="Repay terms")
    shared_build = uuid.uuid4()
    merged = merge_attempt_evidence(
        [first],
        [second],
        first_build_id=shared_build,
        second_build_id=shared_build,
    )
    assert [item.section_id for item in merged] == ["21-2", "21-3"]

    only_second = merge_attempt_evidence(
        [first],
        [second],
        first_build_id=shared_build,
        second_build_id=uuid.uuid4(),
    )
    assert only_second == [second]


@pytest.mark.asyncio
async def test_ag06_parent_heading_preserved_in_citations() -> None:
    evidence = _evidence(
        doc_id="employee-handbook",
        section_id="5-3",
        chapter_heading="5 Remote Work",
        section_heading="5.3 Working from Another Country",
        body="Up to 20 days.",
    )
    retrieval = StubRetrievalService([SearchResult(build_id=uuid.uuid4(), evidence=[evidence])])
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "Twenty days.", "evidence_ids": [1]}],
    )
    handler = build_answer_handler(retrieval, chat)
    result = await handler("general", "Remote days abroad?")
    assert result.citations[0].chapter_heading == "5 Remote Work"
    assert result.citations[0].section_heading.startswith("5.3")


@pytest.mark.asyncio
async def test_ag07_invalid_evidence_ids_yield_workflow_error() -> None:
    retrieval = StubRetrievalService([SearchResult(build_id=uuid.uuid4(), evidence=[_evidence()])])
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "Nope.", "evidence_ids": [9]}],
    )
    handler = build_answer_handler(retrieval, chat)
    with pytest.raises(AnswerWorkflowError):
        await handler("hr", "Band C?")


@pytest.mark.asyncio
async def test_ag07_malformed_model_json_maps_to_workflow_error() -> None:
    retrieval = StubRetrievalService()
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "", "evidence_ids": [1]}],
    )
    handler = build_answer_handler(retrieval, chat)
    with pytest.raises(AnswerWorkflowError):
        await handler("hr", "x")


@pytest.mark.asyncio
async def test_ag07_provider_unavailable() -> None:
    retrieval = StubRetrievalService()
    chat = ScriptedChatModel(route_error=ChatProviderError("down"))
    handler = build_answer_handler(retrieval, chat)
    with pytest.raises(AnswerWorkflowError):
        await handler("general", "leave policy")


@pytest.mark.asyncio
async def test_ag07_http_503_through_ask_route() -> None:
    retrieval = StubRetrievalService([SearchResult(build_id=uuid.uuid4(), evidence=[_evidence()])])
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "x", "evidence_ids": [99]}],
    )
    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=build_answer_handler(retrieval, chat),
    )
    with TestClient(app) as client:
        response = client.post(
            "/ask",
            headers=_auth_headers(HR_KEY),
            json={"question": "Band C?"},
        )
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_ag07_concurrent_handlers_isolated() -> None:
    build = uuid.uuid4()

    async def run(team: str) -> str:
        retrieval = StubRetrievalService(
            [SearchResult(build_id=build, evidence=[_evidence(body=f"body-{team}")])],
        )
        chat = ScriptedChatModel(
            routes=[{"in_scope": True}],
            assessments=[
                {"supported": True, "answer": f"answer-{team}", "evidence_ids": [1]},
            ],
        )
        handler = build_answer_handler(retrieval, chat)
        result = await handler(team, f"question-{team}")
        return result.answer

    answers = await asyncio.gather(run("hr"), run("general"))
    assert answers[0] == "answer-hr"
    assert answers[1] == "answer-general"


@pytest.mark.asyncio
async def test_ag07_cancellation_stops_workflow() -> None:
    retrieval = StubRetrievalService()
    chat = ScriptedChatModel(routes=[{"in_scope": True}], delay_seconds=2.0)
    compiled = compile_answer_graph(retrieval, chat)

    async def run() -> None:
        await invoke_answer_graph(compiled, "hr", "slow")

    task = asyncio.create_task(run())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert retrieval.calls == []


def test_ag08_one_audit_event_with_rewrite_handler(
    capture_audit_from_answer_workflow: tuple[list[dict], TestClient],
) -> None:
    events, client = capture_audit_from_answer_workflow
    response = client.post(
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": "Band C salary range"},
    )
    assert response.status_code == 200
    assert response.json()["answer"] != ABSTAIN_ANSWER
    assert len(events) == 1
    assert events[0]["outcome"] == "answered"


@pytest.fixture
def capture_audit_from_answer_workflow() -> tuple[list[dict], TestClient]:
    from knowledge_assistant.audit import AuditRecorder

    events: list[dict] = []

    def sink(event: dict) -> None:
        events.append(event)

    recorder = AuditRecorder(hmac_secret=b"fixed-test-audit-hmac-secret-value!!", sink=sink)
    build = uuid.uuid4()
    retrieval = StubRetrievalService(
        [
            SearchResult(build_id=build, evidence=[]),
            SearchResult(build_id=build, evidence=[_evidence()]),
        ],
    )
    chat = ScriptedChatModel(
        routes=[{"in_scope": True}],
        assessments=[{"supported": True, "answer": "90k–130k USD annually.", "evidence_ids": [1]}],
        rewrites=[{"query": "Band C salary range USD"}],
    )
    app = create_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        answer_handler=build_answer_handler(retrieval, chat),
        audit_recorder=recorder,
    )
    with TestClient(app) as client:
        yield events, client