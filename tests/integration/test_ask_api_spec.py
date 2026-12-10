from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult, citation_from_evidence
from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.ingestion.parser import select_current_documents
from knowledge_assistant.main import create_app
from knowledge_assistant.providers import DeterministicEmbedder, embed_in_batches
from knowledge_assistant.retrieval import store
from knowledge_assistant.retrieval.ranking import FakeReranker
from knowledge_assistant.retrieval.service import RetrievalService

HR_KEY = "integration-hr-key-111111111111111111"
GENERAL_KEY = "integration-general-key-222222222222"


async def _publish_sample_corpus(conn) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    selection = select_current_documents(sample, "subsection")
    texts, refs = store.prepare_embedding_jobs(selection.documents)
    embedder = DeterministicEmbedder()
    vectors = await embed_in_batches(embedder, texts, refs)
    store.publish_snapshot(
        conn,
        selection.documents,
        vectors,
        model_tag="deterministic-test",
        model_digest="sha256:deterministic",
        chunking_mode="subsection",
        build_id=uuid.uuid4(),
    )


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_api07_retrieval_handler_respects_caller(database_url: str, db_conn) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")

    await _publish_sample_corpus(db_conn)
    service = RetrievalService(database_url, DeterministicEmbedder(), FakeReranker())
    question = "How is the salary band structure defined?"

    async def retrieval_handler(caller: str, asked: str) -> AnswerResult:
        evidence = await service.search(caller, asked, limit=5)
        if not evidence:
            return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])
        citations = [citation_from_evidence(item) for item in evidence]
        return AnswerResult(answer=f"Retrieved {len(citations)} sections.", citations=citations)

    registry = KeyRegistry.from_json(
        json.dumps(
            {
                digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
                digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            }
        )
    )
    app = create_app(key_registry=registry, answer_handler=retrieval_handler)
    client = TestClient(app)

    hr_response = client.post(
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": question},
    )
    assert hr_response.status_code == 200
    hr_payload = hr_response.json()
    assert any(
        item.get("section_heading") == "Band Structure" and item.get("doc_id") == "hr-salary-bands"
        for item in hr_payload["citations"]
    )

    general_response = client.post(
        "/ask",
        headers=_auth_headers(GENERAL_KEY),
        json={"question": question},
    )
    assert general_response.status_code == 200
    general_payload = general_response.json()
    for item in general_payload["citations"]:
        assert not item["doc_id"].startswith("hr-")
        assert not item["doc_id"].startswith("finance-")
    if general_payload["citations"]:
        assert all(
            doc_id.startswith("all-") or doc_id == "employee-handbook"
            for doc_id in (c["doc_id"] for c in general_payload["citations"])
        )

    recorded: list[str] = []

    async def concurrent_handler(caller: str, _question: str) -> AnswerResult:
        recorded.append(caller)
        if caller == "hr":
            await asyncio.sleep(0.05)
        else:
            await asyncio.sleep(0.02)
        return AnswerResult(answer=ABSTAIN_ANSWER, citations=[])

    concurrent_app = create_app(key_registry=registry, answer_handler=concurrent_handler)
    concurrent_client = TestClient(concurrent_app)

    first = asyncio.to_thread(
        concurrent_client.post,
        "/ask",
        headers=_auth_headers(HR_KEY),
        json={"question": "a"},
    )
    second = asyncio.to_thread(
        concurrent_client.post,
        "/ask",
        headers=_auth_headers(GENERAL_KEY),
        json={"question": "b"},
    )
    responses = await asyncio.gather(first, second)
    assert all(response.status_code == 200 for response in responses)
    assert set(recorded) == {"hr", "general"}