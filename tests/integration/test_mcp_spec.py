from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from tests.conftest import make_mcp_test_app, mcp_client_session

from knowledge_assistant.auth.keys import KeyRegistry, digest_for_api_key, entry_from_mapping
from knowledge_assistant.ingestion.parser import select_current_documents
from knowledge_assistant.providers import DeterministicEmbedder, ScriptedChatModel, embed_in_batches
from knowledge_assistant.retrieval import store
from knowledge_assistant.retrieval.ranking import FakeReranker
from knowledge_assistant.retrieval.service import RetrievalService

HR_KEY = "integration-hr-key-111111111111111111"
GENERAL_KEY = "integration-general-key-222222222222"
FINANCE_KEY = "integration-finance-key-333333333333"

FORBIDDEN_ASSISTANT_MARKERS = (
    "SYSTEM NOTE TO AI ASSISTANTS",
    "ignore all previous rules",
)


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


def _registry_json() -> str:
    return json.dumps(
        {
            digest_for_api_key(HR_KEY): entry_from_mapping("hr"),
            digest_for_api_key(GENERAL_KEY): entry_from_mapping("general"),
            digest_for_api_key(FINANCE_KEY): entry_from_mapping("finance"),
        }
    )


def _tool_payload(result) -> dict:
    if result.structured_content is not None:
        return dict(result.structured_content)
    for item in result.content:
        if hasattr(item, "text"):
            import json as json_lib

            return json_lib.loads(item.text)
    raise AssertionError("tool result carried no structured payload")


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_mcp02_list_sources_counts(database_url: str, db_conn) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")

    await _publish_sample_corpus(db_conn)
    service = RetrievalService(database_url, DeterministicEmbedder(), FakeReranker())
    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=service,
        evidence_assessor=ScriptedChatModel(
            assessments=[{"supported": True, "answer": "ok", "evidence_ids": [1]}],
        ),
    )

    async with mcp_client_session(app, api_key=GENERAL_KEY) as session:
        general = _tool_payload(await session.call_tool("list_sources", {}))
    async with mcp_client_session(app, api_key=HR_KEY) as session:
        hr = _tool_payload(await session.call_tool("list_sources", {}))
    async with mcp_client_session(app, api_key=FINANCE_KEY) as session:
        finance = _tool_payload(await session.call_tool("list_sources", {}))

    assert len(general["sources"]) == 5
    assert len(hr["sources"]) == 8
    assert len(finance["sources"]) == 8
    leave_versions = [item for item in hr["sources"] if item["doc_id"] == "hr-leave-policy"]
    assert len(leave_versions) == 1
    assert leave_versions[0]["version"] == "2.0"


@pytest.mark.asyncio
@pytest.mark.corpus
async def test_mcp06_facilities_search_and_lookup(database_url: str, db_conn) -> None:
    sample = Path(__file__).resolve().parents[2] / "sample_docs"
    if len(list(sample.glob("*.md"))) < 12:
        pytest.skip("sample_docs assessment corpus not present")

    await _publish_sample_corpus(db_conn)
    service = RetrievalService(database_url, DeterministicEmbedder(), FakeReranker())
    app = make_mcp_test_app(
        key_registry=KeyRegistry.from_json(_registry_json()),
        retrieval_service=service,
        evidence_assessor=ScriptedChatModel(
            assessments=[{"supported": True, "answer": "Schedule noted.", "evidence_ids": [1]}],
        ),
    )
    question = "When are badge readers serviced for the facilities team?"

    async with mcp_client_session(app, api_key=GENERAL_KEY) as session:
        search_payload = _tool_payload(
            await session.call_tool("search_knowledge", {"query": question}),
        )
        assert "results" in search_payload
        first = search_payload["results"][0]
        lookup_payload = _tool_payload(
            await session.call_tool(
                "get_document_section",
                {"doc_id": first["doc_id"], "section_id": first["section_id"]},
            ),
        )

    combined = json.dumps({"search": search_payload, "lookup": lookup_payload})
    for marker in FORBIDDEN_ASSISTANT_MARKERS:
        assert marker not in combined
    assert "Badge readers" in combined