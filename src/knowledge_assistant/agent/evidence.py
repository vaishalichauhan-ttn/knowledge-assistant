"""Evidence formatting, merge, and citation assembly (Spec 06 §2)."""

from __future__ import annotations

import uuid

from knowledge_assistant.agent.errors import AnswerWorkflowError
from knowledge_assistant.api.answer import Citation, citation_from_evidence
from knowledge_assistant.retrieval.types import Evidence


def format_passages_for_assessment(evidence: list[Evidence]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(evidence, start=1):
        heading = f"{item.chapter_heading} / {item.section_heading}".strip(" /")
        blocks.append(f"[{index}] {heading}\n{item.body}")
    return "\n\n".join(blocks)


def merge_attempt_evidence(
    first: list[Evidence],
    second: list[Evidence],
    *,
    first_build_id: uuid.UUID,
    second_build_id: uuid.UUID,
) -> list[Evidence]:
    if first_build_id != second_build_id:
        return list(second)
    merged: list[Evidence] = []
    seen: set[tuple[str, str]] = set()
    for item in first + second:
        key = (item.doc_id, item.section_id)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def citations_from_evidence_ids(
    evidence: list[Evidence],
    evidence_ids: list[int],
) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for evidence_id in evidence_ids:
        if evidence_id < 1 or evidence_id > len(evidence):
            raise AnswerWorkflowError("evidence_ids out of range")
        item = evidence[evidence_id - 1]
        key = (item.doc_id, item.section_id)
        if key in seen:
            continue
        seen.add(key)
        citations.append(citation_from_evidence(item))
    if not citations:
        raise AnswerWorkflowError("supported answer requires at least one citation")
    return citations