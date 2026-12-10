"""JSON payloads returned inside MCP tool results (Spec 07 §2)."""

from __future__ import annotations

from typing import Any

from knowledge_assistant.retrieval.types import Evidence, SourceSummary

NOT_FOUND_PAYLOAD: dict[str, str] = {"message": "not found"}


def evidence_to_dict(item: Evidence) -> dict[str, str]:
    return {
        "doc_id": item.doc_id,
        "section_id": item.section_id,
        "title": item.title,
        "version": item.version,
        "source_date": item.source_date.isoformat(),
        "chapter_heading": item.chapter_heading,
        "section_heading": item.section_heading,
        "body": item.body,
    }


def source_to_dict(item: SourceSummary) -> dict[str, str]:
    return {
        "doc_id": item.doc_id,
        "title": item.title,
        "version": item.version,
        "source_date": item.source_date.isoformat(),
    }


def search_success_payload(evidence: list[Evidence]) -> dict[str, Any]:
    return {"results": [evidence_to_dict(item) for item in evidence]}


def section_success_payload(item: Evidence) -> dict[str, Any]:
    return {"section": evidence_to_dict(item)}


def sources_success_payload(sources: list[SourceSummary]) -> dict[str, Any]:
    return {"sources": [source_to_dict(item) for item in sources]}