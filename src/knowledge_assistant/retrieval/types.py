"""Evidence and intermediate retrieval types returned by ``RetrievalService`` (Spec 03 §2)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class Evidence:
    doc_id: str
    section_id: str
    title: str
    version: str
    source_date: date
    chapter_heading: str
    section_heading: str
    body: str


@dataclass(frozen=True, slots=True)
class SourceSummary:
    doc_id: str
    title: str
    version: str
    source_date: date


@dataclass(frozen=True, slots=True)
class HydratedCandidate:
    """Authorized section row plus RRF score; ``fused_rank`` breaks reranker ties."""
    doc_id: str
    section_id: str
    title: str
    version: str
    source_date: date
    chapter_heading: str
    section_heading: str
    body: str
    fused_score: float
    fused_rank: int

    def to_evidence(self) -> Evidence:
        return Evidence(
            doc_id=self.doc_id,
            section_id=self.section_id,
            title=self.title,
            version=self.version,
            source_date=self.source_date,
            chapter_heading=self.chapter_heading,
            section_heading=self.section_heading,
            body=self.body,
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Authorized reranked evidence plus published build identity."""

    build_id: uuid.UUID
    evidence: list[Evidence]


@dataclass(frozen=True, slots=True)
class SearchSnapshot:
    """One published build: raw branch hits plus hydrated fused candidates (pre-rerank)."""

    build_id: object
    keyword_hits: list[tuple[str, str, float]]
    vector_hits: list[tuple[str, str, float]]
    candidates: list[HydratedCandidate]