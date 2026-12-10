"""Loads answer-key fixtures; evidence_groups are ANDed, alternatives within a group are ORed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from knowledge_assistant.evaluation.fixtures import FIXTURES_DIR


@dataclass(frozen=True, slots=True)
class SectionRef:
    doc_id: str
    section_id: str


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    case_id: str
    caller: str
    question: str
    evidence_groups: tuple[tuple[SectionRef, ...], ...]


def default_assessment_path() -> Path:
    return FIXTURES_DIR / "retrieval_assessment.yaml"


def load_retrieval_cases(path: Path | None = None) -> list[RetrievalCase]:
    assessment_path = path or default_assessment_path()
    payload = yaml.safe_load(assessment_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "cases" not in payload:
        raise ValueError("assessment file must contain a top-level 'cases' list")
    cases: list[RetrievalCase] = []
    for entry in payload["cases"]:
        groups: list[tuple[SectionRef, ...]] = []
        for group in entry.get("evidence_groups", []):
            alternatives = tuple(
                SectionRef(doc_id=item["doc_id"], section_id=item["section_id"]) for item in group
            )
            groups.append(alternatives)
        cases.append(
            RetrievalCase(
                case_id=str(entry["id"]),
                caller=str(entry["caller"]),
                question=str(entry["question"]),
                evidence_groups=tuple(groups),
            )
        )
    return cases