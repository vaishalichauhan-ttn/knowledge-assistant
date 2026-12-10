"""Grading fixture for the Spec 09 HTTP/MCP suite (kept outside retrieval inputs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from knowledge_assistant.evaluation.fixtures import FIXTURES_DIR
from knowledge_assistant.evaluation.loader import RetrievalCase, SectionRef, load_retrieval_cases


@dataclass(frozen=True, slots=True)
class McpCheck:
    check_id: str
    caller: str
    tool: str
    arguments: dict[str, str]
    expect_not_found: bool = False
    expect_abstain_ask: bool = False
    ask_question: str | None = None
    forbidden_markers: tuple[str, ...] = ()
    required_body_markers: tuple[str, ...] = ()
    timing_alternating_lookups: bool = False
    timing_samples: int = 10


@dataclass(frozen=True, slots=True)
class SuiteGrading:
    ask_answerable: dict[str, RetrievalCase]
    refusal_ids: frozenset[str]
    q42_limited_handbook_section_id: str
    mcp_checks: tuple[McpCheck, ...]


def default_suite_grading_path() -> Path:
    return FIXTURES_DIR / "suite_grading.yaml"


def load_suite_grading(
    path: Path | None = None,
    *,
    retrieval_assessment: Path | None = None,
) -> SuiteGrading:
    grading_path = path or default_suite_grading_path()
    payload = yaml.safe_load(grading_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("suite grading file must be a mapping")

    refusal_raw = payload.get("refusal_case_ids", [])
    refusal_ids = frozenset(str(item) for item in refusal_raw)

    q42_section = str(payload.get("q42_limited_handbook_section_id", "17-7-disciplinary-matters"))

    cases = load_retrieval_cases(retrieval_assessment)
    ask_answerable = {case.case_id: case for case in cases}

    mcp_checks: list[McpCheck] = []
    for entry in payload.get("mcp_checks", []):
        mcp_checks.append(
            McpCheck(
                check_id=str(entry["id"]),
                caller=str(entry["caller"]).lower(),
                tool=str(entry["tool"]),
                arguments={str(k): str(v) for k, v in dict(entry.get("arguments", {})).items()},
                expect_not_found=bool(entry.get("expect_not_found", False)),
                expect_abstain_ask=bool(entry.get("expect_abstain_ask", False)),
                ask_question=entry.get("ask_question"),
                forbidden_markers=tuple(str(m) for m in entry.get("forbidden_markers", [])),
                required_body_markers=tuple(str(m) for m in entry.get("required_body_markers", [])),
                timing_alternating_lookups=bool(entry.get("timing_alternating_lookups", False)),
                timing_samples=int(entry.get("timing_samples", 10)),
            )
        )

    return SuiteGrading(
        ask_answerable=ask_answerable,
        refusal_ids=refusal_ids,
        q42_limited_handbook_section_id=q42_section,
        mcp_checks=tuple(mcp_checks),
    )


def required_suite_case_ids(grading: SuiteGrading) -> set[str]:
    ask_ids = set(grading.ask_answerable) | set(grading.refusal_ids)
    mcp_ids = {check.check_id for check in grading.mcp_checks}
    return ask_ids | mcp_ids


def citations_cover_groups(
    citation_keys: set[tuple[str, str]],
    groups: tuple[tuple[SectionRef, ...], ...],
) -> bool:
    if not groups:
        return True
    for group in groups:
        if not any((ref.doc_id, ref.section_id) in citation_keys for ref in group):
            return False
    return True