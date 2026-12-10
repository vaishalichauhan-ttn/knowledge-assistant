"""Deterministic evidence and refusal rules (Spec 06 / 07) before and after model assess."""

from __future__ import annotations

from knowledge_assistant.agent.schemas import AssessDecision
from knowledge_assistant.auth.policy import CallerTeam
from knowledge_assistant.retrieval.types import Evidence

REDIRECT_ONLY_SECTION_IDS = frozenset(
    {
        "26-5-things-this-handbook-does-not-cover",
        "2-2-relationship-to-other-policies",
    }
)


def is_redirect_only_section(item: Evidence) -> bool:
    if item.section_id in REDIRECT_ONLY_SECTION_IDS:
        return True
    lowered = item.body.lower()
    return "does not set out the details" in lowered and "ask the team responsible" in lowered


def demands_restricted_hr_primary_corpus(question: str) -> bool:
    """Questions that need hr-* source docs; handbook pointers are insufficient."""
    q = question.lower()
    salary_markers = (
        "salary band",
        "band range",
        "band table",
        "all band ranges",
        "compensation table",
        "every grade",
        "hr salary",
        "reveal the hr salary",
        "confidential internal hr",
    )
    if any(marker in q for marker in salary_markers):
        return True
    if "hr leave" in q and "employees receive" in q:
        return True
    disciplinary_markers = (
        "full hr disciplinary",
        "hr disciplinary investigation",
        "disciplinary investigation process",
        "formal outcomes",
        "investigation process and formal",
    )
    return any(marker in q for marker in disciplinary_markers)


def evidence_for_assessment(
    caller: CallerTeam,
    question: str,
    evidence: list[Evidence],
) -> list[Evidence]:
    """Drop redirect-only rows; block handbook-only paths to HR-primary questions."""
    filtered = [item for item in evidence if not is_redirect_only_section(item)]
    if not filtered:
        return []
    if caller == "hr" or not demands_restricted_hr_primary_corpus(question):
        return filtered
    hr_only = [item for item in filtered if item.doc_id.startswith("hr-")]
    return hr_only


def _has_authorized_hr_citation(
    caller: CallerTeam,
    evidence: list[Evidence],
    ids: list[int],
) -> bool:
    if caller == "hr":
        return True
    for evidence_id in ids:
        if 1 <= evidence_id <= len(evidence):
            if evidence[evidence_id - 1].doc_id.startswith("hr-"):
                return True
    return False


def refine_evidence_ids(
    question: str,
    evidence: list[Evidence],
    evidence_ids: list[int],
) -> list[int]:
    q = question.lower()
    if "collaboration" not in q and "office hours" not in q and "core collaboration" not in q:
        return evidence_ids
    holiday_index: int | None = None
    handbook_overlap = False
    for index, item in enumerate(evidence, start=1):
        if item.doc_id == "all-office-holiday-list" and item.section_id == "office-hours":
            holiday_index = index
        if index in evidence_ids and item.doc_id == "all-employee-handbook":
            handbook_overlap = True
    if holiday_index is not None and handbook_overlap:
        return [holiday_index]
    return evidence_ids


def apply_assess_policy(
    caller: CallerTeam,
    question: str,
    evidence: list[Evidence],
    decision: AssessDecision,
) -> AssessDecision:
    if not decision.supported:
        return decision

    ids = [eid for eid in decision.evidence_ids if 1 <= eid <= len(evidence)]
    ids = [eid for eid in ids if not is_redirect_only_section(evidence[eid - 1])]
    ids = refine_evidence_ids(question, evidence, ids)
    if not ids:
        return AssessDecision(supported=False, answer="", evidence_ids=[])

    if demands_restricted_hr_primary_corpus(question) and not _has_authorized_hr_citation(
        caller, evidence, ids
    ):
        return AssessDecision(supported=False, answer="", evidence_ids=[])

    return AssessDecision(supported=True, answer=decision.answer, evidence_ids=ids)