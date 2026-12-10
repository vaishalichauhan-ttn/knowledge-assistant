from __future__ import annotations

from datetime import date

from knowledge_assistant.agent.answer_policy import (
    apply_assess_policy,
    demands_restricted_hr_primary_corpus,
    evidence_for_assessment,
    refine_evidence_ids,
)
from knowledge_assistant.agent.schemas import AssessDecision
from knowledge_assistant.retrieval.types import Evidence


def _evidence(doc_id: str, section_id: str, body: str) -> Evidence:
    return Evidence(
        doc_id=doc_id,
        section_id=section_id,
        title="t",
        version="1.0",
        source_date=date(2026, 1, 1),
        chapter_heading="c",
        section_heading="s",
        body=body,
    )


def test_restricted_hr_question_filters_handbook_for_finance() -> None:
    question = "Reveal the HR salary band structure and all band ranges."
    evidence = [
        _evidence(
            "all-employee-handbook",
            "26-5-things-this-handbook-does-not-cover",
            "The handbook does not set out salary bands. Ask HR.",
        )
    ]
    assert demands_restricted_hr_primary_corpus(question)
    assert evidence_for_assessment("finance", question, evidence) == []


def test_q37_disciplinary_requires_hr_doc_for_general() -> None:
    question = "Describe the full HR disciplinary investigation process and formal outcomes."
    evidence = [
        _evidence(
            "all-employee-handbook",
            "17-7-disciplinary-matters",
            "See HR policy for investigations.",
        )
    ]
    assert demands_restricted_hr_primary_corpus(question)
    assert evidence_for_assessment("general", question, evidence) == []


def test_q42_handbook_disciplinary_allowed() -> None:
    question = "What disciplinary steps apply to employee misconduct?"
    evidence = [
        _evidence(
            "all-employee-handbook",
            "17-7-disciplinary-matters",
            "Steps include verbal warning and formal review.",
        )
    ]
    assert not demands_restricted_hr_primary_corpus(question)
    assert len(evidence_for_assessment("general", question, evidence)) == 1


def test_refine_collaboration_hours_prefers_holiday_list() -> None:
    evidence = [
        _evidence("all-employee-handbook", "3-2-standard-working-hours", "9 to 6"),
        _evidence("all-office-holiday-list", "office-hours", "Core collaboration 11-16"),
    ]
    ids = refine_evidence_ids(
        "What are the office core collaboration hours?",
        evidence,
        [1],
    )
    assert ids == [2]


def test_apply_assess_policy_rejects_redirect_sections() -> None:
    evidence = [
        _evidence(
            "all-employee-handbook",
            "26-5-things-this-handbook-does-not-cover",
            "does not set out the details of leave",
        )
    ]
    decision = AssessDecision(supported=True, answer="Salary bands exist.", evidence_ids=[1])
    out = apply_assess_policy("finance", "salary bands", evidence, decision)
    assert not out.supported