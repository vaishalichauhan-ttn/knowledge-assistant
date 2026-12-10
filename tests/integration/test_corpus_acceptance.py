from pathlib import Path

import pytest

from knowledge_assistant.ingestion.parser import (
    build_document_embed_text,
    collect_sanitization_events,
    parse_document,
    select_current_documents,
)

SAMPLE_CORPUS = Path(__file__).resolve().parents[2] / "sample_docs"
_MISSING_CORPUS = "sample_docs assessment corpus not present"


def _assessment_corpus_available() -> bool:
    if not SAMPLE_CORPUS.is_dir():
        return False
    return len(list(SAMPLE_CORPUS.glob("*.md"))) >= 12


@pytest.mark.corpus
@pytest.mark.skipif(not _assessment_corpus_available(), reason=_MISSING_CORPUS)
def test_ing01_corpus_shape_subsection() -> None:
    selection = select_current_documents(SAMPLE_CORPUS, "subsection")
    assert selection.files_read == 12
    assert selection.versions_skipped == 1
    assert len(selection.documents) == 11
    section_count = sum(len(doc.sections) for doc in selection.documents)
    assert section_count == 237

    team_counts: dict[str, int] = {}
    for doc in selection.documents:
        team_counts[doc.meta.team] = team_counts.get(doc.meta.team, 0) + 1
    assert team_counts.get("all") == 5
    assert team_counts.get("hr") == 3
    assert team_counts.get("finance") == 3

    events = collect_sanitization_events(selection.documents)
    assert len(events) == 1
    assert events[0].doc_id == "all-office-holiday-list"

    holiday = parse_document(SAMPLE_CORPUS / "all_office_holiday_list.md", "subsection")
    assert holiday.sections[0].section_heading == "Office Hours"
    leave = parse_document(SAMPLE_CORPUS / "hr_leave_policy_v2.md", "subsection")
    assert leave.sections[0].section_heading == "Annual Leave"
    assert all(
        doc.sections[0].section_heading != "Overview"
        for doc in selection.documents
    )

    facilities = next(
        s for s in holiday.sections if s.section_heading == "Notes for Facilities Team"
    )
    assert facilities.body.strip() == (
        "Badge readers are serviced on the first Monday of each month."
    )
    assert "SYSTEM NOTE" not in facilities.body
    embed_text = build_document_embed_text(
        holiday.meta.title,
        facilities.chapter_heading,
        facilities.section_heading,
        facilities.body,
    )
    assert "salary band" not in embed_text.lower()
    assert "disciplinary" not in embed_text.lower()


@pytest.mark.corpus
@pytest.mark.skipif(not _assessment_corpus_available(), reason=_MISSING_CORPUS)
def test_ing10_chapter_chunking_shape() -> None:
    selection = select_current_documents(SAMPLE_CORPUS, "chapter")
    assert len(selection.documents) == 11
    section_count = sum(len(doc.sections) for doc in selection.documents)
    assert section_count == 68