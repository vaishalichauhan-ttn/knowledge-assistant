from pathlib import Path

import pytest

from knowledge_assistant.ingestion.parser import (
    ParseError,
    normalize_document_status,
    parse_document,
    select_current_documents,
)


def test_superseded_by_version_status_normalized() -> None:
    assert (
        normalize_document_status("superseded by version 2.0", "hr_leave_policy_v1.md")
        == "superseded"
    )


def test_superseded_by_version_allows_corpus_skip(tmp_path: Path) -> None:
    content = """---
title: Leave Policy
doc_id: hr-leave-policy-old
team: hr
date: 2024-02-01
version: 1.0
status: superseded by version 2.0
---
## Annual Leave
Old body.
"""
    path = tmp_path / "hr_leave_policy_v1.md"
    path.write_text(content, encoding="utf-8")
    current = tmp_path / "hr_leave_policy_v2.md"
    current.write_text(
        content.replace("hr-leave-policy-old", "hr-leave-policy")
        .replace("superseded by version 2.0", "current")
        .replace("Old body", "New body"),
        encoding="utf-8",
    )
    selection = select_current_documents(tmp_path, "subsection")
    assert selection.files_read == 2
    assert selection.versions_skipped == 1


def test_leave_policy_version_selection(fixture_corpus: Path) -> None:
    selection = select_current_documents(fixture_corpus, "subsection")
    leave = next(doc for doc in selection.documents if doc.meta.doc_id == "leave-policy")
    assert leave.meta.version == "2.0"
    assert selection.versions_skipped == 1


def test_handbook_subsections_and_table(fixture_corpus: Path) -> None:
    doc = parse_document(fixture_corpus / "handbook-excerpt.md", "subsection")
    headings = [section.section_heading for section in doc.sections]
    assert "5.1 Professional behavior" in headings
    assert "5.3 Remote work" in headings
    remote = next(s for s in doc.sections if s.section_heading.startswith("5.3"))
    assert "| Punctuality | Join on time |" in next(
        s.body for s in doc.sections if "5.2" in s.section_heading
    )
    assert "conduct standards" in remote.body


def test_title_only_preamble_emits_no_overview_section(tmp_path: Path) -> None:
    content = """---
title: Demo
doc_id: demo-doc
team: all
date: 2025-01-01
version: "1"
status: current
---
# Demo Title

## Real Section

Body text here.
"""
    path = tmp_path / "demo.md"
    path.write_text(content, encoding="utf-8")
    doc = parse_document(path, "subsection")
    assert [s.section_heading for s in doc.sections] == ["Real Section"]
    assert all(s.section_heading != "Overview" for s in doc.sections)


def test_genuine_overview_heading_is_preserved(tmp_path: Path) -> None:
    content = """---
title: Demo
doc_id: demo-overview
team: all
date: 2025-01-01
version: "1"
status: current
---
# Demo Title

## Overview

This overview is a real section.

## Details

More content.
"""
    path = tmp_path / "overview.md"
    path.write_text(content, encoding="utf-8")
    doc = parse_document(path, "subsection")
    assert doc.sections[0].section_heading == "Overview"
    assert "real section" in doc.sections[0].body


def test_chapter_intro_before_subsection(tmp_path: Path) -> None:
    content = """---
title: Handbook bit
doc_id: hb-bit
team: all
date: 2025-01-01
version: "1"
status: current
---
## 5. Conduct

Chapter introduction belongs in its own chunk when subsections follow.

### 5.1 Professional behavior

Detail section.
"""
    path = tmp_path / "hb.md"
    path.write_text(content, encoding="utf-8")
    doc = parse_document(path, "subsection")
    assert doc.sections[0].section_heading == "5. Conduct"
    assert "Chapter introduction" in doc.sections[0].body
    assert doc.sections[1].section_heading == "5.1 Professional behavior"


def test_duplicate_section_ids_rejected(fixture_corpus: Path, tmp_path: Path) -> None:
    content = """---
title: Bad Doc
doc_id: bad-doc
team: all
date: 2025-01-01
version: "1"
status: current
---
## Same
Body one
## Same
Body two
"""
    path = tmp_path / "bad.md"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ParseError, match="duplicate section id"):
        parse_document(path, "subsection")