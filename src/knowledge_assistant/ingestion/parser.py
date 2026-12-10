from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import yaml

from knowledge_assistant.ingestion.sanitizer import SanitizationEvent, sanitize_section_body

ChunkingMode = Literal["subsection", "chapter"]
VALID_TEAMS = frozenset({"all", "hr", "finance"})
VALID_STATUSES = frozenset({"current", "superseded"})
_SUPERSEDED_BY_VERSION = re.compile(r"^superseded\s+by\s+version\s+.+$", re.IGNORECASE)
REQUIRED_FRONT_MATTER = ("title", "doc_id", "team", "date", "version", "status")


class ParseError(ValueError):
    """Corpus or document parse failure."""


@dataclass(frozen=True, slots=True)
class DocumentFrontMatter:
    title: str
    doc_id: str
    team: str
    source_date: date
    version: str
    status: str
    source_filename: str


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    meta: DocumentFrontMatter
    sections: tuple[ParsedSection, ...]
    sanitization_events: tuple[SanitizationEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedSection:
    chapter_heading: str
    section_heading: str
    body: str
    ordinal: int
    section_id: str


@dataclass(frozen=True, slots=True)
class CorpusSelection:
    files_read: int
    versions_skipped: int
    documents: tuple[ParsedDocument, ...]


def section_id_from_heading(heading: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower())
    slug = slug.strip("-")
    if not slug:
        raise ParseError(f"heading produces empty section id: {heading!r}")
    return slug


def make_section_id(chapter_heading: str, section_heading: str) -> str:
    return section_id_from_heading(section_heading)


def build_heading_path(chapter_heading: str, section_heading: str) -> str:
    if chapter_heading == section_heading:
        return chapter_heading
    return f"{chapter_heading}\n{section_heading}"


def build_document_embed_text(
    title: str,
    chapter_heading: str,
    section_heading: str,
    body: str,
) -> str:
    heading_path = build_heading_path(chapter_heading, section_heading)
    return f"search_document: {title}\n{heading_path}\n{body}"


def build_query_embed_text(query: str) -> str:
    """Query-side encoder input (paired with search_document texts for Spec 03)."""
    return f"search_query: {query}"


def normalize_document_status(status: str, source_filename: str) -> str:
    normalized = status.strip()
    lowered = normalized.lower()
    if lowered == "current":
        return "current"
    if lowered == "superseded" or _SUPERSEDED_BY_VERSION.match(normalized):
        return "superseded"
    raise ParseError(f"unknown status {status!r} in {source_filename}")


def parse_front_matter(text: str, source_filename: str) -> DocumentFrontMatter:
    if not text.startswith("---"):
        raise ParseError(f"missing front matter in {source_filename}")
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, re.DOTALL)
    if not match:
        raise ParseError(f"invalid front matter in {source_filename}")
    try:
        raw = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise ParseError(f"invalid YAML front matter in {source_filename}") from exc
    if not isinstance(raw, dict):
        raise ParseError(f"front matter must be a mapping in {source_filename}")

    missing = [key for key in REQUIRED_FRONT_MATTER if key not in raw]
    if missing:
        raise ParseError(f"missing front matter keys {missing} in {source_filename}")

    team = str(raw["team"])
    status = normalize_document_status(str(raw["status"]), source_filename)
    if team not in VALID_TEAMS:
        raise ParseError(f"unknown team {team!r} in {source_filename}")

    parsed_date = raw["date"]
    if isinstance(parsed_date, date):
        source_date = parsed_date
    else:
        source_date = date.fromisoformat(str(parsed_date))

    return DocumentFrontMatter(
        title=str(raw["title"]),
        doc_id=str(raw["doc_id"]),
        team=team,
        source_date=source_date,
        version=str(raw["version"]),
        status=status,
        source_filename=source_filename,
    )


def _strip_front_matter(text: str) -> str:
    if text.startswith("---"):
        match = re.match(r"^---\r?\n.*?\r?\n---\r?\n?", text, re.DOTALL)
        if match:
            return text[match.end() :]
    return text


def _iter_markdown_lines(markdown: str) -> list[tuple[str, int | None]]:
    """Return (line, heading_level) tuples; heading_level is 2, 3, or None."""
    lines: list[tuple[str, int | None]] = []
    in_fence = False
    for line in markdown.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            lines.append((line, None))
            continue
        if not in_fence:
            m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
            if m:
                if len(m.group(1)) == 1:
                    # Top-level title duplicates front-matter metadata; not a section.
                    continue
                lines.append((m.group(2).strip(), len(m.group(1))))
                continue
        lines.append((line, None))
    return lines


def split_sections(markdown: str, chunking: ChunkingMode) -> list[tuple[str, str, str]]:
    """Return list of (chapter_heading, section_heading, body)."""
    if chunking == "chapter":
        return _split_chapter_mode(markdown)
    return _split_subsection_mode(markdown)


def _split_subsection_mode(markdown: str) -> list[tuple[str, str, str]]:
    items = _iter_markdown_lines(markdown)
    sections: list[tuple[str, str, str]] = []
    chapter: str | None = None
    chapter_intro: list[str] = []
    section_heading: str | None = None
    section_lines: list[str] = []

    def flush_intro() -> None:
        nonlocal chapter_intro
        if chapter and chapter_intro:
            body = "\n".join(chapter_intro).strip()
            if body:
                sections.append((chapter, chapter, body))
            chapter_intro = []

    def flush_section() -> None:
        nonlocal section_lines, section_heading
        if section_heading and section_lines:
            body = "\n".join(section_lines).strip()
            if body:
                sections.append((chapter or section_heading, section_heading, body))
        section_lines = []
        section_heading = None

    has_h3 = any(level == 3 for _, level in items if level == 3)

    for line, level in items:
        if level == 2:
            flush_section()
            flush_intro()
            chapter = line
            chapter_intro = []
            if not has_h3:
                section_heading = line
                section_lines = []
            continue
        if level == 3:
            flush_section()
            flush_intro()
            section_heading = line
            section_lines = []
            continue
        if section_heading is not None:
            section_lines.append(line)
        elif chapter is not None:
            chapter_intro.append(line)

    flush_section()
    flush_intro()
    if not sections and chapter and chapter_intro:
        body = "\n".join(chapter_intro).strip()
        if body:
            sections.append((chapter, chapter, body))
    return sections


def _split_chapter_mode(markdown: str) -> list[tuple[str, str, str]]:
    items = _iter_markdown_lines(markdown)
    sections: list[tuple[str, str, str]] = []
    chapter: str | None = None
    lines: list[str] = []

    def flush() -> None:
        nonlocal lines, chapter
        if chapter and lines:
            body = "\n".join(lines).strip()
            if body:
                sections.append((chapter, chapter, body))
        lines = []

    for line, level in items:
        if level == 2:
            flush()
            chapter = line
            continue
        if chapter is not None:
            if level == 3:
                lines.append(f"### {line}")
            else:
                lines.append(line)

    flush()
    return sections


def parse_document(path: Path, chunking: ChunkingMode) -> ParsedDocument:
    raw_text = path.read_text(encoding="utf-8")
    meta = parse_front_matter(raw_text, path.name)
    body_md = _strip_front_matter(raw_text)
    raw_sections = split_sections(body_md, chunking)
    if not raw_sections:
        raise ParseError(f"document {meta.doc_id} has no sections ({path.name})")

    parsed_sections: list[ParsedSection] = []
    sanitization_events: list[SanitizationEvent] = []
    seen_ids: set[str] = set()
    for ordinal, (chapter, section_heading, body) in enumerate(raw_sections, start=1):
        sid = make_section_id(chapter, section_heading)
        if sid in seen_ids:
            raise ParseError(f"duplicate section id {sid!r} in document {meta.doc_id}")
        seen_ids.add(sid)
        sanitized, events = sanitize_section_body(meta.doc_id, sid, body)
        sanitization_events.extend(events)
        if not sanitized.strip():
            raise ParseError(f"empty section body after sanitize: {meta.doc_id}/{sid}")
        parsed_sections.append(
            ParsedSection(
                chapter_heading=chapter,
                section_heading=section_heading,
                body=sanitized,
                ordinal=ordinal,
                section_id=sid,
            )
        )

    return ParsedDocument(
        meta=meta,
        sections=tuple(parsed_sections),
        sanitization_events=tuple(sanitization_events),
    )


def select_current_documents(corpus_dir: Path, chunking: ChunkingMode) -> CorpusSelection:
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise ParseError("corpus directory has no markdown files")

    files_read = len(paths)
    versions_skipped = 0
    by_doc_id: dict[str, list[tuple[DocumentFrontMatter, Path]]] = {}

    for path in paths:
        text = path.read_text(encoding="utf-8")
        meta = parse_front_matter(text, path.name)
        if meta.status == "superseded":
            versions_skipped += 1
            continue
        by_doc_id.setdefault(meta.doc_id, []).append((meta, path))

    documents: list[ParsedDocument] = []
    for doc_id, entries in sorted(by_doc_id.items()):
        if len(entries) != 1:
            names = ", ".join(meta.source_filename for meta, _ in entries)
            raise ParseError(f"ambiguous current version for {doc_id}: {names}")
        _meta, path = entries[0]
        documents.append(parse_document(path, chunking))

    return CorpusSelection(
        files_read=files_read,
        versions_skipped=versions_skipped,
        documents=tuple(documents),
    )


def collect_sanitization_events(documents: tuple[ParsedDocument, ...]) -> list[SanitizationEvent]:
    events: list[SanitizationEvent] = []
    for doc in documents:
        events.extend(doc.sanitization_events)
    return events