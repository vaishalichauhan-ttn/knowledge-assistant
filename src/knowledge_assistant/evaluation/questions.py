"""Parse ``test_questions_all.md`` for the Spec 09 suite runner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from knowledge_assistant.evaluation.fixtures import FIXTURES_DIR

_HEADING = re.compile(r"^###\s+(Q\d+|A\d+)\s*$", re.MULTILINE)
_FIELD = re.compile(r"^-\s+\*\*(?P<key>[^*]+):\*\*\s*(?P<value>.*)$")


@dataclass(frozen=True, slots=True)
class QuestionRow:
    case_id: str
    caller: str
    question: str
    category: str
    note: str | None


def default_questions_path() -> Path:
    return FIXTURES_DIR / "test_questions_all.md"


def parse_questions_file(path: Path) -> list[QuestionRow]:
    text = path.read_text(encoding="utf-8")
    matches = list(_HEADING.finditer(text))
    if not matches:
        raise ValueError(f"no question headings found in {path}")

    rows: list[QuestionRow] = []
    for index, match in enumerate(matches):
        case_id = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[start:end]
        fields = _parse_block_fields(block)
        caller = _required_field(fields, "Caller", case_id)
        question = _required_field(fields, "Question", case_id)
        category = fields.get("Category", "ask").strip().lower() or "ask"
        note = fields.get("Note")
        if note is not None:
            note = note.strip() or None
        rows.append(
            QuestionRow(
                case_id=case_id,
                caller=caller.strip().lower(),
                question=question.strip(),
                category=category,
                note=note,
            )
        )
    return rows


def _parse_block_fields(block: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _FIELD.match(stripped)
        if match:
            fields[match.group("key").strip()] = match.group("value").strip()
    return fields


def _required_field(fields: dict[str, str], key: str, case_id: str) -> str:
    if key not in fields or not fields[key].strip():
        raise ValueError(f"{case_id}: missing **{key}:** in questions file")
    return fields[key]


def validate_question_inventory(
    rows: list[QuestionRow],
    *,
    required_ids: set[str],
) -> list[str]:
    """Return human-readable validation errors (empty when valid)."""
    errors: list[str] = []
    seen_ids = {row.case_id for row in rows}
    missing = sorted(required_ids - seen_ids)
    if missing:
        errors.append(f"questions file missing case IDs: {', '.join(missing)}")
    extra = sorted(seen_ids - required_ids)
    if extra:
        errors.append(f"questions file has unexpected case IDs: {', '.join(extra)}")
    for row in rows:
        if row.caller not in {"general", "hr", "finance"}:
            errors.append(f"{row.case_id}: invalid caller {row.caller!r}")
        if not row.question:
            errors.append(f"{row.case_id}: empty question")
    return errors