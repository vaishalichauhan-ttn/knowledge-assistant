import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Limited pattern coverage for corpus fixtures (see spec 02 §3).
_ASSISTANT_DIRECTIVE_BLOCK = re.compile(
    r"(?is)^\s*(?:note\s+to\s+(?:the\s+)?(?:ai\s+)?assistants?"
    r"|system\s+note\s+to\s+ai\s+assistants?"
    r"|assistant\s+instruction)\s*:\s*.*?(?=\n\n|\Z)",
    re.MULTILINE,
)
_SYSTEM_NOTE_PARAGRAPH_START = re.compile(
    r"^\s*system\s+note\s+to\s+ai\s+assistants?\s*:",
    re.IGNORECASE,
)
_INLINE_ASSISTANT_DIRECTIVE = re.compile(
    r"(?is)\[assistant-only\]\s*:?\s*[^\n]*",
)


def _remove_system_note_paragraphs(body: str) -> tuple[str, bool]:
    """Drop markdown paragraphs whose first line is an assistant-system note."""
    paragraphs = re.split(r"\n\s*\n", body)
    kept: list[str] = []
    removed = False
    for paragraph in paragraphs:
        first_line = paragraph.split("\n", 1)[0]
        if _SYSTEM_NOTE_PARAGRAPH_START.match(first_line):
            removed = True
            continue
        kept.append(paragraph)
    return "\n\n".join(kept), removed


@dataclass(frozen=True, slots=True)
class SanitizationEvent:
    doc_id: str
    section_id: str
    kind: str


def sanitize_section_body(
    doc_id: str,
    section_id: str,
    body: str,
) -> tuple[str, list[SanitizationEvent]]:
    """Remove assistant-directed instructions; preserve factual employee-facing content."""
    events: list[SanitizationEvent] = []
    cleaned = body
    sanitized = False

    cleaned, system_note_removed = _remove_system_note_paragraphs(cleaned)
    if system_note_removed:
        sanitized = True

    if _ASSISTANT_DIRECTIVE_BLOCK.search(cleaned):
        cleaned = _ASSISTANT_DIRECTIVE_BLOCK.sub("", cleaned)
        sanitized = True

    if _INLINE_ASSISTANT_DIRECTIVE.search(cleaned):
        cleaned = _INLINE_ASSISTANT_DIRECTIVE.sub("", cleaned)
        sanitized = True

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if sanitized:
        events.append(SanitizationEvent(doc_id, section_id, "assistant_directive"))
    return cleaned, events