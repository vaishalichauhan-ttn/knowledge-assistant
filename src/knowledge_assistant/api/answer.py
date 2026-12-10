"""Answer handler contract and response validation (Spec 04)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from knowledge_assistant.auth.policy import CallerTeam
from knowledge_assistant.retrieval.types import Evidence

ABSTAIN_ANSWER = "I don't know."


class AnswerHandlerProtocol(Protocol):
    async def __call__(self, caller: CallerTeam, question: str) -> AnswerResult: ...


@dataclass(frozen=True, slots=True)
class Citation:
    doc_id: str
    section_id: str
    title: str
    version: str
    source_date: date
    chapter_heading: str
    section_heading: str

    def to_json_dict(self) -> dict[str, str]:
        return {
            "doc_id": self.doc_id,
            "section_id": self.section_id,
            "title": self.title,
            "version": self.version,
            "source_date": self.source_date.isoformat(),
            "chapter_heading": self.chapter_heading,
            "section_heading": self.section_heading,
        }


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    citations: list[Citation]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "citations": [item.to_json_dict() for item in self.citations],
        }


def citation_from_evidence(evidence: Evidence) -> Citation:
    return Citation(
        doc_id=evidence.doc_id,
        section_id=evidence.section_id,
        title=evidence.title,
        version=evidence.version,
        source_date=evidence.source_date,
        chapter_heading=evidence.chapter_heading,
        section_heading=evidence.section_heading,
    )


class InvalidAnswerResultError(Exception):
    """Handler returned output that does not match the HTTP contract."""


def validate_answer_result(result: AnswerResult) -> None:
    if result.answer == ABSTAIN_ANSWER and not result.citations:
        return
    if not result.answer.strip():
        raise InvalidAnswerResultError("answer must be nonblank when citations are present")
    if not result.citations:
        raise InvalidAnswerResultError("successful answers require at least one citation")


class AnswerHandlerUnavailableError(Exception):
    """No handler is configured for the running application."""


class AnswerHandlerTimeoutError(Exception):
    """The injected handler did not complete in time."""


AnswerHandler = Callable[[CallerTeam, str], Awaitable[AnswerResult]]