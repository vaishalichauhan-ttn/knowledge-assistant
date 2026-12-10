"""Shared evidence-sufficiency assessment (Spec 06 assess / Spec 07 search)."""

from __future__ import annotations

import json

from pydantic import ValidationError

from knowledge_assistant.agent.evidence import format_passages_for_assessment
from knowledge_assistant.agent.schemas import AssessDecision
from knowledge_assistant.providers import (
    AnswerChatModel,
    ChatProviderError,
    ChatStructuredError,
)
from knowledge_assistant.retrieval.types import Evidence


class EvidenceAssessmentError(Exception):
    """Chat provider unavailable or tool-boundary execution failure."""


class EvidenceAssessmentInvalidOutput(Exception):
    """Model output failed schema validation."""


async def assess_evidence_support(
    chat: AnswerChatModel,
    question: str,
    evidence: list[Evidence],
) -> AssessDecision | None:
    """Run the Spec 06 assess model call against authorized passages."""
    if not evidence:
        return None

    try:
        raw = await chat.assess_evidence(
            question,
            format_passages_for_assessment(evidence),
            evidence_count=len(evidence),
        )
        return AssessDecision.model_validate_supported(raw, evidence_count=len(evidence))
    except ChatProviderError as exc:
        raise EvidenceAssessmentError("assess model unavailable") from exc
    except (ValidationError, json.JSONDecodeError, ValueError, ChatStructuredError) as exc:
        raise EvidenceAssessmentInvalidOutput("assess model output invalid") from exc


async def select_supported_evidence(
    chat: AnswerChatModel,
    question: str,
    evidence: list[Evidence],
) -> list[Evidence] | None:
    """Return authorized sections that substantiate the question, in retrieval order."""
    decision = await assess_evidence_support(chat, question, evidence)
    if decision is None or not decision.supported:
        return None

    selected = set(decision.evidence_ids)
    return [item for index, item in enumerate(evidence, start=1) if index in selected]