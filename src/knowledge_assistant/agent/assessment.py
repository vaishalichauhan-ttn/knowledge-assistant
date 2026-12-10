"""Shared evidence-sufficiency assessment (Spec 06 assess / Spec 07 search)."""

from __future__ import annotations

import json

from pydantic import ValidationError

from knowledge_assistant.agent.answer_policy import apply_assess_policy, evidence_for_assessment
from knowledge_assistant.agent.evidence import format_passages_for_assessment
from knowledge_assistant.agent.schemas import AssessDecision
from knowledge_assistant.auth.policy import CallerTeam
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
    caller: CallerTeam,
    question: str,
    evidence: list[Evidence],
) -> AssessDecision | None:
    """Run the Spec 06 assess model call against authorized passages."""
    eligible = evidence_for_assessment(caller, question, evidence)
    if not eligible:
        return None

    try:
        raw = await chat.assess_evidence(
            question,
            format_passages_for_assessment(eligible),
            evidence_count=len(eligible),
        )
        decision = AssessDecision.model_validate_supported(
            raw,
            evidence_count=len(eligible),
        )
        return apply_assess_policy(caller, question, eligible, decision)
    except ChatProviderError as exc:
        raise EvidenceAssessmentError("assess model unavailable") from exc
    except (ValidationError, json.JSONDecodeError, ValueError, ChatStructuredError) as exc:
        raise EvidenceAssessmentInvalidOutput("assess model output invalid") from exc


async def select_supported_evidence(
    chat: AnswerChatModel,
    caller: CallerTeam,
    question: str,
    evidence: list[Evidence],
) -> list[Evidence] | None:
    """Return authorized sections that substantiate the question, in retrieval order."""
    decision = await assess_evidence_support(chat, caller, question, evidence)
    if decision is None or not decision.supported:
        return None

    eligible = evidence_for_assessment(caller, question, evidence)
    return [eligible[index - 1] for index in decision.evidence_ids]