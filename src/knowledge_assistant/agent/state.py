"""LangGraph state for one POST /ask invocation (Spec 06 §3)."""

from __future__ import annotations

import uuid
from typing import TypedDict

from knowledge_assistant.api.answer import AnswerResult
from knowledge_assistant.auth.policy import CallerTeam
from knowledge_assistant.retrieval.types import Evidence


class GraphState(TypedDict, total=False):
    caller: CallerTeam
    original_question: str
    current_query: str
    rewrite_count: int
    search_count: int
    first_evidence: list[Evidence]
    second_evidence: list[Evidence]
    first_build_id: uuid.UUID
    second_build_id: uuid.UUID
    result: AnswerResult
    done: bool


def initial_state(caller: CallerTeam, question: str) -> GraphState:
    return GraphState(
        caller=caller,
        original_question=question,
        current_query=question,
        rewrite_count=0,
        search_count=0,
        done=False,
    )