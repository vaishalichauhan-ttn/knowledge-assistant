"""LangGraph node implementations (Spec 06 §2)."""

from __future__ import annotations

import asyncio
import json
from typing import Literal

from pydantic import ValidationError

from knowledge_assistant.agent.answer_policy import evidence_for_assessment
from knowledge_assistant.agent.assessment import (
    EvidenceAssessmentError,
    EvidenceAssessmentInvalidOutput,
    assess_evidence_support,
)
from knowledge_assistant.agent.errors import AnswerWorkflowError
from knowledge_assistant.agent.evidence import (
    citations_from_evidence_ids,
    merge_attempt_evidence,
)
from knowledge_assistant.agent.progress import emit_progress
from knowledge_assistant.agent.schemas import RewriteDecision, RouteDecision
from knowledge_assistant.agent.state import GraphState
from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerResult
from knowledge_assistant.providers import (
    AnswerChatModel,
    ChatProviderError,
    ChatStructuredError,
)
from knowledge_assistant.retrieval.errors import InvalidRetrievalRequestError, RetrievalError
from knowledge_assistant.retrieval.service import RetrievalService, normalize_question
from knowledge_assistant.retrieval.types import Evidence

RefusalResult = AnswerResult(answer=ABSTAIN_ANSWER, citations=[])


class NodeDependencies:
    def __init__(self, retrieval: RetrievalService, chat: AnswerChatModel) -> None:
        self.retrieval = retrieval
        self.chat = chat


async def _check_cancelled() -> None:
    current = asyncio.current_task()
    if current is not None and current.cancelling() > 0:
        raise asyncio.CancelledError


def _refusal_state() -> GraphState:
    return GraphState(result=RefusalResult, done=True)


def make_route_node(deps: NodeDependencies):
    async def route(state: GraphState) -> GraphState:
        await _check_cancelled()
        try:
            raw = await deps.chat.route_question(state["original_question"])
            decision = RouteDecision.model_validate(raw)
        except (ValidationError, json.JSONDecodeError, ChatStructuredError) as exc:
            raise AnswerWorkflowError("route model output invalid") from exc
        except ChatProviderError as exc:
            raise AnswerWorkflowError("route model unavailable") from exc
        if not decision.in_scope:
            return _refusal_state()
        return GraphState(done=False)

    return route


def make_retrieve_node(deps: NodeDependencies):
    async def retrieve(state: GraphState) -> GraphState:
        await _check_cancelled()
        await emit_progress("retrieving")
        if state.get("search_count", 0) >= 2:
            raise AnswerWorkflowError("search limit exceeded")
        try:
            result = await deps.retrieval.search_with_build(
                state["caller"],
                state["current_query"],
            )
        except InvalidRetrievalRequestError as exc:
            raise AnswerWorkflowError("retrieval input invalid") from exc
        except RetrievalError as exc:
            raise AnswerWorkflowError(f"retrieval failed at {exc.stage}") from exc

        search_count = state.get("search_count", 0) + 1
        update: GraphState = GraphState(search_count=search_count)
        if search_count == 1:
            update["first_evidence"] = result.evidence
            update["first_build_id"] = result.build_id
        else:
            update["second_evidence"] = result.evidence
            update["second_build_id"] = result.build_id
        return update

    return retrieve


def _assessment_evidence(state: GraphState) -> list[Evidence]:
    search_count = state.get("search_count", 0)
    if search_count == 1:
        return list(state.get("first_evidence") or [])
    if search_count == 2:
        first = state.get("first_evidence") or []
        second = state.get("second_evidence") or []
        first_build = state.get("first_build_id")
        second_build = state.get("second_build_id")
        if first_build is None or second_build is None:
            raise AnswerWorkflowError("missing build identity for merged assessment")
        return merge_attempt_evidence(
            first,
            second,
            first_build_id=first_build,
            second_build_id=second_build,
        )
    raise AnswerWorkflowError("assessment without retrieval")


def make_assess_node(deps: NodeDependencies):
    async def assess(state: GraphState) -> GraphState:
        await _check_cancelled()
        await emit_progress("assessing")
        evidence = _assessment_evidence(state)
        eligible = evidence_for_assessment(
            state["caller"],
            state["original_question"],
            evidence,
        )
        if not eligible:
            return GraphState()

        try:
            decision = await assess_evidence_support(
                deps.chat,
                state["caller"],
                state["original_question"],
                evidence,
            )
        except EvidenceAssessmentInvalidOutput as exc:
            raise AnswerWorkflowError("assess model output invalid") from exc
        except EvidenceAssessmentError as exc:
            raise AnswerWorkflowError("assess model unavailable") from exc

        if decision is None or not decision.supported:
            return GraphState()

        citations = citations_from_evidence_ids(eligible, decision.evidence_ids)
        return GraphState(
            result=AnswerResult(answer=decision.answer.strip(), citations=citations),
            done=True,
        )

    return assess


def make_rewrite_node(deps: NodeDependencies):
    async def rewrite(state: GraphState) -> GraphState:
        await _check_cancelled()
        if state.get("rewrite_count", 0) >= 1:
            return _refusal_state()
        try:
            raw = await deps.chat.rewrite_query(
                state["original_question"],
                state["current_query"],
            )
            decision = RewriteDecision.model_validate(raw)
        except (ValidationError, json.JSONDecodeError, ChatStructuredError) as exc:
            raise AnswerWorkflowError("rewrite model output invalid") from exc
        except ChatProviderError as exc:
            raise AnswerWorkflowError("rewrite model unavailable") from exc

        try:
            normalized = normalize_question(decision.query)
        except InvalidRetrievalRequestError as exc:
            raise AnswerWorkflowError("rewrite query invalid") from exc

        rewrite_count = state.get("rewrite_count", 0) + 1
        if normalized == state["current_query"]:
            return GraphState(rewrite_count=rewrite_count, result=RefusalResult, done=True)
        return GraphState(rewrite_count=rewrite_count, current_query=normalized, done=False)

    return rewrite


def assess_branch(state: GraphState) -> Literal["finish", "rewrite", "refuse"]:
    if state.get("done") or state.get("result") is not None:
        return "finish"
    search_count = state.get("search_count", 0)
    rewrite_count = state.get("rewrite_count", 0)
    if search_count == 1 and rewrite_count == 0:
        return "rewrite"
    if search_count >= 1:
        return "refuse"
    raise AnswerWorkflowError("assess branch in unexpected state")


def rewrite_branch(state: GraphState) -> Literal["retrieve", "finish"]:
    if state.get("done"):
        return "finish"
    return "retrieve"


def refuse_node(_state: GraphState) -> GraphState:
    return _refusal_state()


def finish_node(state: GraphState) -> GraphState:
    if state.get("result") is not None:
        return GraphState(done=True)
    return _refusal_state()

