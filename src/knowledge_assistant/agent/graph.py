"""Compiled LangGraph answer workflow (Spec 06)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from langgraph.graph import END, StateGraph

from knowledge_assistant.agent.nodes import (
    NodeDependencies,
    assess_branch,
    finish_node,
    make_assess_node,
    make_retrieve_node,
    make_rewrite_node,
    make_route_node,
    refuse_node,
    rewrite_branch,
)
from knowledge_assistant.agent.progress import ProgressCallback, progress_callback_scope
from knowledge_assistant.agent.state import GraphState, initial_state
from knowledge_assistant.api.answer import ABSTAIN_ANSWER, AnswerHandler, AnswerResult
from knowledge_assistant.auth.policy import CallerTeam
from knowledge_assistant.providers import AnswerChatModel
from knowledge_assistant.retrieval.service import RetrievalService

RefusalResult = AnswerResult(answer=ABSTAIN_ANSWER, citations=[])


def _route_branch(state: GraphState) -> str:
    if state.get("done"):
        return "finish"
    return "retrieve"


def compile_answer_graph(
    retrieval: RetrievalService,
    chat: AnswerChatModel,
):
    deps = NodeDependencies(retrieval, chat)
    graph = StateGraph(GraphState)
    graph.add_node("route", make_route_node(deps))
    graph.add_node("retrieve", make_retrieve_node(deps))
    graph.add_node("assess", make_assess_node(deps))
    graph.add_node("rewrite", make_rewrite_node(deps))
    graph.add_node("refuse", refuse_node)
    graph.add_node("finish", finish_node)

    graph.set_entry_point("route")
    graph.add_conditional_edges(
        "route",
        _route_branch,
        {"finish": "finish", "retrieve": "retrieve"},
    )
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges(
        "assess",
        assess_branch,
        {"finish": "finish", "rewrite": "rewrite", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "rewrite",
        rewrite_branch,
        {"finish": "finish", "retrieve": "retrieve"},
    )
    graph.add_edge("refuse", "finish")
    graph.add_edge("finish", END)
    return graph.compile()


def write_answer_graph_png(
    output_path: str | Path,
    *,
    retrieval: RetrievalService,
    chat: AnswerChatModel,
) -> Path:
    """Render the compiled answer workflow graph to a PNG file (Mermaid via LangGraph)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    compiled = compile_answer_graph(retrieval, chat)
    compiled.get_graph().draw_mermaid_png(output_file_path=str(path))
    return path


async def invoke_answer_graph(
    compiled,
    caller: CallerTeam,
    question: str,
    *,
    on_progress: ProgressCallback | None = None,
) -> AnswerResult:
    async with progress_callback_scope(on_progress):
        final = await compiled.ainvoke(initial_state(caller, question))
    result = final.get("result")
    if isinstance(result, AnswerResult):
        return result
    return RefusalResult


StreamAnswerHandler = Callable[..., Awaitable[AnswerResult]]


def build_answer_handler(
    retrieval: RetrievalService,
    chat: AnswerChatModel,
) -> AnswerHandler:
    compiled = compile_answer_graph(retrieval, chat)

    async def handler(caller: CallerTeam, question: str) -> AnswerResult:
        return await invoke_answer_graph(compiled, caller, question)

    return handler


def build_stream_answer_handler(
    retrieval: RetrievalService,
    chat: AnswerChatModel,
) -> StreamAnswerHandler:
    compiled = compile_answer_graph(retrieval, chat)

    async def handler(
        caller: CallerTeam,
        question: str,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> AnswerResult:
        return await invoke_answer_graph(
            compiled,
            caller,
            question,
            on_progress=on_progress,
        )

    return handler


def build_answer_handler_factory(
    retrieval: RetrievalService,
    chat: AnswerChatModel,
) -> Callable[[CallerTeam, str], Awaitable[AnswerResult]]:
    return build_answer_handler(retrieval, chat)


if __name__ == "__main__":
    import argparse
    from unittest.mock import MagicMock

    parser = argparse.ArgumentParser(description="Export the compiled answer LangGraph as PNG.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("docs/langgraph-answer-workflow.png"),
        help="Output PNG path (default: docs/langgraph-answer-workflow.png)",
    )
    args = parser.parse_args()
    written = write_answer_graph_png(
        args.output,
        retrieval=MagicMock(),
        chat=MagicMock(),
    )
    print(written)