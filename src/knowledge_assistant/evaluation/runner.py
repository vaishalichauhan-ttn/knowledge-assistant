"""Runs Spec 03 Q1–35 checks and writes ``docs/EVALUATION.md`` for live-model runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from knowledge_assistant.config import get_settings
from knowledge_assistant.evaluation.loader import RetrievalCase, SectionRef, load_retrieval_cases
from knowledge_assistant.providers import OllamaEmbedder
from knowledge_assistant.retrieval.ranking import CrossEncoderReranker
from knowledge_assistant.retrieval.service import RetrievalService
from knowledge_assistant.retrieval.types import Evidence


@dataclass(frozen=True, slots=True)
class CaseResult:
    case_id: str
    caller: str
    rrf_top5: tuple[tuple[str, str], ...]
    reranked_top5: tuple[tuple[str, str], ...]
    hit_at5_rrf: bool
    hit_at5_reranked: bool
    complete_coverage_rrf: bool
    complete_coverage_reranked: bool


def _section_keys(evidence: list[Evidence], *, limit: int) -> list[tuple[str, str]]:
    return [(item.doc_id, item.section_id) for item in evidence[:limit]]


def _snapshot_rrf_top5(snapshot) -> list[tuple[str, str]]:
    return [
        (candidate.doc_id, candidate.section_id) for candidate in snapshot.candidates[:5]
    ]


def _hit_at5(
    ranked_ids: list[tuple[str, str]],
    groups: tuple[tuple[SectionRef, ...], ...],
) -> bool:
    # Complete evidence coverage: every required group has at least one section in the top five.
    if not groups:
        return True
    ranked_set = set(ranked_ids)
    for group in groups:
        if not any((ref.doc_id, ref.section_id) in ranked_set for ref in group):
            return False
    return True


def _any_hit_at5(
    ranked_ids: list[tuple[str, str]],
    groups: tuple[tuple[SectionRef, ...], ...],
) -> bool:
    # Hit@5: any accepted section from any required group appears in the top five.
    if not groups:
        return True
    ranked_set = set(ranked_ids)
    for group in groups:
        if any((ref.doc_id, ref.section_id) in ranked_set for ref in group):
            return True
    return False


async def evaluate_case(
    service: RetrievalService,
    case: RetrievalCase,
) -> CaseResult:
    snapshot = await service.search_snapshot_for_eval(case.caller, case.question)
    rrf_ids = _snapshot_rrf_top5(snapshot)
    reranked = await service.search(case.caller, case.question, limit=5)
    reranked_ids = _section_keys(reranked, limit=5)
    return CaseResult(
        case_id=case.case_id,
        caller=case.caller,
        rrf_top5=tuple(rrf_ids),
        reranked_top5=tuple(reranked_ids),
        hit_at5_rrf=_any_hit_at5(rrf_ids, case.evidence_groups),
        hit_at5_reranked=_any_hit_at5(reranked_ids, case.evidence_groups),
        complete_coverage_rrf=_hit_at5(rrf_ids, case.evidence_groups),
        complete_coverage_reranked=_hit_at5(reranked_ids, case.evidence_groups),
    )


def render_evaluation_markdown(
    results: list[CaseResult],
    *,
    metadata: dict[str, str],
) -> str:
    hit_rrf = sum(1 for result in results if result.hit_at5_rrf)
    hit_reranked = sum(1 for result in results if result.hit_at5_reranked)
    cover_rrf = sum(1 for result in results if result.complete_coverage_rrf)
    cover_reranked = sum(1 for result in results if result.complete_coverage_reranked)
    failed = [
        result.case_id
        for result in results
        if not result.hit_at5_reranked or not result.complete_coverage_reranked
    ]
    lines = [
        "# Retrieval evaluation (Spec 03)",
        "",
        "These metrics measure retrieval evidence presence, not answer accuracy.",
        "",
        "## Run metadata",
        "",
    ]
    for key, value in metadata.items():
        lines.append(f"- **{key}**: `{value}`")
    lines.extend(
        [
            "",
            "## Aggregate metrics",
            "",
            f"- Cases: {len(results)}",
            f"- Hit@5 after RRF: {hit_rrf}/{len(results)}",
            f"- Hit@5 after reranking: {hit_reranked}/{len(results)}",
            f"- Complete evidence coverage after RRF: {cover_rrf}/{len(results)}",
            f"- Complete evidence coverage after reranking: {cover_reranked}/{len(results)}",
            "",
            f"- Failed case IDs: {', '.join(failed) if failed else 'none'}",
            "",
            "## Per-case results",
            "",
            "| Case | Caller | Hit@5 RRF | Hit@5 reranked | "
            "Coverage RRF | Coverage reranked | RRF top-5 | Reranked top-5 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for result in results:
        rrf_ids = ",".join(f"{doc}:{sec}" for doc, sec in result.rrf_top5)
        reranked_ids = ",".join(f"{doc}:{sec}" for doc, sec in result.reranked_top5)
        lines.append(
            f"| {result.case_id} | {result.caller} | {result.hit_at5_rrf} | "
            f"{result.hit_at5_reranked} | {result.complete_coverage_rrf} | "
            f"{result.complete_coverage_reranked} | `{rrf_ids}` | `{reranked_ids}` |"
        )
    lines.append("")
    return "\n".join(lines)


async def _run_single_question(
    service: RetrievalService,
    *,
    caller: str,
    question: str,
    limit: int,
) -> None:
    evidence = await service.search(caller, question, limit=limit)
    payload = [
        {
            "doc_id": item.doc_id,
            "section_id": item.section_id,
            "title": item.title,
            "version": item.version,
            "section_heading": item.section_heading,
        }
        for item in evidence
    ]
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrieval-only evaluation runner (Spec 03)")
    parser.add_argument("--assessment", type=Path, default=None)
    parser.add_argument("--caller", default="general")
    parser.add_argument("--question", default=None)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--full", action="store_true", help="Run all assessment cases")
    parser.add_argument(
        "--write-report",
        type=Path,
        default=None,
        help="Write markdown report (default docs/EVALUATION.md for --full)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    embedder = OllamaEmbedder(settings.ollama_url, settings.ollama_embed_model)
    reranker = CrossEncoderReranker(settings.reranker_model)
    service = RetrievalService(settings.database_url, embedder, reranker)

    async def dispatch() -> None:
        async with embedder:
            if args.full:
                cases = load_retrieval_cases(args.assessment)
                results = []
                for case in cases:
                    results.append(await evaluate_case(service, case))
                report_path = args.write_report or (
                    Path(__file__).resolve().parents[3] / "docs" / "EVALUATION.md"
                )
                metadata = {
                    "mode": "live-models",
                    "reranker_model": settings.reranker_model,
                }
                report_path.write_text(
                    render_evaluation_markdown(results, metadata=metadata),
                    encoding="utf-8",
                )
                print(f"Wrote report to {report_path}")
                return
            if args.question:
                await _run_single_question(
                    service,
                    caller=args.caller,
                    question=args.question,
                    limit=args.limit,
                )
                return
            raise SystemExit("Provide --question or --full")

    try:
        asyncio.run(dispatch())
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())