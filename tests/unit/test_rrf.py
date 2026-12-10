import pytest

from knowledge_assistant.retrieval.store import reciprocal_rank_fusion


def test_ret05_rrf_arithmetic_branch_only_and_ties() -> None:
    keyword_hits = [
        ("doc-b", "sec-2", 0.9),
        ("doc-a", "sec-1", 0.8),
    ]
    vector_hits = [
        ("doc-c", "sec-3", 0.1),
        ("doc-a", "sec-1", 0.2),
    ]
    fused = reciprocal_rank_fusion(keyword_hits, vector_hits, k=60)

    scores = {(doc_id, section_id): score for doc_id, section_id, score in fused}
    assert scores[("doc-a", "sec-1")] == pytest.approx(1 / 62 + 1 / 62)
    assert scores[("doc-b", "sec-2")] == pytest.approx(1 / 61)
    assert scores[("doc-c", "sec-3")] == pytest.approx(1 / 61)

    assert fused[0][2] >= fused[1][2] >= fused[2][2]
    assert [item[:2] for item in fused] == [
        ("doc-a", "sec-1"),
        ("doc-b", "sec-2"),
        ("doc-c", "sec-3"),
    ]


def test_ret05_rrf_deduplicates_composite_keys() -> None:
    keyword_hits = [("doc-a", "sec-1", 1.0), ("doc-a", "sec-1", 0.5)]
    vector_hits: list[tuple[str, str, float]] = []
    fused = reciprocal_rank_fusion(keyword_hits, vector_hits)
    assert len(fused) == 1
    assert fused[0][:2] == ("doc-a", "sec-1")