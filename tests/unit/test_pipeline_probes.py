from __future__ import annotations

from knowledge_assistant.ingestion.pipeline import (
    HYBRID_BADGE_READERS_DOC_ID,
    HYBRID_BADGE_READERS_SECTION_ID,
    evaluate_general_policy_probe,
    evaluate_hr_policy_probe,
    hybrid_probe_includes_facilities_section,
)


def test_hr_probe_fails_for_shared_only_results() -> None:
    hits = [("holiday-list", "facilities-access-on-holidays", 0.5)]
    teams = {"holiday-list": "all"}
    assert evaluate_hr_policy_probe(hits, teams) is False


def test_hr_probe_fails_when_finance_result_present() -> None:
    hits = [
        ("expense-policy", "overview", 0.4),
        ("leave-policy", "annual-leave", 0.3),
    ]
    teams = {"expense-policy": "finance", "leave-policy": "hr"}
    assert evaluate_hr_policy_probe(hits, teams) is False


def test_hr_probe_passes_with_hr_and_shared_only() -> None:
    hits = [
        ("leave-policy", "annual-leave", 0.4),
        ("code-of-conduct", "overview", 0.2),
    ]
    teams = {"leave-policy": "hr", "code-of-conduct": "all"}
    assert evaluate_hr_policy_probe(hits, teams) is True


def test_hr_probe_fails_when_team_unresolved() -> None:
    hits = [("missing-doc", "section", 0.1)]
    assert evaluate_hr_policy_probe(hits, {}) is False


def test_general_probe_fails_for_empty_results() -> None:
    assert evaluate_general_policy_probe([], {}) is False


def test_general_probe_fails_when_not_all_shared() -> None:
    hits = [("leave-policy", "annual-leave", 0.2)]
    teams = {"leave-policy": "hr"}
    assert evaluate_general_policy_probe(hits, teams) is False


def test_general_probe_passes_for_shared_only() -> None:
    hits = [("holiday-list", "facilities-access-on-holidays", 0.5)]
    teams = {"holiday-list": "all"}
    assert evaluate_general_policy_probe(hits, teams) is True


def test_hybrid_probe_requires_facilities_section() -> None:
    other = [("other-doc", "other-section", 0.9)]
    assert hybrid_probe_includes_facilities_section(other) is False
    target = [(HYBRID_BADGE_READERS_DOC_ID, HYBRID_BADGE_READERS_SECTION_ID, 0.5)]
    assert hybrid_probe_includes_facilities_section(target) is True