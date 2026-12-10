from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from knowledge_assistant.evaluation.clients import DeployedApiClient, _tool_payload_from_result
from knowledge_assistant.evaluation.loader import SectionRef
from knowledge_assistant.evaluation.questions import (
    parse_questions_file,
    validate_question_inventory,
)
from knowledge_assistant.evaluation.suite import (
    CaseRecord,
    SuiteReport,
    _forbidden_present,
    build_suite_parser,
    render_suite_markdown,
    run_suite,
)
from knowledge_assistant.evaluation.fixtures import FIXTURES_DIR
from knowledge_assistant.evaluation.suite_grading import (
    citations_cover_groups,
    load_suite_grading,
    required_suite_case_ids,
)

FIXTURE_ROOT = FIXTURES_DIR


def test_parse_questions_inventory_matches_grading() -> None:
    grading = load_suite_grading(FIXTURE_ROOT / "suite_grading.yaml")
    rows = parse_questions_file(FIXTURE_ROOT / "test_questions_all.md")
    errors = validate_question_inventory(rows, required_ids=required_suite_case_ids(grading))
    assert errors == []
    assert len([r for r in rows if r.case_id.startswith("Q")]) == 44


def test_tool_payload_handles_plain_text_tool_errors() -> None:
    result = SimpleNamespace(
        structured_content=None,
        content=[SimpleNamespace(text="Tool execution failed")],
        is_error=True,
    )
    payload, error = _tool_payload_from_result(result)
    assert payload is None
    assert error == "Tool execution failed"


@pytest.mark.asyncio
async def test_wait_for_health_retries_until_ok() -> None:
    calls = {"count": 0}
    original_get = httpx.AsyncClient.get

    async def flaky_get(self, url: str, **kwargs: object):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        if calls["count"] < 2:
            raise httpx.ReadError("connection reset")
        request = httpx.Request("GET", url)
        return httpx.Response(200, json={"status": "ok"}, request=request)

    httpx.AsyncClient.get = flaky_get  # type: ignore[method-assign]
    try:
        client = DeployedApiClient("http://127.0.0.1:8000")
        ok, err = await client.wait_for_health(attempts=3, interval=0.0)
        assert ok is True
        assert err is None
        assert calls["count"] == 2
    finally:
        httpx.AsyncClient.get = original_get  # type: ignore[method-assign]


def test_forbidden_markers_skip_none_payload() -> None:
    assert _forbidden_present(None, ("hr-salary-bands",)) == []


def test_tool_payload_prefers_structured_content() -> None:
    result = SimpleNamespace(
        structured_content={"message": "not found"},
        content=[],
        is_error=False,
    )
    payload, error = _tool_payload_from_result(result)
    assert payload == {"message": "not found"}
    assert error is None


def test_citations_cover_groups_and_logic() -> None:
    groups = (
        (SectionRef("finance-budget-approval", "approval-limits"),),
        (SectionRef("finance-budget-approval", "vendor-quotes"),),
    )
    assert citations_cover_groups(
        {("finance-budget-approval", "vendor-quotes")},
        groups,
    ) is False
    assert citations_cover_groups(
        {
            ("finance-budget-approval", "approval-limits"),
            ("finance-budget-approval", "vendor-quotes"),
        },
        groups,
    )


def test_suite_dry_run_parser(tmp_path: Path) -> None:
    parser = build_suite_parser()
    args = parser.parse_args(
        [
            "--base-url",
            "http://127.0.0.1:8000",
            "--questions",
            str(FIXTURE_ROOT / "test_questions_all.md"),
            "--grading",
            str(FIXTURE_ROOT / "suite_grading.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    report = asyncio.run(run_suite(args))
    assert report.results[0].passed
    markdown = render_suite_markdown(
        SuiteReport(
            started_at="t",
            git_commit="abc",
            base_url="http://example",
            mode="live",
            results=[CaseRecord("Q1", "ask", True, "ok")],
        )
    )
    assert "Q1" in markdown