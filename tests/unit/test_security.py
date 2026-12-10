from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from knowledge_assistant.auth.policy import (
    UnauthorizedCallerError,
    authorized_teams_for_caller,
)
from knowledge_assistant.retrieval import store


@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        ("general", ("all",)),
        ("hr", ("all", "hr")),
        ("finance", ("all", "finance")),
    ],
)
def test_authorized_teams_for_valid_callers(caller: str, expected: tuple[str, ...]) -> None:
    assert authorized_teams_for_caller(caller) == expected


def test_unknown_caller_raises() -> None:
    with pytest.raises(UnauthorizedCallerError, match="unknown caller"):
        authorized_teams_for_caller("contractor")


def test_keyword_search_rejects_unknown_caller_before_cursor() -> None:
    conn = MagicMock()
    with pytest.raises(UnauthorizedCallerError):
        store.keyword_search(conn, "contractor", "policy")  # type: ignore[arg-type]
    conn.cursor.assert_not_called()


def test_vector_search_rejects_unknown_caller_before_cursor() -> None:
    conn = MagicMock()
    vector = [0.1] * 768
    with pytest.raises(UnauthorizedCallerError):
        store.vector_search(conn, "contractor", vector)  # type: ignore[arg-type]
    conn.cursor.assert_not_called()