"""Team authorization helpers for retrieval (extended in later specs)."""

from typing import Literal

Team = Literal["all", "hr", "finance"]
CallerTeam = Literal["general", "hr", "finance"]


class UnauthorizedCallerError(ValueError):
    """Caller team is not one of the configured authorization roles."""


def authorized_teams_for_caller(caller: str) -> tuple[Team, ...]:
    if caller == "general":
        return ("all",)
    if caller == "hr":
        return ("all", "hr")
    if caller == "finance":
        return ("all", "finance")
    raise UnauthorizedCallerError(f"unknown caller team: {caller!r}")