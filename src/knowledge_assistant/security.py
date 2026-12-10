"""Team authorization helpers for retrieval (extended in later specs)."""

from typing import Literal

Team = Literal["all", "hr", "finance"]
CallerTeam = Literal["general", "hr", "finance"]


def authorized_teams_for_caller(caller: CallerTeam) -> tuple[Team, ...]:
    if caller == "general":
        return ("all",)
    if caller == "hr":
        return ("all", "hr")
    return ("all", "finance")