"""Structured chat outputs for the answer workflow (Spec 06 §3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    in_scope: bool


class AssessDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    answer: str
    evidence_ids: list[int] = Field(default_factory=list)

    @field_validator("evidence_ids", mode="before")
    @classmethod
    def coerce_evidence_ids(cls, value: object) -> list[int]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("evidence_ids must be a list")
        parsed: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("evidence_ids must contain integers")
            parsed.append(item)
        return parsed

    @classmethod
    def model_validate_supported(
        cls,
        raw: dict[str, object],
        *,
        evidence_count: int,
    ) -> AssessDecision:
        decision = cls.model_validate(raw)
        if decision.supported:
            if not decision.answer.strip():
                raise ValueError("supported answer must be nonblank")
            if not decision.evidence_ids:
                raise ValueError("supported answer requires evidence_ids")
            for evidence_id in decision.evidence_ids:
                if evidence_id < 1 or evidence_id > evidence_count:
                    raise ValueError("evidence_ids out of range")
        elif decision.answer != "" or decision.evidence_ids:
            raise ValueError("insufficient assessment must use empty answer and evidence_ids")
        return decision


class RewriteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str

    @field_validator("query")
    @classmethod
    def query_nonblank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("rewrite query must be nonblank")
        return trimmed