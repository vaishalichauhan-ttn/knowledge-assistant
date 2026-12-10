"""API key registry and bearer resolution (framework-agnostic)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from knowledge_assistant.auth.policy import CallerTeam


class KeyRegistryConfigurationError(ValueError):
    """Team API key environment configuration failed validation."""


@dataclass(frozen=True, slots=True)
class KeyEntry:
    team: CallerTeam
    revoked: bool


def _normalize_digest_key(raw: str) -> str:
    return raw.strip().lower()


def parse_api_keys_json(raw: str) -> dict[str, KeyEntry]:
    if not raw or not raw.strip():
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KeyRegistryConfigurationError("API_KEYS_JSON must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise KeyRegistryConfigurationError("API_KEYS_JSON must be a JSON object")

    registry: dict[str, KeyEntry] = {}
    for digest, entry_raw in payload.items():
        if not isinstance(digest, str) or not digest.strip():
            raise KeyRegistryConfigurationError("API_KEYS_JSON keys must be non-empty strings")
        if not isinstance(entry_raw, dict):
            raise KeyRegistryConfigurationError(
                f"API_KEYS_JSON entry for {digest!r} must be an object"
            )
        team = entry_raw.get("team")
        revoked = entry_raw.get("revoked")
        if team not in ("general", "hr", "finance"):
            raise KeyRegistryConfigurationError(
                f"API_KEYS_JSON entry for {digest!r} has invalid team {team!r}"
            )
        if not isinstance(revoked, bool):
            raise KeyRegistryConfigurationError(
                f"API_KEYS_JSON entry for {digest!r} must include boolean revoked"
            )
        normalized = _normalize_digest_key(digest)
        if normalized in registry:
            raise KeyRegistryConfigurationError(f"duplicate API_KEYS_JSON digest {digest!r}")
        registry[normalized] = KeyEntry(team=team, revoked=revoked)
    return registry


@dataclass(frozen=True, slots=True)
class KeyRegistry:
    """Maps SHA-256 key digests to team entries."""

    entries: dict[str, KeyEntry]

    @classmethod
    def from_json(cls, raw: str) -> KeyRegistry:
        return cls(entries=parse_api_keys_json(raw))

    @classmethod
    def from_team_env(
        cls,
        *,
        api_key_general: str = "",
        api_key_hr: str = "",
        api_key_finance: str = "",
        api_key_general_revoked: bool = False,
        api_key_hr_revoked: bool = False,
        api_key_finance_revoked: bool = False,
    ) -> KeyRegistry:
        return cls(
            entries=build_key_registry_from_team_env(
                api_key_general=api_key_general,
                api_key_hr=api_key_hr,
                api_key_finance=api_key_finance,
                api_key_general_revoked=api_key_general_revoked,
                api_key_hr_revoked=api_key_hr_revoked,
                api_key_finance_revoked=api_key_finance_revoked,
            )
        )

    def resolve_bearer_token(self, authorization_header: str | None) -> CallerTeam | None:
        token = extract_bearer_token(authorization_header)
        if token is None:
            return None
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        entry = self.entries.get(digest)
        if entry is None or entry.revoked:
            return None
        return entry.team


def extract_bearer_token(authorization_header: str | None) -> str | None:
    if authorization_header is None:
        return None
    header = authorization_header.strip()
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    if not token:
        return None
    return token


def digest_for_api_key(api_key: str) -> str:
    """Return the registry key for a plaintext API key (for local setup docs)."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _register_plaintext_team_key(
    registry: dict[str, KeyEntry],
    *,
    team: CallerTeam,
    secret: str,
    revoked: bool,
) -> None:
    normalized = secret.strip()
    if not normalized:
        return
    digest = digest_for_api_key(normalized)
    if digest in registry:
        raise KeyRegistryConfigurationError(
            "the same API key secret is configured for more than one team"
        )
    registry[digest] = KeyEntry(team=team, revoked=revoked)


def build_key_registry_from_team_env(
    *,
    api_key_general: str = "",
    api_key_hr: str = "",
    api_key_finance: str = "",
    api_key_general_revoked: bool = False,
    api_key_hr_revoked: bool = False,
    api_key_finance_revoked: bool = False,
) -> dict[str, KeyEntry]:
    registry: dict[str, KeyEntry] = {}
    _register_plaintext_team_key(
        registry,
        team="general",
        secret=api_key_general,
        revoked=api_key_general_revoked,
    )
    _register_plaintext_team_key(
        registry, team="hr", secret=api_key_hr, revoked=api_key_hr_revoked
    )
    _register_plaintext_team_key(
        registry,
        team="finance",
        secret=api_key_finance,
        revoked=api_key_finance_revoked,
    )
    return registry


def entry_from_mapping(team: CallerTeam, *, revoked: bool = False) -> dict[str, Any]:
    return {"team": team, "revoked": revoked}