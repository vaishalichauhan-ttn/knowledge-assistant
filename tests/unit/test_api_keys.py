from __future__ import annotations

import json

import pytest

from knowledge_assistant.auth.keys import (
    KeyRegistry,
    KeyRegistryConfigurationError,
    digest_for_api_key,
)
from knowledge_assistant.config import Settings, get_settings


def test_empty_registry_denies_all() -> None:
    registry = KeyRegistry.from_json("{}")
    assert registry.resolve_bearer_token(None) is None
    assert registry.resolve_bearer_token("Bearer x") is None


def test_resolve_active_key() -> None:
    raw = "super-secret-key"
    payload = json.dumps(
        {digest_for_api_key(raw): {"team": "hr", "revoked": False}},
    )
    registry = KeyRegistry.from_json(payload)
    assert registry.resolve_bearer_token(f"Bearer {raw}") == "hr"


def test_revoked_key_denied_like_unknown() -> None:
    raw = "soon-revoked"
    payload = json.dumps(
        {digest_for_api_key(raw): {"team": "finance", "revoked": True}},
    )
    registry = KeyRegistry.from_json(payload)
    assert registry.resolve_bearer_token(f"Bearer {raw}") is None


def test_invalid_configuration_rejected() -> None:
    with pytest.raises(KeyRegistryConfigurationError):
        KeyRegistry.from_json("[]")
    with pytest.raises(KeyRegistryConfigurationError):
        KeyRegistry.from_json('{"deadbeef": {"team": "legal", "revoked": false}}')


def test_team_env_registry_resolves_keys() -> None:
    registry = KeyRegistry.from_team_env(
        api_key_hr="super-secret-key",
        api_key_finance="finance-only",
    )
    assert registry.resolve_bearer_token("Bearer super-secret-key") == "hr"
    assert registry.resolve_bearer_token("Bearer finance-only") == "finance"


def test_team_env_registry_revoked_key_denied() -> None:
    registry = KeyRegistry.from_team_env(
        api_key_finance="soon-revoked",
        api_key_finance_revoked=True,
    )
    assert registry.resolve_bearer_token("Bearer soon-revoked") is None


def test_team_env_rejects_duplicate_secret() -> None:
    with pytest.raises(KeyRegistryConfigurationError):
        KeyRegistry.from_team_env(
            api_key_general="shared-secret",
            api_key_hr="shared-secret",
        )


def test_settings_rejects_duplicate_team_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("API_KEY_GENERAL", "shared-secret")
    monkeypatch.setenv("API_KEY_HR", "shared-secret")
    try:
        with pytest.raises(ValueError):
            Settings()
    finally:
        get_settings.cache_clear()