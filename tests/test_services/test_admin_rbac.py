from types import SimpleNamespace

from src.services import clerk_auth
from src.services.repositories.workspace import WorkspaceRepository


def test_clerk_public_metadata_role_grants_admin(monkeypatch):
    monkeypatch.setattr(clerk_auth, "get_settings", lambda: SimpleNamespace(admin_actor_ids=""))

    profile = clerk_auth.actor_profile_from_claims({"sub": "user_admin", "public_metadata": {"role": "admin"}})

    assert profile["actor_type"] == "admin"


def test_server_allowlist_grants_admin_without_custom_jwt_claim(monkeypatch):
    monkeypatch.setattr(clerk_auth, "get_settings", lambda: SimpleNamespace(admin_actor_ids="user_local_admin"))

    profile = clerk_auth.actor_profile_from_claims({"sub": "user_local_admin", "unsafe_metadata": {"role": "admin"}})

    assert profile["actor_type"] == "admin"


def test_clerk_sync_preserves_existing_admin_when_claim_has_no_role(postgres_test_url):
    repository = WorkspaceRepository(postgres_test_url)
    repository.upsert_actor("user_admin", actor_type="admin")

    actor = repository.upsert_actor("user_admin", display_name="Admin user")

    assert actor["actor_type"] == "admin"
