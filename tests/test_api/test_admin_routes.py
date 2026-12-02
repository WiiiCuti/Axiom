import pytest
from fastapi import HTTPException

from src.api.routers import admin
from src.models.schemas.admin import AdminKeyCreate, AdminModelCreate, AdminModelUpdate


class FakeAdminRepository:
    def __init__(self):
        self.model = {
            "id": "model_1",
            "name": "gemini-test",
            "provider": "google",
            "type": "llm",
            "is_active": True,
            "priority": 10,
            "key_count": 0,
        }

    def list_models(self):
        return [self.model]

    def create_model(self, values):
        return {**self.model, **values}

    def update_model(self, _model_id, values):
        self.model.update(values)
        return self.model

    def create_keys(self, model_id, values, is_active):
        return [{"id": "key_1", "model_id": model_id, "key_value": "abcd****wxyz", "is_active": is_active}]


def test_admin_role_is_required():
    with pytest.raises(HTTPException) as captured:
        admin.require_admin({"actor_id": "user", "actor_type": "researcher"})

    assert captured.value.status_code == 403


def test_admin_model_and_bulk_key_handlers(monkeypatch):
    repository = FakeAdminRepository()
    monkeypatch.setattr(admin, "_repository", lambda: repository)
    actor = {"actor_id": "admin", "actor_type": "admin"}

    created = admin.create_model(
        AdminModelCreate(name="gemini-test", provider="google", type="llm", priority=10),
        actor,
    )
    updated = admin.update_model("model_1", AdminModelUpdate(priority=1), actor)
    keys = admin.create_keys(
        AdminKeyCreate(model_id="model_1", key_values=["key-a", "key-b"]),
        actor,
    )

    assert created["model"]["name"] == "gemini-test"
    assert updated["model"]["priority"] == 1
    assert keys["items"][0]["key_value"] == "abcd****wxyz"
