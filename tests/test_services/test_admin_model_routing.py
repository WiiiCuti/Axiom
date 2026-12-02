import asyncio

import httpx
import pytest

from src.config import Settings
from src.db.models import ModelAPIKey
from src.services import llm, vector_store
from src.services.repositories.model_configuration import ModelConfigurationRepository, ModelRoute, _mask_key
from src.services.vector_store import EmbeddingClient, EmbeddingRoute


class FakeRoutingRepository:
    def __init__(self, routes=None, configured=None):
        self.routes = routes or []
        self.configured = bool(self.routes) if configured is None else configured
        self.used = []
        self.errors = []

    def active_routes(self, model_type):
        assert model_type in {"llm", "embedding"}
        return self.routes

    def mark_used(self, key_id):
        self.used.append(key_id)

    def mark_error(self, key_id, _status_code=None, *, cooldown_seconds=None):
        self.errors.append((key_id, cooldown_seconds))

    def has_active_routes(self, _model_type):
        return self.configured


def _settings():
    return Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost/axiom",
        google_api_key="env-key",
        google_model="gemini-env",
        llm_provider="google",
    )


def test_database_llm_routes_override_env_and_keep_priority_order(monkeypatch):
    repository = FakeRoutingRepository(
        [
            ModelRoute("model_fast", "key_fast", "gemini-fast", "google", "llm", 10, "secret-fast"),
            ModelRoute("model_backup", "key_backup", "gpt-backup", "openai", "llm", 20, "secret-backup"),
        ]
    )
    monkeypatch.setattr(llm, "get_model_configuration_repository", lambda: repository)

    endpoints = llm._runtime_endpoints(_settings())

    assert [endpoint.model for endpoint in endpoints] == ["gemini-fast", "gpt-backup"]
    assert [endpoint.key_id for endpoint in endpoints] == ["key_fast", "key_backup"]


def test_graphrag_pool_keeps_stable_endpoint_order(monkeypatch):
    repository = FakeRoutingRepository(
        [
            ModelRoute("model_fast", "key_1", "gemini-fast", "google", "llm", 10, "secret-1"),
            ModelRoute("model_fast", "key_2", "gemini-fast", "google", "llm", 10, "secret-2"),
            ModelRoute("model_fast", "key_3", "gemini-fast", "google", "llm", 10, "secret-3"),
        ]
    )
    monkeypatch.setattr(llm, "get_model_configuration_repository", lambda: repository)
    monkeypatch.setattr(llm, "get_settings", _settings)
    monkeypatch.setattr(llm, "_build_client", lambda endpoint, _settings: endpoint.key_id)

    first = llm.get_flat_endpoint_pool()
    second = llm.get_flat_endpoint_pool()

    assert [item.endpoint.key_id for item in first] == ["key_1", "key_2", "key_3"]
    assert [item.endpoint.key_id for item in second] == ["key_1", "key_2", "key_3"]


def test_managed_key_usage_and_rate_limit_are_recorded(monkeypatch):
    repository = FakeRoutingRepository()
    endpoint = llm.LLMEndpoint("google", "gemini", "secret", key_id="key_1")
    monkeypatch.setattr(llm, "get_model_configuration_repository", lambda: repository)

    llm.record_endpoint_used(endpoint)
    llm.record_endpoint_error(endpoint, RuntimeError("status code 429: Too Many Requests"))
    llm.record_endpoint_error(endpoint, RuntimeError("ordinary parse error"))

    assert repository.used == ["key_1"]
    assert repository.errors == [("key_1", 60)]


def test_llm_does_not_fall_back_to_environment_while_all_managed_keys_cool_down(monkeypatch):
    monkeypatch.setattr(llm, "get_model_configuration_repository", lambda: FakeRoutingRepository(configured=True))

    with pytest.raises(ValueError, match="temporarily cooling down"):
        llm._runtime_endpoints(_settings())


@pytest.mark.asyncio
async def test_embedding_rotates_managed_keys_after_401_and_records_result(monkeypatch, gemini_embedding_settings):
    request_keys = []

    async def handler(request):
        request_keys.append(request.headers["x-goog-api-key"])
        if request_keys[-1] == "invalid-key":
            return httpx.Response(401, json={"error": {"status": "UNAUTHENTICATED"}})
        return httpx.Response(200, json={"embeddings": [{"values": [0.5] * 768}]})

    repository = FakeRoutingRepository()
    monkeypatch.setattr(vector_store, "get_model_configuration_repository", lambda: repository)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = EmbeddingClient(client=client)
        embedder._managed_routes = [
            EmbeddingRoute("google", "gemini-primary", "invalid-key", "key_invalid"),
            EmbeddingRoute("google", "gemini-backup", "working-key", "key_working"),
        ]
        vectors = await embedder.embed(["paper text"])

    assert len(vectors) == 1
    assert request_keys == ["invalid-key", "working-key"]
    # Authentication failures quarantine a project until an administrator
    # explicitly reenables it; they are not a short transient cooldown.
    assert repository.errors == [("key_invalid", 3600)]
    assert repository.used == ["key_working"]
    assert embedder.last_model == "gemini-backup"


@pytest.mark.asyncio
async def test_embedding_and_text_share_an_api_project_lease(monkeypatch):
    """A Gemini embedding must wait while the same project's LLM call is live."""

    settings = Settings(
        _env_file=None,
        redis_enabled=False,
        llm_provider="google",
        google_api_key="shared-project",
        google_api_keys="",
        nvidia_embedding_model="",
        openrouter_embedding_model="",
        gemini_embedding_model="gemini-embedding-2",
        gemini_embedding_dimensions=128,
        gemini_embedding_batch_size=1,
    )
    llm._llm_pools.clear()
    llm._shared_key_schedulers.clear()
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.setattr(vector_store, "get_settings", lambda: settings)
    text_candidate = llm.LLMClientCandidate(
        endpoint=llm.LLMEndpoint("google", "gemini-text", "shared-project"),
        client=object(),
        native_schema_supported=True,
    )
    text_pool = llm.get_llm_lease_pool([text_candidate])
    request_started = asyncio.Event()

    async def handler(_request):
        request_started.set()
        return httpx.Response(200, json={"embeddings": [{"values": [0.1] * 128}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = vector_store.EmbeddingClient(client=client)
        async with text_pool.lease():
            embedding = asyncio.create_task(embedder.embed(["shared project"]))
            await asyncio.sleep(0)
            assert not request_started.is_set()
        result = await asyncio.wait_for(embedding, timeout=1)

    assert request_started.is_set()
    assert len(result) == 1 and len(result[0]) == 128


@pytest.mark.asyncio
async def test_embedding_reports_cooling_managed_routes_when_no_environment_key_exists(
    gemini_embedding_settings,
):
    async def refuse(request):  # pragma: no cover - reached only if the guard regresses
        raise AssertionError(f"No provider call may happen while routes cool down: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        embedder = EmbeddingClient(client=client)
        embedder._has_managed_routes = True
        embedder.api_keys = []

        with pytest.raises(vector_store.VectorStoreError, match="temporarily cooling down"):
            await embedder.embed(["paper text"])


@pytest.mark.asyncio
async def test_embedding_falls_back_to_environment_route_after_managed_model_configuration_error(
    gemini_embedding_settings,
):
    requested_models = []

    async def handler(request):
        model = request.url.path.split("/models/", 1)[1].split(":", 1)[0]
        requested_models.append(model)
        if model == "gemini-2.5-flash":
            return httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT"}})
        return httpx.Response(200, json={"embeddings": [{"values": [0.5] * 768}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = EmbeddingClient(client=client)
        embedder._managed_routes = [EmbeddingRoute("google", "gemini-2.5-flash", "managed-key", "managed-key-id")]
        embedder.api_keys = ["environment-key"]
        vectors = await embedder.embed(["paper text"])

    assert len(vectors) == 1
    assert requested_models == ["gemini-2.5-flash", embedder.model]
    assert embedder.last_model == embedder.model


def test_admin_api_never_returns_the_complete_key_value():
    masked = _mask_key("abcd-super-secret-wxyz")

    assert masked.startswith("abcd")
    assert masked.endswith("wxyz")
    assert "super-secret" not in masked


def test_repository_persists_priority_key_order_and_error_count(postgres_test_url):
    repository = ModelConfigurationRepository(postgres_test_url)
    backup = repository.create_model(
        {"name": "gemini-backup", "provider": "google", "type": "llm", "is_active": True, "priority": 20}
    )
    primary = repository.create_model(
        {"name": "gemini-primary", "provider": "google", "type": "llm", "is_active": True, "priority": 10}
    )
    repository.create_keys(backup["id"], ["backup-key"], True)
    primary_keys = repository.create_keys(primary["id"], ["primary-key-1", "primary-key-2"], True)

    routes = repository.active_routes("llm")
    repository.mark_error(primary_keys[0]["id"])
    listed_keys = repository.list_keys(primary["id"])

    assert [route.name for route in routes] == ["gemini-primary", "gemini-primary", "gemini-backup"]
    assert [route.key_value for route in routes[:2]] == ["primary-key-1", "primary-key-2"]
    assert listed_keys[0]["key_value"] != "primary-key-1"
    assert listed_keys[0]["error_count"] == 1


def test_repository_encrypts_keys_and_skips_cooling_routes(postgres_test_url):
    repository = ModelConfigurationRepository(postgres_test_url)
    model = repository.create_model(
        {"name": "gemini-secure", "provider": "google", "type": "embedding", "is_active": True, "priority": 10}
    )
    key = repository.create_keys(model["id"], ["plaintext-secret"], True)[0]

    with repository._connect() as session:
        stored = session.get(ModelAPIKey, key["id"])
        assert stored.key_value.startswith("enc:aes:")
        assert "plaintext-secret" not in stored.key_value
        assert stored.key_fingerprint

    assert [route.key_value for route in repository.active_routes("embedding")] == ["plaintext-secret"]
    repository.mark_error(key["id"], 429)
    assert repository.active_routes("embedding") == []

    repository.mark_used(key["id"])
    restored = repository.active_routes("embedding")
    assert [route.key_value for route in restored] == ["plaintext-secret"]
    assert repository.list_keys(model["id"])[0]["error_count"] == 0


def test_repository_exposes_only_secret_free_scheduler_state(postgres_test_url):
    repository = ModelConfigurationRepository(postgres_test_url)
    model = repository.create_model(
        {"name": "gemini-scheduler", "provider": "google", "type": "llm", "is_active": True, "priority": 10}
    )
    key = repository.create_keys(model["id"], ["never-return-this-secret"], True)[0]
    repository.mark_error(key["id"], 429, cooldown_seconds=60)

    states = repository.scheduler_key_states([key["id"], "missing"])

    assert set(states) == {key["id"]}
    assert states[key["id"]]["disabled"] is False
    assert states[key["id"]]["consecutive_errors"] == 1
    assert states[key["id"]]["cooldown_until_ms"] > 0
    assert states[key["id"]]["last_selected_at_ms"] > 0
    assert "never-return-this-secret" not in repr(states)


def test_repository_persists_auth_quarantine_until_an_admin_reenables_key(postgres_test_url):
    repository = ModelConfigurationRepository(postgres_test_url)
    model = repository.create_model(
        {"name": "gemini-auth", "provider": "google", "type": "llm", "is_active": True, "priority": 10}
    )
    key = repository.create_keys(model["id"], ["invalid-auth-key"], True)[0]

    repository.mark_error(key["id"], 401)

    assert repository.active_routes("llm") == []
    state = repository.scheduler_key_states([key["id"]])[key["id"]]
    assert state["disabled"] is True
    repository.update_key(key["id"], {"is_active": True, "reset_error_count": True})
    assert [route.key_id for route in repository.active_routes("llm")] == [key["id"]]


def test_repository_groups_duplicate_model_routes_by_credential_fingerprint(postgres_test_url):
    """The same API project cannot bypass durable state through another model."""

    repository = ModelConfigurationRepository(postgres_test_url)
    first_model = repository.create_model(
        {"name": "gemini-project-primary", "provider": "google", "type": "llm", "is_active": True, "priority": 10}
    )
    second_model = repository.create_model(
        {"name": "gemini-project-alias", "provider": "google", "type": "llm", "is_active": True, "priority": 20}
    )
    unrelated_provider_model = repository.create_model(
        {"name": "openai-unrelated-secret", "provider": "openai", "type": "llm", "is_active": True, "priority": 30}
    )
    first_key = repository.create_keys(first_model["id"], ["one-shared-project"], True)[0]
    second_key = repository.create_keys(second_model["id"], ["one-shared-project"], True)[0]
    unrelated_key = repository.create_keys(unrelated_provider_model["id"], ["one-shared-project"], True)[0]

    repository.mark_error(first_key["id"], 429, cooldown_seconds=60)
    states = repository.scheduler_key_states([first_key["id"], second_key["id"], unrelated_key["id"]])

    assert states[first_key["id"]]["consecutive_errors"] == states[second_key["id"]]["consecutive_errors"] == 1
    assert states[unrelated_key["id"]]["consecutive_errors"] == 0
    assert states[first_key["id"]]["cooldown_until_ms"] > 0
    assert states[second_key["id"]]["cooldown_until_ms"] > 0
    assert states[unrelated_key["id"]]["cooldown_until_ms"] == 0
    assert [route.key_id for route in repository.active_routes("llm")] == [unrelated_key["id"]]

    repository.mark_used(second_key["id"])
    states = repository.scheduler_key_states([first_key["id"], second_key["id"], unrelated_key["id"]])
    assert all(state["consecutive_errors"] == 0 for state in states.values())
    assert {route.key_id for route in repository.active_routes("llm")} == {
        first_key["id"],
        second_key["id"],
        unrelated_key["id"],
    }
