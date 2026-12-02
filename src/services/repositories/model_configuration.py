from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from src.config import get_settings
from src.db.models import AIModel, ModelAPIKey
from src.db.session import session_scope
from src.services.api_key_encryption import APIKeyCipher, APIKeyEncryptionError
from src.services.repositories.database import run_migrations


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _mask_key(value: str) -> str:
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * min(16, len(value) - 8)}{value[-4:]}"


@dataclass(frozen=True)
class ModelRoute:
    model_id: str
    key_id: str
    name: str
    provider: str
    type: str
    priority: int
    key_value: str


class ModelConfigurationRepository:
    """CRUD and runtime routing data for admin-managed AI providers."""

    def __init__(self, database_url: str | None = None, cipher: APIKeyCipher | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.product_database_url or settings.database_url
        self._cipher = cipher
        run_migrations(self.database_url)

    def _connect(self):
        return session_scope(self.database_url)

    def _key_cipher(self) -> APIKeyCipher:
        return self._cipher or APIKeyCipher.from_settings()

    def list_models(self) -> list[dict[str, Any]]:
        with self._connect() as session:
            rows = session.execute(
                select(AIModel, func.count(ModelAPIKey.id).label("key_count"))
                .outerjoin(ModelAPIKey, ModelAPIKey.model_id == AIModel.id)
                .group_by(AIModel.id)
                .order_by(AIModel.type, AIModel.priority, AIModel.created_at)
            ).all()
        return [{**self._model_dict(row[0]), "key_count": int(row[1])} for row in rows]

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._connect() as session:
            model = session.get(AIModel, model_id)
            if model is None:
                return None
            key_count = session.scalar(
                select(func.count()).select_from(ModelAPIKey).where(ModelAPIKey.model_id == model_id)
            )
            return {**self._model_dict(model), "key_count": int(key_count or 0)}

    def create_model(self, values: dict[str, Any]) -> dict[str, Any]:
        now = _now()
        model = AIModel(id=f"model_{uuid4().hex}", created_at=now, updated_at=now, **values)
        try:
            with self._connect() as session:
                session.add(model)
                session.flush()
                result = self._model_dict(model)
        except IntegrityError as exc:
            raise ValueError("A model with this provider, name, and type already exists") from exc
        return {**result, "key_count": 0}

    def update_model(self, model_id: str, values: dict[str, Any]) -> dict[str, Any] | None:
        changes = {key: value for key, value in values.items() if value is not None}
        try:
            with self._connect() as session:
                model = session.get(AIModel, model_id)
                if model is None:
                    return None
                for key, value in changes.items():
                    setattr(model, key, value)
                model.updated_at = _now()
                session.flush()
                result = self._model_dict(model)
                key_count = session.scalar(
                    select(func.count()).select_from(ModelAPIKey).where(ModelAPIKey.model_id == model_id)
                )
        except IntegrityError as exc:
            raise ValueError("A model with this provider, name, and type already exists") from exc
        return {**result, "key_count": int(key_count or 0)}

    def delete_model(self, model_id: str) -> bool:
        with self._connect() as session:
            session.execute(delete(ModelAPIKey).where(ModelAPIKey.model_id == model_id))
            return bool(session.execute(delete(AIModel).where(AIModel.id == model_id)).rowcount)

    def list_keys(self, model_id: str | None = None) -> list[dict[str, Any]]:
        statement = (
            select(ModelAPIKey, AIModel.name.label("model_name"), AIModel.provider.label("provider"))
            .join(AIModel, AIModel.id == ModelAPIKey.model_id)
            .order_by(AIModel.priority, ModelAPIKey.created_at)
        )
        if model_id:
            statement = statement.where(ModelAPIKey.model_id == model_id)
        with self._connect() as session:
            rows = session.execute(statement).all()
        return [self._key_dict(row[0], row.model_name, row.provider) for row in rows]

    def create_keys(self, model_id: str, values: list[str], is_active: bool) -> list[dict[str, Any]]:
        cipher = self._key_cipher()
        protected_values = [(cipher.encrypt(value), cipher.fingerprint(value)) for value in values]
        try:
            with self._connect() as session:
                model = session.get(AIModel, model_id)
                if model is None:
                    raise LookupError("Model not found")
                legacy_keys = session.scalars(
                    select(ModelAPIKey).where(
                        ModelAPIKey.model_id == model_id,
                        ModelAPIKey.key_fingerprint.is_(None),
                    )
                ).all()
                for legacy_key in legacy_keys:
                    self._decrypt_for_runtime(session, legacy_key)
                existing = session.scalar(
                    select(ModelAPIKey.id)
                    .where(
                        ModelAPIKey.model_id == model_id,
                        ModelAPIKey.key_fingerprint.in_([item[1] for item in protected_values]),
                    )
                    .limit(1)
                )
                if existing:
                    raise ValueError("One or more API keys already exist for this model")
                created_at = datetime.now(UTC)
                keys = []
                for index, (value, fingerprint) in enumerate(protected_values):
                    now = (created_at + timedelta(microseconds=index)).isoformat()
                    keys.append(
                        ModelAPIKey(
                            id=f"key_{uuid4().hex}",
                            model_id=model_id,
                            key_value=value,
                            key_fingerprint=fingerprint,
                            is_active=is_active,
                            last_used_at=None,
                            error_count=0,
                            created_at=now,
                            updated_at=now,
                        )
                    )
                session.add_all(keys)
                session.flush()
                result = [self._key_dict(key, model.name, model.provider) for key in keys]
        except IntegrityError as exc:
            raise ValueError("One or more API keys already exist for this model") from exc
        return result

    def update_key(self, key_id: str, values: dict[str, Any]) -> dict[str, Any] | None:
        try:
            with self._connect() as session:
                key = session.get(ModelAPIKey, key_id)
                if key is None:
                    return None
                if values.get("key_value") is not None:
                    cipher = self._key_cipher()
                    key.key_value = cipher.encrypt(values["key_value"])
                    key.key_fingerprint = cipher.fingerprint(values["key_value"])
                if values.get("is_active") is not None:
                    key.is_active = values["is_active"]
                if values.get("reset_error_count"):
                    key.error_count = 0
                    key.cooldown_until = None
                key.updated_at = _now()
                model = session.get(AIModel, key.model_id)
                session.flush()
                result = self._key_dict(key, model.name if model else "", model.provider if model else "")
        except IntegrityError as exc:
            raise ValueError("This API key already exists for the model") from exc
        return result

    def delete_key(self, key_id: str) -> bool:
        with self._connect() as session:
            return bool(session.execute(delete(ModelAPIKey).where(ModelAPIKey.id == key_id)).rowcount)

    def active_routes(self, model_type: str) -> list[ModelRoute]:
        now = _now()
        with self._connect() as session:
            rows = session.execute(
                select(AIModel, ModelAPIKey)
                .join(ModelAPIKey, ModelAPIKey.model_id == AIModel.id)
                .where(
                    AIModel.type == model_type,
                    AIModel.is_active.is_(True),
                    ModelAPIKey.is_active.is_(True),
                    or_(ModelAPIKey.cooldown_until.is_(None), ModelAPIKey.cooldown_until <= now),
                )
                .order_by(AIModel.priority, AIModel.created_at, ModelAPIKey.created_at)
            ).all()
            routes = []
            for model, key in rows:
                key_value = self._decrypt_for_runtime(session, key)
                routes.append(
                    ModelRoute(
                        model_id=model.id,
                        key_id=key.id,
                        name=model.name,
                        provider=model.provider,
                        type=model.type,
                        priority=model.priority,
                        key_value=key_value,
                    )
                )
        return routes

    def has_active_routes(self, model_type: str) -> bool:
        with self._connect() as session:
            count = session.scalar(
                select(func.count())
                .select_from(AIModel)
                .join(ModelAPIKey, ModelAPIKey.model_id == AIModel.id)
                .where(AIModel.type == model_type, AIModel.is_active.is_(True), ModelAPIKey.is_active.is_(True))
            )
        return bool(count)

    def scheduler_key_states(self, key_ids: list[str]) -> dict[str, dict[str, int | bool]]:
        """Return secret-free runtime state used to seed a restarted scheduler.

        Redis is a coordination cache, not the authority for an Admin-managed
        key's cooldown history.  This deliberately exposes only key IDs and
        status metadata — never the encrypted or plaintext API key.
        """

        if not key_ids:
            return {}
        with self._connect() as session:
            rows = session.execute(
                select(
                    ModelAPIKey.id,
                    ModelAPIKey.is_active,
                    ModelAPIKey.error_count,
                    ModelAPIKey.cooldown_until,
                    ModelAPIKey.last_used_at,
                ).where(ModelAPIKey.id.in_(key_ids))
            ).all()

        states: dict[str, dict[str, int | bool]] = {}
        for key_id, is_active, error_count, cooldown_until, last_used_at in rows:
            cooldown_ms = 0
            if cooldown_until:
                try:
                    parsed = datetime.fromisoformat(cooldown_until)
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=UTC)
                    cooldown_ms = int(parsed.timestamp() * 1000)
                except ValueError:
                    # A corrupt legacy timestamp must not strand a key; the
                    # scheduler still applies fresh runtime policy on errors.
                    cooldown_ms = 0
            last_selected_ms = 0
            if last_used_at:
                try:
                    parsed = datetime.fromisoformat(last_used_at)
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=UTC)
                    last_selected_ms = int(parsed.timestamp() * 1000)
                except ValueError:
                    last_selected_ms = 0
            states[key_id] = {
                "disabled": not bool(is_active),
                "consecutive_errors": max(0, int(error_count or 0)),
                "cooldown_until_ms": max(0, cooldown_ms),
                "last_selected_at_ms": max(0, last_selected_ms),
                "last_used_at_ms": max(0, last_selected_ms),
            }
        return states

    def mark_used(self, key_id: str) -> None:
        now = _now()
        with self._connect() as session:
            key = session.get(ModelAPIKey, key_id)
            if key is None:
                return
            # Scheduling treats copies of the same credential as one project.
            # A successful request therefore clears the shared failure state;
            # leaving a sibling record in cooldown would make a later restart
            # unnecessarily suppress an otherwise proven healthy project.
            project_key_ids = self._same_provider_project_key_ids(session, key)
            session.execute(
                update(ModelAPIKey)
                .where(ModelAPIKey.id.in_(project_key_ids))
                .values(last_used_at=now, error_count=0, cooldown_until=None, updated_at=now)
            )

    def mark_leased(self, key_id: str) -> None:
        """Persist the start of a distributed LLM lease without clearing errors."""

        now = _now()
        with self._connect() as session:
            key = session.get(ModelAPIKey, key_id)
            if key is None:
                return
            # Keep every duplicate Admin route on the same restart-recovery
            # timeline.  Their physical credential is one project.
            project_key_ids = self._same_provider_project_key_ids(session, key)
            session.execute(
                update(ModelAPIKey).where(ModelAPIKey.id.in_(project_key_ids)).values(last_used_at=now, updated_at=now)
            )

    def mark_error(
        self,
        key_id: str,
        status_code: int | None = None,
        *,
        cooldown_seconds: int | None = None,
    ) -> None:
        settings = get_settings()
        now = datetime.now(UTC)
        if cooldown_seconds is None:
            cooldown_seconds = (
                settings.api_key_invalid_cooldown_seconds
                if status_code == 401
                else settings.api_key_rate_limit_cooldown_seconds
            )
        cooldown_seconds = max(0, cooldown_seconds)
        timestamp = now.isoformat()
        cooldown_until = (now + timedelta(seconds=cooldown_seconds)).isoformat()
        values: dict[str, Any] = {
            "error_count": ModelAPIKey.error_count + 1,
            "last_used_at": timestamp,
            "cooldown_until": cooldown_until,
            "updated_at": timestamp,
        }
        if status_code in {401, 403}:
            # Authentication/authorization is a credential configuration
            # error, not a transient provider event.  Keep it disabled across
            # scheduler/Redis restarts until an administrator explicitly
            # enables or replaces the key.
            values["is_active"] = False
        with self._connect() as session:
            key = session.get(ModelAPIKey, key_id)
            if key is None:
                return
            # One API credential may have been configured under multiple
            # models.  Runtime scheduling groups those records by credential
            # fingerprint, so durable error state must do the same or a restart
            # could revive an equivalent route that bypasses the cooldown.
            project_key_ids = self._same_provider_project_key_ids(session, key)
            session.execute(update(ModelAPIKey).where(ModelAPIKey.id.in_(project_key_ids)).values(**values))

    @staticmethod
    def _same_provider_project_key_ids(session: Any, key: ModelAPIKey) -> list[str]:
        """Return Admin rows that represent the same provider project.

        The encrypted-key fingerprint is intentionally provider-agnostic. A
        coincidentally identical secret registered for two different APIs must
        not cross-quarantine those unrelated accounts, so the provider is part
        of the durable project identity just as it is in the runtime hash.
        """

        if not key.key_fingerprint:
            return [key.id]
        provider = session.scalar(select(AIModel.provider).where(AIModel.id == key.model_id))
        if not provider:
            return [key.id]
        return list(
            session.scalars(
                select(ModelAPIKey.id)
                .join(AIModel, AIModel.id == ModelAPIKey.model_id)
                .where(ModelAPIKey.key_fingerprint == key.key_fingerprint, AIModel.provider == provider)
            )
        )

    def _decrypt_for_runtime(self, session, key: ModelAPIKey) -> str:
        cipher = self._key_cipher()
        value, is_legacy = cipher.decrypt(key.key_value)
        fingerprint = cipher.fingerprint(value)
        if is_legacy or key.key_fingerprint != fingerprint:
            key.key_value = cipher.encrypt(value)
            key.key_fingerprint = fingerprint
            key.updated_at = _now()
            session.flush()
        return value

    @staticmethod
    def _model_dict(model: AIModel) -> dict[str, Any]:
        return {
            "id": model.id,
            "name": model.name,
            "provider": model.provider,
            "type": model.type,
            "is_active": model.is_active,
            "priority": model.priority,
            "created_at": model.created_at,
            "updated_at": model.updated_at,
        }

    def _key_dict(self, key: ModelAPIKey, model_name: str, provider: str) -> dict[str, Any]:
        display_value = key.key_value
        if display_value.startswith("enc:aes:"):
            try:
                display_value, _ = self._key_cipher().decrypt(display_value)
            except APIKeyEncryptionError:
                display_value = "encrypted"
        return {
            "id": key.id,
            "model_id": key.model_id,
            "model_name": model_name,
            "provider": provider,
            "key_value": _mask_key(display_value),
            "is_active": key.is_active,
            "last_used_at": key.last_used_at,
            "error_count": key.error_count,
            "cooldown_until": key.cooldown_until,
            "created_at": key.created_at,
            "updated_at": key.updated_at,
        }


@lru_cache(maxsize=4)
def get_model_configuration_repository(database_url: str | None = None) -> ModelConfigurationRepository:
    return ModelConfigurationRepository(database_url)
