from __future__ import annotations

import hashlib
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken

from src.config import get_settings

_PREFIX = "enc:aes:"
_TEST_FERNET_KEY = "KwYcANczWZTdJrFf-mpGsm2edQC92OdJtkC_RiTOfIQ="


class APIKeyEncryptionError(ValueError):
    """Raised when managed provider credentials cannot be encrypted safely."""


@dataclass(frozen=True)
class APIKeyCipher:
    _fernet: Fernet

    @classmethod
    def from_settings(cls) -> APIKeyCipher:
        settings = get_settings()
        key = settings.api_key_encryption_key.strip()
        if not key and settings.app_env == "test":
            key = _TEST_FERNET_KEY
        if not key:
            raise APIKeyEncryptionError("API_KEY_ENCRYPTION_KEY must be configured before using Admin-managed API keys")
        try:
            return cls(Fernet(key.encode("utf-8")))
        except (TypeError, ValueError) as exc:
            raise APIKeyEncryptionError("API_KEY_ENCRYPTION_KEY must be a valid Fernet key") from exc

    @staticmethod
    def fingerprint(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def encrypt(self, value: str) -> str:
        return f"{_PREFIX}{self._fernet.encrypt(value.encode('utf-8')).decode('utf-8')}"

    def decrypt(self, stored_value: str) -> tuple[str, bool]:
        """Return plaintext and whether a legacy plaintext value needs re-encryption."""

        if not stored_value.startswith(_PREFIX):
            return stored_value, True
        try:
            return self._fernet.decrypt(stored_value.removeprefix(_PREFIX).encode("utf-8")).decode("utf-8"), False
        except InvalidToken as exc:
            raise APIKeyEncryptionError("Stored API key cannot be decrypted with API_KEY_ENCRYPTION_KEY") from exc
