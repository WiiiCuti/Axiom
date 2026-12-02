import asyncio
import os
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from tests.database import ensure_test_database, reset_test_database, test_database_url

_TEST_DATABASE_URL = test_database_url()
ensure_test_database(_TEST_DATABASE_URL)
os.environ["DATABASE_URL"] = _TEST_DATABASE_URL
os.environ["PRODUCT_DATABASE_URL"] = _TEST_DATABASE_URL
os.environ["APP_ENV"] = "test"
# Test cases that require Redis inject a fake client/settings explicitly.  A
# developer's Docker-only ``redis://redis`` from .env must not make ordinary
# unit tests attempt a cross-process lease or fail closed before their mock is
# reached.
os.environ["REDIS_ENABLED"] = "false"

from src.config import get_settings  # noqa: E402

get_settings.cache_clear()

from src.main import app  # noqa: E402

# Use the production event-loop policy when it is available.
try:
    import uvloop
except ImportError:  # pragma: no cover - Windows does not support uvloop.
    pass
else:
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


@pytest_asyncio.fixture
async def client():
    """Execute client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def postgres_test_url() -> str:
    return _TEST_DATABASE_URL


@pytest.fixture(autouse=True)
def _reset_postgres_test_database():
    reset_test_database(_TEST_DATABASE_URL)
    yield
    reset_test_database(_TEST_DATABASE_URL)


@pytest.fixture(autouse=True)
def _virtual_time_arxiv_throttle(monkeypatch):
    """Keep the process-wide arXiv throttle/backoff semantics without real waiting.

    Each test gets a fresh throttle on a virtual clock whose sleep advances the
    clock, so mocked arXiv calls (and their retries) never block for seconds.
    """
    from src.services import academic_search

    virtual_now = [0.0]

    async def virtual_sleep(seconds: float) -> None:
        virtual_now[0] += max(0.0, seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(
        academic_search,
        "_ARXIV_THROTTLE",
        academic_search._ArxivThrottle(clock=lambda: virtual_now[0], sleep=virtual_sleep),
    )


@pytest.fixture
def gemini_embedding_settings(monkeypatch):
    """Pin the Gemini embedding provider.

    EmbeddingClient picks its provider from settings at construction time, so a
    developer .env that configures NVIDIA or OpenRouter embeddings would silently
    redirect provider-protocol tests — and, without a mock transport, send them to
    a real paid endpoint.
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "nvidia_embedding_model", "", raising=False)
    monkeypatch.setattr(settings, "openrouter_embedding_model", "", raising=False)
    monkeypatch.setattr(settings, "gemini_embedding_model", "gemini-embedding-2", raising=False)
    monkeypatch.setattr(settings, "gemini_embedding_dimensions", 768, raising=False)
    return settings


@pytest.fixture
def mock_llm():
    """Execute mock llm."""
    mock = AsyncMock()
    mock.ainvoke.return_value = AsyncMock(content="Mocked LLM response")
    return mock
