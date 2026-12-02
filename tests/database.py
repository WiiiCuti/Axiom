"""PostgreSQL-only test database bootstrap and cleanup helpers."""

from __future__ import annotations

import os
import re

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from src.db.models import Base
from src.services.repositories.database import is_postgres_url, sqlalchemy_url

DEFAULT_TEST_DATABASE_URL = "postgresql://postgres:postgres@localhost:15432/axiom_test"


def test_database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL).strip()
    if not is_postgres_url(url):
        raise RuntimeError("TEST_DATABASE_URL must use PostgreSQL")
    database = make_url(url).database or ""
    if not re.fullmatch(r"[A-Za-z0-9_]+_test", database):
        raise RuntimeError("TEST_DATABASE_URL must target a database whose name ends with '_test'")
    return url


def ensure_test_database(url: str) -> None:
    """Create the explicitly named local test database if it is absent."""

    parsed = make_url(sqlalchemy_url(url))
    admin_url = parsed.set(database="postgres")
    engine = create_engine(admin_url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5}, future=True)
    try:
        try:
            with engine.connect() as connection:
                exists = connection.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": parsed.database}
                ).scalar()
                if not exists:
                    connection.execute(text(f'CREATE DATABASE "{parsed.database}"'))
        except SQLAlchemyError as exc:
            raise RuntimeError(
                "PostgreSQL test database is unavailable. Start PostgreSQL or set TEST_DATABASE_URL to a reachable *_test database."
            ) from exc
    finally:
        engine.dispose()


def reset_test_database(url: str) -> None:
    """Remove application rows while retaining Alembic's schema version."""

    table_names = ", ".join(f'"{table.name}"' for table in Base.metadata.sorted_tables)
    engine = create_engine(sqlalchemy_url(url), connect_args={"connect_timeout": 5}, future=True)
    try:
        with engine.begin() as connection:
            connection.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))
    finally:
        engine.dispose()
