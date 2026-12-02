from sqlalchemy import inspect

from src.services.repositories.database import run_migrations


def test_postgres_migrations_create_review_tables(postgres_test_url) -> None:
    run_migrations(postgres_test_url)

    from src.db.session import get_engine

    assert inspect(get_engine(postgres_test_url)).has_table("review_jobs")
