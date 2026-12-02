from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.db.models import Base  # noqa: E402
from src.services.repositories.database import sqlalchemy_url  # noqa: E402

config = context.config
settings = get_settings()
# Keep Alembic's CLI connection aligned with the application's PostgreSQL
# configuration without placing credentials in alembic.ini. ConfigParser treats
# percent signs specially, so preserve encoded passwords such as "%40" safely.
database_url = sqlalchemy_url(settings.product_database_url or settings.database_url)
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))

if config.config_file_name is not None:
    # The application runs migrations in-process at startup. fileConfig defaults
    # to disable_existing_loggers=True, which would silence every ``src.*``
    # logger created before that call — the API would keep serving traffic with
    # no application logs at all.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
