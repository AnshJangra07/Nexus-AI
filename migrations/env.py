"""Alembic environment: the database URL always comes from NEXUS settings (DATABASE_URL)."""

from alembic import context
from sqlalchemy import create_engine

from nexus_ai.core.config import get_settings
from nexus_ai.db.models import Base

target_metadata = Base.metadata
url = get_settings().DATABASE_URL


def run_migrations_offline() -> None:
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(url)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
