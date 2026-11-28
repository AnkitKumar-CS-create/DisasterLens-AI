from alembic import context

from api.config import settings
from api.database import Base, get_engine

if not settings.database_url:
    raise RuntimeError("Set DISASTERLENS_DATABASE_URL before running migrations")

if context.is_offline_mode():
    context.configure(url=settings.database_url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with get_engine(settings.database_url).connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
