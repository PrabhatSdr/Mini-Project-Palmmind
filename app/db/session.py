"""Async SQLAlchemy engine and session factory."""

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the async engine for PostgreSQL.

    Args:
        settings: Application settings containing the database URL and pool sizes.

    Returns:
        A configured :class:`AsyncEngine` with connection health checks enabled.
    """
    return create_async_engine(
        settings.database_url,
        echo=settings.database_echo,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create a session factory bound to ``engine``.

    ``expire_on_commit=False`` keeps ORM objects usable after commit, which
    is needed because responses are built after the transaction finishes.
    """
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
