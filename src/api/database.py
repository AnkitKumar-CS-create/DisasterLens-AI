"""Persistence for completed analysis snapshots."""

from datetime import datetime, timezone
from functools import lru_cache
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, LargeBinary, String, Uuid, create_engine, select, tuple_
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from api.config import settings


class Base(DeclarativeBase):
    pass


class Analysis(Base):
    __tablename__ = "analyses"
    __table_args__ = (Index("ix_analyses_created_id", "created_at", "id"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    severity: Mapped[str] = mapped_column(String(32))
    runtime: Mapped[float] = mapped_column(Float)
    result: Mapped[dict] = mapped_column(JSON().with_variant(JSONB, "postgresql"))


class AnalysisArtifact(Base):
    __tablename__ = "analysis_artifacts"

    analysis_id: Mapped[UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True)
    name: Mapped[str] = mapped_column(String(48), primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)


@lru_cache(maxsize=1)
def get_engine(url: str):
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)


def open_session() -> Session:
    return Session(get_engine(settings.database_url))


def list_analyses(session: Session, limit: int, cursor: UUID | None):
    stmt = select(Analysis.id, Analysis.created_at, Analysis.severity, Analysis.runtime)
    if cursor is not None:
        anchor = session.execute(
            select(Analysis.created_at, Analysis.id).where(Analysis.id == cursor)
        ).one_or_none()
        if anchor is None:
            raise ValueError("Unknown history cursor")
        stmt = stmt.where(tuple_(Analysis.created_at, Analysis.id) < tuple_(*anchor))
    return session.execute(stmt.order_by(Analysis.created_at.desc(), Analysis.id.desc()).limit(limit + 1)).all()


def utc_now():
    return datetime.now(timezone.utc)
