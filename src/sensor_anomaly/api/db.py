"""Database layer. SQLite by default, PostgreSQL via DATABASE_URL."""
from __future__ import annotations

import os
from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    model: Mapped[str] = mapped_column(String(32))
    score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    top_signal: Mapped[str] = mapped_column(String(64), default="")


def make_engine(url: str | None = None):
    url = url or os.getenv("DATABASE_URL", "sqlite:///./alerts.db")
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    return create_engine(url, **kwargs)


def init_db(engine) -> sessionmaker[Session]:
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def save_alert(factory, **kw) -> None:
    with factory() as s:
        s.add(Alert(**kw))
        s.commit()


def recent_alerts(factory, limit: int = 50) -> list[Alert]:
    with factory() as s:
        return list(s.scalars(select(Alert).order_by(Alert.ts.desc()).limit(limit)))
