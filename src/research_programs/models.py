from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ResearchProgram(Base):
    __tablename__ = "research_programs"
    program_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id", ondelete="CASCADE"), index=True)
    requested_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    idempotency_key: Mapped[str] = mapped_column(Text)
    input_hash: Mapped[str] = mapped_column(Text)
    mission_json: Mapped[dict[str, Any]] = mapped_column(JSONB)
    state_json: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, index=True)
    lease_token: Mapped[str | None] = mapped_column(Text)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_tick: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deadline: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revision: Mapped[int] = mapped_column(Integer, default=0)
    __table_args__ = (UniqueConstraint("project_id", "idempotency_key", name="uq_program_idempotency"),)


class ResearchDataset(Base):
    __tablename__ = "research_program_datasets"
    dataset_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id", ondelete="CASCADE"), index=True)
    data_json: Mapped[dict[str, Any]] = mapped_column(JSONB)
    data_hash: Mapped[str] = mapped_column(Text)
    holdout_hash: Mapped[str] = mapped_column(Text)
    holdout_used_by: Mapped[str | None] = mapped_column(Text)
    development_exposed: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("project_id", "holdout_hash", name="uq_program_dataset_holdout"),)
