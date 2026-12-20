"""Database models for submissions and evaluation records."""

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from biodiagram.backend.database import Base


class Submission(Base):
    """Stores student diagram submission details."""

    __tablename__ = "submissions"

    submission_id = Column(String(50), primary_key=True, index=True)
    student_id = Column(String(100), nullable=False, index=True)

    image_filename = Column(String(255), nullable=False)
    image_path = Column(String(500), nullable=False)

    status = Column(
        String(30),
        nullable=False,
        default="submitted",
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # One submission can have multiple evaluation records.
    evaluations = relationship(
        "EvaluationRecord",
        back_populates="submission",
        cascade="all, delete-orphan",
    )


class EvaluationRecord(Base):
    """Stores evaluation results for a student submission."""

    __tablename__ = "evaluation_records"

    id = Column(Integer, primary_key=True, index=True)

    submission_id = Column(
        String(50),
        ForeignKey("submissions.submission_id"),
        nullable=False,
        index=True,
    )

    status = Column(
        String(30),
        nullable=False,
        default="pending",
    )

    score = Column(Float, nullable=True)

    feedback = Column(Text, nullable=True)
    errors = Column(Text, nullable=True)
    scene_graph = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Link evaluation record to its submission.
    submission = relationship(
        "Submission",
        back_populates="evaluations",
    )
