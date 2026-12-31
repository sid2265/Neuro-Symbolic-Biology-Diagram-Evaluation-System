"""Database models for submissions, evaluations and assessment assignments."""

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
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

    evaluations = relationship(
        "EvaluationRecord",
        back_populates="submission",
        cascade="all, delete-orphan",
    )

    assessment_assignment = relationship(
        "AssessmentAssignment",
        back_populates="submission",
        uselist=False,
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

    submission = relationship(
        "Submission",
        back_populates="evaluations",
    )


class AssessmentAssignment(Base):
    """Stores the assessment assigned to a student submission."""

    __tablename__ = "assessment_assignments"

    __table_args__ = (
        UniqueConstraint(
            "submission_id",
            name="uq_assessment_assignment_submission",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)

    submission_id = Column(
        String(50),
        ForeignKey("submissions.submission_id"),
        nullable=False,
        index=True,
    )

    # References an assessment stored in configs/assessments.json.
    assessment_id = Column(
        String(100),
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    submission = relationship(
        "Submission",
        back_populates="assessment_assignment",
    )
