
"""Database connection, session management and version storage."""

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Database directory
DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# SQLite database URL
DATABASE_URL = f"sqlite:///{DATABASE_DIR / 'biodiagram.db'}"

# Create database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

# Create database sessions
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# Base class for SQLAlchemy models
Base = declarative_base()


class OntologyVersion(Base):
    """Store different versions of the biological ontology."""

    __tablename__ = "ontology_versions"

    __table_args__ = (
        UniqueConstraint(
            "ontology_id",
            "version",
            name="uq_ontology_version",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    ontology_id = Column(String(100), nullable=False, index=True)
    version = Column(String(50), nullable=False)
    schema_data = Column(JSON, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class AssessmentVersion(Base):
    """Store different versions of assessment configurations."""

    __tablename__ = "assessment_versions"

    __table_args__ = (
        UniqueConstraint(
            "assessment_id",
            "version",
            name="uq_assessment_version",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    assessment_id = Column(String(100), nullable=False, index=True)
    version = Column(String(50), nullable=False)
    schema_data = Column(JSON, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def get_db():
    """Provide a database session for each request."""

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
