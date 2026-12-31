"""Pydantic schemas for ontology and assessment data."""

from math import isclose, isfinite
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class OntologyEntity(BaseModel):
    """Represents a biological entity in the ontology."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    name: str | None = None
    description: str | None = None


class OntologyRelationType(BaseModel):
    """Represents a relationship type between biological entities."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    domain: list[str]
    range: list[str]


class OntologyFact(BaseModel):
    """Represents a biological fact using subject-predicate-object."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)


class OntologySchema(BaseModel):
    """Complete biological ontology structure."""

    model_config = ConfigDict(extra="allow")

    version: str = "1.0.0"
    ontology_id: str | None = None
    name: str | None = None
    description: str | None = None

    entity_categories: list[str]
    entities: list[OntologyEntity]
    relation_types: list[OntologyRelationType]
    facts: list[OntologyFact]


class AssessmentCriterion(BaseModel):
    """Represents one criterion in an assessment rubric."""

    model_config = ConfigDict(extra="allow")

    criterion_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""
    max_marks: float = Field(gt=0, allow_inf_nan=False)


class AssessmentSchema(BaseModel):
    """Represents a complete teacher-created assessment."""

    model_config = ConfigDict(extra="allow")

    assessment_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""
    version: str = "1.0.0"

    total_marks: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )

    rubric: list[AssessmentCriterion] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rubric_total(self):
        """Ensure total marks match the rubric criteria."""

        criterion_ids = [
            criterion.criterion_id for criterion in self.rubric
        ]

        if len(criterion_ids) != len(set(criterion_ids)):
            raise ValueError("Duplicate criterion IDs are not allowed.")

        calculated_total = sum(
            criterion.max_marks for criterion in self.rubric
        )

        if not isfinite(calculated_total) or calculated_total <= 0:
            raise ValueError("Total marks must be a positive finite number.")

        if self.total_marks is None:
            self.total_marks = calculated_total
        elif not isclose(
            self.total_marks,
            calculated_total,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Total marks must equal the sum of rubric maximum marks."
            )

        return self
