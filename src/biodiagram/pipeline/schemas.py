"""Shared schemas for the diagram evaluation pipeline."""

from typing import Optional

from pydantic import BaseModel, Field

from biodiagram.representation.schemas import SceneGraph


class PipelineInput(BaseModel):
    """Input data required to start diagram evaluation."""

    student_id: str
    submission_id: str
    image_path: str
    reference_id: Optional[str] = None


class EvaluationResult(BaseModel):
    """Stores the result of evaluating a student's diagram."""

    submission_id: str
    status: str
    scene_graph: Optional[SceneGraph] = None
    score: Optional[float] = Field(default=None, ge=0.0)
    feedback: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class PipelineOutput(BaseModel):
    """Final output returned by the evaluation pipeline."""

    submission_id: str
    result: EvaluationResult
