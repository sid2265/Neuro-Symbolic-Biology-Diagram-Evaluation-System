"""Application service coordinating diagram submission and evaluation."""

import json
from typing import Any, Mapping, Sequence

from sqlalchemy.orm import Session

from biodiagram.backend.models import Submission, EvaluationRecord
from biodiagram.representation.graph_builder import build_scene_graph
from biodiagram.pipeline.schemas import (
    PipelineInput,
    PipelineOutput,
    EvaluationResult,
)


def evaluate_submission(
    db: Session,
    submission_id: str,
    detections: Sequence[Mapping[str, Any]] | None = None,
    relationships: Sequence[Mapping[str, Any]] | None = None,
    labels: Sequence[Mapping[str, Any]] | None = None,
) -> PipelineOutput:
    """
    Coordinate the initial evaluation of a student's submission.

    Retrieves the submission, builds its scene graph from manually
    supplied detections and stores an initial evaluation record.

    Automatic image recognition and scoring are not implemented yet.
    """

    # Retrieve the student's submission.
    submission = (
        db.query(Submission)
        .filter(Submission.submission_id == submission_id)
        .first()
    )

    if submission is None:
        raise ValueError(
            f"Submission not found: {submission_id}"
        )

    # Prepare the pipeline input.
    pipeline_input = PipelineInput(
        student_id=submission.student_id,
        submission_id=submission.submission_id,
        image_path=submission.image_path,
    )

    # Build the initial scene graph.
    scene_graph = build_scene_graph(
        detections=detections or [],
        relationships=relationships or [],
        labels=labels or [],
    )

    # Prepare the initial evaluation result.
    result = EvaluationResult(
        submission_id=pipeline_input.submission_id,
        status="graph_built",
        scene_graph=scene_graph,
        score=None,
        feedback=[
            "Scene graph successfully constructed from supplied detections.",
            "Automated diagram recognition and scoring are not implemented yet.",
        ],
        errors=[],
    )

    # Store the evaluation record in the database.
    evaluation_record = EvaluationRecord(
        submission_id=pipeline_input.submission_id,
        status=result.status,
        score=result.score,
        feedback=json.dumps(result.feedback),
        errors=json.dumps(result.errors),
        scene_graph=json.dumps(scene_graph.model_dump()),
    )

    try:
        db.add(evaluation_record)

        submission.status = "graph_built"

        db.commit()

    except Exception:
        db.rollback()
        raise

    # Return the structured pipeline output.
    return PipelineOutput(
        submission_id=pipeline_input.submission_id,
        result=result,
    )
