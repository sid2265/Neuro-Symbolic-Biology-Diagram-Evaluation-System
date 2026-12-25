"""Application service coordinating diagram submission and evaluation."""

import json
from typing import Any, Mapping, Sequence

from sqlalchemy.orm import Session

from biodiagram.backend.models import Submission, EvaluationRecord
from biodiagram.pipeline.evaluation_pipeline import EvaluationPipeline
from biodiagram.pipeline.schemas import (
    PipelineInput,
    PipelineOutput,
    EvaluationResult,
)
from biodiagram.representation.graph_builder import build_scene_graph
from biodiagram.representation.relation_extractor import (
    extract_spatial_relations,
)

def evaluate_submission(
    db: Session,
    submission_id: str,
    detections: Sequence[Mapping[str, Any]] | None = None,
    relationships: Sequence[Mapping[str, Any]] | None = None,
    labels: Sequence[Mapping[str, Any]] | None = None,
    inference_engine: Any | None = None,
) -> PipelineOutput:
    """
    Coordinate diagram perception, scene graph construction,
    and storage of the evaluation result.

    If manual detections are supplied, they are used to construct
    the scene graph. Otherwise, the perception pipeline is executed.
    """

    # Retrieve the student's submission.
    submission = (
        db.query(Submission)
        .filter(Submission.submission_id == submission_id)
        .first()
    )

    if submission is None:
        raise ValueError(f"Submission not found: {submission_id}")

    # Prepare the pipeline input.
    pipeline_input = PipelineInput(
        student_id=submission.student_id,
        submission_id=submission.submission_id,
        image_path=submission.image_path,
    )

    # Use manual graph input when explicitly supplied.
    if (
        detections is not None
        or relationships is not None
        or labels is not None
    ):
        try:
            scene_graph = build_scene_graph(
                detections=detections or [],
                relationships=relationships or [],
                labels=labels or [],
        )

            # Extract spatial relationships between detected elements.
            scene_graph = extract_spatial_relations(scene_graph)

            result = EvaluationResult(
                submission_id=pipeline_input.submission_id,
                status="graph_built",
                scene_graph=scene_graph,
                score=None,
                feedback=[
                    "Scene graph successfully constructed from supplied detections."
                ],
                errors=[],
            )

        except Exception as exc:
            result = EvaluationResult(
                submission_id=pipeline_input.submission_id,
                status="failed",
                errors=[f"Scene graph construction failed: {exc}"],
            )

    else:
        # Run the complete perception and graph construction pipeline.
        try:
            pipeline = EvaluationPipeline(
                inference_engine=inference_engine
            )
            pipeline_output = pipeline.run(pipeline_input)
            result = pipeline_output.result

        except Exception as exc:
            result = EvaluationResult(
                submission_id=pipeline_input.submission_id,
                status="failed",
                errors=[f"Evaluation pipeline initialization failed: {exc}"],
            )

    # Prepare the evaluation record.
    scene_graph_data = (
        result.scene_graph.model_dump()
        if result.scene_graph is not None
        else None
    )

    evaluation_record = EvaluationRecord(
        submission_id=pipeline_input.submission_id,
        status=result.status,
        score=result.score,
        feedback=json.dumps(result.feedback),
        errors=json.dumps(result.errors),
        scene_graph=(
            json.dumps(scene_graph_data)
            if scene_graph_data is not None
            else None
        ),
    )

    # Store the result and update submission status.
    try:
        db.add(evaluation_record)
        submission.status = result.status
        db.commit()

    except Exception:
        db.rollback()
        raise

    # Return the complete pipeline output.
    return PipelineOutput(
        submission_id=pipeline_input.submission_id,
        result=result,
    )
