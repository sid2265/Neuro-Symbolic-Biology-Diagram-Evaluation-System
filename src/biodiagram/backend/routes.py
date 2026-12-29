"""API routes for image upload, evaluation and backend health checks."""

import json
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from biodiagram.backend.database import get_db
from biodiagram.backend.evaluation_service import evaluate_submission
from biodiagram.backend.models import EvaluationRecord, Submission
from biodiagram.pipeline.schemas import EvaluationResult, PipelineOutput

router = APIRouter(tags=["Backend"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _parse_json_field(value, default):
    """Safely convert a database JSON string into Python data."""
    if not value:
        return default

    try:
        parsed = json.loads(value)
        return parsed
    except (TypeError, json.JSONDecodeError):
        return default


@router.get("/health")
def health_check():
    """Check whether the backend API is running."""
    return {
        "status": "success",
        "message": "BioDiagramAI backend is healthy.",
    }


@router.post("/upload")
async def upload_diagram(
    student_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload and register a student's biology diagram."""

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB limit.")

    is_png = content.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = content.startswith(b"\xff\xd8\xff")

    if not (is_png or is_jpeg):
        raise HTTPException(status_code=400, detail="Invalid image file.")

    if extension == ".png" and not is_png:
        raise HTTPException(
            status_code=400,
            detail="File extension does not match image.",
        )

    if extension in {".jpg", ".jpeg"} and not is_jpeg:
        raise HTTPException(
            status_code=400,
            detail="File extension does not match image.",
        )

    submission_id = str(uuid4())
    saved_filename = f"{submission_id}{extension}"
    saved_path = UPLOAD_DIR / saved_filename

    saved_path.write_bytes(content)

    submission = Submission(
        submission_id=submission_id,
        student_id=student_id,
        image_filename=file.filename or saved_filename,
        image_path=str(saved_path),
        status="submitted",
    )

    try:
        db.add(submission)
        db.commit()
        db.refresh(submission)
    except Exception:
        db.rollback()
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save the submission.",
        )

    return {
        "message": "Diagram uploaded successfully.",
        "submission_id": submission.submission_id,
        "student_id": submission.student_id,
        "status": submission.status,
    }


@router.post(
    "/evaluate/{submission_id}",
    response_model=PipelineOutput,
)
def evaluate_diagram(
    submission_id: str,
    db: Session = Depends(get_db),
):
    """Evaluate a student's uploaded biology diagram."""

    try:
        result = evaluate_submission(
            db=db,
            submission_id=submission_id,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while evaluating the submission.",
        ) from exc


@router.get(
    "/results/{submission_id}",
    response_model=PipelineOutput,
)
def get_evaluation_results(
    submission_id: str,
    db: Session = Depends(get_db),
):
    """Retrieve the latest saved evaluation result for a submission."""

    submission = (
        db.query(Submission)
        .filter(Submission.submission_id == submission_id)
        .first()
    )

    if submission is None:
        raise HTTPException(
            status_code=404,
            detail="Submission not found.",
        )

    evaluation = (
        db.query(EvaluationRecord)
        .filter(EvaluationRecord.submission_id == submission_id)
        .order_by(
            EvaluationRecord.created_at.desc(),
            EvaluationRecord.id.desc(),
        )
        .first()
    )

    if evaluation is None:
        raise HTTPException(
            status_code=404,
            detail="Evaluation results not found for this submission.",
        )

    feedback = _parse_json_field(evaluation.feedback, [])
    errors = _parse_json_field(evaluation.errors, [])
    scene_graph = _parse_json_field(evaluation.scene_graph, None)

    # Ensure feedback and errors always match the expected list format.
    if not isinstance(feedback, list):
        feedback = []

    if not isinstance(errors, list):
        errors = []

    result = EvaluationResult(
        submission_id=submission_id,
        status=evaluation.status,
        scene_graph=scene_graph,
        score=evaluation.score,
        feedback=feedback,
        errors=errors,
    )

    return PipelineOutput(
        submission_id=submission_id,
        result=result,
    )