"""API routes for image upload and backend health checks."""

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from biodiagram.backend.database import get_db
from biodiagram.backend.models import Submission

router = APIRouter(tags=["Backend"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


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
        raise HTTPException(status_code=400, detail="File extension does not match image.")

    if extension in {".jpg", ".jpeg"} and not is_jpeg:
        raise HTTPException(status_code=400, detail="File extension does not match image.")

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