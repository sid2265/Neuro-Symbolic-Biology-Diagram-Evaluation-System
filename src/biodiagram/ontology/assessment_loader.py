"""Load, validate, and save teacher-created assessment configurations."""

import json
import math
from pathlib import Path


# Default location for teacher-created assessments.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ASSESSMENTS_PATH = (
    PROJECT_ROOT / "configs" / "assessments.json"
)


def validate_assessment(assessment_data):
    """
    Validate and normalize an assessment configuration.

    Required fields:
        assessment_id
        name
        rubric

    Each rubric criterion requires:
        criterion_id
        name
        max_marks

    Returns:
        Validated assessment dictionary.

    Raises:
        ValueError: If the configuration is invalid.
    """

    if not isinstance(assessment_data, dict):
        raise ValueError("Assessment must be a dictionary.")

    assessment_id = assessment_data.get("assessment_id")
    name = assessment_data.get("name")
    description = assessment_data.get("description", "")

    if not isinstance(assessment_id, str) or not assessment_id.strip():
        raise ValueError("Assessment ID is required.")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Assessment name is required.")

    if not isinstance(description, str):
        raise ValueError("Description must be a string.")

    rubric = assessment_data.get("rubric")

    if not isinstance(rubric, list) or not rubric:
        raise ValueError("At least one rubric criterion is required.")

    validated_rubric = []
    criterion_ids = set()
    total_marks = 0.0

    for criterion in rubric:

        if not isinstance(criterion, dict):
            raise ValueError("Each rubric criterion must be a dictionary.")

        criterion_id = criterion.get("criterion_id")
        criterion_name = criterion.get("name")
        criterion_description = criterion.get("description", "")
        max_marks = criterion.get("max_marks")

        if not isinstance(criterion_id, str) or not criterion_id.strip():
            raise ValueError("Every criterion needs a valid ID.")

        if criterion_id in criterion_ids:
            raise ValueError(
                f"Duplicate criterion ID: {criterion_id}"
            )

        criterion_ids.add(criterion_id)

        if not isinstance(criterion_name, str) or not criterion_name.strip():
            raise ValueError("Every criterion needs a name.")

        if not isinstance(criterion_description, str):
            raise ValueError(
                "Criterion description must be a string."
            )

        if (
            isinstance(max_marks, bool)
            or not isinstance(max_marks, (int, float))
            or not math.isfinite(max_marks)
            or max_marks <= 0
        ):
            raise ValueError(
                f"Invalid maximum marks for criterion {criterion_id}."
            )

        total_marks += max_marks

        validated_rubric.append({
            "criterion_id": criterion_id.strip(),
            "name": criterion_name.strip(),
            "description": criterion_description.strip(),
            "max_marks": max_marks,
        })

    supplied_total = assessment_data.get("total_marks", total_marks)

    if (
        isinstance(supplied_total, bool)
        or not isinstance(supplied_total, (int, float))
        or not math.isfinite(supplied_total)
        or supplied_total <= 0
    ):
        raise ValueError("Total marks must be a positive number.")

    if not math.isclose(
        supplied_total,
        total_marks,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "Total marks must equal the sum of rubric maximum marks."
        )

    return {
        "assessment_id": assessment_id.strip(),
        "name": name.strip(),
        "description": description.strip(),
        "total_marks": total_marks,
        "rubric": validated_rubric,
    }


def load_assessments(file_path=None):
    """
    Load all saved assessment configurations.

    Args:
        file_path: Optional custom JSON file path.

    Returns:
        List of validated assessment dictionaries.
        Returns an empty list if the file does not exist.
    """

    path = Path(file_path) if file_path else DEFAULT_ASSESSMENTS_PATH

    if not path.exists():
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid assessment JSON file: {error}"
        ) from error

    if isinstance(data, dict):
        data = data.get("assessments")

    if not isinstance(data, list):
        raise ValueError(
            "Assessment file must contain a list of assessments."
        )

    assessments = []
    assessment_ids = set()

    for item in data:
        assessment = validate_assessment(item)

        assessment_id = assessment["assessment_id"]

        if assessment_id in assessment_ids:
            raise ValueError(
                f"Duplicate assessment ID: {assessment_id}"
            )

        assessment_ids.add(assessment_id)
        assessments.append(assessment)

    return assessments


def get_assessment_by_id(assessment_id, file_path=None):
    """
    Retrieve a particular assessment using its ID.

    Returns:
        Assessment dictionary if found, otherwise None.
    """

    if not isinstance(assessment_id, str) or not assessment_id.strip():
        raise ValueError("A valid assessment ID is required.")

    assessments = load_assessments(file_path)

    for assessment in assessments:
        if assessment["assessment_id"] == assessment_id.strip():
            return assessment

    return None


def save_assessment(assessment_data, file_path=None):
    """
    Save a new assessment or update an existing assessment.

    If an assessment with the same ID exists, it is updated.
    Otherwise, a new assessment is added.

    Returns:
        The validated and saved assessment dictionary.
    """

    assessment = validate_assessment(assessment_data)

    path = Path(file_path) if file_path else DEFAULT_ASSESSMENTS_PATH

    assessments = load_assessments(path)

    updated = False

    for index, existing in enumerate(assessments):

        if existing["assessment_id"] == assessment["assessment_id"]:
            assessments[index] = assessment
            updated = True
            break

    if not updated:
        assessments.append(assessment)

    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file before replacing the original.
    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                {"assessments": assessments},
                file,
                indent=4,
                ensure_ascii=False,
            )

        temporary_path.replace(path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return assessment
