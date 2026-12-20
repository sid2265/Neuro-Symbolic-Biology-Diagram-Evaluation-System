
"""
Pydantic schemas for BioDiagramAI perception outputs.

The perception subsystem includes:
    - Object/entity detection
    - OCR text detection
    - OCR text recognition
    - Combined perception result

Coordinates use the format:
    [x_min, y_min, x_max, y_max]

Coordinates are absolute pixel values in the image being described.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class BoundingBox(BaseModel):
    """Bounding box coordinates for an image region."""

    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)
    x_max: float = Field(ge=0)
    y_max: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_box(self) -> "BoundingBox":
        if self.x_max <= self.x_min:
            raise ValueError(
                "x_max must be greater than x_min"
            )

        if self.y_max <= self.y_min:
            raise ValueError(
                "y_max must be greater than y_min"
            )

        return self

    def to_list(self) -> list[float]:
        """Return coordinates as [x_min, y_min, x_max, y_max]."""
        return [
            self.x_min,
            self.y_min,
            self.x_max,
            self.y_max,
        ]


class ImageMetadata(BaseModel):
    """Metadata describing an input image."""

    image_id: str
    filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    color_mode: Literal["BGR", "RGB", "GRAYSCALE"] = "BGR"
    source: str = "dataset"
    preprocessing_applied: bool = False


class EntityDetection(BaseModel):
    """Detection result for one biological entity or diagram object."""

    detection_id: str

    class_id: int = Field(ge=0)

    class_name: str

    bbox: BoundingBox

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    model_name: str = "unspecified"

    attributes: dict[str, str | int | float | bool] = Field(
        default_factory=dict
    )


class OCRDetection(BaseModel):
    """OCR result for a text region."""

    text_region_id: str

    bbox: BoundingBox

    recognized_text: str

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    language: str = "unknown"

    ocr_model: str = "unspecified"


class PerceptionResult(BaseModel):
    """Combined detector and OCR output for an image."""

    image: ImageMetadata

    detections: list[EntityDetection] = Field(
        default_factory=list
    )

    text_regions: list[OCRDetection] = Field(
        default_factory=list
    )

    processing_time_seconds: float = Field(
        ge=0.0,
        default=0.0,
    )

    detector_status: Literal[
        "not_run",
        "success",
        "failed",
    ] = "not_run"

    ocr_status: Literal[
        "not_run",
        "success",
        "failed",
    ] = "not_run"

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_detection_bounds(self) -> "PerceptionResult":
        image_width = self.image.width
        image_height = self.image.height

        all_boxes = [
            detection.bbox
            for detection in self.detections
        ]

        all_boxes.extend(
            text_region.bbox
            for text_region in self.text_regions
        )

        for box in all_boxes:
            if box.x_max > image_width:
                raise ValueError(
                    "Bounding box exceeds image width"
                )

            if box.y_max > image_height:
                raise ValueError(
                    "Bounding box exceeds image height"
                )

        return self


if __name__ == "__main__":
    # Small schema demonstration.
    sample = EntityDetection(
        detection_id="det_001",
        class_id=0,
        class_name="nucleus",
        bbox=BoundingBox(
            x_min=100,
            y_min=120,
            x_max=250,
            y_max=280,
        ),
        confidence=0.92,
        model_name="baseline_detector",
    )

    print(sample.model_dump_json(indent=2))
