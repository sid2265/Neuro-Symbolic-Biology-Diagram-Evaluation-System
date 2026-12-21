
"""
BioDiagramAI Object Detector.

Loads a YOLO detector, performs inference on biology diagram images,
and returns detected objects with bounding boxes, class IDs, and
confidence scores.

The model weights and inference settings are configurable.

Run:
    python src/biodiagram/perception/detector.py image.jpg

Run with custom config:
    python src/biodiagram/perception/detector.py image.jpg \
        --config models/detector_config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import yaml

from ultralytics import YOLO
from ultralytics.engine.results import Boxes, Results


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load detector configuration from YAML."""

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Detector config not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if "model" not in config:
        raise ValueError(
            "Config must contain a 'model' section."
        )

    if "inference" not in config:
        raise ValueError(
            "Config must contain an 'inference' section."
        )

    return config


def resolve_path(path: str | Path) -> Path:
    """Resolve a model or image path relative to project root."""

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


class BiologyDetector:
    """YOLO-based object detector for biological diagrams."""

    def __init__(
        self,
        config_path: str | Path = "models/detector_config.yaml",
    ):
        self.config = load_config(config_path)

        weights = self.config["model"].get("weights")

        if not weights:
            raise ValueError(
                "Model weights path is missing in detector config."
            )

        # Allow Ultralytics to download standard pretrained weights.
        if Path(weights).name == weights:
            self.model = YOLO(weights)
        else:
            weights_path = resolve_path(weights)
            self.model = YOLO(str(weights_path))

        self.inference_config = self.config["inference"]

        self.class_names = self.config.get("class_names")

        if self.class_names is None:
            self.class_names = self.model.names

    def get_class_name(self, class_id: int) -> str:
        """Return class name safely for dictionary or list mappings."""

        if isinstance(self.class_names, dict):
            return str(
                self.class_names.get(class_id, class_id)
            )

        if isinstance(self.class_names, list):
            if 0 <= class_id < len(self.class_names):
                return str(self.class_names[class_id])

        return str(class_id)

    def predict(
        self,
        image_path: str | Path,
        confidence: float | None = None,
        iou: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Detect objects in an input image.

        Returns:
            List containing class_id, class_name, confidence,
            and bbox_xyxy for every detection.
        """

        image_path = resolve_path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Input image not found: {image_path}"
            )

        if confidence is None:
            confidence = self.inference_config.get(
                "confidence_threshold", 0.25
            )

        if iou is None:
            iou = self.inference_config.get(
                "iou_threshold", 0.45
            )

        image_size = self.inference_config.get(
            "image_size", 640
        )

        device = self.inference_config.get("device")

        prediction_args: dict[str, Any] = {
            "source": str(image_path),
            "conf": confidence,
            "iou": iou,
            "imgsz": image_size,
            "verbose": False,
        }

        if device is not None:
            prediction_args["device"] = device

        results = self.model.predict(**prediction_args)

        detections: list[dict[str, Any]] = []

        for result in results:

            # Narrow the Ultralytics union return type.
            if not isinstance(result, Results):
                continue

            boxes: Boxes | None = result.boxes

            if boxes is None or len(boxes) == 0:
                continue

            for index in range(len(boxes)):

                class_id = int(
                    boxes.cls[index].item()
                )

                score = float(
                    boxes.conf[index].item()
                )

                coordinates = boxes.xyxy[index].tolist()

                x1, y1, x2, y2 = coordinates

                class_name = self.get_class_name(
                    class_id
                )

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(score, 4),
                        "bbox_xyxy": [
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2),
                        ],
                    }
                )

        return detections

    def save_annotated_image(
        self,
        image_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        """Save an image with detected boxes and labels."""

        image_path = resolve_path(image_path)
        output_path = resolve_path(output_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Input image not found: {image_path}"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        results = self.model.predict(
            source=str(image_path),
            conf=self.inference_config.get(
                "confidence_threshold", 0.25
            ),
            imgsz=self.inference_config.get(
                "image_size", 640
            ),
            verbose=False,
        )

        annotated_image = None

        for result in results:
            if isinstance(result, Results):
                annotated_image = result.plot()
                break

        if annotated_image is None:
            raise RuntimeError(
                "YOLO returned no valid prediction results."
            )

        success = cv2.imwrite(
            str(output_path),
            annotated_image,
        )

        if not success:
            raise RuntimeError(
                f"Could not save annotated image: {output_path}"
            )

        return output_path


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Run BioDiagramAI YOLO object detection."
    )

    parser.add_argument(
        "image",
        type=str,
        help="Input image path.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="models/detector_config.yaml",
        help="Detector YAML configuration path.",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Optional confidence threshold override.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path for saving annotated image.",
    )

    args = parser.parse_args()

    detector = BiologyDetector(
        config_path=args.config
    )

    detections = detector.predict(
        image_path=args.image,
        confidence=args.confidence,
    )

    print("\nDetection results:")

    if not detections:
        print("No objects detected.")

    for detection in detections:
        print(detection)

    if args.output:
        saved_path = detector.save_annotated_image(
            image_path=args.image,
            output_path=args.output,
        )

        print(
            f"\nAnnotated image saved to: {saved_path}"
        )


if __name__ == "__main__":
    main()
