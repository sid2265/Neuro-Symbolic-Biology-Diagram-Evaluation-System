
"""
BioDiagramAI Object Detector.

Configurable YOLO inference for biological diagrams.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Results


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate detector configuration."""
    path = resolve_path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Detector config not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config.get("model"), dict):
        raise ValueError(
            "Config requires a model section."
        )

    if not isinstance(config.get("inference"), dict):
        raise ValueError(
            "Config requires an inference section."
        )

    return config


class BiologyDetector:
    """YOLO-based detector for biological diagrams."""

    def __init__(
        self,
        config_path: str | Path = "models/detector_config.yaml",
    ):
        self.config = load_config(config_path)

        weights = self.config["model"].get("weights")

        if not weights:
            raise ValueError("Model weights are missing.")

        weight_path = Path(str(weights))

        if (
            weight_path.is_absolute()
            or weight_path.exists()
            or "/" in str(weights)
            or "\\" in str(weights)
        ):
            resolved = resolve_path(weights)

            if not resolved.exists():
                raise FileNotFoundError(
                    f"Model weights not found: {resolved}"
                )

            self.model = YOLO(str(resolved))
        else:
            # Allows Ultralytics model names such as yolov8n.pt
            self.model = YOLO(str(weights))

        self.inference_config = self.config["inference"]

        # YOLO class names may be a dictionary or list.
        configured_names = self.config.get("class_names")

        if configured_names:
            self.class_names = configured_names
        else:
            self.class_names = self.model.names

    def get_class_name(self, class_id: int) -> str:
        """Return the class name for a YOLO class ID."""
        names = self.class_names

        if isinstance(names, dict):
            return str(names.get(class_id, "unknown"))

        if isinstance(names, (list, tuple)):
            if 0 <= class_id < len(names):
                return str(names[class_id])

        return str(class_id)

    def predict(
        self,
        image_path: str | Path,
        confidence: float | None = None,
        iou: float | None = None,
        image_size: int | None = None,
        device: str | int | None = None,
    ) -> list[dict[str, Any]]:
        """Run YOLO inference and return detected objects."""

        path = resolve_path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        cfg = self.inference_config

        conf = float(
            confidence
            if confidence is not None
            else cfg.get("confidence_threshold", 0.25)
        )

        iou_value = float(
            iou
            if iou is not None
            else cfg.get("iou_threshold", 0.45)
        )

        imgsz = int(
            image_size
            if image_size is not None
            else cfg.get("image_size", 640)
        )

        if not 0 <= conf <= 1:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if not 0 <= iou_value <= 1:
            raise ValueError(
                "IoU must be between 0 and 1."
            )

        if imgsz < 32:
            raise ValueError(
                "Image size must be at least 32."
            )

        selected_device = (
            device
            if device is not None
            else cfg.get("device")
        )

        prediction_args: dict[str, Any] = {
            "source": str(path),
            "conf": conf,
            "iou": iou_value,
            "imgsz": imgsz,
            "verbose": False,
            "max_det": int(
                cfg.get("max_detections", 300)
            ),
        }

        if selected_device is not None:
            prediction_args["device"] = selected_device

        results = self.model.predict(**prediction_args)

        detections: list[dict[str, Any]] = []

        for result in results:

            if not isinstance(result, Results):
                continue

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())

                coordinates = [
                    float(value)
                    for value in box.xyxy[0].tolist()
                ]

                if not all(np.isfinite(coordinates)):
                    continue

                x1, y1, x2, y2 = coordinates

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "class_id": class_id,
                    "class_name": self.get_class_name(class_id),
                    "confidence": round(score, 4),
                    "bbox_xyxy": [
                        round(value, 2)
                        for value in coordinates
                    ],
                })

        return detections

    def save_annotated_image(
        self,
        image_path: str | Path,
        output_path: str | Path,
        confidence: float | None = None,
    ) -> Path:
        """Run YOLO and save an image with bounding boxes."""

        src = resolve_path(image_path)
        dst = resolve_path(output_path)

        if not src.exists():
            raise FileNotFoundError(
                f"Image not found: {src}"
            )

        dst.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args: dict[str, Any] = {
            "source": str(src),
            "conf": (
                confidence
                if confidence is not None
                else self.inference_config.get(
                    "confidence_threshold", 0.25
                )
            ),
            "iou": self.inference_config.get(
                "iou_threshold", 0.45
            ),
            "imgsz": self.inference_config.get(
                "image_size", 640
            ),
            "verbose": False,
        }

        device = self.inference_config.get("device")

        if device is not None:
            args["device"] = device

        results = self.model.predict(**args)

        result = next(
            (
                item
                for item in results
                if isinstance(item, Results)
            ),
            None,
        )

        if result is None or result.orig_img is None:
            raise RuntimeError(
                "YOLO returned no valid result."
            )

        annotated_image = result.plot()

        if not cv2.imwrite(
            str(dst),
            annotated_image,
        ):
            raise IOError(
                f"Could not save annotated image: {dst}"
            )

        return dst


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="BioDiagramAI YOLO detection"
    )

    parser.add_argument("image")

    parser.add_argument(
        "--config",
        default="models/detector_config.yaml",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    detector = BiologyDetector(args.config)

    detections = detector.predict(
        args.image,
        confidence=args.confidence,
        image_size=args.image_size,
    )

    print("\nDetection results:")

    for detection in detections:
        print(detection)

    if not detections:
        print("No objects detected.")

    if args.output:
        saved_path = detector.save_annotated_image(
            args.image,
            args.output,
            args.confidence,
        )

        print("Saved annotated image:", saved_path)


if __name__ == "__main__":
    main()
