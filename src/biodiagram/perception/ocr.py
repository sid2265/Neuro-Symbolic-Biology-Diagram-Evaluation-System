"""
BioDiagramAI OCR processor.

Uses EasyOCR to extract text from biology diagram labels.
Includes memory-conscious inference settings.
"""

from pathlib import Path
from typing import List, Optional

import argparse
import json

import cv2
import easyocr
import numpy as np

from biodiagram.perception.preprocessing import (
    load_image,
    preprocess_for_ocr,
)

from biodiagram.perception.schemas import (
    BoundingBox,
    OCRDetection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "ocr"
)


class OCRProcessor:
    """EasyOCR wrapper for diagram text extraction."""

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu=False,
        confidence_threshold=0.20,
        ocr_model_name="EasyOCR",
        mode="general",
        text_threshold=None,
        low_text=None,
        link_threshold=None,
        mag_ratio=1.0,
        min_box_size=6,
        overlap_threshold=0.80,
    ):

        self.languages = languages or ["en"]

        self.gpu = gpu

        self.confidence_threshold = float(
            confidence_threshold
        )

        self.ocr_model_name = ocr_model_name

        if mode not in ("general", "labels"):
            raise ValueError(
                "mode must be general or labels"
            )

        self.mode = mode

        self.text_threshold = float(
            text_threshold
            if text_threshold is not None
            else (
                0.60 if mode == "general"
                else 0.50
            )
        )

        self.low_text = float(
            low_text
            if low_text is not None
            else (
                0.30 if mode == "general"
                else 0.20
            )
        )

        self.link_threshold = float(
            link_threshold
            if link_threshold is not None
            else (
                0.40 if mode == "general"
                else 0.25
            )
        )

        self.mag_ratio = float(mag_ratio)

        self.min_box_size = int(min_box_size)

        self.overlap_threshold = float(
            overlap_threshold
        )

        print(
            "Initializing EasyOCR. "
            "CPU mode may require substantial RAM."
        )

        self.reader = easyocr.Reader(
            self.languages,
            gpu=self.gpu,
        )

    @staticmethod
    def _xyxy(poly):

        array = np.asarray(
            poly,
            dtype=np.float32,
        )

        if array.shape != (4, 2):
            return None

        if not np.isfinite(array).all():
            return None

        x1 = float(array[:, 0].min())
        y1 = float(array[:, 1].min())
        x2 = float(array[:, 0].max())
        y2 = float(array[:, 1].max())

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    @staticmethod
    def _iou(box_a, box_b):

        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])

        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        intersection = (
            max(0, x2 - x1)
            * max(0, y2 - y1)
        )

        area_a = (
            max(0, box_a[2] - box_a[0])
            * max(0, box_a[3] - box_a[1])
        )

        area_b = (
            max(0, box_b[2] - box_b[0])
            * max(0, box_b[3] - box_b[1])
        )

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def extract_text(
        self,
        image_path,
        suppress_lines=False,
        use_preprocessing=True,
    ):

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(path)

        original_image = load_image(str(path))

        original_height, original_width = (
            original_image.shape[:2]
        )

        if use_preprocessing:

            processed_image = preprocess_for_ocr(
                str(path),
                suppress_lines=suppress_lines,
            )

        else:

            processed_image = original_image

        processed_height, processed_width = (
            processed_image.shape[:2]
        )

        # Limit magnification to help control CPU memory usage.
        safe_mag_ratio = min(
            self.mag_ratio,
            1.25,
        )

        results = self.reader.readtext(
            processed_image,
            detail=1,
            paragraph=False,
            decoder="greedy",
            text_threshold=self.text_threshold,
            low_text=self.low_text,
            link_threshold=self.link_threshold,
            mag_ratio=safe_mag_ratio,
            min_size=self.min_box_size,
            batch_size=1,
            workers=0,
        )

        candidates = []

        for result in results:

            if len(result) < 3:
                continue

            box, text, raw_confidence = result

            try:
                confidence = float(raw_confidence)
            except (ValueError, TypeError):
                continue

            text = str(text).strip()

            coordinates = self._xyxy(box)

            if not text or coordinates is None:
                continue

            if not np.isfinite(confidence):
                continue

            if confidence < self.confidence_threshold:
                continue

            x1, y1, x2, y2 = coordinates

            if (
                x2 - x1 < self.min_box_size
                or y2 - y1 < self.min_box_size
            ):
                continue

            # Map coordinates back to original image.
            x1 = x1 * original_width / processed_width
            x2 = x2 * original_width / processed_width

            y1 = y1 * original_height / processed_height
            y2 = y2 * original_height / processed_height

            coordinates = (
                max(0, x1),
                max(0, y1),
                min(original_width, x2),
                min(original_height, y2),
            )

            candidates.append({
                "bbox": coordinates,
                "text": text,
                "confidence": confidence,
            })

        # Remove highly overlapping duplicate text regions.
        candidates.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        kept = []

        for candidate in candidates:

            duplicate = any(
                self._iou(
                    candidate["bbox"],
                    previous["bbox"],
                ) >= self.overlap_threshold
                for previous in kept
            )

            if not duplicate:
                kept.append(candidate)

        detections = []

        for index, candidate in enumerate(kept):

            x1, y1, x2, y2 = candidate["bbox"]

            detections.append(
                OCRDetection(
                    text_region_id=f"ocr_{index + 1}",
                    bbox=BoundingBox(
                        x_min=x1,
                        y_min=y1,
                        x_max=x2,
                        y_max=y2,
                    ),
                    recognized_text=candidate["text"],
                    confidence=float(
                        candidate["confidence"]
                    ),
                    language=self.languages[0],
                    ocr_model=self.ocr_model_name,
                )
            )

        return detections

    def save_visualization(
        self,
        image_path,
        detections,
        output_path,
    ):

        image = load_image(str(image_path))

        for detection in detections:

            bbox = detection.bbox

            x1, y1, x2, y2 = map(
                int,
                [
                    bbox.x_min,
                    bbox.y_min,
                    bbox.x_max,
                    bbox.y_max,
                ],
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            label = (
                f"{detection.recognized_text} "
                f"{detection.confidence:.2f}"
            )

            cv2.putText(
                image,
                label,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not cv2.imwrite(
            str(destination),
            image,
        ):
            raise IOError(
                f"Failed saving {destination}"
            )

    @staticmethod
    def save_json(
        detections,
        output_path,
    ):

        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                [
                    detection.model_dump()
                    for detection in detections
                ],
                file,
                indent=2,
                ensure_ascii=False,
            )


def main():

    parser = argparse.ArgumentParser(
        description="BioDiagramAI OCR"
    )

    parser.add_argument("image")

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
    )

    parser.add_argument(
        "--mode",
        choices=["general", "labels"],
        default="labels",
    )

    parser.add_argument(
        "--mag-ratio",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
    )

    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
    )

    args = parser.parse_args()

    processor = OCRProcessor(
        gpu=args.gpu,
        confidence_threshold=args.confidence,
        mode=args.mode,
        mag_ratio=args.mag_ratio,
    )

    detections = processor.extract_text(
        args.image,
        suppress_lines=args.suppress_lines,
        use_preprocessing=(
            not args.no_preprocessing
        ),
    )

    output_dir = Path(args.output)

    processor.save_json(
        detections,
        str(output_dir / "ocr_result.json"),
    )

    processor.save_visualization(
        args.image,
        detections,
        str(output_dir / "ocr_visualized.jpg"),
    )

    print(
        f"OCR complete: {len(detections)} regions"
    )


if __name__ == "__main__":
    main()