
"""
BioDiagramAI OCR Module

Extracts handwritten text and biological labels from diagram images
using EasyOCR.

Features:
- Optional image preprocessing
- Tunable EasyOCR text detection
- General and label-focused OCR modes
- Confidence filtering
- Bounding box validation
- Duplicate and overlapping box suppression
- Original image coordinate mapping for resize-only preprocessing
- OCR visualization
- JSON export
- Integration with BioDiagramAI perception schemas
"""

from pathlib import Path
from typing import List, Optional, Tuple
import argparse
import json
import time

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


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "ocr"


# ============================================================
# OCR PROCESSOR
# ============================================================

class OCRProcessor:
    """
    OCR processor for handwritten biology diagrams.

    Supports:
    - General text extraction
    - Label-focused text extraction
    - Detection parameter tuning
    - Duplicate bounding box suppression
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: bool = False,
        confidence_threshold: float = 0.25,
        ocr_model_name: str = "EasyOCR",
        mode: str = "general",
        text_threshold: Optional[float] = None,
        low_text: Optional[float] = None,
        link_threshold: Optional[float] = None,
        mag_ratio: Optional[float] = None,
        min_box_size: Optional[int] = None,
        overlap_threshold: float = 0.75,
    ) -> None:

        if languages is None:
            languages = ["en"]

        if mode not in ("general", "labels"):
            raise ValueError(
                "mode must be either 'general' or 'labels'"
            )

        self.languages = languages
        self.gpu = gpu
        self.confidence_threshold = float(confidence_threshold)
        self.ocr_model_name = ocr_model_name
        self.mode = mode

        # ----------------------------------------------------
        # OCR parameter presets
        # ----------------------------------------------------

        if mode == "general":
            self.text_threshold = (
                0.65 if text_threshold is None else text_threshold
            )
            self.low_text = (
                0.30 if low_text is None else low_text
            )
            self.link_threshold = (
                0.35 if link_threshold is None else link_threshold
            )
            self.mag_ratio = (
                1.5 if mag_ratio is None else mag_ratio
            )
            self.min_box_size = (
                8 if min_box_size is None else min_box_size
            )

        else:
            # More sensitive settings for small diagram labels.
            self.text_threshold = (
                0.55 if text_threshold is None else text_threshold
            )
            self.low_text = (
                0.20 if low_text is None else low_text
            )
            self.link_threshold = (
                0.25 if link_threshold is None else link_threshold
            )
            self.mag_ratio = (
                2.0 if mag_ratio is None else mag_ratio
            )
            self.min_box_size = (
                5 if min_box_size is None else min_box_size
            )

        self.overlap_threshold = float(overlap_threshold)

        print("Initializing EasyOCR...")

        self.reader = easyocr.Reader(
            self.languages,
            gpu=self.gpu,
        )

        print("EasyOCR initialized successfully.")

        print(f"OCR mode: {self.mode}")
        print(f"Confidence threshold: {self.confidence_threshold}")
        print(f"Text threshold: {self.text_threshold}")
        print(f"Low text: {self.low_text}")
        print(f"Link threshold: {self.link_threshold}")
        print(f"Magnification ratio: {self.mag_ratio}")

    # ========================================================
    # BOX UTILITIES
    # ========================================================

    @staticmethod
    def _bbox_to_xyxy(
        raw_bbox,
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Convert EasyOCR polygon coordinates into XYXY format.
        """

        try:
            points = np.asarray(
                raw_bbox,
                dtype=np.float32,
            )
        except (TypeError, ValueError):
            return None

        if points.shape != (4, 2):
            return None

        if not np.all(np.isfinite(points)):
            return None

        x_min = float(np.min(points[:, 0]))
        y_min = float(np.min(points[:, 1]))
        x_max = float(np.max(points[:, 0]))
        y_max = float(np.max(points[:, 1]))

        if x_max <= x_min or y_max <= y_min:
            return None

        return x_min, y_min, x_max, y_max

    @staticmethod
    def _intersection_over_union(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        """
        Calculate IoU between two XYXY boxes.
        """

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)

        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection_width = max(0.0, ix2 - ix1)
        intersection_height = max(0.0, iy2 - iy1)

        intersection_area = (
            intersection_width * intersection_height
        )

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        union_area = area_a + area_b - intersection_area

        if union_area <= 0:
            return 0.0

        return intersection_area / union_area

    def _remove_duplicate_boxes(
        self,
        candidates: list,
    ) -> list:
        """
        Remove highly overlapping duplicate OCR detections.

        Candidates are sorted by confidence. Higher confidence
        detections are retained first.

        This does not merge adjacent word boxes.
        """

        candidates.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        retained = []

        for candidate in candidates:

            current_box = candidate["bbox"]

            duplicate = False

            for existing in retained:

                existing_box = existing["bbox"]

                iou = self._intersection_over_union(
                    current_box,
                    existing_box,
                )

                if iou >= self.overlap_threshold:
                    duplicate = True
                    break

            if not duplicate:
                retained.append(candidate)

        return retained

    # ========================================================
    # TEXT EXTRACTION
    # ========================================================

    def extract_text(
        self,
        image_path: str,
        suppress_lines: bool = False,
        use_preprocessing: bool = True,
    ) -> List[OCRDetection]:
        """
        Extract text from a diagram image.

        Args:
            image_path:
                Input image path.

            suppress_lines:
                Suppress notebook lines during preprocessing.

            use_preprocessing:
                Use preprocess_for_ocr when True.
                Use the original image when False.

        Returns:
            List of OCRDetection objects.
        """

        input_path = Path(image_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Image not found: {input_path}"
            )

        start_time = time.time()

        # ----------------------------------------------------
        # Load original image
        # ----------------------------------------------------

        original_image = load_image(
            str(input_path)
        )

        original_height, original_width = (
            original_image.shape[:2]
        )

        # ----------------------------------------------------
        # Preprocess image
        # ----------------------------------------------------

        if use_preprocessing:

            processed_image = preprocess_for_ocr(
                str(input_path),
                suppress_lines=suppress_lines,
            )

        else:

            processed_image = original_image.copy()

        if processed_image is None:
            raise ValueError(
                "OCR preprocessing returned an empty image."
            )

        processed_height, processed_width = (
            processed_image.shape[:2]
        )

        if processed_width <= 0 or processed_height <= 0:
            raise ValueError(
                "Invalid dimensions in OCR image."
            )

        # Coordinate scaling assumes only resizing.
        scale_x = original_width / processed_width
        scale_y = original_height / processed_height

        # ----------------------------------------------------
        # Run EasyOCR
        # ----------------------------------------------------

        print("Running EasyOCR...")

        results = self.reader.readtext(
            processed_image,
            detail=1,
            paragraph=False,
            decoder="greedy",
            text_threshold=self.text_threshold,
            low_text=self.low_text,
            link_threshold=self.link_threshold,
            mag_ratio=self.mag_ratio,
            min_size=self.min_box_size,
        )

        candidates = []

        # ----------------------------------------------------
        # Process OCR results
        # ----------------------------------------------------

        for index, result in enumerate(results):

            if len(result) < 3:
                continue

            raw_bbox, recognized_text, raw_confidence = result

            # ------------------------------------------------
            # Validate confidence
            # ------------------------------------------------

            try:
                confidence = float(raw_confidence)
            except (TypeError, ValueError):
                continue

            if not np.isfinite(confidence):
                continue

            if confidence < self.confidence_threshold:
                continue

            recognized_text = str(
                recognized_text
            ).strip()

            if not recognized_text:
                continue

            # ------------------------------------------------
            # Convert bounding box
            # ------------------------------------------------

            bbox = self._bbox_to_xyxy(
                raw_bbox
            )

            if bbox is None:
                continue

            x_min, y_min, x_max, y_max = bbox

            box_width = x_max - x_min
            box_height = y_max - y_min

            if box_width < self.min_box_size:
                continue

            if box_height < self.min_box_size:
                continue

            # ------------------------------------------------
            # Map to original image coordinates
            # ------------------------------------------------

            x_min *= scale_x
            x_max *= scale_x

            y_min *= scale_y
            y_max *= scale_y

            # Clamp to image boundaries
            x_min = max(
                0.0,
                min(x_min, float(original_width - 1)),
            )

            x_max = max(
                0.0,
                min(x_max, float(original_width - 1)),
            )

            y_min = max(
                0.0,
                min(y_min, float(original_height - 1)),
            )

            y_max = max(
                0.0,
                min(y_max, float(original_height - 1)),
            )

            if x_max <= x_min or y_max <= y_min:
                continue

            candidates.append(
                {
                    "bbox": (
                        x_min,
                        y_min,
                        x_max,
                        y_max,
                    ),
                    "text": recognized_text,
                    "confidence": confidence,
                    "original_index": index,
                }
            )

        # ----------------------------------------------------
        # Remove duplicate detections
        # ----------------------------------------------------

        candidates = self._remove_duplicate_boxes(
            candidates
        )

        # ----------------------------------------------------
        # Create schema objects
        # ----------------------------------------------------

        detections: List[OCRDetection] = []

        for index, candidate in enumerate(candidates):

            x_min, y_min, x_max, y_max = (
                candidate["bbox"]
            )

            detection = OCRDetection(
                text_region_id=f"ocr_{index + 1}",
                bbox=BoundingBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                ),
                recognized_text=candidate["text"],
                confidence=float(candidate["confidence"]),
                language=self.languages[0],
                ocr_model=self.ocr_model_name,
            )

            detections.append(detection)

        elapsed_time = time.time() - start_time

        print(
            f"OCR completed in {elapsed_time:.2f} seconds."
        )

        print(
            f"Raw OCR detections: {len(results)}"
        )

        print(
            f"Final text regions: {len(detections)}"
        )

        return detections

    # ========================================================
    # VISUALIZATION
    # ========================================================

    def save_visualization(
        self,
        image_path: str,
        detections: List[OCRDetection],
        output_path: str,
    ) -> None:
        """
        Draw OCR bounding boxes and text on the original image.
        """

        input_path = Path(image_path)
        destination = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Image not found: {input_path}"
            )

        image = load_image(
            str(input_path)
        )

        for detection in detections:

            bbox = detection.bbox

            x_min = int(bbox.x_min)
            y_min = int(bbox.y_min)

            x_max = int(bbox.x_max)
            y_max = int(bbox.y_max)

            text = detection.recognized_text
            confidence = float(detection.confidence)

            label = f"{text} ({confidence:.2f})"

            # Bounding box
            cv2.rectangle(
                image,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2,
            )

            # Draw label background to improve visibility
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness,
                )
            )

            label_y = max(
                text_height + 5,
                y_min - 5,
            )

            cv2.rectangle(
                image,
                (
                    x_min,
                    label_y - text_height - 5,
                ),
                (
                    x_min + text_width + 4,
                    label_y + baseline,
                ),
                (255, 255, 255),
                -1,
            )

            cv2.putText(
                image,
                label,
                (x_min + 2, label_y),
                font,
                font_scale,
                (0, 0, 255),
                thickness,
                cv2.LINE_AA,
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success = cv2.imwrite(
            str(destination),
            image,
        )

        if not success:
            raise IOError(
                f"Could not save visualization: {destination}"
            )

        print(
            f"OCR visualization saved to: {destination}"
        )

    # ========================================================
    # JSON EXPORT
    # ========================================================

    @staticmethod
    def save_json(
        detections: List[OCRDetection],
        output_path: str,
    ) -> None:
        """
        Save OCR detections as JSON.
        """

        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = [
            detection.model_dump()
            for detection in detections
        ]

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"OCR JSON saved to: {destination}"
        )


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="BioDiagramAI OCR processing"
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to input diagram image",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.20,
        help="Minimum OCR confidence threshold",
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable GPU processing",
    )

    parser.add_argument(
        "--mode",
        choices=["general", "labels"],
        default="general",
        help="OCR mode: general text or small diagram labels",
    )

    parser.add_argument(
        "--text-threshold",
        type=float,
        default=None,
        help="EasyOCR text detection threshold",
    )

    parser.add_argument(
        "--low-text",
        type=float,
        default=None,
        help="EasyOCR low text threshold",
    )

    parser.add_argument(
        "--link-threshold",
        type=float,
        default=None,
        help="EasyOCR text linking threshold",
    )

    parser.add_argument(
        "--mag-ratio",
        type=float,
        default=None,
        help="EasyOCR magnification ratio",
    )

    parser.add_argument(
        "--min-box-size",
        type=int,
        default=None,
        help="Minimum OCR text box size",
    )

    parser.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.75,
        help="IoU threshold for removing duplicate boxes",
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
        help="Suppress notebook lines during preprocessing",
    )

    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
        help="Run OCR directly on the original image",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Initialize OCR processor
    # --------------------------------------------------------

    processor = OCRProcessor(
        languages=["en"],
        gpu=args.gpu,
        confidence_threshold=args.confidence,
        mode=args.mode,
        text_threshold=args.text_threshold,
        low_text=args.low_text,
        link_threshold=args.link_threshold,
        mag_ratio=args.mag_ratio,
        min_box_size=args.min_box_size,
        overlap_threshold=args.overlap_threshold,
    )

    # --------------------------------------------------------
    # Extract text
    # --------------------------------------------------------

    detections = processor.extract_text(
        image_path=args.image,
        suppress_lines=args.suppress_lines,
        use_preprocessing=not args.no_preprocessing,
    )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    output_dir = Path(args.output)

    json_path = output_dir / "ocr_result.json"

    visualization_path = (
        output_dir / "ocr_visualized.jpg"
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    processor.save_json(
        detections,
        str(json_path),
    )

    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    processor.save_visualization(
        image_path=args.image,
        detections=detections,
        output_path=str(visualization_path),
    )

    print("\nOCR processing completed successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
