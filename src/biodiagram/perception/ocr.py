
"""
BioDiagramAI OCR processor using PaddleOCR PP-OCRv6.

Features:
- Full-image text detection and recognition
- Handwritten biology label recognition
- Bounding box conversion to original image coordinates
- Confidence threshold filtering
- Optional light preprocessing
- OCR visualization and JSON export

Existing API preserved:
    OCRProcessor(...)
    extract_text(...)
    save_visualization(...)
    save_json(...)

PaddleOCR 3.x backend.
"""

from __future__ import annotations

import argparse
import json
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np

from paddleocr import PaddleOCR

from biodiagram.perception.preprocessing import load_image
from biodiagram.perception.schemas import (
    BoundingBox,
    OCRDetection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class OCRProcessor:
    """PaddleOCR-based handwritten diagram text processor."""

    def __init__(
        self,
        languages=None,
        gpu=False,
        confidence_threshold=0.20,
        mode="labels",
        mag_ratio=1.0,
    ):
        """
        Initialize PaddleOCR.

        Existing EasyOCR-compatible arguments are retained.
        PaddleOCR 3.x does not use EasyOCR's mag_ratio setting,
        so mag_ratio is retained only for API compatibility.
        """

        self.languages = languages or ["en"]
        self.gpu = gpu
        self.confidence_threshold = float(confidence_threshold)
        self.mode = mode
        self.mag_ratio = mag_ratio

        self.ocr_model_name = "PaddleOCR PP-OCRv6"

        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "confidence_threshold must be between 0 and 1"
            )

        language = self.languages[0] if self.languages else "en"

        print("Initializing PaddleOCR PP-OCRv6...")

        self.reader = PaddleOCR(
            lang=language,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            engine="paddle",
        )

        print("PaddleOCR initialized.")

    # -----------------------------------------------------
    # RESULT PARSING
    # -----------------------------------------------------

    @staticmethod
    def _get_result_payload(result_item):
        """Extract the dictionary payload from PaddleOCR 3.x."""

        payload = getattr(result_item, "json", None)

        if callable(payload):
            payload = payload()

        if payload is None and hasattr(result_item, "to_dict"):
            try:
                payload = result_item.to_dict()
            except Exception:
                payload = None

        if isinstance(payload, dict) and "res" in payload:
            payload = payload["res"]

        if isinstance(payload, dict):
            return payload

        return {}

    @staticmethod
    def _polygon_to_bbox(
        polygon,
        image_width,
        image_height,
    ):
        """
        Convert polygon or rectangle coordinates into xyxy.

        PaddleOCR commonly returns quadrilateral points:
        [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]

        Also supports axis-aligned [x1,y1,x2,y2].
        """

        points = np.asarray(
            polygon,
            dtype=np.float32,
        )

        if points.ndim == 1 and points.size >= 4:
            x_min, y_min, x_max, y_max = points[:4]

        elif points.ndim == 2 and points.shape[1] >= 2:
            x_min = np.min(points[:, 0])
            y_min = np.min(points[:, 1])
            x_max = np.max(points[:, 0])
            y_max = np.max(points[:, 1])

        else:
            raise ValueError(
                f"Unsupported OCR polygon format: {points.shape}"
            )

        x_min = float(np.clip(x_min, 0, image_width - 1))
        y_min = float(np.clip(y_min, 0, image_height - 1))
        x_max = float(np.clip(x_max, 0, image_width))
        y_max = float(np.clip(y_max, 0, image_height))

        # Guarantee a valid positive-area box.
        if x_max <= x_min:
            x_max = min(image_width, x_min + 1)

        if y_max <= y_min:
            y_max = min(image_height, y_min + 1)

        return BoundingBox(
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
        )

    # -----------------------------------------------------
    # OCR
    # -----------------------------------------------------

    def extract_text(
        self,
        image_path,
        suppress_lines=False,
        use_preprocessing=True,
    ):
        """
        Run OCR on a complete biology diagram.

        Returns:
            list[OCRDetection]

        Note:
            Full original image is used by default.
            Light preprocessing can be enabled without resizing
            or geometric transformations.

            suppress_lines is retained for compatibility but
            is not applied by default because notebook-line
            removal can erase diagram arrows and handwriting.
        """

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        original_image = load_image(path)

        image_height, image_width = original_image.shape[:2]

        inference_path = str(path)
        temporary_path = None

        try:
            if use_preprocessing:
                # Mild contrast enhancement only.
                # No resizing, perspective correction,
                # thresholding, or line suppression.
                lab = cv2.cvtColor(
                    original_image,
                    cv2.COLOR_BGR2LAB,
                )

                l_channel, a_channel, b_channel = cv2.split(lab)

                clahe = cv2.createCLAHE(
                    clipLimit=1.5,
                    tileGridSize=(8, 8),
                )

                enhanced_l = clahe.apply(l_channel)

                enhanced_image = cv2.cvtColor(
                    cv2.merge(
                        (
                            enhanced_l,
                            a_channel,
                            b_channel,
                        )
                    ),
                    cv2.COLOR_LAB2BGR,
                )

                with tempfile.NamedTemporaryFile(
                    suffix=path.suffix or ".png",
                    delete=False,
                ) as temp_file:
                    temporary_path = temp_file.name

                if not cv2.imwrite(
                    temporary_path,
                    enhanced_image,
                ):
                    raise IOError(
                        "Failed to save temporary OCR image."
                    )

                inference_path = temporary_path

            start_time = time.perf_counter()

            raw_results = self.reader.predict(
                inference_path
            )

            processing_time = (
                time.perf_counter() - start_time
            )

            print(
                f"PaddleOCR completed in "
                f"{processing_time:.2f} seconds."
            )

            text_regions = []
            region_counter = 0

            for result_item in raw_results:

                payload = self._get_result_payload(
                    result_item
                )

                recognized_texts = payload.get(
                    "rec_texts",
                    [],
                ) or []

                confidence_scores = payload.get(
                    "rec_scores",
                    [],
                ) or []

                polygons = payload.get(
                    "rec_polys",
                    payload.get(
                        "dt_polys",
                        payload.get(
                            "rec_boxes",
                            [],
                        ),
                    ),
                ) or []

                for index, recognized_text in enumerate(
                    recognized_texts
                ):

                    recognized_text = str(
                        recognized_text
                    ).strip()

                    if not recognized_text:
                        continue

                    confidence = (
                        float(confidence_scores[index])
                        if index < len(confidence_scores)
                        else 0.0
                    )

                    if confidence < self.confidence_threshold:
                        continue

                    if index >= len(polygons):
                        continue

                    bbox = self._polygon_to_bbox(
                        polygons[index],
                        image_width,
                        image_height,
                    )

                    region_counter += 1

                    text_regions.append(
                        OCRDetection(
                            text_region_id=(
                                f"ocr_{region_counter}"
                            ),
                            bbox=bbox,
                            recognized_text=recognized_text,
                            confidence=confidence,
                            language="en",
                            ocr_model=self.ocr_model_name,
                        )
                    )

            print(
                f"OCR complete: "
                f"{len(text_regions)} text regions"
            )

            return text_regions

        finally:
            if temporary_path and Path(temporary_path).exists():
                try:
                    Path(temporary_path).unlink()
                except OSError:
                    pass

    # -----------------------------------------------------
    # VISUALIZATION
    # -----------------------------------------------------

    def save_visualization(
        self,
        image_path,
        text_regions,
        output_path,
    ):
        """Draw OCR boxes and recognized text on the original image."""

        image = load_image(image_path)

        for region in text_regions:

            bbox = region.bbox

            x1 = int(bbox.x_min)
            y1 = int(bbox.y_min)
            x2 = int(bbox.x_max)
            y2 = int(bbox.y_max)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            label = (
                f"{region.recognized_text} "
                f"({region.confidence:.2f})"
            )

            cv2.putText(
                image,
                label[:80],
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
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
                f"Failed to save visualization: {destination}"
            )

        print(
            f"Saved OCR visualization: {destination.resolve()}"
        )

    # -----------------------------------------------------
    # JSON EXPORT
    # -----------------------------------------------------

    @staticmethod
    def save_json(
        text_regions,
        output_path,
    ):
        """Save OCR detections in JSON format."""

        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = [
            region.model_dump()
            for region in text_regions
        ]

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"Saved OCR JSON: {destination.resolve()}"
        )


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="BioDiagramAI PaddleOCR processor"
    )

    parser.add_argument("image")

    parser.add_argument(
        "--mode",
        default="labels",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--mag-ratio",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
    )

    parser.add_argument(
        "--disable-preprocessing",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default="artifacts/ocr",
    )

    args = parser.parse_args()

    processor = OCRProcessor(
        languages=["en"],
        gpu=args.gpu,
        confidence_threshold=args.confidence,
        mode=args.mode,
        mag_ratio=args.mag_ratio,
    )

    results = processor.extract_text(
        args.image,
        suppress_lines=args.suppress_lines,
        use_preprocessing=(
            not args.disable_preprocessing
        ),
    )

    output_dir = Path(args.output)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    processor.save_visualization(
        args.image,
        results,
        output_dir / "ocr_visualization.png",
    )

    processor.save_json(
        results,
        output_dir / "ocr_results.json",
    )


if __name__ == "__main__":
    main()
