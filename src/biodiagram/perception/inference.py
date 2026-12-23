
"""
BioDiagramAI Unified Perception Inference Pipeline.

Combines:
- Image loading and preprocessing
- YOLO object detection
- OCR text extraction
- Perception schema integration
- JSON result export
- Detection and OCR status tracking

File:
src/biodiagram/perception/inference.py
"""

from pathlib import Path
from typing import Optional, List
import argparse
import json
import time
import traceback

import cv2

from biodiagram.perception.detector import (
    BiologyDetector,
    resolve_path,
)

from biodiagram.perception.preprocessing import (
    load_image,
    preprocess_image,
)

from biodiagram.perception.ocr import (
    OCRProcessor,
)

from biodiagram.perception.schemas import (
    ImageMetadata,
    BoundingBox,
    EntityDetection,
    PerceptionResult,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "inference"


# ============================================================
# UNIFIED INFERENCE PIPELINE
# ============================================================

class DiagramInference:
    """
    Unified perception pipeline for biology diagrams.

    Combines object detection and OCR into a single
    PerceptionResult schema.

    Note:
    The current detector processes the original image to
    preserve original-coordinate bounding boxes.

    Preprocessing is executed independently for image
    validation and enhancement.
    """

    def __init__(
        self,
        detector_config: str = "models/detector_config.yaml",
        ocr_confidence: float = 0.25,
        gpu: bool = False,
    ) -> None:

        self.detector_config = detector_config
        self.ocr_confidence = float(ocr_confidence)
        self.gpu = gpu

        self.detector: Optional[BiologyDetector] = None
        self.ocr_processor: Optional[OCRProcessor] = None

        self.initialization_warnings: List[str] = []

        # ----------------------------------------------------
        # Initialize object detector
        # ----------------------------------------------------

        try:
            self.detector = BiologyDetector(
                config_path=detector_config,
            )

            print("Biology detector initialized.")

        except Exception as exc:

            warning = (
                f"Detector initialization failed: {exc}"
            )

            self.initialization_warnings.append(warning)

            print(warning)

        # ----------------------------------------------------
        # Initialize OCR processor
        # ----------------------------------------------------

        try:
            self.ocr_processor = OCRProcessor(
                languages=["en"],
                gpu=self.gpu,
                confidence_threshold=self.ocr_confidence,
            )

            print("OCR processor initialized.")

        except Exception as exc:

            warning = (
                f"OCR initialization failed: {exc}"
            )

            self.initialization_warnings.append(warning)

            print(warning)

    # ========================================================
    # IMAGE METADATA
    # ========================================================

    @staticmethod
    def create_image_metadata(
        image_path: str,
        image,
        preprocessing_applied: bool = False,
    ) -> ImageMetadata:
        """
        Create image metadata from an image.
        """

        path = Path(image_path)

        height, width = image.shape[:2]

        return ImageMetadata(
            image_id=path.stem,
            filename=path.name,
            width=int(width),
            height=int(height),
            color_mode="BGR",
            source="user_upload",
            preprocessing_applied=preprocessing_applied,
        )

    # ========================================================
    # OBJECT DETECTION
    # ========================================================

    def run_detector(
        self,
        image_path: str,
        confidence: Optional[float] = None,
    ) -> List[EntityDetection]:
        """
        Execute YOLO detection and convert results
        into EntityDetection schema objects.
        """

        if self.detector is None:
            raise RuntimeError(
                "Detector is not initialized."
            )

        raw_detections = self.detector.predict(
            image_path=str(image_path),
            confidence=confidence,
        )

        detections: List[EntityDetection] = []

        for index, detection in enumerate(raw_detections):

            bbox_values = detection["bbox_xyxy"]

            entity = EntityDetection(
                detection_id=f"det_{index + 1}",
                class_id=int(detection["class_id"]),
                class_name=str(detection["class_name"]),
                bbox=BoundingBox(
                    x_min=float(bbox_values[0]),
                    y_min=float(bbox_values[1]),
                    x_max=float(bbox_values[2]),
                    y_max=float(bbox_values[3]),
                ),
                confidence=float(detection["confidence"]),
                model_name="YOLO",
                attributes={},
            )

            detections.append(entity)

        return detections

    # ========================================================
    # OCR
    # ========================================================

    def run_ocr(
        self,
        image_path: str,
        suppress_lines: bool = False,
    ):
        """
        Execute OCR and return OCRDetection objects.
        """

        if self.ocr_processor is None:
            raise RuntimeError(
                "OCR processor is not initialized."
            )

        return self.ocr_processor.extract_text(
            image_path=str(image_path),
            suppress_lines=suppress_lines,
        )

    # ========================================================
    # MAIN INFERENCE
    # ========================================================

    def run(
        self,
        image_path: str,
        detector_confidence: Optional[float] = None,
        suppress_lines: bool = False,
        enable_preprocessing: bool = True,
    ) -> PerceptionResult:
        """
        Run unified perception on a biology diagram.

        Args:
            image_path:
                Input diagram image.

            detector_confidence:
                Optional YOLO confidence threshold.

            suppress_lines:
                Enable notebook line suppression for OCR.

            enable_preprocessing:
                Run preprocessing before perception.

        Returns:
            PerceptionResult object.
        """

        input_path = Path(image_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Input image not found: {input_path}"
            )

        start_time = time.time()

        warnings = list(self.initialization_warnings)

        # ----------------------------------------------------
        # Load original image
        # ----------------------------------------------------

        original_image = load_image(str(input_path))

        image_metadata = self.create_image_metadata(
            image_path=str(input_path),
            image=original_image,
            preprocessing_applied=False,
        )

        # ----------------------------------------------------
        # Preprocessing
        # ----------------------------------------------------

        preprocessing_success = False

        if enable_preprocessing:

            try:

                processed_image = preprocess_image(
                    image_path=str(input_path),
                    rotation_angle=0.0,
                    max_width=1280,
                    max_height=1280,
                    apply_perspective=False,
                    apply_denoising=True,
                    apply_normalization=False,
                    apply_contrast_enhancement=True,
                )

                if processed_image is None:
                    warnings.append(
                        "Preprocessing returned an empty image."
                    )

                else:

                    preprocessing_success = True

                    print(
                        "Image preprocessing completed successfully."
                    )

            except Exception as exc:

                warnings.append(
                    f"Preprocessing failed: {exc}"
                )

                print(
                    f"Preprocessing warning: {exc}"
                )

        image_metadata.preprocessing_applied = (
            preprocessing_success
        )

        # ----------------------------------------------------
        # Object detection
        # ----------------------------------------------------

        entity_detections = []

        detector_status = "not_run"

        try:

            if self.detector is not None:

                entity_detections = self.run_detector(
                    image_path=str(input_path),
                    confidence=detector_confidence,
                )

                detector_status = "success"

                print(
                    f"Object detections: {len(entity_detections)}"
                )

            else:

                detector_status = "failed"

                warnings.append(
                    "Object detector is unavailable."
                )

        except Exception as exc:

            detector_status = "failed"

            warnings.append(
                f"Detector inference failed: {exc}"
            )

            print(
                f"Detector error: {exc}"
            )

        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        text_regions = []

        ocr_status = "not_run"

        try:

            if self.ocr_processor is not None:

                text_regions = self.run_ocr(
                    image_path=str(input_path),
                    suppress_lines=suppress_lines,
                )

                ocr_status = "success"

                print(
                    f"OCR text regions: {len(text_regions)}"
                )

            else:

                ocr_status = "failed"

                warnings.append(
                    "OCR processor is unavailable."
                )

        except Exception as exc:

            ocr_status = "failed"

            warnings.append(
                f"OCR inference failed: {exc}"
            )

            print(
                f"OCR error: {exc}"
            )

        # ----------------------------------------------------
        # Processing time
        # ----------------------------------------------------

        processing_time = time.time() - start_time

        # ----------------------------------------------------
        # Construct final perception result
        # ----------------------------------------------------

        result = PerceptionResult(
            image=image_metadata,
            detections=entity_detections,
            text_regions=text_regions,
            processing_time_seconds=float(processing_time),
            detector_status=detector_status,
            ocr_status=ocr_status,
            warnings=warnings,
        )

        print("\nInference completed.")
        print(f"Detector status: {detector_status}")
        print(f"OCR status: {ocr_status}")
        print(f"Processing time: {processing_time:.2f} seconds")

        return result

    # ========================================================
    # JSON EXPORT
    # ========================================================

    @staticmethod
    def save_result(
        result: PerceptionResult,
        output_path: str,
    ) -> None:
        """
        Save unified perception result as JSON.
        """

        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result_data = result.model_dump()

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result_data,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"Perception result saved to: {destination}"
        )


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="BioDiagramAI unified perception inference"
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to input diagram image",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="models/detector_config.yaml",
        help="YOLO detector configuration path",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(
            DEFAULT_OUTPUT_DIR / "perception_result.json"
        ),
        help="Output JSON path",
    )

    parser.add_argument(
        "--ocr-confidence",
        type=float,
        default=0.25,
        help="Minimum OCR confidence",
    )

    parser.add_argument(
        "--detector-confidence",
        type=float,
        default=None,
        help="Optional detector confidence threshold",
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable GPU for OCR",
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
        help="Suppress notebook lines during OCR",
    )

    parser.add_argument(
        "--disable-preprocessing",
        action="store_true",
        help="Disable image preprocessing",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Initialize pipeline
    # --------------------------------------------------------

    pipeline = DiagramInference(
        detector_config=args.config,
        ocr_confidence=args.ocr_confidence,
        gpu=args.gpu,
    )

    # --------------------------------------------------------
    # Run inference
    # --------------------------------------------------------

    result = pipeline.run(
        image_path=args.image,
        detector_confidence=args.detector_confidence,
        suppress_lines=args.suppress_lines,
        enable_preprocessing=not args.disable_preprocessing,
    )

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    pipeline.save_result(
        result=result,
        output_path=args.output,
    )

    print("\nBioDiagramAI perception pipeline completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
