"""
BioDiagramAI unified perception pipeline.

Runs object detection and OCR and combines their results
into a PerceptionResult object.
"""

from pathlib import Path
import argparse
import json
import time

from biodiagram.perception.detector import (
    BiologyDetector,
    resolve_path,
)

from biodiagram.perception.preprocessing import (
    load_image,
    preprocess_image,
)

from biodiagram.perception.ocr import OCRProcessor

from biodiagram.perception.schemas import (
    ImageMetadata,
    BoundingBox,
    EntityDetection,
    PerceptionResult,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "inference"
)


class DiagramInference:
    """Combined YOLO and OCR inference."""

    def __init__(
        self,
        detector_config="models/detector_config.yaml",
        ocr_confidence=0.20,
        gpu=False,
        run_detector=True,
        run_ocr=True,
    ):

        self.detector_config = detector_config

        self.ocr_confidence = float(ocr_confidence)

        self.gpu = gpu

        self.detector = (
            BiologyDetector(detector_config)
            if run_detector
            else None
        )

        self.ocr_processor = (
            OCRProcessor(
                languages=["en"],
                gpu=gpu,
                confidence_threshold=self.ocr_confidence,
                mode="labels",
                mag_ratio=1.0,
            )
            if run_ocr
            else None
        )

    @staticmethod
    def create_image_metadata(
        image_path,
        image,
        preprocessing_applied=False,
    ):

        height, width = image.shape[:2]

        return ImageMetadata(
            image_id=Path(image_path).stem,
            filename=Path(image_path).name,
            width=width,
            height=height,
            color_mode="BGR",
            preprocessing_applied=preprocessing_applied,
        )

    def run(
        self,
        image_path,
        detector_confidence=None,
        suppress_lines=False,
        apply_preprocessing=True,
    ):

        path = resolve_path(image_path)

        if not path.exists():
            raise FileNotFoundError(path)

        start_time = time.time()

        original_image = load_image(str(path))

        warnings = []
        entities = []
        text_regions = []

        detector_status = "not_run"
        ocr_status = "not_run"

        # Keep YOLO on the original image so boxes match its coordinates.
        # Preprocessing is used for validation here.
        if apply_preprocessing:
            try:
                preprocess_image(str(path))
            except Exception as exc:
                warnings.append(
                    f"Preprocessing check failed: {exc}"
                )

        if self.detector:

            try:
                raw_detections = self.detector.predict(
                    path,
                    confidence=detector_confidence,
                )

                for index, item in enumerate(raw_detections):

                    x1, y1, x2, y2 = item["bbox_xyxy"]

                    entities.append(
                        EntityDetection(
                            detection_id=f"det_{index + 1}",
                            class_id=item["class_id"],
                            class_name=item["class_name"],
                            bbox=BoundingBox(
                                x_min=x1,
                                y_min=y1,
                                x_max=x2,
                                y_max=y2,
                            ),
                            confidence=item["confidence"],
                            model_name="YOLO",
                        )
                    )

                detector_status = "success"

                if not raw_detections:
                    warnings.append(
                        "Detector returned zero detections."
                    )

            except Exception as exc:
                detector_status = "failed"

                warnings.append(
                    f"Detector failed: {exc}"
                )

        if self.ocr_processor:

            try:
                text_regions = (
                    self.ocr_processor.extract_text(
                        str(path),
                        suppress_lines=suppress_lines,
                        use_preprocessing=apply_preprocessing,
                    )
                )

                ocr_status = "success"

                if not text_regions:
                    warnings.append(
                        "OCR returned zero text regions."
                    )

            except Exception as exc:
                ocr_status = "failed"

                warnings.append(
                    f"OCR failed: {exc}"
                )

        result = PerceptionResult(
            image=self.create_image_metadata(
                str(path),
                original_image,
                apply_preprocessing,
            ),
            detections=entities,
            text_regions=text_regions,
            processing_time_seconds=float(
                time.time() - start_time
            ),
            detector_status=detector_status,
            ocr_status=ocr_status,
            warnings=warnings,
        )

        return result

    @staticmethod
    def save_result(result, output_path):

        destination = resolve_path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result.model_dump(),
                file,
                indent=2,
                ensure_ascii=False,
            )


def main():

    parser = argparse.ArgumentParser(
        description="BioDiagramAI perception inference"
    )

    parser.add_argument("image")

    parser.add_argument(
        "--config",
        default="models/detector_config.yaml",
    )

    parser.add_argument(
        "--output",
        default=str(
            DEFAULT_OUTPUT_DIR / "perception_result.json"
        ),
    )

    parser.add_argument(
        "--ocr-confidence",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--detector-confidence",
        type=float,
        default=None,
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

    args = parser.parse_args()

    pipeline = DiagramInference(
        detector_config=args.config,
        ocr_confidence=args.ocr_confidence,
        gpu=args.gpu,
    )

    result = pipeline.run(
        image_path=args.image,
        detector_confidence=args.detector_confidence,
        suppress_lines=args.suppress_lines,
        apply_preprocessing=(
            not args.disable_preprocessing
        ),
    )

    pipeline.save_result(
        result,
        args.output,
    )

    print(
        f"Detector={result.detector_status}; "
        f"OCR={result.ocr_status}; "
        f"detections={len(result.detections)}; "
        f"text={len(result.text_regions)}"
    )

    print("Warnings:", result.warnings)

    print(
        "Saved:",
        resolve_path(args.output),
    )


if __name__ == "__main__":
    main()