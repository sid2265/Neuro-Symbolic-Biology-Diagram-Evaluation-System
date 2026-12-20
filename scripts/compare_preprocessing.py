
"""
Compare preprocessing methods on a single biology diagram.

Run from the project root:
python scripts/compare_preprocessing.py "C:/Users/Siddhesh/Downloads/IMG_20260911_142807.jpg"
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from biodiagram.perception.preprocessing import (
    load_image,
    preprocess_image,
    preprocess_for_ocr,
    perspective_correct,
    suppress_horizontal_lines,
)


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save: {path}")


def main():

    if len(sys.argv) < 2:
        print("Usage: python scripts/compare_preprocessing.py image.jpg")
        return

    image_path = Path(sys.argv[1])

    output_dir = Path("artifacts/preprocessing_comparison")

    original = load_image(image_path)

    # 1. Original image
    save_image(
        output_dir / "01_original.jpg",
        original,
    )

    # 2. Standard preprocessing
    standard = preprocess_image(
        image_path,
        apply_perspective=False,
    )

    save_image(
        output_dir / "02_standard_enhancement.jpg",
        standard,
    )

    # 3. Perspective correction only
    perspective = perspective_correct(original)

    save_image(
        output_dir / "03_perspective_correction.jpg",
        perspective,
    )

    # 4. OCR adaptive threshold
    ocr = preprocess_for_ocr(
        image_path,
        suppress_lines=False,
    )

    save_image(
        output_dir / "04_adaptive_threshold_ocr.jpg",
        ocr,
    )

    # 5. OCR with notebook line suppression
    ocr_lines_removed = suppress_horizontal_lines(
        ocr,
    )

    save_image(
        output_dir / "05_ocr_line_suppression.jpg",
        ocr_lines_removed,
    )

    print("Comparison completed.")
    print(f"Images saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
