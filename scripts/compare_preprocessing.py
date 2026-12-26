
"""
Compare preprocessing techniques for BioDiagramAI.

Outputs:
- Original image
- Perspective-corrected image
- Denoised image
- Contrast-enhanced image
- Full preprocessing pipeline
"""

from pathlib import Path
import sys

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from biodiagram.perception.preprocessing import (
    load_image,
    perspective_correct,
    denoise_image,
    enhance_contrast,
    preprocess_image,
)


def save_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to save image: {path}")

    print(f"Saved: {path}")


def compare_preprocessing(image_path: str):

    input_path = Path(image_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_dir = PROJECT_ROOT / "artifacts" / "preprocessing_comparison"

    original = load_image(input_path)

    # 1. Original image
    save_image(
        output_dir / "01_original.jpg",
        original,
    )

    # 2. Perspective correction
    perspective = perspective_correct(original)

    save_image(
        output_dir / "02_perspective_corrected.jpg",
        perspective,
    )

    # 3. Denoising
    denoised = denoise_image(
        perspective,
        strength=5,
    )

    save_image(
        output_dir / "03_denoised.jpg",
        denoised,
    )

    # 4. Contrast enhancement
    enhanced = enhance_contrast(
        denoised,
        clip_limit=2.0,
    )

    save_image(
        output_dir / "04_contrast_enhanced.jpg",
        enhanced,
    )

    # 5. Full preprocessing
    full = preprocess_image(
        image_path=input_path,
        apply_perspective=True,
        apply_denoising=True,
        apply_contrast_enhancement=True,
    )

    save_image(
        output_dir / "05_full_preprocessing.jpg",
        full,
    )

    print("\nPreprocessing comparison completed.")
    print("Results directory:", output_dir)


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            'Usage: python scripts/compare_preprocessing.py '
            '"path/to/image.jpg"'
        )
        sys.exit(1)

    compare_preprocessing(sys.argv[1])
