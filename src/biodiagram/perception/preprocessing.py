
"""
BioDiagramAI image preprocessing utilities.

Prepares student-submitted biology diagrams for:
- Object detection
- OCR
- Scene graph construction

Features:
1. Image loading and validation
2. Optional perspective correction
3. Rotation correction with expanded canvas
4. Aspect-ratio-preserving resizing
5. Color and grayscale denoising
6. Intensity normalization
7. CLAHE contrast enhancement
8. Adaptive thresholding for OCR
9. Optional notebook-line suppression
10. Basic preprocessing metadata

Original images are never overwritten.

Run:
    python src/biodiagram/perception/preprocessing.py input.jpg

With perspective correction:
    python src/biodiagram/perception/preprocessing.py input.jpg --perspective

With OCR:
    python src/biodiagram/perception/preprocessing.py input.jpg --ocr

With OCR and notebook-line suppression:
    python src/biodiagram/perception/preprocessing.py input.jpg --ocr --suppress-lines

Import:
    from biodiagram.perception.preprocessing import preprocess_image
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ---------------------------------------------------------
# METADATA
# ---------------------------------------------------------

@dataclass
class PreprocessResult:
    """Image and basic preprocessing metadata."""

    image: np.ndarray
    original_shape: tuple
    processed_shape: tuple
    scale_x: float
    scale_y: float
    rotation_angle: float = 0.0


# ---------------------------------------------------------
# 1. IMAGE LOADING
# ---------------------------------------------------------

def load_image(image_path: str | Path) -> np.ndarray:
    """Load and validate an image in BGR format."""

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension: {path.suffix}"
        )

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image is None or image.size == 0:
        raise ValueError(
            f"Unable to load image: {path}"
        )

    return image


# ---------------------------------------------------------
# 2. PERSPECTIVE CORRECTION
# ---------------------------------------------------------

def order_points(points: np.ndarray) -> np.ndarray:
    """
    Order four points as:
    top-left, top-right, bottom-right, bottom-left.
    """

    points = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(4, 2)

    ordered = np.zeros(
        (4, 2),
        dtype=np.float32,
    )

    sums = points.sum(axis=1)

    differences = (
        points[:, 1] - points[:, 0]
    )

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]

    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


def perspective_correct(
    image: np.ndarray,
    min_area_ratio: float = 0.40,
) -> np.ndarray:
    """
    Detect a large four-corner page boundary and rectify it.

    Uses OpenCV contour detection and perspective warping.

    If a reliable quadrilateral is not detected,
    the original image is returned unchanged.

    Important:
    This is intended for images where the page boundary
    is visible. It may not work on tightly cropped diagrams
    or pages with unclear boundaries.
    """

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if not 0 < min_area_ratio <= 1:
        raise ValueError(
            "min_area_ratio must be between 0 and 1."
        )

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0,
    )

    edges = cv2.Canny(
        blurred,
        40,
        120,
    )

    # Connect nearby page boundary edges.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5),
    )

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    image_area = height * width

    page_corners = None

    # Examine the largest contours first.
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True,
    )

    for contour in contours[:15]:

        area = cv2.contourArea(contour)

        if area < image_area * min_area_ratio:
            continue

        perimeter = cv2.arcLength(
            contour,
            True,
        )

        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True,
        )

        if len(approximation) == 4:
            page_corners = approximation.reshape(
                4,
                2,
            )
            break

    # Fallback: no reliable page detected.
    if page_corners is None:
        return image.copy()

    corners = order_points(page_corners)

    top_left = corners[0]
    top_right = corners[1]
    bottom_right = corners[2]
    bottom_left = corners[3]

    width_top = np.linalg.norm(
        top_right - top_left
    )

    width_bottom = np.linalg.norm(
        bottom_right - bottom_left
    )

    height_left = np.linalg.norm(
        bottom_left - top_left
    )

    height_right = np.linalg.norm(
        bottom_right - top_right
    )

    output_width = int(
        max(width_top, width_bottom)
    )

    output_height = int(
        max(height_left, height_right)
    )

    if output_width < 100 or output_height < 100:
        return image.copy()

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        corners,
        destination,
    )

    corrected = cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    return corrected


# ---------------------------------------------------------
# 3. ROTATION CORRECTION
# ---------------------------------------------------------

def correct_rotation(
    image: np.ndarray,
    angle: float = 0.0,
) -> np.ndarray:
    """
    Rotate image by angle in degrees.

    Expands the output canvas so image content is not
    cropped during rotation.
    """

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if angle == 0:
        return image.copy()

    height, width = image.shape[:2]

    center = (
        width / 2.0,
        height / 2.0,
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        float(angle),
        1.0,
    )

    cos_value = abs(matrix[0, 0])
    sin_value = abs(matrix[0, 1])

    new_width = int(
        height * sin_value + width * cos_value
    )

    new_height = int(
        height * cos_value + width * sin_value
    )

    matrix[0, 2] += (
        new_width / 2.0 - center[0]
    )

    matrix[1, 2] += (
        new_height / 2.0 - center[1]
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    return rotated


# ---------------------------------------------------------
# 4. RESIZING
# ---------------------------------------------------------

def resize_image(
    image: np.ndarray,
    max_width: int = 1280,
    max_height: int = 1280,
) -> np.ndarray:
    """Resize while preserving aspect ratio."""

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if max_width <= 0 or max_height <= 0:
        raise ValueError(
            "Maximum dimensions must be positive."
        )

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0,
    )

    if scale >= 1.0:
        return image.copy()

    new_width = max(
        1,
        int(round(width * scale)),
    )

    new_height = max(
        1,
        int(round(height * scale)),
    )

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


# ---------------------------------------------------------
# 5. DENOISING
# ---------------------------------------------------------

def denoise_image(
    image: np.ndarray,
    strength: int = 5,
) -> np.ndarray:
    """Reduce color noise while preserving edges."""

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if strength < 0:
        raise ValueError(
            "Denoising strength cannot be negative."
        )

    if strength == 0:
        return image.copy()

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=strength,
        hColor=strength,
        templateWindowSize=7,
        searchWindowSize=21,
    )


# ---------------------------------------------------------
# 6. NORMALIZATION
# ---------------------------------------------------------

def normalize_image(
    image: np.ndarray,
) -> np.ndarray:
    """Normalize image intensity to 0-255."""

    result = np.empty_like(image)

    cv2.normalize(
        image,
        result,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    )

    return result


# ---------------------------------------------------------
# 7. CONTRAST ENHANCEMENT
# ---------------------------------------------------------

def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to the lightness channel."""

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if clip_limit <= 0:
        raise ValueError(
            "clip_limit must be positive."
        )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    enhanced_l = clahe.apply(
        l_channel
    )

    enhanced_lab = cv2.merge(
        (
            enhanced_l,
            a_channel,
            b_channel,
        )
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )


# ---------------------------------------------------------
# 8. ADAPTIVE THRESHOLDING
# ---------------------------------------------------------

def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 31,
    constant: int = 10,
) -> np.ndarray:
    """Convert BGR image into a binary OCR image."""

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError(
            "block_size must be odd and greater than 1."
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant,
    )


# ---------------------------------------------------------
# 9. NOTEBOOK LINE SUPPRESSION
# ---------------------------------------------------------

def suppress_horizontal_lines(
    image: np.ndarray,
    line_scale: int = 25,
    kernel_thickness: int = 2,
) -> np.ndarray:
    """
    Suppress horizontal lines from a binary OCR image.

    Input:
        Grayscale binary image.
        White background = 255.
        Dark strokes = 0.

    Warning:
        Thin diagram structures or arrows may also be removed.
    """

    if image is None or image.size == 0:
        raise ValueError(
            "Input image is empty."
        )

    if image.ndim != 2:
        raise ValueError(
            "Expected a grayscale image."
        )

    if line_scale < 1:
        raise ValueError(
            "line_scale must be positive."
        )

    inverted = cv2.bitwise_not(
        image
    )

    height, width = image.shape

    kernel_width = max(
        1,
        width // line_scale,
    )

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            kernel_width,
            max(1, kernel_thickness),
        ),
    )

    lines = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1,
    )

    cleaned = cv2.subtract(
        inverted,
        lines,
    )

    return cv2.bitwise_not(
        cleaned
    )


# ---------------------------------------------------------
# 10. STANDARD PREPROCESSING PIPELINE
# ---------------------------------------------------------

def preprocess_image(
    image_path: str | Path,
    output_path: Optional[str | Path] = None,
    rotation_angle: float = 0.0,
    max_width: int = 1280,
    max_height: int = 1280,
    apply_perspective: bool = False,
    apply_denoising: bool = True,
    apply_normalization: bool = False,
    apply_contrast_enhancement: bool = True,
) -> np.ndarray:
    """
    Apply standard image preprocessing.

    Returns a color BGR image.

    Perspective correction is optional because it can
    change geometry and original-image coordinates.
    """

    image = load_image(
        image_path
    )

    if apply_perspective:
        image = perspective_correct(
            image
        )

    if rotation_angle:
        image = correct_rotation(
            image,
            angle=rotation_angle,
        )

    image = resize_image(
        image,
        max_width=max_width,
        max_height=max_height,
    )

    if apply_denoising:
        image = denoise_image(
            image
        )

    if apply_normalization:
        image = normalize_image(
            image
        )

    if apply_contrast_enhancement:
        image = enhance_contrast(
            image
        )

    if output_path is not None:

        destination = Path(
            output_path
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
                f"Could not save image: {destination}"
            )

    return image


# ---------------------------------------------------------
# 11. PREPROCESSING WITH METADATA
# ---------------------------------------------------------

def preprocess_with_metadata(
    image_path: str | Path,
    rotation_angle: float = 0.0,
    max_width: int = 1280,
    max_height: int = 1280,
    apply_perspective: bool = False,
    apply_denoising: bool = True,
    apply_normalization: bool = False,
    apply_contrast_enhancement: bool = True,
) -> PreprocessResult:
    """
    Run preprocessing and return basic shape and scale metadata.

    Note:
        scale_x and scale_y describe overall dimension changes.
        They are not sufficient for reversing perspective or
        arbitrary rotation transformations on bounding boxes.
    """

    original = load_image(
        image_path
    )

    original_height, original_width = original.shape[:2]

    image = original.copy()

    if apply_perspective:
        image = perspective_correct(
            image
        )

    if rotation_angle:
        image = correct_rotation(
            image,
            angle=rotation_angle,
        )

    image = resize_image(
        image,
        max_width=max_width,
        max_height=max_height,
    )

    if apply_denoising:
        image = denoise_image(
            image
        )

    if apply_normalization:
        image = normalize_image(
            image
        )

    if apply_contrast_enhancement:
        image = enhance_contrast(
            image
        )

    processed_height, processed_width = image.shape[:2]

    return PreprocessResult(
        image=image,
        original_shape=original.shape,
        processed_shape=image.shape,
        scale_x=processed_width / original_width,
        scale_y=processed_height / original_height,
        rotation_angle=float(rotation_angle),
    )


# ---------------------------------------------------------
# 12. OCR PREPROCESSING
# ---------------------------------------------------------

def preprocess_for_ocr(
    image_path: str | Path,
    output_path: Optional[str | Path] = None,
    apply_perspective: bool = False,
    suppress_lines: bool = False,
    block_size: int = 31,
    constant: int = 10,
) -> np.ndarray:
    """
    Prepare an image for OCR.

    Produces a separate grayscale binary image.
    Does not overwrite the original image.
    """

    image = load_image(
        image_path
    )

    if apply_perspective:
        image = perspective_correct(
            image
        )

    image = resize_image(
        image,
        max_width=1600,
        max_height=1600,
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=7,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    gray = clahe.apply(
        gray
    )

    result = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant,
    )

    if suppress_lines:
        result = suppress_horizontal_lines(
            result
        )

    if output_path is not None:

        destination = Path(
            output_path
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success = cv2.imwrite(
            str(destination),
            result,
        )

        if not success:
            raise IOError(
                f"Could not save OCR image: {destination}"
            )

    return result


# ---------------------------------------------------------
# 13. COMMAND LINE
# ---------------------------------------------------------

def main() -> None:
    """Command-line interface for preprocessing."""

    parser = argparse.ArgumentParser(
        description="BioDiagramAI image preprocessing"
    )

    parser.add_argument(
        "image",
        help="Input image path",
    )

    parser.add_argument(
        "--output",
        default="artifacts/preprocessed/processed.png",
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Generate binary OCR image",
    )

    parser.add_argument(
        "--perspective",
        action="store_true",
        help="Attempt automatic page perspective correction",
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
        help="Suppress notebook lines in OCR output",
    )

    parser.add_argument(
        "--rotation",
        type=float,
        default=0.0,
        help="Rotation angle in degrees",
    )

    parser.add_argument(
        "--disable-denoising",
        action="store_true",
    )

    parser.add_argument(
        "--disable-contrast",
        action="store_true",
    )

    parser.add_argument(
        "--normalize",
        action="store_true",
    )

    args = parser.parse_args()

    if args.ocr:

        result = preprocess_for_ocr(
            image_path=args.image,
            output_path=args.output,
            apply_perspective=args.perspective,
            suppress_lines=args.suppress_lines,
        )

    else:

        result = preprocess_image(
            image_path=args.image,
            output_path=args.output,
            rotation_angle=args.rotation,
            apply_perspective=args.perspective,
            apply_denoising=not args.disable_denoising,
            apply_normalization=args.normalize,
            apply_contrast_enhancement=not args.disable_contrast,
        )

    print("\nPreprocessing completed.")
    print(f"Output saved to: {args.output}")
    print(
        f"Processed dimensions: "
        f"{result.shape[1]}x{result.shape[0]}"
    )


if __name__ == "__main__":
    main()
