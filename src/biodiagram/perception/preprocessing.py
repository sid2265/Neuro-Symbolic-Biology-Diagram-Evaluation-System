"""
Image preprocessing utilities for BioDiagramAI.

Prepares student-submitted biology diagrams for:
- Object detection
- OCR
- Scene graph construction

Available operations:
1. Load and validate image
2. Optional perspective correction
3. Manual rotation correction
4. Resize while preserving aspect ratio
5. Denoising
6. Optional intensity normalization
7. Local contrast enhancement
8. Adaptive thresholding for OCR
9. Automatic skew estimation (deskew)
10. Optional notebook ruled-line suppression (with auto-deskew)
11. Transform metadata tracking for bounding-box mapping

Original images are never overwritten.

Run:
    python src/biodiagram/perception/preprocessing.py input.jpg

With perspective correction:
    python src/biodiagram/perception/preprocessing.py input.jpg --perspective

With OCR output:
    python src/biodiagram/perception/preprocessing.py input.jpg --ocr

With OCR + line suppression:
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
# METADATA CONTAINER
# ---------------------------------------------------------

@dataclass
class PreprocessResult:
    """Stores a preprocessed image along with its coordinate transform metadata."""

    image: np.ndarray
    original_shape: tuple[int, int]   # (height, width)
    processed_shape: tuple[int, int]  # (height, width)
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
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise ValueError(f"Could not read image: {path}")

    return image


# ---------------------------------------------------------
# 2. PERSPECTIVE CORRECTION
# ---------------------------------------------------------

def order_points(points: np.ndarray) -> np.ndarray:
    """
    Order four corner points as:
    top-left, top-right, bottom-right, bottom-left.
    """

    points = np.asarray(points, dtype=np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).flatten()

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
    Attempt to flatten a photographed page.

    Detects a large four-corner contour and applies a
    perspective transform.

    If a reliable page boundary cannot be detected,
    the original image is returned unchanged.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 40, 120)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    image_area = height * width

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True,
    )

    page_corners = None

    for contour in contours[:10]:

        area = cv2.contourArea(contour)

        if area < image_area * min_area_ratio:
            continue

        perimeter = cv2.arcLength(contour, True)

        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True,
        )

        if len(approximation) == 4:
            page_corners = approximation.reshape(4, 2)
            break

    if page_corners is None:
        return image.copy()

    corners = order_points(page_corners)

    top_left, top_right, bottom_right, bottom_left = corners

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)

    height_left = np.linalg.norm(bottom_left - top_left)
    height_right = np.linalg.norm(bottom_right - top_right)

    output_width = int(max(width_top, width_bottom))
    output_height = int(max(height_left, height_right))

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
    """Rotate image by a specified angle (counter-clockwise in degrees)."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if angle == 0:
        return image.copy()

    height, width = image.shape[:2]

    center = (width / 2.0, height / 2.0)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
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

    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]

    border_value = 255 if len(image.shape) == 2 else (255, 255, 255)

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )

    return rotated


# ---------------------------------------------------------
# 4. RESIZING
# ---------------------------------------------------------

def resize_image(
    image: np.ndarray,
    max_width: int = 1280,
    max_height: int = 1280,
    allow_upscale: bool = False,
) -> np.ndarray:
    """Resize while preserving aspect ratio."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if max_width <= 0 or max_height <= 0:
        raise ValueError("Dimensions must be positive.")

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
    )

    if not allow_upscale:
        scale = min(scale, 1.0)

    if scale == 1.0:
        return image.copy()

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    interpolation = (
        cv2.INTER_AREA if scale < 1.0
        else cv2.INTER_CUBIC
    )

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation,
    )


# ---------------------------------------------------------
# 5. DENOISING
# ---------------------------------------------------------

def denoise_image(
    image: np.ndarray,
    strength: int = 5,
) -> np.ndarray:
    """Reduce noise while preserving edges."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if strength < 0:
        raise ValueError("Strength cannot be negative.")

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
# 6. INTENSITY NORMALIZATION
# ---------------------------------------------------------

def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize intensity values to the 0-255 range."""

    dst = np.empty_like(image)

    cv2.normalize(
        image,
        dst,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    )

    return dst


# ---------------------------------------------------------
# 7. LOCAL CONTRAST ENHANCEMENT
# ---------------------------------------------------------

def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to the lightness channel."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive.")

    lab_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )

    lightness, channel_a, channel_b = cv2.split(
        lab_image
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced_lab = cv2.merge(
        [
            enhanced_lightness,
            channel_a,
            channel_b,
        ]
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )


# ---------------------------------------------------------
# 8. ADAPTIVE THRESHOLDING FOR OCR
# ---------------------------------------------------------

def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 31,
    constant: int = 10,
) -> np.ndarray:
    """
    Convert image into a black-and-white OCR image.

    Adaptive thresholding handles uneven lighting better
    than one global threshold.

    Returns a grayscale image.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and greater than 1.")

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    thresholded = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant,
    )

    return thresholded


# ---------------------------------------------------------
# 9. AUTOMATIC SKEW ESTIMATION & DESKEW
# ---------------------------------------------------------


def estimate_skew_angle(image: np.ndarray) -> float:
    """
    Estimate image skew angle using probabilistic Hough transform.

    Args:
        image: Grayscale or binary image.

    Returns:
        Estimated skew angle in degrees.
        Returns 0.0 if no reliable lines are detected.
    """

    if image is None or image.size == 0:
        return 0.0

    # Convert to grayscale if the image is colored.
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Ensure uint8 image format.
    if gray.dtype != np.uint8:
        gray = cv2.normalize(
            gray,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

    # Detect edges.
    edges = cv2.Canny(
        gray,
        50,
        150,
        apertureSize=3,
    )

    # Detect line segments.
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(30, gray.shape[1] // 10),
        maxLineGap=10,
    )

    if lines is None:
        return 0.0

    # Safely reshape line coordinates to (N, 4).
    lines = np.asarray(lines)

    if lines.size == 0 or lines.size % 4 != 0:
        return 0.0

    lines = lines.reshape(-1, 4)

    angles = []

    for line in lines:
        x1, y1, x2, y2 = map(float, line)

        dx = x2 - x1
        dy = y2 - y1

        # Ignore vertical or very short lines.
        if abs(dx) < 1:
            continue

        angle = np.degrees(np.arctan2(dy, dx))

        # Keep angles close to horizontal.
        if -45.0 <= angle <= 45.0:
            angles.append(angle)

    if not angles:
        return 0.0

    # Median is robust to outlier lines.
    skew_angle = float(np.median(angles))

    return skew_angle



def deskew_image(
    image: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Rotate image to cancel a detected skew angle."""

    if abs(angle) < 0.1:
        return image.copy()

    return correct_rotation(image, angle=-angle)


# ---------------------------------------------------------
# 10. OPTIONAL NOTEBOOK RULED-LINE SUPPRESSION
# ---------------------------------------------------------

def suppress_horizontal_lines(
    image: np.ndarray,
    line_scale: int = 25,
    kernel_thickness: int = 2,
    auto_deskew: bool = True,
) -> np.ndarray:
    """
    Reduce horizontal notebook lines in a thresholded image.

    Input should be a binary grayscale image:
        White background = 255
        Dark strokes = 0

    Caution:
        Horizontal biological structures can also be removed.
        Use this only as an optional OCR experiment.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if len(image.shape) != 2:
        raise ValueError("Expected a grayscale image.")

    if line_scale < 1:
        raise ValueError("line_scale must be positive.")

    working = image.copy()

    if auto_deskew:
        skew_angle = estimate_skew_angle(working)
        if abs(skew_angle) >= 0.1:
            working = deskew_image(working, skew_angle)

    inverted = cv2.bitwise_not(working)

    _, width = working.shape

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(1, width // line_scale), max(1, kernel_thickness)),
    )

    horizontal_lines = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1,
    )

    without_lines = cv2.subtract(
        inverted,
        horizontal_lines,
    )

    result = cv2.bitwise_not(without_lines)

    return result


# ---------------------------------------------------------
# 11. STANDARD PREPROCESSING PIPELINE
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
    Standard image preprocessing.

    Output remains a color BGR image, suitable for
    detector input or later processing.
    """

    image = load_image(image_path)

    if apply_perspective:
        image = perspective_correct(image)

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
        image = denoise_image(image)

    if apply_normalization:
        image = normalize_image(image)

    if apply_contrast_enhancement:
        image = enhance_contrast(image)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success = cv2.imwrite(
            str(output),
            image,
        )

        if not success:
            raise IOError(f"Could not save image: {output}")

    return image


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
    Run standard preprocessing and return both the image and
    scale/rotation metadata so bounding boxes can be mapped back.
    """

    original = load_image(image_path)
    original_h, original_w = original.shape[:2]

    image = original
    if apply_perspective:
        image = perspective_correct(image)

    image = correct_rotation(image, angle=rotation_angle)
    image = resize_image(image, max_width=max_width, max_height=max_height)

    if apply_denoising:
        image = denoise_image(image)

    if apply_normalization:
        image = normalize_image(image)

    if apply_contrast_enhancement:
        image = enhance_contrast(image)

    processed_h, processed_w = image.shape[:2]

    return PreprocessResult(
        image=image,
        original_shape=(original_h, original_w),
        processed_shape=(processed_h, processed_w),
        scale_x=processed_w / original_w,
        scale_y=processed_h / original_h,
        rotation_angle=rotation_angle,
    )


# ---------------------------------------------------------
# 12. OCR-SPECIFIC PREPROCESSING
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
    Create a separate black-and-white OCR image.

    This output is not intended to replace the original
    image for biological object detection.
    """

    image = load_image(image_path)

    if apply_perspective:
        image = perspective_correct(image)

    image = resize_image(image)

    image = denoise_image(
        image,
        strength=3,
    )

    image = enhance_contrast(
        image,
        clip_limit=2.0,
    )

    result = adaptive_threshold(
        image,
        block_size=block_size,
        constant=constant,
    )

    if suppress_lines:
        result = suppress_horizontal_lines(result)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success = cv2.imwrite(
            str(output),
            result,
        )

        if not success:
            raise IOError(f"Could not save OCR image: {output}")

    return result


# ---------------------------------------------------------
# 13. COMMAND LINE
# ---------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Preprocess a biology diagram."
    )

    parser.add_argument(
        "input",
        type=str,
        help="Input image path.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/preprocessed/processed.png",
    )

    parser.add_argument(
        "--rotation",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--perspective",
        action="store_true",
        help="Attempt automatic page perspective correction.",
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Generate a black-and-white OCR image.",
    )

    parser.add_argument(
        "--suppress-lines",
        action="store_true",
        help="Apply optional notebook-line suppression for OCR.",
    )

    parser.add_argument(
        "--disable-denoising",
        action="store_true",
    )

    parser.add_argument(
        "--disable-contrast",
        action="store_true",
    )

    args = parser.parse_args()

    if args.ocr:

        processed = preprocess_for_ocr(
            image_path=args.input,
            output_path=args.output,
            apply_perspective=args.perspective,
            suppress_lines=args.suppress_lines,
        )

    else:

        processed = preprocess_image(
            image_path=args.input,
            output_path=args.output,
            rotation_angle=args.rotation,
            apply_perspective=args.perspective,
            apply_denoising=not args.disable_denoising,
            apply_contrast_enhancement=not args.disable_contrast,
        )

    print("Preprocessing completed.")
    print(f"Output saved to: {args.output}")

    print(
        f"Processed dimensions: "
        f"{processed.shape[1]}x{processed.shape[0]}"
    )


if __name__ == "__main__":
    main()