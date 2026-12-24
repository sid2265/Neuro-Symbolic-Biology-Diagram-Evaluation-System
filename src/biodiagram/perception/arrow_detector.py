"""Detect arrows, leader lines, and pointer endpoints in biological diagrams."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass
class ArrowDetection:
    """A detected line or pointer in a diagram."""

    start: tuple[int, int]
    end: tuple[int, int]
    arrowhead_tip: tuple[int, int] | None = None
    kind: str = "leader_line"
    confidence: float = 0.0


def _load_grayscale_image(
    image: str | Path | np.ndarray,
) -> np.ndarray:
    """Load an image or convert an image array to grayscale."""

    if isinstance(image, (str, Path)):
        grayscale = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if grayscale is None:
            raise ValueError(f"Could not read image: {image}")
        return grayscale

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a file path or NumPy array")

    if image.size == 0:
        raise ValueError("image cannot be empty")

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError("image must be grayscale, BGR, or BGRA")


def _find_arrowhead_tips(
    grayscale: np.ndarray,
) -> list[tuple[int, int]]:
    """Find likely triangular arrowheads using image contours."""

    blurred = cv2.GaussianBlur(grayscale, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    tips = []

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 12:
            continue

        polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)

        if len(polygon) != 3 or not cv2.isContourConvex(polygon):
            continue

        area = cv2.contourArea(polygon)
        if area < 8:
            continue

        vertices = polygon.reshape(-1, 2)
        candidates = []

        for index in range(3):
            other_vertices = np.delete(vertices, index, axis=0)
            base_midpoint = other_vertices.mean(axis=0)
            distance = np.linalg.norm(vertices[index] - base_midpoint)
            candidates.append((distance, vertices[index]))

        _, tip = max(candidates, key=lambda item: item[0])
        tips.append((int(tip[0]), int(tip[1])))

    return tips


def detect_arrows(
    image: str | Path | np.ndarray,
    min_line_length: int = 20,
    max_line_gap: int = 8,
    arrowhead_tolerance: float = 18.0,
) -> list[ArrowDetection]:
    """
    Detect line segments and likely arrowheads in a diagram image.

    Args:
        image: Image path or NumPy image array.
        min_line_length: Minimum accepted line length in pixels.
        max_line_gap: Maximum gap between connected line segments.
        arrowhead_tolerance: Maximum endpoint-to-tip distance in pixels.

    Returns:
        Detected lines, classified as arrows or leader lines.
    """

    if min_line_length < 1:
        raise ValueError("min_line_length must be positive")
    if max_line_gap < 0:
        raise ValueError("max_line_gap cannot be negative")
    if arrowhead_tolerance < 0:
        raise ValueError("arrowhead_tolerance cannot be negative")

    grayscale = _load_grayscale_image(image)
    edges = cv2.Canny(grayscale, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if lines is None:
        return []

    arrowhead_tips = _find_arrowhead_tips(grayscale)
    detections = []

    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = (int(value) for value in line)
        start = (x1, y1)
        end = (x2, y2)

        line_length = float(np.hypot(x2 - x1, y2 - y1))
        if line_length == 0:
            continue

        nearest_tip = None
        nearest_distance = float("inf")
        tip_at_start = False

        for tip in arrowhead_tips:
            start_distance = float(np.hypot(
                tip[0] - x1, tip[1] - y1
            ))
            end_distance = float(np.hypot(
                tip[0] - x2, tip[1] - y2
            ))

            distance = min(start_distance, end_distance)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_tip = tip
                tip_at_start = start_distance <= end_distance

        if (
            nearest_tip is not None
            and nearest_distance <= arrowhead_tolerance
        ):
            if tip_at_start:
                start, end = end, start

            detections.append(
                ArrowDetection(
                    start=start,
                    end=end,
                    arrowhead_tip=nearest_tip,
                    kind="arrow",
                    confidence=0.8,
                )
            )
        else:
            detections.append(
                ArrowDetection(
                    start=start,
                    end=end,
                    kind="leader_line",
                    confidence=0.5,
                )
            )

    return detections


def _coordinates(item: Any) -> tuple[float, float]:
    """Read x and y coordinates from a mapping or model object."""

    if isinstance(item, Mapping):
        return float(item["x"]), float(item["y"])

    return float(item.x), float(item.y)


def _identifier(item: Any, key: str) -> str:
    """Read an identifier from a mapping or model object."""

    if isinstance(item, Mapping):
        return str(item[key])

    return str(getattr(item, key))


def extract_pointer_targets(
    detections: Sequence[ArrowDetection],
    labels: Sequence[Any],
    nodes: Sequence[Any],
    max_distance: float = 40.0,
) -> dict[str, str]:
    """
    Associate labels and scene-graph nodes connected by detected pointers.

    The endpoint nearest a label is treated as the label end; the opposite
    endpoint is associated with the nearest scene-graph node.

    Returns:
        A mapping of label IDs to node IDs.
    """

    if max_distance < 0:
        raise ValueError("max_distance cannot be negative")

    pointer_targets = {}

    for detection in detections:
        endpoints = (detection.start, detection.end)
        best_match = None
        best_distance = float("inf")

        for label in labels:
            label_x, label_y = _coordinates(label)

            for label_endpoint_index, label_endpoint in enumerate(endpoints):
                label_distance = float(np.hypot(
                    label_x - label_endpoint[0],
                    label_y - label_endpoint[1],
                ))

                if label_distance > max_distance:
                    continue

                node_endpoint = endpoints[1 - label_endpoint_index]

                for node in nodes:
                    node_x, node_y = _coordinates(node)
                    node_distance = float(np.hypot(
                        node_x - node_endpoint[0],
                        node_y - node_endpoint[1],
                    ))

                    total_distance = label_distance + node_distance
                    if (
                        node_distance <= max_distance
                        and total_distance < best_distance
                    ):
                        best_distance = total_distance
                        best_match = (
                            _identifier(label, "label_id"),
                            _identifier(node, "node_id"),
                        )

        if best_match is not None:
            label_id, node_id = best_match
            pointer_targets[label_id] = node_id

    return pointer_targets
