
"""
BioDiagramAI YOLO Detector Evaluation - Version 3

Evaluates a trained YOLO detector on the validation or test split.

Metrics:
- Overall Precision
- Overall Recall
- Overall F1
- mAP@0.50
- mAP@0.50:0.95
- Per-class Precision
- Per-class Recall
- Per-class F1
- Per-class mAP@0.50
- Per-class mAP@0.50:0.95
- Mean IoU of matched detections
- Per-class mean IoU
- True Positives, False Positives, False Negatives
- Confusion matrix
- Precision-Recall curve
- F1 curve

Reports:
- evaluation_summary.json
- class_metrics.csv
- iou_metrics.csv

Run:
    python scripts/evaluate_detector.py

    python scripts/evaluate_detector.py --split val

    python scripts/evaluate_detector.py \
        --weights artifacts/training/biology_detector/weights/best.pt \
        --data dataset/yolo/data.yaml \
        --split test

    python scripts/evaluate_detector.py \
        --split val \
        --imgsz 640 \
        --batch 4 \
        --iou-threshold 0.50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, cast

from ultralytics.engine.results import Results

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ============================================================
# PATH UTILITIES
# ============================================================

def resolve_path(path_value: str | Path) -> Path:
    """
    Resolve relative paths from the project root.
    """

    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# ============================================================
# DATASET CONFIGURATION
# ============================================================

def load_dataset_config(data_path: Path) -> dict[str, Any]:
    """
    Load and validate YOLO dataset configuration.
    """

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_path}"
        )

    with data_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Dataset YAML must contain a valid dictionary."
        )

    required_keys = {"train", "val", "names"}

    missing_keys = required_keys - config.keys()

    if missing_keys:
        raise ValueError(
            "Dataset YAML is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )

    names = config["names"]

    if isinstance(names, list):

        class_names = names

    elif isinstance(names, dict):

        try:
            class_ids = sorted(
                int(key) for key in names.keys()
            )

        except (ValueError, TypeError) as exc:
            raise ValueError(
                "Dataset class IDs must be integers."
            ) from exc

        expected_ids = list(range(len(class_ids)))

        if class_ids != expected_ids:
            raise ValueError(
                "Dataset class IDs must start at zero "
                "and be sequential."
            )

        class_names = [
            names[str(class_id)]
            if str(class_id) in names
            else names[class_id]
            for class_id in class_ids
        ]

    else:
        raise ValueError(
            "Dataset 'names' must be a list or dictionary."
        )

    if not class_names:
        raise ValueError(
            "Dataset must contain at least one class."
        )

    if not all(
        isinstance(name, str) and name.strip()
        for name in class_names
    ):
        raise ValueError(
            "Every dataset class name must be a non-empty string."
        )

    if "nc" in config:
        if int(config["nc"]) != len(class_names):
            raise ValueError(
                "Dataset 'nc' does not match class count."
            )

    config["_class_names"] = class_names

    print(f"Dataset classes: {len(class_names)}")

    return config


# ============================================================
# CLASS MAPPING
# ============================================================

def load_class_mapping(
    dataset_config: dict[str, Any],
) -> dict[int, str]:
    """
    Build class ID -> class name mapping.

    Dataset YAML is authoritative.
    """

    class_names = dataset_config["_class_names"]

    return {
        class_id: class_name
        for class_id, class_name in enumerate(class_names)
    }


def validate_model_classes(
    model: YOLO,
    class_mapping: dict[int, str],
) -> None:
    """
    Ensure model class IDs and names match the dataset.
    """

    model_names = model.names

    if isinstance(model_names, list):
        model_names = {
            index: name
            for index, name in enumerate(model_names)
        }

    normalized_model_names = {
        int(class_id): str(name)
        for class_id, name in model_names.items()
    }

    if normalized_model_names != class_mapping:

        raise ValueError(
            "Model class mapping does not match dataset class mapping.\n"
            f"Model: {normalized_model_names}\n"
            f"Dataset: {class_mapping}\n"
            "Use weights trained with the same class mapping."
        )


# ============================================================
# DATASET IMAGE RESOLUTION
# ============================================================

def resolve_dataset_root(
    dataset_yaml: Path,
    dataset_config: dict[str, Any],
) -> Path:
    """
    Resolve dataset root.

    If YAML defines 'path', it is used.
    Otherwise, dataset YAML parent directory is used.
    """

    root_value = dataset_config.get("path")

    if root_value is None:
        return dataset_yaml.parent.resolve()

    root_path = Path(root_value)

    if root_path.is_absolute():
        return root_path.resolve()

    return (
        dataset_yaml.parent / root_path
    ).resolve()


def resolve_split_images(
    split_value: str | list[str],
    dataset_root: Path,
) -> list[Path]:
    """
    Resolve dataset split into image paths.

    Supports:
    - Directory paths
    - Single image paths
    - Text files containing image paths
    - Lists of image paths/directories
    """

    if isinstance(split_value, str):
        split_values = [split_value]

    elif isinstance(split_value, list):
        split_values = split_value

    else:
        raise ValueError(
            "Dataset split must be a path or list of paths."
        )

    image_paths: list[Path] = []

    for item in split_values:

        item_path = Path(item)

        if not item_path.is_absolute():
            item_path = dataset_root / item_path

        item_path = item_path.resolve()

        if not item_path.exists():
            raise FileNotFoundError(
                f"Dataset split path not found: {item_path}"
            )

        if item_path.is_dir():

            for image_path in item_path.rglob("*"):

                if (
                    image_path.is_file()
                    and image_path.suffix.lower()
                    in SUPPORTED_IMAGE_EXTENSIONS
                ):
                    image_paths.append(
                        image_path.resolve()
                    )

        elif item_path.suffix.lower() == ".txt":

            with item_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                for line in file:

                    line = line.strip()

                    if not line:
                        continue

                    image_path = Path(line)

                    if not image_path.is_absolute():
                        image_path = (
                            item_path.parent / image_path
                        )

                    if image_path.exists():
                        image_paths.append(
                            image_path.resolve()
                        )

                    else:
                        raise FileNotFoundError(
                            "Image referenced in split file "
                            f"was not found: {image_path}"
                        )

        elif item_path.suffix.lower() in (
            SUPPORTED_IMAGE_EXTENSIONS
        ):

            image_paths.append(item_path)

        else:

            raise ValueError(
                f"Unsupported dataset split path: {item_path}"
            )

    # Remove duplicate paths while preserving order.
    unique_paths = list(
        dict.fromkeys(image_paths)
    )

    if not unique_paths:
        raise ValueError(
            "No images found in selected dataset split."
        )

    return unique_paths


# ============================================================
# YOLO LABEL RESOLUTION
# ============================================================

def resolve_label_path(
    image_path: Path,
) -> Path:
    """
    Resolve YOLO annotation path.

    Standard structure:

        dataset/
            images/
                train/
                    image.jpg
            labels/
                train/
                    image.txt

    This method replaces the last 'images' directory
    component with 'labels'.
    """

    parts = list(image_path.parts)

    for index in range(len(parts) - 1, -1, -1):

        if parts[index].lower() == "images":

            parts[index] = "labels"

            label_path = Path(*parts)

            return label_path.with_suffix(".txt")

    raise ValueError(
        "Cannot derive label path because image path "
        "does not contain an 'images' directory:\n"
        f"{image_path}\n"
        "Expected standard YOLO images/labels folder structure."
    )


# ============================================================
# YOLO LABEL LOADING
# ============================================================

def load_yolo_labels(
    label_path: Path,
    class_count: int,
) -> list[dict[str, Any]]:
    """
    Load standard YOLO annotation file.

    Format:
        class_id x_center y_center width height

    Coordinates are normalized to [0, 1].
    """

    if not label_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {label_path}"
        )

    boxes = []

    with label_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid YOLO annotation in {label_path}, "
                    f"line {line_number}: expected 5 values."
                )

            class_id = int(values[0])

            x_center = float(values[1])
            y_center = float(values[2])
            width = float(values[3])
            height = float(values[4])

            if not 0 <= class_id < class_count:
                raise ValueError(
                    f"Invalid class ID {class_id} in "
                    f"{label_path}, line {line_number}."
                )

            coordinates = [
                x_center,
                y_center,
                width,
                height,
            ]

            if not all(
                math.isfinite(value)
                for value in coordinates
            ):
                raise ValueError(
                    f"Non-finite coordinates in {label_path}, "
                    f"line {line_number}."
                )

            if not all(
                0.0 <= value <= 1.0
                for value in coordinates
            ):
                raise ValueError(
                    f"Normalized coordinates must be within "
                    f"[0, 1] in {label_path}, line {line_number}."
                )

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Box width and height must be positive in "
                    f"{label_path}, line {line_number}."
                )

            x_min = x_center - width / 2
            y_min = y_center - height / 2

            x_max = x_center + width / 2
            y_max = y_center + height / 2

            boxes.append({
                "class_id": class_id,
                "bbox": [
                    x_min,
                    y_min,
                    x_max,
                    y_max,
                ],
            })

    return boxes


# ============================================================
# IOU CALCULATION
# ============================================================

def calculate_iou(
    box_a: list[float],
    box_b: list[float],
) -> float:
    """
    Calculate Intersection over Union.

    Box format:
        [x_min, y_min, x_max, y_max]
    """

    x_min = max(
        box_a[0],
        box_b[0],
    )

    y_min = max(
        box_a[1],
        box_b[1],
    )

    x_max = min(
        box_a[2],
        box_b[2],
    )

    y_max = min(
        box_a[3],
        box_b[3],
    )

    intersection_width = max(
        0.0,
        x_max - x_min,
    )

    intersection_height = max(
        0.0,
        y_max - y_min,
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(0.0, box_a[2] - box_a[0])
        * max(0.0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0.0, box_b[2] - box_b[0])
        * max(0.0, box_b[3] - box_b[1])
    )

    union_area = (
        area_a
        + area_b
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


# ============================================================
# ONE-TO-ONE BOX MATCHING
# ============================================================

def match_boxes(
    ground_truth_boxes: list[dict[str, Any]],
    predicted_boxes: list[dict[str, Any]],
    iou_threshold: float,
) -> dict[str, Any]:
    """
    Perform class-aware one-to-one greedy box matching.

    Predictions are processed by descending confidence.

    A prediction matches at most one ground-truth box.
    A ground-truth box matches at most one prediction.

    Only same-class boxes can match.
    """

    predictions = sorted(
        predicted_boxes,
        key=lambda box: box["confidence"],
        reverse=True,
    )

    matched_gt_indices = set()

    matched_ious = []

    true_positives = 0
    false_positives = 0

    for prediction in predictions:

        best_iou = 0.0
        best_gt_index = None

        for gt_index, ground_truth in enumerate(
            ground_truth_boxes
        ):

            if gt_index in matched_gt_indices:
                continue

            if (
                prediction["class_id"]
                != ground_truth["class_id"]
            ):
                continue

            iou = calculate_iou(
                prediction["bbox"],
                ground_truth["bbox"],
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):

            matched_gt_indices.add(
                best_gt_index
            )

            matched_ious.append(
                best_iou
            )

            true_positives += 1

        else:

            false_positives += 1

    false_negatives = (
        len(ground_truth_boxes)
        - len(matched_gt_indices)
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "matched_ious": matched_ious,
    }


# ============================================================
# SEPARATE IOU EVALUATION
# ============================================================

def evaluate_mean_iou(
    model: YOLO,
    image_paths: list[Path],
    dataset_config: dict[str, Any],
    class_mapping: dict[int, str],
    confidence: float = 0.25,
    iou_threshold: float = 0.50,
    image_size: int = 640,
    device: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate box localization using a separate prediction pass.

    Mean IoU is calculated over matched predicted and
    ground-truth boxes.

    Matching:
        Same class
        IoU >= configured threshold
        One-to-one greedy matching

    This is not mAP and is not directly equivalent
    to Ultralytics precision/recall.
    """

    class_count = len(class_mapping)

    class_stats = {
        class_id: {
            "matched_ious": [],
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "ground_truth_count": 0,
            "prediction_count": 0,
        }
        for class_id in class_mapping
    }

    dataset_root = resolve_dataset_root(
        dataset_yaml=Path(
            dataset_config["_dataset_yaml"]
        ),
        dataset_config=dataset_config,
    )

    split_images = image_paths

    for image_path in split_images:

        label_path = resolve_label_path(
            image_path
        )

        ground_truth_boxes = load_yolo_labels(
            label_path=label_path,
            class_count=class_count,
        )

        for ground_truth in ground_truth_boxes:

            class_stats[
                ground_truth["class_id"]
            ]["ground_truth_count"] += 1

        prediction_args = {
            "source": str(image_path),
            "imgsz": image_size,
            "conf": confidence,
            "verbose": False,
        }

        if device is not None:
            prediction_args["device"] = device

        prediction_results = model.predict(
            **prediction_args
        )

        predicted_boxes = []

        # Ultralytics may expose prediction results as an iterable.
        # Use next(iter(...)) instead of indexing to avoid Pylance's
        # "getitem is not defined on Iterator[Results]" warning.
        first_result = next(iter(prediction_results), None)

        if first_result is not None:
            result = cast(Results, first_result)

            if result.boxes is not None:
                for box in result.boxes:

                    class_id = int(
                        box.cls.item()
                    )

                    if class_id not in class_mapping:
                        continue

                    bbox = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                    predicted_boxes.append({
                        "class_id": class_id,
                        "bbox": bbox,
                        "confidence": float(
                            box.conf.item()
                        ),
                    })

                    class_stats[
                        class_id
                    ]["prediction_count"] += 1

        matched = match_boxes(
            ground_truth_boxes=ground_truth_boxes,
            predicted_boxes=predicted_boxes,
            iou_threshold=iou_threshold,
        )

        for class_id in class_mapping:

            class_gt = [
                box
                for box in ground_truth_boxes
                if box["class_id"] == class_id
            ]

            class_predictions = [
                box
                for box in predicted_boxes
                if box["class_id"] == class_id
            ]

            class_match = match_boxes(
                ground_truth_boxes=class_gt,
                predicted_boxes=class_predictions,
                iou_threshold=iou_threshold,
            )

            stats = class_stats[class_id]

            stats["matched_ious"].extend(
                class_match["matched_ious"]
            )

            stats["true_positives"] += (
                class_match["true_positives"]
            )

            stats["false_positives"] += (
                class_match["false_positives"]
            )

            stats["false_negatives"] += (
                class_match["false_negatives"]
            )

    per_class_results = []

    all_matched_ious = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for class_id, stats in class_stats.items():

        matched_ious = stats["matched_ious"]

        if matched_ious:

            mean_iou = (
                sum(matched_ious)
                / len(matched_ious)
            )

        else:

            mean_iou = None

        all_matched_ious.extend(
            matched_ious
        )

        total_tp += stats["true_positives"]
        total_fp += stats["false_positives"]
        total_fn += stats["false_negatives"]

        per_class_results.append({
            "class_id": class_id,
            "class_name": class_mapping[class_id],
            "mean_iou": mean_iou,
            "matched_boxes": len(matched_ious),
            "ground_truth_count": (
                stats["ground_truth_count"]
            ),
            "prediction_count": (
                stats["prediction_count"]
            ),
            "true_positives": (
                stats["true_positives"]
            ),
            "false_positives": (
                stats["false_positives"]
            ),
            "false_negatives": (
                stats["false_negatives"]
            ),
        })

    overall_mean_iou = (
        sum(all_matched_ious)
        / len(all_matched_ious)
        if all_matched_ious
        else None
    )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "iou_threshold": iou_threshold,
        "prediction_confidence_threshold": confidence,
        "matching_strategy": (
            "Class-aware one-to-one greedy matching "
            "with descending prediction confidence"
        ),
        "overall_mean_iou": overall_mean_iou,
        "matched_boxes": len(all_matched_ious),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision_at_iou_threshold": precision,
        "recall_at_iou_threshold": recall,
        "f1_at_iou_threshold": f1,
        "per_class": per_class_results,
    }


# ============================================================
# CLASS METRIC CSV
# ============================================================

def save_class_metrics_csv(
    class_metrics: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Save per-class metrics to CSV.
    """

    fieldnames = [
        "class_id",
        "class_name",
        "precision",
        "recall",
        "f1",
        "map50",
        "map50_95",
        "evaluated",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            class_metrics
        )


# ============================================================
# IOU CSV
# ============================================================

def save_iou_metrics_csv(
    iou_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Save per-class IoU metrics to CSV.
    """

    fieldnames = [
        "class_id",
        "class_name",
        "mean_iou",
        "matched_boxes",
        "ground_truth_count",
        "prediction_count",
        "true_positives",
        "false_positives",
        "false_negatives",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            iou_metrics["per_class"]
        )


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate_detector(
    weights_path,
    dataset_yaml,
    split="test",
    image_size=640,
    batch_size=8,
    confidence=0.001,
    device=None,
    output_directory="artifacts/evaluation",
    experiment_name="biology_detector_evaluation",
    iou_threshold=0.50,
    iou_confidence=0.25,
):
    """
    Evaluate trained YOLO detector.
    """

    weights_path = resolve_path(
        weights_path
    )

    dataset_yaml = resolve_path(
        dataset_yaml
    )

    output_directory = resolve_path(
        output_directory
    )

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {dataset_yaml}"
        )

    dataset_config = load_dataset_config(
        dataset_yaml
    )

    dataset_config["_dataset_yaml"] = str(
        dataset_yaml
    )

    if split not in dataset_config:
        raise ValueError(
            f"Split '{split}' is not defined in dataset YAML."
        )

    class_mapping = load_class_mapping(
        dataset_config
    )

    print("\nLoading trained detector...")

    model = YOLO(
        str(weights_path)
    )

    validate_model_classes(
        model=model,
        class_mapping=class_mapping,
    )

    print(
        f"\nEvaluating on {split} split..."
    )

    validation_args = {
        "data": str(dataset_yaml),
        "split": split,
        "imgsz": image_size,
        "batch": batch_size,
        "conf": confidence,
        "project": str(output_directory),
        "name": experiment_name,
        "plots": True,
        "save_json": True,
        "verbose": True,
    }

    if device is not None:
        validation_args["device"] = device

    results = model.val(
        **validation_args
    )

    metrics = results.box

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    overall_precision = float(
        metrics.mp
    )

    overall_recall = float(
        metrics.mr
    )

    overall_f1 = (
        2 * overall_precision * overall_recall
        / (
            overall_precision
            + overall_recall
        )
        if overall_precision + overall_recall > 0
        else 0.0
    )

    overall_map50 = float(
        metrics.map50
    )

    overall_map50_95 = float(
        metrics.map
    )

    # --------------------------------------------------------
    # PER-CLASS METRICS
    # --------------------------------------------------------

    per_class_metrics = []

    evaluated_class_ids = set(
        int(class_id)
        for class_id in metrics.ap_class_index
    )

    # Ultralytics per-class metric arrays correspond
    # to ap_class_index, not necessarily all dataset classes.
    metric_class_ids = [
        int(class_id)
        for class_id in metrics.ap_class_index
    ]

    for metric_index, class_id in enumerate(
        metric_class_ids
    ):

        class_name = class_mapping.get(
            class_id,
            f"class_{class_id}",
        )

        precision_value = float(
            metrics.p[metric_index]
        )

        recall_value = float(
            metrics.r[metric_index]
        )

        f1_value = float(
            metrics.f1[metric_index]
        )

        ap50_value = float(
            metrics.class_result(metric_index)[2]
        )

        ap50_95_value = float(
            metrics.class_result(metric_index)[3]
        )

        per_class_metrics.append({
            "class_id": class_id,
            "class_name": class_name,
            "precision": precision_value,
            "recall": recall_value,
            "f1": f1_value,
            "map50": ap50_value,
            "map50_95": ap50_95_value,
            "evaluated": True,
        })

    # Add classes absent from validation labels.
    # They are not assigned fabricated per-class mAP.
    for class_id, class_name in class_mapping.items():

        if class_id not in evaluated_class_ids:

            per_class_metrics.append({
                "class_id": class_id,
                "class_name": class_name,
                "precision": None,
                "recall": None,
                "f1": None,
                "map50": None,
                "map50_95": None,
                "evaluated": False,
            })

    per_class_metrics.sort(
        key=lambda item: item["class_id"]
    )

    # --------------------------------------------------------
    # RESOLVE EVALUATION IMAGES
    # --------------------------------------------------------

    dataset_root = resolve_dataset_root(
        dataset_yaml=dataset_yaml,
        dataset_config=dataset_config,
    )

    image_paths = resolve_split_images(
        split_value=dataset_config[split],
        dataset_root=dataset_root,
    )

    print(
        f"\nImages selected for IoU evaluation: "
        f"{len(image_paths)}"
    )

    # --------------------------------------------------------
    # SEPARATE IOU EVALUATION
    # --------------------------------------------------------

    print(
        "\nRunning separate matched-box IoU evaluation..."
    )

    iou_metrics = evaluate_mean_iou(
        model=model,
        image_paths=image_paths,
        dataset_config=dataset_config,
        class_mapping=class_mapping,
        confidence=iou_confidence,
        iou_threshold=iou_threshold,
        image_size=image_size,
        device=device,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {
        "model_weights": str(weights_path),
        "dataset_yaml": str(dataset_yaml),
        "evaluated_split": split,
        "image_count": len(image_paths),
        "class_count": len(class_mapping),
        "ultralytics_version": __import__(
            "ultralytics"
        ).__version__,
        "overall_metrics": {
            "precision": overall_precision,
            "recall": overall_recall,
            "f1": overall_f1,
            "map50": overall_map50,
            "map50_95": overall_map50_95,
        },
        "per_class_metrics": per_class_metrics,
        "iou_metrics": iou_metrics,
        "results_directory": str(
            results.save_dir
        ),
    }

    results_directory = Path(
        results.save_dir
    )

    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    summary_path = (
        results_directory
        / "evaluation_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # SAVE CLASS METRICS CSV
    # --------------------------------------------------------

    class_metrics_path = (
        results_directory
        / "class_metrics.csv"
    )

    save_class_metrics_csv(
        class_metrics=per_class_metrics,
        output_path=class_metrics_path,
    )

    # --------------------------------------------------------
    # SAVE IOU CSV
    # --------------------------------------------------------

    iou_metrics_path = (
        results_directory
        / "iou_metrics.csv"
    )

    save_iou_metrics_csv(
        iou_metrics=iou_metrics,
        output_path=iou_metrics_path,
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print(
        "\n========== EVALUATION RESULTS =========="
    )

    print(f"Split: {split}")

    print(
        f"Precision: {overall_precision:.4f}"
    )

    print(
        f"Recall: {overall_recall:.4f}"
    )

    print(
        f"F1: {overall_f1:.4f}"
    )

    print(
        f"mAP@0.50: {overall_map50:.4f}"
    )

    print(
        f"mAP@0.50:0.95: {overall_map50_95:.4f}"
    )

    print(
        "\n========== PER-CLASS METRICS =========="
    )

    for class_metric in per_class_metrics:

        if class_metric["evaluated"]:

            print(
                f"{class_metric['class_name']}: "
                f"P={class_metric['precision']:.4f}, "
                f"R={class_metric['recall']:.4f}, "
                f"F1={class_metric['f1']:.4f}, "
                f"mAP50={class_metric['map50']:.4f}, "
                f"mAP50-95={class_metric['map50_95']:.4f}"
            )

        else:

            print(
                f"{class_metric['class_name']}: "
                "Not evaluated (no ground-truth instances)"
            )

    print(
        "\n========== IOU RESULTS =========="
    )

    print(
        f"IoU matching threshold: "
        f"{iou_metrics['iou_threshold']:.2f}"
    )

    print(
        f"Prediction confidence threshold: "
        f"{iou_metrics['prediction_confidence_threshold']:.2f}"
    )

    print(
        f"Matched boxes: "
        f"{iou_metrics['matched_boxes']}"
    )

    print(
        f"Mean IoU: "
        f"{iou_metrics['overall_mean_iou']}"
    )

    print(
        f"True Positives: "
        f"{iou_metrics['true_positives']}"
    )

    print(
        f"False Positives: "
        f"{iou_metrics['false_positives']}"
    )

    print(
        f"False Negatives: "
        f"{iou_metrics['false_negatives']}"
    )

    print(
        f"\nResults saved at: {results_directory}"
    )

    print(
        f"Summary saved at: {summary_path}"
    )

    print(
        f"Class metrics CSV: {class_metrics_path}"
    )

    print(
        f"IoU metrics CSV: {iou_metrics_path}"
    )

    return summary


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate BioDiagramAI YOLO detector."
        )
    )

    parser.add_argument(
        "--weights",
        default=(
            "artifacts/training/biology_detector/"
            "weights/best.pt"
        ),
        help="Path to trained model weights.",
    )

    parser.add_argument(
        "--data",
        default="dataset/yolo/data.yaml",
        help="Path to YOLO dataset YAML.",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Evaluation image size.",
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Evaluation batch size.",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Ultralytics validation confidence threshold.",
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="IoU threshold used for one-to-one box matching.",
    )

    parser.add_argument(
        "--iou-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for separate IoU prediction pass.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Device such as 0 or cpu.",
    )

    parser.add_argument(
        "--project",
        default="artifacts/evaluation",
        help="Evaluation output directory.",
    )

    parser.add_argument(
        "--name",
        default="biology_detector_evaluation",
        help="Evaluation experiment name.",
    )

    args = parser.parse_args()

    evaluate_detector(
        weights_path=args.weights,
        dataset_yaml=args.data,
        split=args.split,
        image_size=args.imgsz,
        batch_size=args.batch,
        confidence=args.conf,
        device=args.device,
        output_directory=args.project,
        experiment_name=args.name,
        iou_threshold=args.iou_threshold,
        iou_confidence=args.iou_conf,
    )


if __name__ == "__main__":
    main()
