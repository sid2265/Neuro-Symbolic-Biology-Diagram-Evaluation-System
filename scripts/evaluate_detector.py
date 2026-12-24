"""Evaluate object detector performance using ground-truth annotations.

Expected JSON input format:

{
    "images": [
        {
            "image_id": "image_001",
            "ground_truth": [
                {"class_name": "cell", "bbox": [10, 10, 100, 100]}
            ],
            "predictions": [
                {
                    "class_name": "cell",
                    "bbox": [12, 12, 98, 98],
                    "confidence": 0.95
                }
            ],
            "baseline_predictions": []
        }
    ]
}

Bounding boxes use [x_min, y_min, x_max, y_max].
Baseline predictions are optional.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def calculate_iou(box_a, box_b):
    """Calculate Intersection over Union for two bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)
    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union_area = area_a + area_b - intersection_area

    if union_area == 0:
        return 0.0

    return intersection_area / union_area


def validate_box(box):
    """Validate a bounding box."""
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(
            "Each bounding box must be a list of four coordinates."
        )

    coordinates = [float(value) for value in box]

    x_min, y_min, x_max, y_max = coordinates

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Bounding boxes must have positive width and height.")

    return coordinates


def validate_annotation(annotation, is_prediction=False):
    """Validate and normalize an annotation."""
    if not isinstance(annotation, dict):
        raise ValueError("Each annotation must be a JSON object.")

    class_name = annotation.get("class_name")

    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("Each annotation must have a class_name.")

    normalized = {
        "class_name": class_name.strip(),
        "bbox": validate_box(annotation.get("bbox")),
    }

    if is_prediction:
        confidence = float(annotation.get("confidence", 1.0))

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Prediction confidence must be between 0 and 1.")

        normalized["confidence"] = confidence

    return normalized


def match_detections(ground_truth, predictions, iou_threshold):
    """Match predictions to ground-truth boxes using greedy IoU matching."""
    candidates = []

    for prediction_index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(ground_truth):
            if prediction["class_name"] != truth["class_name"]:
                continue

            iou = calculate_iou(
                prediction["bbox"],
                truth["bbox"],
            )

            if iou >= iou_threshold:
                candidates.append(
                    (iou, prediction_index, truth_index)
                )

    candidates.sort(reverse=True)

    matched_predictions = set()
    matched_truth = set()

    for _, prediction_index, truth_index in candidates:
        if (
            prediction_index not in matched_predictions
            and truth_index not in matched_truth
        ):
            matched_predictions.add(prediction_index)
            matched_truth.add(truth_index)

    return matched_predictions, matched_truth


def calculate_metrics(true_positives, false_positives, false_negatives):
    """Calculate precision, recall, and F1-score."""
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = (
        true_positives / precision_denominator
        if precision_denominator
        else 0.0
    )

    recall = (
        true_positives / recall_denominator
        if recall_denominator
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
    }


def evaluate_predictions(
    images,
    iou_threshold=0.5,
    confidence_threshold=0.0,
    prediction_key="predictions",
):
    """Evaluate predictions and return metrics with error analysis."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be greater than 0 and at most 1.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    class_counts = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    false_positive_errors = []
    missed_detection_errors = []

    for image in images:
        image_id = image.get("image_id", "unknown")

        ground_truth = [
            validate_annotation(item)
            for item in image.get("ground_truth", [])
        ]

        predictions = [
            validate_annotation(item, is_prediction=True)
            for item in image.get(prediction_key, [])
        ]

        predictions = [
            item for item in predictions
            if item.get("confidence", 1.0) >= confidence_threshold
        ]

        matched_predictions, matched_truth = match_detections(
            ground_truth,
            predictions,
            iou_threshold,
        )

        for index, prediction in enumerate(predictions):
            class_name = prediction["class_name"]

            if index in matched_predictions:
                class_counts[class_name]["tp"] += 1
                total_tp += 1
            else:
                class_counts[class_name]["fp"] += 1
                total_fp += 1

                false_positive_errors.append(
                    {
                        "image_id": image_id,
                        "predicted_class": class_name,
                        "bbox": prediction["bbox"],
                        "reason": "No matching ground-truth detection.",
                    }
                )

        for index, truth in enumerate(ground_truth):
            if index not in matched_truth:
                class_name = truth["class_name"]
                class_counts[class_name]["fn"] += 1
                total_fn += 1

                missed_detection_errors.append(
                    {
                        "image_id": image_id,
                        "missed_class": class_name,
                        "bbox": truth["bbox"],
                        "reason": "No matching prediction.",
                    }
                )

    per_class = {}

    for class_name in sorted(class_counts):
        counts = class_counts[class_name]

        per_class[class_name] = calculate_metrics(
            counts["tp"],
            counts["fp"],
            counts["fn"],
        )

    return {
        "overall": calculate_metrics(total_tp, total_fp, total_fn),
        "per_class": per_class,
        "error_analysis": {
            "false_positives": false_positive_errors,
            "missed_detections": missed_detection_errors,
        },
    }


def evaluate_dataset(data, iou_threshold=0.5, confidence_threshold=0.0):
    """Evaluate detector predictions and optional baseline predictions."""
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise ValueError("Input JSON must contain an 'images' list.")

    if not data["images"]:
        raise ValueError("The evaluation dataset contains no images.")

    detector_results = evaluate_predictions(
        data["images"],
        iou_threshold,
        confidence_threshold,
        prediction_key="predictions",
    )

    result = {
        "evaluation_settings": {
            "iou_threshold": iou_threshold,
            "confidence_threshold": confidence_threshold,
            "image_count": len(data["images"]),
        },
        "detector_results": detector_results,
    }

    has_baseline = any(
        "baseline_predictions" in image
        for image in data["images"]
    )

    if has_baseline:
        result["baseline_results"] = evaluate_predictions(
            data["images"],
            iou_threshold,
            confidence_threshold,
            prediction_key="baseline_predictions",
        )
    else:
        result["baseline_results"] = None

    return result


def main():
    """Run detector evaluation from the command line."""
    parser = argparse.ArgumentParser(
        description="Evaluate biology diagram object detector performance."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to JSON file containing ground truth and predictions.",
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum IoU for a detection to count as a match.",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Minimum prediction confidence.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")

    try:
        with input_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        results = evaluate_dataset(
            data,
            iou_threshold=args.iou_threshold,
            confidence_threshold=args.confidence_threshold,
        )

        print(json.dumps(results, indent=4))

    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
