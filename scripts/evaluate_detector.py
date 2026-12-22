"""
BioDiagramAI YOLO Detector Evaluation

Evaluates a trained YOLO detector on the validation or test split.

Metrics:
- Precision
- Recall
- mAP@0.50
- mAP@0.50:0.95
- Per-class mAP
- Confusion matrix
- Precision-recall curve
- F1 curve

Run:
    python scripts/evaluate_detector.py

    python scripts/evaluate_detector.py --split val

    python scripts/evaluate_detector.py \
        --weights artifacts/training/biology_detector/weights/best.pt \
        --data dataset/yolo/data.yaml \
        --split test
"""

import argparse
import json
from pathlib import Path

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_value):
    """Resolve relative paths from the project root."""
    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_dataset_config(data_path):
    """Load and validate YOLO dataset configuration."""

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_path}"
        )

    with open(data_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Dataset YAML must contain a valid dictionary."
        )

    if "names" not in config:
        raise ValueError(
            "Dataset YAML must contain class names under 'names'."
        )

    return config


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
):
    """Evaluate trained YOLO detector."""

    weights_path = resolve_path(weights_path)
    dataset_yaml = resolve_path(dataset_yaml)
    output_directory = resolve_path(output_directory)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    dataset_config = load_dataset_config(dataset_yaml)

    if split not in dataset_config:
        raise ValueError(
            f"Split '{split}' is not defined in the dataset YAML."
        )

    print("Loading trained detector...")
    model = YOLO(str(weights_path))

    print(f"Evaluating on {split} split...")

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

    results = model.val(**validation_args)

    metrics = results.box

    summary = {
        "model_weights": str(weights_path),
        "dataset_yaml": str(dataset_yaml),
        "evaluated_split": split,
        "precision": float(metrics.mp),
        "recall": float(metrics.mr),
        "map50": float(metrics.map50),
        "map50_95": float(metrics.map),
        "per_class_map50_95": metrics.maps.tolist(),
        "results_directory": str(results.save_dir),
    }

    results_directory = Path(results.save_dir)

    summary_path = (
        results_directory / "evaluation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Split: {split}")
    print(f"Precision: {metrics.mp:.4f}")
    print(f"Recall: {metrics.mr:.4f}")
    print(f"mAP@0.50: {metrics.map50:.4f}")
    print(f"mAP@0.50:0.95: {metrics.map:.4f}")

    print("\nPer-class mAP@0.50:0.95:")
    for class_id, class_map in enumerate(metrics.maps):
        class_name = dataset_config["names"][class_id]
        print(f"{class_name}: {class_map:.4f}")

    print(f"\nResults saved at: {results_directory}")
    print(f"Summary saved at: {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate BioDiagramAI YOLO detector"
    )

    parser.add_argument(
        "--weights",
        default="artifacts/training/biology_detector/weights/best.pt",
        help="Path to trained model weights",
    )

    parser.add_argument(
        "--data",
        default="dataset/yolo/data.yaml",
        help="Path to YOLO dataset YAML",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Dataset split to evaluate",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Evaluation image size",
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Evaluation batch size",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Device such as 0 or cpu",
    )

    parser.add_argument(
        "--project",
        default="artifacts/evaluation",
        help="Evaluation output directory",
    )

    parser.add_argument(
        "--name",
        default="biology_detector_evaluation",
        help="Evaluation experiment name",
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
    )


if __name__ == "__main__":
    main()