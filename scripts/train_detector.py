
"""
BioDiagramAI YOLO detector training script.

Reads training configuration from configs/model.yaml and
trains a YOLO object detector using a YOLO-compatible dataset.

The dataset YAML should be provided by the CVAT export or
prepared after annotation export and dataset splitting.

Run:
    python scripts/train_detector.py

Run with custom config:
    python scripts/train_detector.py --config configs/model.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict[str, Any]:
    """
    Load a YAML file and ensure it contains a dictionary.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML dictionary in {path}"
        )

    return data


def resolve_project_path(path: str | Path) -> Path:
    """
    Resolve relative paths from the repository root.
    """

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def validate_dataset_yaml(
    dataset_yaml_path: Path,
) -> dict[str, Any]:
    """
    Validate basic YOLO dataset YAML structure.
    """

    dataset_config = load_yaml(dataset_yaml_path)

    required_keys = {"train", "val", "names"}

    missing = required_keys - dataset_config.keys()

    if missing:
        raise ValueError(
            "Dataset YAML is missing required keys: "
            + ", ".join(sorted(missing))
        )

    names = dataset_config["names"]

    if isinstance(names, list):

        class_count = len(names)

    elif isinstance(names, dict):

        class_count = len(names)

        # Ensure class IDs are sequential from zero.
        expected_ids = list(range(class_count))

        try:
            actual_ids = sorted(
                int(key) for key in names.keys()
            )

        except (ValueError, TypeError):
            raise ValueError(
                "Dataset class IDs must be integers."
            )

        if actual_ids != expected_ids:
            raise ValueError(
                "Dataset class IDs must start at 0 "
                "and be sequential."
            )

    else:
        raise ValueError(
            "Dataset 'names' must be a list or dictionary."
        )

    if class_count == 0:
        raise ValueError(
            "Dataset must contain at least one class."
        )

    if "nc" in dataset_config:
        if int(dataset_config["nc"]) != class_count:
            raise ValueError(
                "Dataset 'nc' does not match "
                "the number of classes."
            )

    print(f"Dataset classes: {class_count}")
    print(f"Class names: {names}")

    return dataset_config


def train_detector(
    config_path: str | Path = "configs/model.yaml",
) -> Path:
    """
    Train a YOLO detector using the configured dataset.

    Returns:
        Configured training output directory.
    """

    config_path = resolve_project_path(config_path)

    config = load_yaml(config_path)

    model_config = config.get("model", {})
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    output_config = config.get("output", {})

    architecture = model_config.get(
        "architecture",
        "yolov8n.pt",
    )

    dataset_yaml = dataset_config.get("yaml_path")

    if not dataset_yaml:
        raise ValueError(
            "Dataset YAML path is missing "
            "in configs/model.yaml"
        )

    dataset_yaml_path = resolve_project_path(
        dataset_yaml
    )

    validate_dataset_yaml(dataset_yaml_path)

    # Load pretrained YOLO architecture or weights.
    model = YOLO(architecture)

    # Prepare training output configuration.
    project_path = resolve_project_path(
        output_config.get(
            "project",
            "artifacts/training",
        )
    )

    experiment_name = output_config.get(
        "experiment_name",
        "biology_detector",
    )

    save_dir = project_path / experiment_name

    # Prepare training arguments.
    train_args: dict[str, Any] = {
        "data": str(dataset_yaml_path),
        "epochs": int(
            training_config.get("epochs", 50)
        ),
        "imgsz": int(
            training_config.get("image_size", 640)
        ),
        "batch": int(
            training_config.get("batch_size", 8)
        ),
        "workers": int(
            training_config.get("workers", 4)
        ),
        "patience": int(
            training_config.get("patience", 10)
        ),
        "seed": int(
            training_config.get("seed", 42)
        ),
        "project": str(project_path),
        "name": experiment_name,
        "save_period": int(
            output_config.get("save_period", 10)
        ),
        "exist_ok": bool(
            output_config.get("exist_ok", True)
        ),
    }

    device = training_config.get("device")

    if device is not None:
        train_args["device"] = device

    print("\nStarting YOLO training...")
    print(f"Architecture: {architecture}")
    print(f"Dataset: {dataset_yaml_path}")
    print(f"Epochs: {train_args['epochs']}")
    print(f"Image size: {train_args['imgsz']}")
    print(f"Batch size: {train_args['batch']}")
    print(f"Output directory: {save_dir}")

    # Start model training.
    model.train(**train_args)

    print("\nTraining completed.")

    # Locate the saved model weights.
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    if best_weights.exists():
        print(f"Best weights: {best_weights}")
    else:
        print(
            "Best weights not found at expected path: "
            f"{best_weights}"
        )

    if last_weights.exists():
        print(f"Last weights: {last_weights}")
    else:
        print(
            "Last weights not found at expected path: "
            f"{last_weights}"
        )

    print(f"\nTraining results saved to: {save_dir}")

    return save_dir


def main() -> None:
    """
    Command-line entry point.
    """

    parser = argparse.ArgumentParser(
        description="Train BioDiagramAI YOLO detector."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/model.yaml",
        help="Path to training configuration YAML.",
    )

    args = parser.parse_args()

    train_detector(
        config_path=args.config
    )


if __name__ == "__main__":
    main()
