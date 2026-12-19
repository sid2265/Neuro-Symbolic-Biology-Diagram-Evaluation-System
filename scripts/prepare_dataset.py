
"""
Prepare the biological diagram dataset.

Features:
- Scans category folders for supported image files.
- Detects exact duplicate files using SHA-256 hashes.
- Checks image readability when Pillow is installed.
- Generates dataset/dataset_manifest.csv.
- Never deletes or modifies original images.
"""

import argparse
import csv
import hashlib
from pathlib import Path

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def calculate_hash(file_path):
    """Calculate SHA-256 hash of a file."""
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def check_image_readability(file_path):
    """Check image validity if Pillow is installed."""
    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        with Image.open(file_path) as image:
            image.verify()
        return True
    except Exception:
        return False

def prepare_dataset(dataset_dir):
    raw_dir = dataset_dir / "images" / "raw"
    manifest_path = dataset_dir / "dataset_manifest.csv"

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw image directory not found: {raw_dir}"
        )

    image_records = []
    hash_records = {}
    duplicate_files = []
    invalid_files = []
    unreadable_files = []
    readability_checked = 0

    category_dirs = sorted(
        folder for folder in raw_dir.iterdir()
        if folder.is_dir()
    )

    if not category_dirs:
        raise ValueError("No category folders found in raw image directory.")

    for category_dir in category_dirs:
        category = category_dir.name

        files = sorted(
            file for file in category_dir.rglob("*")
            if file.is_file()
        )

        for file_path in files:
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            relative_path = file_path.relative_to(PROJECT_ROOT).as_posix()

            try:
                file_hash = calculate_hash(file_path)
            except OSError as error:
                invalid_files.append((relative_path, str(error)))
                continue

            if file_hash in hash_records:
                duplicate_files.append(
                    (relative_path, hash_records[file_hash])
                )
            else:
                hash_records[file_hash] = relative_path

            readable = check_image_readability(file_path)

            if readable is not None:
                readability_checked += 1

                if not readable:
                    unreadable_files.append(relative_path)

            image_records.append({
                "image_id": file_path.stem,
                "category": category,
                "image_path": relative_path,
                "split": "",
                "annotation_path": ""
            })

    # Write the dataset manifest.
    with manifest_path.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        fieldnames = [
            "image_id",
            "category",
            "image_path",
            "split",
            "annotation_path"
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(image_records)

    # Print summary.
    print("\nDATASET PREPARATION SUMMARY")
    print("-" * 45)

    for category_dir in category_dirs:
        category = category_dir.name
        count = sum(
            1 for record in image_records
            if record["category"] == category
        )
        print(f"{category}: {count}")

    print("-" * 45)
    print(f"Total supported images: {len(image_records)}")
    print(f"Exact duplicate files: {len(duplicate_files)}")
    print(f"Unreadable images: {len(unreadable_files)}")
    print(f"Files with read errors: {len(invalid_files)}")

    if readability_checked == 0:
        print("Image readability: Not checked (Pillow unavailable)")
    else:
        print(f"Images checked for readability: {readability_checked}")

    print(f"\nManifest saved to: {manifest_path}")

    if duplicate_files:
        print("\nDUPLICATES (not deleted):")
        for duplicate, original in duplicate_files:
            print(f"{duplicate} matches {original}")

    if unreadable_files:
        print("\nUNREADABLE IMAGES:")
        for file_path in unreadable_files:
            print(file_path)

    if invalid_files:
        print("\nFILES WITH READ ERRORS:")
        for file_path, error in invalid_files:
            print(f"{file_path}: {error}")

def main():
    parser = argparse.ArgumentParser(
        description="Prepare the BioDiagramAI image dataset."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset",
        help="Path to the dataset directory."
    )

    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()

    try:
        prepare_dataset(dataset_dir)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"Error: {error}")

if __name__ == "__main__":
    main()