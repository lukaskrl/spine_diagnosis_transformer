#%%
import json
import os
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import SimpleITK as sitk


BASE_PATH = Path("/home/lukas/data/ARTILLERY")
CSV_PATH = BASE_PATH / "dataset_individual_veretbrae.csv"
BINARY_DIR = BASE_PATH / "individual_binary_images_64x64x64"
ANNOTATIONS_DIR = BASE_PATH / "annotations"
TARGET_SIZE = (64, 64, 64)


def resize_image(image: sitk.Image, new_size: Tuple[int, int, int]) -> sitk.Image:
    """Resize a SimpleITK image to a new size."""
    original_size = image.GetSize()
    scale_factors = [new_size[i] / original_size[i] for i in range(len(new_size))]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(
        [image.GetSpacing()[i] / scale_factors[i] for i in range(len(scale_factors))]
    )
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)


def to_float(value: object) -> Optional[float]:
    """Convert a value to float, returning None if conversion fails."""
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def relative_to_base(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_PATH))
    except ValueError:
        return str(path)


def main() -> None:
    ensure_dir(BINARY_DIR)
    ensure_dir(ANNOTATIONS_DIR)

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} vertebra entries from CSV")

    data = {
        "info": {
            "description": "ARTILLERY individual vertebrae dataset",
            "version": "1.0",
            "year": 2025,
            "contributor": "Lukas",
            "date_created": "2025/01/01",
        },
        "images": [],
    }

    entry_id = 0
    skipped_missing_paths = 0
    skipped_missing_targets = 0

    for idx, row in df.iterrows():
        art_id = str(row.get("image_id", "")).strip()
        vertebra_label = row.get("label")
        image_path = Path(str(row.get("cropped_image_path", "")).strip())
        segmentation_path = row.get("cropped_segmentation_path")
        trabecular_path = row.get("cropped_trabecular_path")

        # Basic validation
        if not art_id or art_id == "nan":
            print(f"[Row {idx}] Missing ART ID. Skipping.")
            continue
        if pd.isna(vertebra_label):
            print(f"[Row {idx}] Missing vertebra label. Skipping.")
            continue
        if not image_path.exists():
            skipped_missing_paths += 1
            print(f"[Row {idx}] Cropped image missing: {image_path}")
            continue

        bmd = to_float(row.get("BMD"))
        age = to_float(row.get("Age"))
        t_score = to_float(row.get("T_score"))
        z_score = to_float(row.get("Z_score"))
        time_gap = to_float(row.get("time_gap"))

        if bmd is None:
            skipped_missing_targets += 1
            print(f"[Row {idx}] Missing BMD target. Skipping.")
            continue

        try:
            ct_image = sitk.ReadImage(str(image_path))
        except Exception as exc:
            print(f"[Row {idx}] Failed to read image {image_path}: {exc}")
            continue

        image_size = ct_image.GetSize()
        image_spacing = ct_image.GetSpacing()
        image_origin = ct_image.GetOrigin()
        image_direction = ct_image.GetDirection()

        try:
            resized = resize_image(ct_image, TARGET_SIZE)
            resized_array = sitk.GetArrayFromImage(resized)
        except Exception as exc:
            print(f"[Row {idx}] Failed to resize image {image_path}: {exc}")
            continue

        binary_filename = f"{art_id}_label_{int(vertebra_label):02d}.npy"
        binary_path = BINARY_DIR / binary_filename
        np.save(binary_path, resized_array)

        entry_id += 1
        image_entry = {
            "id": entry_id,
            "file_name": image_path.name,
            "art_id": art_id,
            "vertebra_label": int(vertebra_label),
            "cropped_image_path": relative_to_base(image_path),
            "cropped_segmentation_path": relative_to_base(Path(segmentation_path))
            if isinstance(segmentation_path, str) and segmentation_path
            else None,
            "cropped_trabecular_path": relative_to_base(Path(trabecular_path))
            if isinstance(trabecular_path, str) and trabecular_path
            else None,
            "image_size": list(image_size),
            "image_spacing": list(image_spacing),
            "image_origin": list(image_origin),
            "image_direction": list(image_direction),
            "binary_path": relative_to_base(binary_path),
            "bmd": bmd,
            "age": age,
            "t_score": t_score,
            "z_score": z_score,
            "time_gap": time_gap,
            "ct_date": None,
            "bmd_date": None,
        }

        data["images"].append(image_entry)

    print(f"\nCreated {len(data['images'])} vertebra entries")
    print(f"Skipped missing images: {skipped_missing_paths}")
    print(f"Skipped missing targets: {skipped_missing_targets}")

    all_json = ANNOTATIONS_DIR / "artillery_individual_all.json"
    with open(all_json, "w") as f:
        json.dump(data, f, indent=4)
    print(f"All entries JSON written to {all_json}")

    valid_ids = [
        img["id"] for img in data["images"] if img.get("time_gap") is not None and img["time_gap"] <= 6
    ]
    np.random.shuffle(valid_ids)

    split = int(0.8 * len(valid_ids))
    train_ids = set(valid_ids[:split])
    val_ids = set(valid_ids[split:])

    train_data = {
        "info": data["info"],
        "images": [img for img in data["images"] if img["id"] in train_ids],
    }
    val_data = {
        "info": data["info"],
        "images": [img for img in data["images"] if img["id"] in val_ids],
    }

    train_json = ANNOTATIONS_DIR / "artillery_individual_train_6months.json"
    val_json = ANNOTATIONS_DIR / "artillery_individual_val_6months.json"

    with open(train_json, "w") as f:
        json.dump(train_data, f, indent=4)
    with open(val_json, "w") as f:
        json.dump(val_data, f, indent=4)

    print(
        f"Train split ({len(train_data['images'])} entries) saved to {train_json}"
    )
    print(
        f"Val split ({len(val_data['images'])} entries) saved to {val_json}"
    )

    bmd_values: List[float] = [
        img["bmd"] for img in data["images"] if img.get("bmd") is not None
    ]
    if bmd_values:
        print("\nBMD statistics:")
        print(f"  Count: {len(bmd_values)}")
        print(f"  Mean: {np.mean(bmd_values):.3f}")
        print(f"  Std: {np.std(bmd_values):.3f}")
        print(f"  Min: {np.min(bmd_values):.3f}")
        print(f"  Max: {np.max(bmd_values):.3f}")


if __name__ == "__main__":
    main()

