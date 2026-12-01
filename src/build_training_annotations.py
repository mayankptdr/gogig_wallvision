
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
MANIFEST_PATH = ROOT / "data/training/training_manifest.csv"
MASK_DIR = ROOT / "outputs/debug/batch_pilot"

OUT_DIR = ROOT / "data/training"
ANNOTATION_DIR = OUT_DIR / "annotations"
ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

segmentation_annotations = []
updated_rows = []

for _, row in df.iterrows():
    filename = row["file"]
    stem = Path(filename).stem

    image_path = IMAGE_DIR / filename
    mask_path = MASK_DIR / f"{stem}_mask.png"

    clarity = row["clarity"]
    is_positive = clarity != "no_painting"

    item = row.to_dict()
    item["mask_path"] = None
    item["mask_available"] = False
    item["bbox_from_mask"] = None
    item["segmentation_polygon"] = None

    # No-painting images must not become positive mask examples.
    if not is_positive:
        item["painting_found"] = False
        updated_rows.append(item)
        continue

    if not mask_path.exists():
        updated_rows.append(item)
        continue

    if not image_path.exists():
        print(f"WARNING: Image missing: {filename}")
        updated_rows.append(item)
        continue

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print(f"WARNING: Could not read image/mask: {filename}")
        updated_rows.append(item)
        continue

    height, width = image.shape[:2]

    if mask.shape[:2] != (height, width):
        print(f"WARNING: Mask size mismatch: {filename}")
        updated_rows.append(item)
        continue

    binary = (mask > 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print(f"WARNING: Empty mask: {filename}")
        updated_rows.append(item)
        continue

    largest = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)

    if w <= 0 or h <= 0:
        updated_rows.append(item)
        continue

    polygon = largest.reshape(-1, 2).astype(int).tolist()

    annotation = {
        "file": filename,
        "image_width_px": width,
        "image_height_px": height,
        "bbox_xyxy_px": [x, y, x + w, y + h],
        "bbox_xywh_px": [x, y, w, h],
        "segmentation_polygon": polygon,
        "mask_path": str(mask_path.relative_to(ROOT)),
        "width_ft": row["width_ft"],
        "height_ft": row["height_ft"],
        "clarity": clarity,
        "surroundings": row["surroundings"],
    }

    segmentation_annotations.append(annotation)

    item["mask_path"] = str(mask_path.relative_to(ROOT))
    item["mask_available"] = True
    item["bbox_from_mask"] = json.dumps([x, y, x + w, y + h])
    item["segmentation_polygon"] = json.dumps(polygon)

    updated_rows.append(item)

# Save updated full manifest.
updated_df = pd.DataFrame(updated_rows)
updated_df.to_csv(OUT_DIR / "training_manifest.csv", index=False)

# Save segmentation annotations.
annotation_path = ANNOTATION_DIR / "segmentation_annotations.json"

with open(annotation_path, "w", encoding="utf-8") as f:
    json.dump(segmentation_annotations, f, indent=2)

# Save classification dataset separately.
classification_df = updated_df[
    ["file", "clarity", "surroundings"]
].copy()

classification_df.to_csv(
    OUT_DIR / "classification_labels.csv",
    index=False
)

print("\n========== ANNOTATION SUMMARY ==========")
print("Total images:", len(updated_df))
print("Positive painting images:", (updated_df["clarity"] != "no_painting").sum())
print("No-painting images:", (updated_df["clarity"] == "no_painting").sum())
print("Usable segmentation masks:", len(segmentation_annotations))
print(
    "Positive images missing masks:",
    (
        (updated_df["clarity"] != "no_painting")
        & (~updated_df["mask_available"])
    ).sum()
)
print("\nSaved files:")
print(OUT_DIR / "training_manifest.csv")
print(annotation_path)
print(OUT_DIR / "classification_labels.csv")
print("========================================")
