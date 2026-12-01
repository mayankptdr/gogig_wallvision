
import json
import random
import shutil
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
ANNOTATION_FILE = ROOT / "data/training/annotations/segmentation_annotations.json"
MANIFEST_FILE = ROOT / "data/training/training_manifest.csv"

OUT = ROOT / "data/training/yolo_seg"

random.seed(42)

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    annotations = json.load(f)

manifest = pd.read_csv(MANIFEST_FILE)

annotation_map = {item["file"]: item for item in annotations}

positive_files = sorted(annotation_map.keys())
negative_files = sorted(
    manifest.loc[manifest["clarity"] == "no_painting", "file"].tolist()
)

random.shuffle(positive_files)

# 80/20 split for positive images.
split_index = max(1, int(len(positive_files) * 0.8))
train_files = positive_files[:split_index]
val_files = positive_files[split_index:]

# Keep one negative image in each split when available.
if len(negative_files) >= 2:
    train_files.append(negative_files[0])
    val_files.append(negative_files[1])
elif len(negative_files) == 1:
    train_files.append(negative_files[0])

splits = {
    "train": train_files,
    "val": val_files,
}

# Recreate only the generated YOLO dataset directory.
if OUT.exists():
    shutil.rmtree(OUT)

for split, filenames in splits.items():
    image_out = OUT / "images" / split
    label_out = OUT / "labels" / split

    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        source_image = IMAGE_DIR / filename
        destination_image = image_out / filename

        if not source_image.exists():
            raise FileNotFoundError(source_image)

        shutil.copy2(source_image, destination_image)

        label_path = label_out / f"{Path(filename).stem}.txt"

        # Empty label file represents a negative image.
        if filename not in annotation_map:
            label_path.write_text("", encoding="utf-8")
            continue

        image = cv2.imread(str(source_image))
        height, width = image.shape[:2]

        polygon = annotation_map[filename]["segmentation_polygon"]

        contour = cv2.approxPolyDP(
            cv2.UMat(
                __import__("numpy").array(
                    polygon, dtype="int32"
                ).reshape(-1, 1, 2)
            ),
            0.003 * cv2.arcLength(
                __import__("numpy").array(
                    polygon, dtype="int32"
                ).reshape(-1, 1, 2),
                True
            ),
            True
        ).get()

        points = contour.reshape(-1, 2)

        if len(points) < 3:
            raise ValueError(f"Invalid polygon: {filename}")

        normalized = []

        for x, y in points:
            normalized.extend([
                max(0.0, min(1.0, float(x) / width)),
                max(0.0, min(1.0, float(y) / height))
            ])

        line = "0 " + " ".join(f"{v:.6f}" for v in normalized)
        label_path.write_text(line + "\n", encoding="utf-8")

# Create YOLO dataset configuration.
yaml_text = f"""path: {OUT.as_posix()}
train: images/train
val: images/val

names:
  0: wall_painting
"""

(OUT / "data.yaml").write_text(yaml_text, encoding="utf-8")

print("\n========== YOLO DATASET ==========")
print("Training images:", len(train_files))
print("Validation images:", len(val_files))
print("Positive images:", len(positive_files))
print("Negative images:", len(negative_files))
print("Dataset config:", OUT / "data.yaml")
print("=================================")
