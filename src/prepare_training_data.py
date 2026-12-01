
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "data/wall-painting-assignment-samples/labels.csv"
RESULT_PATH = ROOT / "outputs/debug/batch_pilot/pilot_results.json"
OUT_DIR = ROOT / "data/training"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load CSV labels and model predictions
labels = pd.read_csv(CSV_PATH)

with open(RESULT_PATH, "r", encoding="utf-8") as f:
    predictions = json.load(f)

# Index predictions by image filename
prediction_map = {
    item["file"]: item
    for item in predictions
    if "file" in item
}

rows = []

for _, label in labels.iterrows():
    filename = label["file"]
    pred = prediction_map.get(filename, {})

    box = pred.get("box_xyxy_px")

    rows.append({
        "file": filename,
        "image_width_px": pred.get("image_width_px"),
        "image_height_px": pred.get("image_height_px"),
        "painting_found": pred.get("painting_found", False),
        "bbox_xyxy_px": json.dumps(box) if box else None,
        "width_ft": label["width_ft_entered"],
        "height_ft": label["height_ft_entered"],
        "clarity": label["draft_painting_clarity"],
        "surroundings": label["draft_surroundings"],
        "detection_confidence": pred.get("detection_confidence"),
        "detected_phrase": pred.get("detected_phrase"),
        "segmentation_score": pred.get("segmentation_score"),
        "processing_seconds": pred.get("processing_seconds"),
    })

df = pd.DataFrame(rows)

output_path = OUT_DIR / "training_manifest.csv"
df.to_csv(output_path, index=False)

print("\n========== TRAINING DATA SUMMARY ==========")
print("Total images:", len(df))
print("Prediction matches:", df["detection_confidence"].notna().sum())
print("Missing predictions:", df["detection_confidence"].isna().sum())
print("Painting labels:", (df["clarity"] != "no_painting").sum())
print("No-painting labels:", (df["clarity"] == "no_painting").sum())
print("\nClarity distribution:")
print(df["clarity"].value_counts(dropna=False))
print("\nSurroundings distribution:")
print(df["surroundings"].value_counts(dropna=False))
print("\nSaved:", output_path)
print("===========================================\n")
