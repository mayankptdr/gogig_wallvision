
import os
import csv
import json
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    ROOT, "runs", "wallvision", "segmentation_v2",
    "weights", "best.pt"
)

IMAGE_DIR = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples", "images"
)

LABELS_PATH = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples", "labels.csv"
)

BATCH_JSON = os.path.join(
    ROOT, "outputs", "batch_measurement",
    "batch_measurement_results.json"
)

OUTPUT_DIR = os.path.join(ROOT, "outputs", "visibility_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def calculate_image_metrics(image, mask=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(
        gray, cv2.CV_64F
    ).var())

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    metrics = {
        "blur_score": round(blur_score, 3),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3)
    }

    if mask is not None:
        binary = mask > 0
        area = int(np.count_nonzero(binary))

        metrics["mask_area_px"] = area
        metrics["mask_coverage_ratio"] = round(
            area / max(image.shape[0] * image.shape[1], 1), 5
        )

        if area > 0:
            ys, xs = np.where(binary)
            metrics["mask_bbox_width_px"] = int(xs.max() - xs.min() + 1)
            metrics["mask_bbox_height_px"] = int(ys.max() - ys.min() + 1)

            roi = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            metrics["painting_region_blur_score"] = round(
                float(cv2.Laplacian(roi, cv2.CV_64F).var()), 3
            )

    return metrics


print("Loading YOLO V2...")
model = YOLO(MODEL_PATH)

labels = pd.read_csv(LABELS_PATH)
label_map = {
    row["file"]: row
    for _, row in labels.iterrows()
}

with open(BATCH_JSON, "r", encoding="utf-8") as file:
    batch_results = json.load(file)

batch_map = {
    item["image"]: item
    for item in batch_results
}

results = []

image_files = sorted(
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

for index, filename in enumerate(image_files, 1):
    image_path = os.path.join(IMAGE_DIR, filename)
    image = cv2.imread(image_path)

    if image is None:
        print(f"[{index}/{len(image_files)}] {filename}: read error")
        continue

    batch_item = batch_map.get(filename, {})
    label = label_map.get(filename)

    metrics = calculate_image_metrics(image)

    detected = bool(batch_item.get("painting_detected", False))
    status = batch_item.get("status", "unknown")

    mask = None

    if detected:
        prediction = model.predict(
            source=image,
            conf=0.25,
            iou=0.50,
            imgsz=640,
            device="cpu",
            verbose=False
        )[0]

        if prediction.masks is not None and len(prediction.masks.xy):
            scores = prediction.boxes.conf.cpu().numpy()
            best_index = int(np.argmax(scores))

            polygon = prediction.masks.xy[best_index]
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

            if len(polygon) >= 3:
                cv2.fillPoly(
                    mask,
                    [np.round(polygon).astype(np.int32)],
                    255
                )

                metrics.update(calculate_image_metrics(image, mask))

    actual_clarity = None
    actual_surroundings = None

    if label is not None:
        actual_clarity = (
            None if pd.isna(label["draft_painting_clarity"])
            else str(label["draft_painting_clarity"])
        )
        actual_surroundings = (
            None if pd.isna(label["draft_surroundings"])
            else str(label["draft_surroundings"])
        )

    # Do not claim obstruction classes from blur or brightness alone.
    clarity_assessment = (
        "no_painting_candidate" if not detected
        else "needs_review"
    )

    surroundings_assessment = "needs_review"

    results.append({
        "image": filename,
        "painting_detected": detected,
        "detection_status": status,
        "clarity_assessment": clarity_assessment,
        "surroundings_assessment": surroundings_assessment,
        "actual_painting_clarity": actual_clarity,
        "actual_surroundings": actual_surroundings,
        **metrics
    })

    print(
        f"[{index}/{len(image_files)}] {filename}: "
        f"detection={detected}, clarity={clarity_assessment}"
    )


json_path = os.path.join(
    OUTPUT_DIR, "visibility_analysis_results.json"
)

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

csv_path = os.path.join(
    OUTPUT_DIR, "visibility_analysis_results.csv"
)

fieldnames = sorted({
    key for item in results for key in item.keys()
})

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print("\n========== VISIBILITY ANALYSIS ==========")
print(f"Images analyzed: {len(results)}")
print(
    "Painting detections:",
    sum(item["painting_detected"] for item in results)
)
print(
    "Needs manual clarity review:",
    sum(item["clarity_assessment"] == "needs_review" for item in results)
)
print(
    "Needs manual surroundings review:",
    sum(item["surroundings_assessment"] == "needs_review" for item in results)
)
print(f"CSV: {csv_path}")
print(f"JSON: {json_path}")
print("=========================================")
