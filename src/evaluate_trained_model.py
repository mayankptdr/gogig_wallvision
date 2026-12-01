
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
CSV_PATH = ROOT / "data/wall-painting-assignment-samples/labels.csv"

MODEL_PATH = ROOT / "runs/wallvision/segmentation_v2/weights/best.pt"

OUT_DIR = ROOT / "outputs/trained_model_v2_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(CSV_PATH)
label_map = dict(zip(labels["file"], labels["draft_painting_clarity"]))

model = YOLO(str(MODEL_PATH))

results = model.predict(
    source=str(IMAGE_DIR),
    imgsz=640,
    conf=0.35,
    iou=0.50,
    verbose=False
)

rows = []

for result in results:
    filename = Path(result.path).name
    actual = label_map[filename]
    actual_found = actual != "no_painting"

    count = len(result.boxes) if result.boxes is not None else 0
    predicted_found = count > 0

    if count:
        confidences = result.boxes.conf.cpu().numpy()
        best_idx = int(confidences.argmax())
        best_conf = float(confidences[best_idx])
        best_box = result.boxes.xyxy[best_idx].cpu().numpy().tolist()
    else:
        best_conf = None
        best_box = None

    rows.append({
        "file": filename,
        "actual_label": actual,
        "actual_found": actual_found,
        "predicted_found": predicted_found,
        "detection_count": count,
        "best_confidence": best_conf,
        "best_box_xyxy": best_box,
        "correct": actual_found == predicted_found
    })

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "image_level_predictions.csv", index=False)

tp = int((df.actual_found & df.predicted_found).sum())
tn = int((~df.actual_found & ~df.predicted_found).sum())
fp = int((~df.actual_found & df.predicted_found).sum())
fn = int((df.actual_found & ~df.predicted_found).sum())

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
accuracy = (tp + tn) / len(df)

print("\n========== V2 EVALUATION ==========")
print("Images:", len(df))
print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

print("\nMultiple detections:")
print(df[df.detection_count > 1][["file", "detection_count"]].to_string(index=False))

print("\nIncorrect predictions:")
print(df[~df.correct][["file", "actual_label", "predicted_found"]].to_string(index=False))

print("\nSaved:", OUT_DIR / "image_level_predictions.csv")
print("==================================")
