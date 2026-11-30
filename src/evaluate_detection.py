import json
import pandas as pd
from pathlib import Path

root = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")

labels_path = root / "data/wall-painting-assignment-samples/labels.csv"
results_path = root / "outputs/debug/batch_pilot/pilot_results.json"

labels = pd.read_csv(labels_path)
results = pd.read_json(results_path)

df = labels.merge(results, on="file", how="left")

df["actual_painting"] = (
    df["draft_painting_clarity"].fillna("").str.lower() != "no_painting"
)
df["predicted_painting"] = df["painting_found"].fillna(False).astype(bool)

tp = ((df.actual_painting) & (df.predicted_painting)).sum()
tn = ((~df.actual_painting) & (~df.predicted_painting)).sum()
fp = ((~df.actual_painting) & (df.predicted_painting)).sum()
fn = ((df.actual_painting) & (~df.predicted_painting)).sum()

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
accuracy = (tp + tn) / len(df)

print("\n========== DETECTION EVALUATION ==========")
print("Total images:", len(df))
print("True positives:", tp)
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")
print(f"F1 score:  {f1:.2%}")

print("\n========== MISCLASSIFIED IMAGES ==========")
errors = df[df.actual_painting != df.predicted_painting]

if errors.empty:
    print("No detection errors.")
else:
    print(errors[[
        "file", "draft_painting_clarity",
        "painting_found", "detection_confidence"
    ]].to_string(index=False))

output = root / "outputs/debug/detection_evaluation.csv"
df.to_csv(output, index=False)
print("\nDetailed evaluation saved:", output)
