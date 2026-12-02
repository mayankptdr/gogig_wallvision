import cv2, json, time, traceback
import pandas as pd
from pathlib import Path
from wallcheck.pipeline import analyze_image

ROOT = Path.cwd()
IMG_DIR = ROOT / "data" / "wall-painting-assignment-samples" / "images"
CSV = ROOT / "data" / "wall-painting-assignment-samples" / "labels.csv"
OUT = ROOT / "outputs" / "hybrid_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
rows = []
times = []

print(f"Running hybrid pipeline on {len(df)} labelled samples...\n")

for _, row in df.iterrows():
    name = str(row["file"])
    path = IMG_DIR / name
    if not path.exists():
        print("MISSING:", name)
        continue

    img = cv2.imread(str(path))
    if img is None:
        print("INVALID:", name)
        continue

    start = time.perf_counter()
    try:
        result = analyze_image(img, name=name, out_dir=str(OUT), allow_prior=False)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        result["processing_time_sec"] = round(elapsed, 3)
        (OUT / f"{path.stem}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

        expected_no_painting = str(row["draft_painting_clarity"]).strip().lower() == "no_painting"
        predicted_no_painting = not result.get("painting_found", False)

        rows.append({
            "file": name,
            "expected_no_painting": expected_no_painting,
            "predicted_no_painting": predicted_no_painting,
            "detection_correct": expected_no_painting == predicted_no_painting,
            "painting_found": result.get("painting_found"),
            "height_ft": (result.get("dimensions") or {}).get("height_ft"),
            "width_ft": (result.get("dimensions") or {}).get("width_ft"),
            "scale_source": (result.get("dimensions") or {}).get("scale_source"),
            "clarity": (result.get("painting_clarity") or {}).get("status"),
            "surroundings": (result.get("surroundings") or {}).get("status"),
            "time_sec": round(elapsed, 3),
            "error": ""
        })
        print(f"{name}: found={result.get('painting_found')} | "
              f"size={(result.get('dimensions') or {}).get('width_ft')} x "
              f"{(result.get('dimensions') or {}).get('height_ft')} ft | "
              f"clarity={(result.get('painting_clarity') or {}).get('status')} | "
              f"{elapsed:.2f}s")
    except Exception as e:
        traceback.print_exc()
        rows.append({"file": name, "error": repr(e)})
        print("FAILED:", name, repr(e))

report = pd.DataFrame(rows)
report.to_csv(OUT / "hybrid_comparison.csv", index=False)

valid = report[report["error"].fillna("") == ""] if "error" in report else report
if len(valid):
    print("\n========== HYBRID EVALUATION ==========")
    print("Images processed:", len(valid))
    print("Detection accuracy:", round(100 * valid["detection_correct"].mean(), 2), "%")
    measured = valid[valid["height_ft"].notna() & valid["width_ft"].notna()]
    print("Images with physical dimensions:", len(measured), "/", len(valid))
    print("Average processing time:", round(sum(times)/len(times), 2), "sec")
    print("Max processing time:", round(max(times), 2), "sec")
    print("Results folder:", OUT)
    print("Comparison CSV:", OUT / "hybrid_comparison.csv")