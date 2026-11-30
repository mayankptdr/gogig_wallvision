import json
from pathlib import Path

root = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")
source = root / "outputs/debug/batch_pilot/pilot_results.json"
destination = root / "outputs/debug/batch_pilot/validated_candidates.json"

results = json.loads(source.read_text(encoding="utf-8"))
validated = []

for item in results:
    box = item["box_xyxy_px"]
    image_area = item["image_width_px"] * item["image_height_px"]

    if not item["painting_found"] or not box:
        status = "no_detection"
        area_ratio = 0.0
        reasons = ["No candidate detected"]
    else:
        x1, y1, x2, y2 = box
        box_area = max(0, x2-x1) * max(0, y2-y1)
        area_ratio = box_area / image_area
        reasons = []

        if area_ratio < 0.04:
            status = "review_required"
            reasons.append("Candidate occupies less than 4% of image")
        elif item["detection_confidence"] < 0.45:
            status = "review_required"
            reasons.append("Detection confidence is relatively low")
        else:
            status = "candidate"
            reasons.append("Candidate passed preliminary checks")

    validated.append({
        "file": item["file"],
        "painting_found": item["painting_found"],
        "candidate_status": status,
        "box_area_ratio": round(area_ratio, 4),
        "detection_confidence": item["detection_confidence"],
        "segmentation_score": item["segmentation_score"],
        "review_reasons": reasons
    })

destination.write_text(json.dumps(validated, indent=2), encoding="utf-8")

for item in validated:
    print(
        f'{item["file"]:15} | '
        f'{item["candidate_status"]:16} | '
        f'area={item["box_area_ratio"]:.2%} | '
        f'{item["review_reasons"]}'
    )

print("\nSaved:", destination)
