
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
OUTPUT_DIR = ROOT / "outputs/debug/batch_pilot"
CANDIDATE_JSON = ROOT / "outputs/debug/candidate_selection_v2/candidate_selection_results.json"

CONFIG = ROOT / "sam2/sam2/configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"

TARGETS = ["sample_08.jpg", "sample_15.jpg"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CANDIDATE_JSON, "r", encoding="utf-8") as f:
    records = json.load(f)

candidate_map = {item["file"]: item for item in records}

device = "cpu"

print("Loading SAM2 model...")
model = build_sam2(
    str(CONFIG),
    str(CHECKPOINT),
    device=device
)
predictor = SAM2ImagePredictor(model)

results = []

for filename in TARGETS:
    print(f"\nProcessing {filename}...")

    record = candidate_map.get(filename)

    if not record or not record.get("best_candidate"):
        print("ERROR: Candidate not found. Skipping.")
        continue

    box = record["best_candidate"]["box"]

    image_path = IMAGE_DIR / filename
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        print("ERROR: Image could not be loaded.")
        continue

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    predictor.set_image(image_rgb)

    masks, scores, _ = predictor.predict(
        box=np.array(box, dtype=np.float32),
        multimask_output=False
    )

    mask = masks[0].astype(np.uint8) * 255

    mask_path = OUTPUT_DIR / f"{Path(filename).stem}_mask.png"
    overlay_path = OUTPUT_DIR / f"{Path(filename).stem}_overlay.jpg"

    cv2.imwrite(str(mask_path), mask)

    overlay = image_bgr.copy()
    colored = np.zeros_like(image_bgr)
    colored[:, :, 1] = mask

    overlay = cv2.addWeighted(overlay, 1.0, colored, 0.4, 0)

    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

    cv2.imwrite(str(overlay_path), overlay)

    results.append({
        "file": filename,
        "box_xyxy_px": box,
        "segmentation_score": float(scores[0]),
        "mask_path": str(mask_path.relative_to(ROOT))
    })

    print("Mask saved:", mask_path)
    print("SAM2 score:", round(float(scores[0]), 4))

result_path = OUTPUT_DIR / "generated_missing_masks.json"

with open(result_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\n========== COMPLETED ==========")
print("Generated masks:", len(results))
print("Results:", result_path)
print("================================")
