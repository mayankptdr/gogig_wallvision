from pathlib import Path
import json
import time
import cv2
import numpy as np
import torch

from groundingdino.util.inference import load_model, load_image, predict
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")
IMAGE_DIR = ROOT / "data" / "wall-painting-assignment-samples" / "images"
OUTPUT_DIR = ROOT / "outputs" / "debug" / "batch_pilot_t030"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DINO_CONFIG = ROOT / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
DINO_CHECKPOINT = ROOT / "models" / "grounding_dino" / "groundingdino_swint_ogc.pth"

SAM_CONFIG = ROOT / "sam2" / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_t.yaml"
SAM_CHECKPOINT = ROOT / "sam2" / "checkpoints" / "sam2.1_hiera_tiny.pt"

DEVICE = "cpu"
SAMPLES = sorted(p.name for p in IMAGE_DIR.glob("*.jpg"))

print("Loading GroundingDINO...")
start = time.time()
dino = load_model(str(DINO_CONFIG), str(DINO_CHECKPOINT), device=DEVICE)
print(f"GroundingDINO loaded in {time.time()-start:.2f}s")

print("Loading SAM2...")
start = time.time()
sam = build_sam2(str(SAM_CONFIG), str(SAM_CHECKPOINT), device=DEVICE)
predictor = SAM2ImagePredictor(sam)
print(f"SAM2 loaded in {time.time()-start:.2f}s")

results = []

for filename in SAMPLES:
    image_path = IMAGE_DIR / filename
    print(f"\nProcessing {filename}...")
    start = time.time()

    image_source, image = load_image(str(image_path))
    height, width = image_source.shape[:2]

    boxes, logits, phrases = predict(
        model=dino,
        image=image,
        caption="painted wall advertisement",
        box_threshold=0.30,
        text_threshold=0.25,
        device=DEVICE
    )

    record = {
        "file": filename,
        "image_width_px": width,
        "image_height_px": height,
        "painting_found": False,
        "detection_confidence": None,
        "detected_phrase": None,
        "box_xyxy_px": None,
        "segmentation_score": None,
        "processing_seconds": None
    }

    if len(boxes) > 0:
        best_idx = int(torch.argmax(logits).item())
        box = boxes[best_idx].detach().cpu().numpy()

        cx, cy, bw, bh = box
        x1 = max(0, int((cx - bw/2) * width))
        y1 = max(0, int((cy - bh/2) * height))
        x2 = min(width, int((cx + bw/2) * width))
        y2 = min(height, int((cy + bh/2) * height))
        box_xyxy = np.array([x1, y1, x2, y2])

        predictor.set_image(image_source)
        masks, scores, _ = predictor.predict(
            box=box_xyxy,
            multimask_output=False
        )

        mask = masks[0].astype(bool)
        mask_path = OUTPUT_DIR / f"{Path(filename).stem}_mask.png"
        cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)

        overlay = image_source.copy()
        overlay[mask] = (
            0.5 * overlay[mask] + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

        overlay_path = OUTPUT_DIR / f"{Path(filename).stem}_overlay.jpg"
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        record.update({
            "painting_found": True,
            "detection_confidence": float(logits[best_idx].item()),
            "detected_phrase": str(phrases[best_idx]),
            "box_xyxy_px": [x1, y1, x2, y2],
            "segmentation_score": float(scores[0])
        })

    record["processing_seconds"] = round(time.time() - start, 2)
    results.append(record)

    print("  Found:", record["painting_found"])
    print("  Confidence:", record["detection_confidence"])
    print("  Segmentation:", record["segmentation_score"])
    print("  Time:", record["processing_seconds"], "seconds")

with open(OUTPUT_DIR / "pilot_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nPilot complete. Results:", OUTPUT_DIR)

