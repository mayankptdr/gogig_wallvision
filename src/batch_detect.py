
from pathlib import Path
import json
import time
import cv2
import numpy as np
import torch

from groundingdino.util.inference import load_model, load_image, predict

ROOT = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")
IMAGE_DIR = ROOT / "data" / "wall-painting-assignment-samples" / "images"
OUTPUT_DIR = ROOT / "outputs" / "debug" / "candidate_selection_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DINO_CONFIG = ROOT / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
DINO_CHECKPOINT = ROOT / "models" / "grounding_dino" / "groundingdino_swint_ogc.pth"

DEVICE = "cpu"
SAMPLES = ["sample_08.jpg", "sample_15.jpg", "sample_26.jpg"]

PROMPTS = [
    "commercial wall mural with painted advertising text and graphics",
    "large outdoor wall painting with brand logo and product illustration"
]

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.20

MIN_AREA_RATIO = 0.04
MAX_AREA_RATIO = 0.80
IOU_MERGE_THRESHOLD = 0.50


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def detect_candidates(model, image, width, height, filename):
    candidates = []

    for prompt_id, caption in enumerate(PROMPTS, start=1):
        start = time.time()

        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=caption,
            box_threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            device=DEVICE
        )

        for i in range(len(boxes)):
            cx, cy, bw, bh = boxes[i].detach().cpu().numpy()

            x1 = max(0, int((cx - bw / 2) * width))
            y1 = max(0, int((cy - bh / 2) * height))
            x2 = min(width, int((cx + bw / 2) * width))
            y2 = min(height, int((cy + bh / 2) * height))

            if x2 <= x1 or y2 <= y1:
                continue

            area_ratio = (
                (x2 - x1) * (y2 - y1)
            ) / (width * height)

            candidates.append({
                "prompt_id": prompt_id,
                "prompt": caption,
                "confidence": float(logits[i].item()),
                "phrase": str(phrases[i]),
                "box": [x1, y1, x2, y2],
                "area_ratio": area_ratio,
                "prompt_time": round(time.time() - start, 2)
            })

    return candidates


def merge_candidates(candidates):
    candidates = sorted(
        candidates,
        key=lambda x: x["confidence"],
        reverse=True
    )

    merged = []

    for candidate in candidates:
        match = None

        for existing in merged:
            if box_iou(candidate["box"], existing["box"]) >= IOU_MERGE_THRESHOLD:
                match = existing
                break

        if match is None:
            merged.append({
                "box": candidate["box"],
                "confidence": candidate["confidence"],
                "phrases": [candidate["phrase"]],
                "prompts": [candidate["prompt_id"]],
                "support_count": 1,
                "area_ratio": candidate["area_ratio"]
            })
        else:
            match["phrases"].append(candidate["phrase"])
            match["prompts"].append(candidate["prompt_id"])
            match["support_count"] = len(set(match["prompts"]))

            if candidate["confidence"] > match["confidence"]:
                match["confidence"] = candidate["confidence"]
                match["box"] = candidate["box"]
                match["area_ratio"] = candidate["area_ratio"]

    for candidate in merged:
        candidate["prompts"] = sorted(set(candidate["prompts"]))
        candidate["support_count"] = len(candidate["prompts"])

        # Candidate score: confidence + independent prompt support.
        candidate["selection_score"] = round(
            candidate["confidence"] +
            0.08 * (candidate["support_count"] - 1),
            4
        )

        if candidate["area_ratio"] > MAX_AREA_RATIO:
            candidate["decision"] = "rejected_full_image_region"
        elif candidate["area_ratio"] < MIN_AREA_RATIO:
            candidate["decision"] = "manual_review_small_candidate"
        else:
            candidate["decision"] = "candidate_for_visual_validation"

    return sorted(
        merged,
        key=lambda x: x["selection_score"],
        reverse=True
    )


print("Loading GroundingDINO...")
load_start = time.time()

model = load_model(
    str(DINO_CONFIG),
    str(DINO_CHECKPOINT),
    device=DEVICE
)

print(f"Model loaded in {time.time() - load_start:.2f}s")

all_results = []

for filename in SAMPLES:
    image_path = IMAGE_DIR / filename

    if not image_path.exists():
        print("Missing:", filename)
        continue

    print(f"\nProcessing {filename}...")
    start = time.time()

    image_source, image = load_image(str(image_path))
    height, width = image_source.shape[:2]

    raw_candidates = detect_candidates(
        model, image, width, height, filename
    )

    selected_candidates = merge_candidates(raw_candidates)

    # Only candidates that pass the initial geometric filters.
    valid_candidates = [
        c for c in selected_candidates
        if c["decision"] == "candidate_for_visual_validation"
    ]

    best_candidate = valid_candidates[0] if valid_candidates else None

    original = cv2.imread(str(image_path))
    overlay = original.copy()

    for candidate in selected_candidates:
        x1, y1, x2, y2 = candidate["box"]

        if candidate["decision"] == "rejected_full_image_region":
            color = (0, 0, 255)
        elif candidate["decision"] == "manual_review_small_candidate":
            color = (0, 165, 255)
        elif candidate is best_candidate:
            color = (0, 255, 0)
        else:
            color = (255, 180, 0)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        label = (
            f"{candidate['selection_score']:.2f} "
            f"support:{candidate['support_count']}"
        )

        cv2.putText(
            overlay,
            label,
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    overlay_path = OUTPUT_DIR / f"{Path(filename).stem}_candidates.jpg"
    cv2.imwrite(str(overlay_path), overlay)

    record = {
        "file": filename,
        "image_width_px": width,
        "image_height_px": height,
        "raw_candidate_count": len(raw_candidates),
        "merged_candidate_count": len(selected_candidates),
        "painting_found": best_candidate is not None,
        "best_candidate": best_candidate,
        "candidates": selected_candidates,
        "overlay": str(overlay_path),
        "processing_seconds": round(time.time() - start, 2)
    }

    all_results.append(record)

    print("Raw candidates:", len(raw_candidates))
    print("Merged candidates:", len(selected_candidates))
    print("Selected:", best_candidate)
    print("Time:", record["processing_seconds"], "seconds")

with open(
    OUTPUT_DIR / "candidate_selection_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(all_results, f, indent=2)

print("\nCandidate selection test complete.")
print("Results:", OUTPUT_DIR)
