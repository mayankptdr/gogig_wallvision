import os
import time
import cv2
import torch
import numpy as np

from groundingdino.util.inference import load_model, load_image, predict
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DINO_CONFIG = os.path.join(
    ROOT, "GroundingDINO", "groundingdino", "config",
    "GroundingDINO_SwinT_OGC.py"
)
DINO_CHECKPOINT = os.path.join(
    ROOT, "models", "grounding_dino", "groundingdino_swint_ogc.pth"
)

SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM_CHECKPOINT = os.path.join(
    ROOT, "sam2", "checkpoints", "sam2.1_hiera_tiny.pt"
)

IMAGE_PATH = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples",
    "images", "sample_01.jpg"
)

OUTPUT_DIR = os.path.join(ROOT, "outputs", "debug", "integrated_sample_01")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device: CPU")
print("Loading Grounding DINO...")
start_load = time.perf_counter()

dino = load_model(DINO_CONFIG, DINO_CHECKPOINT, device="cpu")

print("Loading SAM 2.1 Tiny...")
sam_model = build_sam2(SAM_CONFIG, SAM_CHECKPOINT, device="cpu")
sam_predictor = SAM2ImagePredictor(sam_model)

load_time = time.perf_counter() - start_load
print(f"Combined model loading time: {load_time:.2f}s")

print("\nReading image...")
image_source, image = load_image(IMAGE_PATH)
height, width = image_source.shape[:2]

total_start = time.perf_counter()

print("Running Grounding DINO...")
dino_start = time.perf_counter()

boxes, logits, phrases = predict(
    model=dino,
    image=image,
    caption="painted wall advertisement",
    box_threshold=0.40,
    text_threshold=0.25,
    device="cpu"
)

dino_time = time.perf_counter() - dino_start
print(f"Grounding DINO time: {dino_time:.2f}s")
print(f"Candidate detections: {len(boxes)}")

if len(boxes) == 0:
    print("No painting candidate detected.")
    raise SystemExit(0)

# Select highest-confidence candidate for this first integration test.
best_index = int(torch.argmax(logits).item())
best_box = boxes[best_index].detach().cpu().numpy()
best_score = float(logits[best_index].item())
best_phrase = phrases[best_index]

# Convert normalized cx,cy,w,h into pixel xyxy coordinates.
cx, cy, bw, bh = best_box
box_xyxy = np.array([
    (cx - bw / 2) * width,
    (cy - bh / 2) * height,
    (cx + bw / 2) * width,
    (cy + bh / 2) * height
], dtype=np.float32)

box_xyxy[[0, 2]] = np.clip(box_xyxy[[0, 2]], 0, width - 1)
box_xyxy[[1, 3]] = np.clip(box_xyxy[[1, 3]], 0, height - 1)

print(f"Selected candidate: {best_phrase}")
print(f"DINO confidence: {best_score:.4f}")
print(f"Pixel box: {box_xyxy.round(1).tolist()}")

print("\nRunning SAM 2.1 segmentation...")
sam_start = time.perf_counter()

sam_predictor.set_image(image_source)
masks, sam_scores, _ = sam_predictor.predict(
    box=box_xyxy,
    multimask_output=False
)

sam_time = time.perf_counter() - sam_start
mask = masks[0].astype(bool)

print(f"SAM segmentation time: {sam_time:.2f}s")
print(f"SAM mask score: {float(sam_scores[0]):.4f}")
print(f"Mask shape: {mask.shape}")

# Save binary mask.
mask_path = os.path.join(OUTPUT_DIR, "painting_mask.png")
cv2.imwrite(mask_path, mask.astype(np.uint8) * 255)

# Create overlay.
overlay = image_source.copy()
overlay[mask] = (
    0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0])
).astype(np.uint8)

# Draw selected DINO box.
x1, y1, x2, y2 = box_xyxy.astype(int)
cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 3)

# Draw largest external mask contour.
contours, _ = cv2.findContours(
    mask.astype(np.uint8),
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if contours:
    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(overlay, [largest], -1, (255, 255, 0), 3)

overlay_path = os.path.join(OUTPUT_DIR, "integrated_overlay.jpg")
cv2.imwrite(
    overlay_path,
    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
)

total_time = time.perf_counter() - total_start

print("\n----- INTEGRATION RESULTS -----")
print(f"Model loading: {load_time:.2f}s")
print(f"DINO inference: {dino_time:.2f}s")
print(f"SAM inference: {sam_time:.2f}s")
print(f"Combined per-image pipeline: {total_time:.2f}s")
print(f"Under 10 seconds: {total_time < 10}")
print(f"Saved mask: {mask_path}")
print(f"Saved overlay: {overlay_path}")

