
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    ROOT, "runs", "wallvision", "segmentation_v2",
    "weights", "best.pt"
)

IMAGE_PATH = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples",
    "images", "sample_01.jpg"
)

OUTPUT_DIR = os.path.join(
    ROOT, "outputs", "debug", "integrated_sample_01"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading trained YOLO V2 model...")
load_start = time.perf_counter()
model = YOLO(MODEL_PATH)
load_time = time.perf_counter() - load_start

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

height, width = image.shape[:2]

print(f"Image size: {width}x{height}")
print("Running YOLO V2 segmentation...")

inference_start = time.perf_counter()

result = model.predict(
    source=image,
    conf=0.25,
    iou=0.50,
    imgsz=640,
    device="cpu",
    verbose=False
)[0]

inference_time = time.perf_counter() - inference_start

if result.masks is None or len(result.masks.xy) == 0:
    print("No painting detected.")
    raise SystemExit(0)

# Select the highest-confidence detection.
scores = result.boxes.conf.cpu().numpy()
best_index = int(np.argmax(scores))
confidence = float(scores[best_index])

# Convert the selected segmentation polygon into a full-resolution mask.
polygon = result.masks.xy[best_index]
mask = np.zeros((height, width), dtype=np.uint8)

if len(polygon) >= 3:
    polygon = np.round(polygon).astype(np.int32)
    cv2.fillPoly(mask, [polygon], 255)
else:
    print("Invalid segmentation polygon.")
    raise SystemExit(0)

mask_path = os.path.join(OUTPUT_DIR, "painting_mask.png")
cv2.imwrite(mask_path, mask)

# Draw overlay and selected detection.
overlay = image.copy()
colored = image.copy()
colored[mask > 0] = (
    0.55 * colored[mask > 0] +
    0.45 * np.array([0, 255, 0])
).astype(np.uint8)

overlay = cv2.addWeighted(image, 0.45, colored, 0.55, 0)

x1, y1, x2, y2 = (
    result.boxes.xyxy[best_index].cpu().numpy().astype(int)
)
cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

cv2.polylines(
    overlay, [polygon.reshape(-1, 1, 2)],
    True, (0, 255, 255), 2
)

cv2.putText(
    overlay,
    f"Painting {confidence:.2f}",
    (x1, max(25, y1 - 10)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2
)

overlay_path = os.path.join(OUTPUT_DIR, "integrated_overlay.jpg")
cv2.imwrite(overlay_path, overlay)

total_time = time.perf_counter() - inference_start

print("\n========== YOLO V2 INTEGRATION ==========")
print(f"Model loading time: {load_time:.3f}s")
print(f"Inference time: {inference_time:.3f}s")
print(f"Selected confidence: {confidence:.4f}")
print(f"Total pipeline time: {total_time:.3f}s")
print(f"Under 10 seconds: {total_time < 10}")
print(f"Mask: {mask_path}")
print(f"Overlay: {overlay_path}")
print("=========================================")
