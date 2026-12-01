
import os
import cv2
import csv
import json
import time
import numpy as np
from ultralytics import YOLO
from scale_calibration import calibrate_dimensions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    ROOT, "runs", "wallvision", "segmentation_v2",
    "weights", "best.pt"
)

IMAGE_DIR = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples", "images"
)

OUTPUT_DIR = os.path.join(ROOT, "outputs", "batch_measurement")
DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)


def order_points(points):
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def extract_corners(mask):
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None, None

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0 or area < 100:
        return None, area, None

    candidate = None
    method = "contour_approximation"

    for ratio in [0.01, 0.015, 0.02, 0.025, 0.03,
                  0.04, 0.05, 0.06, 0.08]:
        approx = cv2.approxPolyDP(
            contour, ratio * perimeter, True
        )
        if len(approx) == 4 and cv2.isContourConvex(approx):
            candidate = approx.reshape(4, 2)
            break

    if candidate is None:
        rect = cv2.minAreaRect(contour)
        candidate = cv2.boxPoints(rect)
        method = "minimum_area_rectangle_fallback"

    return order_points(candidate), area, method


def process_image(model, image_path):
    filename = os.path.basename(image_path)
    image = cv2.imread(image_path)

    if image is None:
        return {
            "image": filename,
            "painting_detected": False,
            "status": "image_read_error"
        }

    height, width = image.shape[:2]

    result = model.predict(
        source=image,
        conf=0.25,
        iou=0.50,
        imgsz=640,
        device="cpu",
        verbose=False
    )[0]

    if result.masks is None or len(result.masks.xy) == 0:
        return {
            "image": filename,
            "painting_detected": False,
            "status": "no_detection",
            "image_width_px": width,
            "image_height_px": height
        }

    scores = result.boxes.conf.cpu().numpy()
    best_index = int(np.argmax(scores))
    confidence = float(scores[best_index])

    polygon = result.masks.xy[best_index]
    mask = np.zeros((height, width), dtype=np.uint8)

    if len(polygon) < 3:
        return {
            "image": filename,
            "painting_detected": True,
            "status": "invalid_mask",
            "confidence": confidence
        }

    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)

    corners, area, method = extract_corners(mask)

    image_debug_dir = os.path.join(
        DEBUG_DIR, os.path.splitext(filename)[0]
    )
    os.makedirs(image_debug_dir, exist_ok=True)

    cv2.imwrite(
        os.path.join(image_debug_dir, "painting_mask.png"), mask
    )

    if corners is None:
        return {
            "image": filename,
            "painting_detected": True,
            "status": "corner_extraction_failed",
            "confidence": confidence,
            "mask_area_px": area
        }

    tl, tr, br, bl = corners

    pixel_width = int(round(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl)
    )))

    pixel_height = int(round(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr)
    )))

    if pixel_width < 2 or pixel_height < 2:
        return {
            "image": filename,
            "painting_detected": True,
            "status": "invalid_geometry",
            "confidence": confidence
        }

    destination = np.array([
        [0, 0],
        [pixel_width - 1, 0],
        [pixel_width - 1, pixel_height - 1],
        [0, pixel_height - 1]
    ], dtype=np.float32)

    homography = cv2.getPerspectiveTransform(corners, destination)

    warped = cv2.warpPerspective(
        image, homography, (pixel_width, pixel_height)
    )

    cv2.imwrite(
        os.path.join(image_debug_dir, "perspective_corrected.jpg"),
        warped
    )

    corner_data = {
        name: [round(float(p[0]), 2), round(float(p[1]), 2)]
        for name, p in zip(["TL", "TR", "BR", "BL"], corners)
    }

    physical = calibrate_dimensions(
        image=image,
        painting_corners=corners,
        marker_size_cm=20.0,
        expected_marker_id=0
    )

    return {
        "image": filename,
        "painting_detected": True,
        "status": "success",
        "confidence": round(confidence, 4),
        "mask_area_px": round(area, 2),
        "pixel_width": pixel_width,
        "pixel_height": pixel_height,
        "corner_method": method,
        "corners": corner_data,
        "physical_width_ft": physical["width_ft"],
        "physical_height_ft": physical["height_ft"],
        "scale_source": physical["scale_source"],
        "scale_confidence": physical["confidence"],
        "scale_reason": physical.get("reason"),
        "debug_directory": image_debug_dir
    }


print("Loading YOLO V2...")
model = YOLO(MODEL_PATH)

image_files = sorted(
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

results = []
start = time.perf_counter()

for index, filename in enumerate(image_files, 1):
    image_path = os.path.join(IMAGE_DIR, filename)

    try:
        result = process_image(model, image_path)
    except Exception as exc:
        result = {
            "image": filename,
            "painting_detected": False,
            "status": "processing_error",
            "error": str(exc)
        }

    results.append(result)

    print(
        f"[{index}/{len(image_files)}] "
        f"{filename}: {result['status']}"
    )

total_time = time.perf_counter() - start

json_path = os.path.join(OUTPUT_DIR, "batch_measurement_results.json")
with open(json_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

csv_path = os.path.join(OUTPUT_DIR, "batch_measurement_results.csv")

csv_fields = [
    "image", "painting_detected", "status", "confidence",
    "mask_area_px", "pixel_width", "pixel_height",
    "corner_method", "physical_width_ft", "physical_height_ft",
    "scale_source", "scale_confidence", "scale_reason"
]

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=csv_fields)
    writer.writeheader()

    for item in results:
        writer.writerow({
            key: item.get(key) for key in csv_fields
        })

detected = sum(r.get("painting_detected", False) for r in results)
successful = sum(r.get("status") == "success" for r in results)
physical_available = sum(
    r.get("physical_width_ft") is not None for r in results
)

print("\n========== BATCH MEASUREMENT SUMMARY ==========")
print(f"Images processed: {len(results)}")
print(f"Painting detections: {detected}")
print(f"Successful corner extractions: {successful}")
print(f"Physical dimensions available: {physical_available}")
print(f"Total processing time: {total_time:.2f}s")
print(f"Average per image: {total_time / max(len(results), 1):.2f}s")
print(f"CSV: {csv_path}")
print(f"JSON: {json_path}")
print("===============================================")
