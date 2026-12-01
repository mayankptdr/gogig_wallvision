
import os
import cv2
import json
import numpy as np

from scale_calibration import calibrate_dimensions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASK_PATH = os.path.join(
    ROOT, "outputs", "debug", "integrated_sample_01",
    "painting_mask.png"
)

IMAGE_PATH = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples",
    "images", "sample_01.jpg"
)

OUTPUT_DIR = os.path.join(
    ROOT, "outputs", "debug", "integrated_sample_01"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


image = cv2.imread(IMAGE_PATH)
mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise FileNotFoundError("Image or segmentation mask not found.")

_, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

kernel = np.ones((5, 5), np.uint8)
cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

contours, _ = cv2.findContours(
    cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise RuntimeError("No painting contour found.")

contour = max(contours, key=cv2.contourArea)
area = float(cv2.contourArea(contour))
perimeter = cv2.arcLength(contour, True)

candidate = None
selected_epsilon = None

for ratio in [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08]:
    approx = cv2.approxPolyDP(contour, ratio * perimeter, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        candidate = approx.reshape(4, 2).astype(np.float32)
        selected_epsilon = ratio
        break

method = "contour_approximation"

if candidate is None:
    rect = cv2.minAreaRect(contour)
    candidate = cv2.boxPoints(rect).astype(np.float32)
    method = "minimum_area_rectangle_fallback"

corners = order_points(candidate)

tl, tr, br, bl = corners

width_top = float(np.linalg.norm(tr - tl))
width_bottom = float(np.linalg.norm(br - bl))
height_left = float(np.linalg.norm(bl - tl))
height_right = float(np.linalg.norm(br - tr))

pixel_width = int(round(max(width_top, width_bottom)))
pixel_height = int(round(max(height_left, height_right)))

if pixel_width < 2 or pixel_height < 2:
    raise RuntimeError("Invalid pixel dimensions.")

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

# Save corner visualization.
debug = image.copy()
cv2.drawContours(debug, [contour], -1, (0, 255, 0), 2)

names = ["TL", "TR", "BR", "BL"]

for name, point in zip(names, corners):
    x, y = point.astype(int)
    cv2.circle(debug, (x, y), 8, (0, 0, 255), -1)
    cv2.putText(
        debug, name, (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2
    )

cv2.polylines(
    debug, [corners.astype(np.int32)], True, (255, 255, 0), 3
)

cv2.imwrite(os.path.join(OUTPUT_DIR, "four_corner_debug.jpg"), debug)
cv2.imwrite(os.path.join(OUTPUT_DIR, "perspective_corrected.jpg"), warped)

# Physical scale calibration.
# Without a valid reference marker, the function returns null dimensions.
physical = calibrate_dimensions(
    image=image,
    painting_corners=corners,
    marker_size_cm=20.0,
    expected_marker_id=0
)

measurement = {
    "image": os.path.basename(IMAGE_PATH),
    "painting_detected": True,
    "segmentation": {
        "mask_area_px": round(area, 2)
    },
    "corners": {
        name: [round(float(point[0]), 2), round(float(point[1]), 2)]
        for name, point in zip(names, corners)
    },
    "geometry": {
        "pixel_width": pixel_width,
        "pixel_height": pixel_height,
        "corner_method": method,
        "epsilon_ratio": selected_epsilon,
        "perspective_corrected": True
    },
    "physical_dimensions": physical
}

json_path = os.path.join(OUTPUT_DIR, "measurement_result.json")

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(measurement, f, indent=4)

print("\n========== MEASUREMENT RESULT ==========")
print(f"Image: {measurement['image']}")
print(f"Painting detected: True")
print(f"Pixel width: {pixel_width} px")
print(f"Pixel height: {pixel_height} px")
print(f"Corner method: {method}")
print(f"Physical width: {physical['width_ft']}")
print(f"Physical height: {physical['height_ft']}")
print(f"Scale source: {physical['scale_source']}")
print(f"Scale confidence: {physical['confidence']}")
print(f"JSON saved: {json_path}")
print("========================================")
