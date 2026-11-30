import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASK_PATH = os.path.join(
    ROOT, "outputs", "debug", "integrated_sample_01", "painting_mask.png"
)
IMAGE_PATH = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples", "images", "sample_01.jpg"
)
OUTPUT_DIR = os.path.join(
    ROOT, "outputs", "debug", "integrated_sample_01"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
image = cv2.imread(IMAGE_PATH)

if mask is None or image is None:
    raise FileNotFoundError("Could not load input image or SAM mask.")

# Convert mask into binary format.
_, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

# Remove small isolated noise and close tiny gaps.
kernel = np.ones((5, 5), np.uint8)
cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

contours, _ = cv2.findContours(
    cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise RuntimeError("No foreground contour found in SAM mask.")

# Select largest connected component.
contour = max(contours, key=cv2.contourArea)
area = cv2.contourArea(contour)
perimeter = cv2.arcLength(contour, True)

print(f"Largest contour area: {area:.0f} pixels")
print(f"Contour perimeter: {perimeter:.1f} pixels")

# Try multiple approximation tolerances to find a 4-corner polygon.
candidate = None
selected_epsilon = None

for ratio in [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08]:
    approx = cv2.approxPolyDP(
        contour, ratio * perimeter, True
    )

    if len(approx) == 4 and cv2.isContourConvex(approx):
        candidate = approx.reshape(4, 2).astype(np.float32)
        selected_epsilon = ratio
        break

method = "contour_approximation"

# Fallback: minimum-area rectangle, explicitly marked as an estimate.
if candidate is None:
    rect = cv2.minAreaRect(contour)
    candidate = cv2.boxPoints(rect).astype(np.float32)
    method = "minimum_area_rectangle_fallback"

# Order points: top-left, top-right, bottom-right, bottom-left.
def order_points(points):
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]   # top-left
    ordered[2] = points[np.argmax(sums)]  # bottom-right
    ordered[1] = points[np.argmin(diffs)] # top-right
    ordered[3] = points[np.argmax(diffs)] # bottom-left

    return ordered

corners = order_points(candidate)

# Draw mask contour and estimated four corners.
debug = image.copy()
cv2.drawContours(debug, [contour], -1, (0, 255, 0), 2)

corner_names = ["TL", "TR", "BR", "BL"]

for name, point in zip(corner_names, corners):
    x, y = point.astype(int)
    cv2.circle(debug, (x, y), 8, (0, 0, 255), -1)
    cv2.putText(
        debug, name, (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2
    )

cv2.polylines(
    debug, [corners.astype(np.int32)], True, (255, 255, 0), 3
)

output_path = os.path.join(OUTPUT_DIR, "four_corner_debug.jpg")
cv2.imwrite(output_path, debug)

print("\n----- FOUR CORNER EXTRACTION -----")
print(f"Method: {method}")
if selected_epsilon is not None:
    print(f"Approximation epsilon ratio: {selected_epsilon}")

for name, point in zip(corner_names, corners):
    print(f"{name}: ({point[0]:.1f}, {point[1]:.1f})")

print(f"\nSaved debug image: {output_path}")

# Perspective rectification using extracted four corners.
tl, tr, br, bl = corners

width_top = np.linalg.norm(tr - tl)
width_bottom = np.linalg.norm(br - bl)
height_right = np.linalg.norm(br - tr)
height_left = np.linalg.norm(bl - tl)

rect_width = int(max(width_top, width_bottom))
rect_height = int(max(height_left, height_right))

destination = np.array([
    [0, 0],
    [rect_width - 1, 0],
    [rect_width - 1, rect_height - 1],
    [0, rect_height - 1]
], dtype=np.float32)

transform = cv2.getPerspectiveTransform(corners, destination)

warped = cv2.warpPerspective(
    image,
    transform,
    (rect_width, rect_height)
)

warped_path = os.path.join(OUTPUT_DIR, "perspective_corrected.jpg")
cv2.imwrite(warped_path, warped)

print("\n----- PERSPECTIVE CORRECTION -----")
print(f"Rectified pixel width: {rect_width}")
print(f"Rectified pixel height: {rect_height}")
print(f"Saved rectified image: {warped_path}")
