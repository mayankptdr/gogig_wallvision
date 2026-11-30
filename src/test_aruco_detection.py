import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MARKER_PATH = os.path.join(
    ROOT, "outputs", "calibration", "wallvision_marker_id_0.png"
)
OUTPUT_DIR = os.path.join(ROOT, "outputs", "calibration")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPECTED_ID = 0

marker = cv2.imread(MARKER_PATH, cv2.IMREAD_GRAYSCALE)

if marker is None:
    raise FileNotFoundError(MARKER_PATH)

# Add a white quiet zone around the marker for reliable detection.
margin = 150
canvas = np.full(
    (marker.shape[0] + 2 * margin, marker.shape[1] + 2 * margin),
    255,
    dtype=np.uint8
)
canvas[margin:margin + marker.shape[0],
       margin:margin + marker.shape[1]] = marker

test_path = os.path.join(OUTPUT_DIR, "marker_detection_test.png")
cv2.imwrite(test_path, canvas)

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

corners, ids, rejected = detector.detectMarkers(canvas)

print("----- ARUCO DETECTION TEST -----")
print("Expected marker ID:", EXPECTED_ID)

if ids is None:
    print("Detection failed.")
    print("Rejected candidates:", len(rejected))
    raise SystemExit(1)

for marker_corners, marker_id in zip(corners, ids.flatten()):
    points = marker_corners.reshape(4, 2)

    print(f"\nDetected marker ID: {marker_id}")
    print("Four corners:")
    for index, point in enumerate(points):
        print(f"  Corner {index + 1}: ({point[0]:.1f}, {point[1]:.1f})")

    if marker_id == EXPECTED_ID:
        print("\nExpected marker successfully detected!")
    else:
        print("\nWarning: Detected an unexpected marker ID.")

output = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
cv2.aruco.drawDetectedMarkers(output, corners, ids)

debug_path = os.path.join(OUTPUT_DIR, "aruco_detection_debug.jpg")
cv2.imwrite(debug_path, output)

print("\nSaved test image:", test_path)
print("Saved detection debug:", debug_path)
