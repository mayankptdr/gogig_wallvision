import os
import cv2
import json

from scale_calibration import calibrate_dimensions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image_path = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples",
    "images", "sample_01.jpg"
)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

# Previously extracted corners: TL, TR, BR, BL.
painting_corners = [
    [294, 352],
    [1000, 274],
    [993, 570],
    [281, 534]
]

result = calibrate_dimensions(
    image=image,
    painting_corners=painting_corners,
    marker_size_cm=20.0,
    expected_marker_id=0
)

print("----- SCALE CALIBRATION TEST -----")
print(json.dumps(result, indent=4))
