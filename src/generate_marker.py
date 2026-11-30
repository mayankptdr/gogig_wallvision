import cv2
import os

output_dir = "outputs/calibration"
os.makedirs(output_dir, exist_ok=True)

aruco = cv2.aruco
dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

marker_id = 0
marker_size_px = 1000

marker = aruco.generateImageMarker(
    dictionary,
    marker_id,
    marker_size_px
)

output_path = os.path.join(output_dir, "wallvision_marker_id_0.png")
cv2.imwrite(output_path, marker)

print("ArUco marker generated successfully")
print("Dictionary: DICT_4X4_50")
print("Marker ID:", marker_id)
print("Black marker square: 20 cm when printed")
print("Image resolution:", marker.shape)
print("Saved:", output_path)
