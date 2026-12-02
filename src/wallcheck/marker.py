"""ArUco marker scale reference (the recommended capture protocol).

Stick/paint a printed marker of known side length on the wall. We find it with OpenCV's aruco module,
back-project its 4 corners onto the wall plane and read lambda (metres per plane unit) directly.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import Plane


def detect_marker_scale(img, plane: Plane, marker_side_m: float, dict_name: str = "DICT_4X4_50"):
    if not hasattr(cv2, "aruco"):
        return None, []
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    det = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img)
    if ids is None or len(ids) == 0:
        return None, []
    sides, boxes = [], []
    for c in corners:
        pts = c.reshape(4, 2)
        P = [plane.hit_plane(x, y) for x, y in pts]
        if any(p is None for p in P):
            continue
        P = np.array(P)
        s = np.mean([np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)])
        sides.append(s)
        boxes.append(pts)
    if not sides:
        return None, []
    lam = marker_side_m / float(np.median(sides))
    return dict(source="aruco", lam=lam, sigma=0.03), boxes
