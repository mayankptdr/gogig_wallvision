"""Single-view metrology: rectangle aspect ratio and metric scale from a quadrilateral.

Given the 4 image corners of a physical rectangle and the camera intrinsics K (assumed: principal
point at the image centre, focal length from a typical phone FOV) we recover the rectangle's 3-D shape
up to ONE global scale (Zhang & He 2007, "Whiteboard scanning and image enhancement"). Everything that
follows (person/vehicle cue, camera-height prior, ArUco marker) only has to supply that one scale.
"""
from __future__ import annotations

import cv2
import numpy as np

FT_PER_M = 3.28084
# 26 mm-equivalent main camera of a typical low/mid Android phone, cropped to 16:9 -> f ~ 0.664 * width
DEFAULT_F_FRAC = 0.664


def intrinsics(w: int, h: int, f_px: float | None = None) -> np.ndarray:
    f = f_px or DEFAULT_F_FRAC * max(w, h)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


class Plane:
    """Metric (up to scale 1 unit = lambda metres) 3-D model of the painting rectangle."""

    def __init__(self, quad: np.ndarray, K: np.ndarray):
        self.K, self.Kinv = K, np.linalg.inv(K)
        r = [self.Kinv @ np.array([x, y, 1.0]) for x, y in quad]      # TL, TR, BR, BL
        r1, r2, r4, r3 = r[0], r[1], r[2], r[3]
        num2, den2 = np.dot(np.cross(r1, r4), r3), np.dot(np.cross(r2, r4), r3)
        num3, den3 = np.dot(np.cross(r1, r4), r2), np.dot(np.cross(r3, r4), r2)
        self.valid = abs(den2) > 1e-12 and abs(den3) > 1e-12
        if not self.valid:
            return
        k2, k3 = num2 / den2, num3 / den3
        if k2 <= 0 or k3 <= 0:
            self.valid = False
            return
        self.M1, self.M2, self.M3 = r1, k2 * r2, k3 * r3
        self.M4 = self.M2 + self.M3 - self.M1
        self.w_u = float(np.linalg.norm(self.M2 - self.M1))
        self.h_u = float(np.linalg.norm(self.M3 - self.M1))
        self.aspect = self.w_u / self.h_u                              # width / height
        up = (self.M1 - self.M3) + (self.M2 - self.M4)
        self.up = up / np.linalg.norm(up)
        n = np.cross(self.M2 - self.M1, self.M3 - self.M1)
        self.normal = n / np.linalg.norm(n)
        # angle between wall normal and the optical axis (0 = frontal, 90 = edge-on)
        self.obliquity_deg = float(np.degrees(np.arccos(abs(self.normal[2]))))
        mb = (self.M3 + self.M4) / 2.0
        self.m_bottom_up = float(mb @ self.up)                        # height of bottom edge vs camera (units)
        # elevation angle of the bottom edge relative to the camera's horizontal plane (negative = below eye level)
        self.bottom_elev_deg = float(np.degrees(np.arcsin(np.clip(self.m_bottom_up / np.linalg.norm(mb), -1, 1))))

    # ---- plane intersection helpers --------------------------------------------------------
    def ray(self, x, y):
        return self.Kinv @ np.array([x, y, 1.0])

    def hit_plane(self, x, y):
        r = self.ray(x, y)
        d = float(self.normal @ r)
        if abs(d) < 1e-9:
            return None
        t = float(self.normal @ self.M1) / d
        return None if t <= 0 else t * r

    def wall_coords(self, P):
        """Return (a, v): along-wall fraction (0..1 across the width) and height fraction above the bottom edge."""
        a = float((P - self.M1) @ (self.M2 - self.M1)) / self.w_u ** 2
        v = float((P - self.M3) @ self.up) / self.h_u
        return a, v

    def standing_object_height_units(self, x_foot, y_foot, y_head):
        """Height (in plane units) of a vertical object whose foot stands on this plane at pixel (x_foot, y_foot)
        and whose head appears at pixel row y_head (same column)."""
        P = self.hit_plane(x_foot, y_foot)
        if P is None:
            return None, None
        rh = self.ray(x_foot, y_head)
        A = np.stack([self.up, -rh], axis=1)
        sol, *_ = np.linalg.lstsq(A, -P, rcond=None)
        s, mu = float(sol[0]), float(sol[1])
        if s <= 0 or mu <= 0:
            return None, P
        return s, P


def warp_to_canvas(img, quad, aspect, width=640):
    """Rectify the painting to a fronto-parallel canvas of the given aspect ratio. Returns (canvas, H, (w,h))."""
    w = width
    h = int(np.clip(round(w / max(aspect, 1e-3)), 48, 1200))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_LINEAR), Hm, (w, h)
