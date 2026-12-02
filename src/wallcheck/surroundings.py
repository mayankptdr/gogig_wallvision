"""Surroundings visibility: can people on the street SEE the painting?

Zone definition (image space, derived from the painting quad, hpx = mean height of its side edges):
  * frontage corridor : the strip directly below the painting's bottom edge, 1.0*hpx deep, as wide as the
                        painting (+8 % each side) - what a passer-by looks across to reach the wall
  * margin ring       : the painting quad dilated by 0.30*hpx (top / left / right context)
Hindrance evidence inside the zone:
  vehicles & people (detector), tree canopy / vegetation (green textured pixels in the ring, not the
  painting's own colour), poles (tall thin dark structures near the painting).
Status: blocked if the corridor is mostly occupied or half the ring is vegetation, hindered if any hindrance
is above a small threshold, else clear. This is deliberately separate from painting clarity: here the
painting may be perfectly visible on its own and still be hard to see from the road.
"""
from __future__ import annotations

import cv2
import numpy as np

VEH = {"car": "parked_vehicle", "truck": "parked_vehicle", "bus": "parked_vehicle",
       "motorcycle": "two_wheeler", "bicycle": "two_wheeler", "person": "people"}


def analyse(img, quad, dets, paint_hue):
    H, W = img.shape[:2]
    q = quad.astype(np.float32)
    left = np.linalg.norm(q[0] - q[3])
    right = np.linalg.norm(q[1] - q[2])
    hpx = float((left + right) / 2.0)
    quad_mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(quad_mask, q.astype(np.int32), 1)

    # frontage corridor below the bottom edge
    bl, br = q[3], q[2]
    ex = 0.08 * np.linalg.norm(br - bl)
    d = (br - bl) / max(np.linalg.norm(br - bl), 1e-6)
    a, b = bl - d * ex, br + d * ex
    depth = np.array([0, 1.0 * hpx], np.float32)
    corridor_poly = np.array([a, b, b + depth, a + depth], np.float32)
    corridor = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(corridor, corridor_poly.astype(np.int32), 1)
    corridor[quad_mask > 0] = 0
    # margin ring
    k = int(max(5, 0.30 * hpx))
    ring = cv2.dilate(quad_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    ring[quad_mask > 0] = 0
    ring[corridor > 0] = 0
    zone = ((corridor > 0) | (ring > 0)).astype(np.uint8)

    hind = {}
    # vehicles / people occupying the zone
    occ = np.zeros((H, W), np.uint8)
    for dd in dets:
        if dd["cls"] not in VEH:
            continue
        x0, y0, x1, y1 = [int(v) for v in dd["box"]]
        bm = np.zeros((H, W), np.uint8)
        cv2.rectangle(bm, (x0, y0), (x1, y1), 1, -1)
        inter_c = int((bm & corridor).sum())
        inter_z = int((bm & zone).sum())
        if inter_z > 0.02 * max(zone.sum(), 1) or inter_c > 0.04 * max(corridor.sum(), 1):
            hind[VEH[dd["cls"]]] = hind.get(VEH[dd["cls"]], 0) + 1
            occ |= bm
    corr_block = float(((occ & corridor).sum()) / max(corridor.sum(), 1))

    # vegetation / tree canopy in the ring (+ any tall growth reaching the corridor)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 3)
    veg = ((hsv[..., 0] >= 28) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 45) & (tex > 3.5)).astype(np.uint8)
    painting_green = 35 <= paint_hue <= 90
    veg_ring = float((veg & ring).sum() / max(ring.sum(), 1)) if not painting_green else 0.0
    # tree canopy above/beside the painting = vegetation in the top & side ring (ignore ground-level grass)
    ring_top = ring.copy()
    ring_top[int(max(q[2][1], q[3][1])):, :] = 0
    veg_top = float((veg & ring_top).sum() / max(ring_top.sum(), 1)) if not painting_green else 0.0
    if veg_top > 0.20:
        hind["tree"] = round(veg_top, 2)

    # poles: tall thin dark structures near the painting
    dark = ((hsv[..., 2] < 90)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    near = cv2.dilate(quad_mask, np.ones((int(0.6 * hpx) | 1, int(0.6 * hpx) | 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark & near)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h > 0.9 * hpx and w < 0.06 * W and h > 5 * w and area > 0.5 * h * w * 0.4:
            hind["pole"] = hind.get("pole", 0) + 1

    score = 0.0
    score += min(corr_block / 0.15, 2.0)                       # vehicles/people in the corridor
    score += 1.0 if ("tree" in hind) else 0.0
    score += 0.7 * min(hind.get("pole", 0), 2)
    score += 0.6 * (1 if "parked_vehicle" in hind else 0) + 0.4 * (1 if "two_wheeler" in hind else 0)
    if corr_block > 0.35 or veg_top > 0.55:
        status = "blocked"
    elif score >= 0.9:
        status = "hindered"
    else:
        status = "clear"
    margin = min(abs(score - 0.9), 1.0) / 1.0
    conf = float(np.clip(0.50 + 0.25 * margin, 0.35, 0.8))
    reasons = sorted(hind) if hind else ["nothing_in_zone"]
    return dict(status=status, hindrances=sorted(hind), confidence=round(conf, 2),
                reason=";".join(reasons), corridor=corridor, ring=ring, corridor_poly=corridor_poly,
                corridor_block=round(corr_block, 3), veg_top=round(veg_top, 3), score=round(score, 2))
