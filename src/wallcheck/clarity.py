"""Painting clarity: how much of the painted surface is hidden, and is the paint itself in good shape?

Work happens on the rectified (fronto-parallel) canvas so obstructed_pct is a fraction of real painted area,
not of perspective-distorted pixels.
Obstruction evidence (all projected into the canvas):
  * detected people / vehicles overlapping the quad (box minus pixels that still look like paint)
  * vegetation: green textured pixels on a non-green painting (branches/leaves)
  * long thin dark structures crossing the painting and continuing beyond it (poles, cables)
  * thick dark/brown vertical structures crossing it (tree trunks)
Quality issues: glare (large soft bright low-chroma patch), shadow (large soft dark patch of paint hue).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import warp_to_canvas

VEHICLES = {"car": "four_wheeler", "truck": "four_wheeler", "bus": "four_wheeler",
            "motorcycle": "two_wheeler", "bicycle": "two_wheeler", "person": "person"}


def _paint_palette(canvas_bgr, k=5):
    lab = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    idx = np.random.RandomState(0).choice(len(lab), size=min(6000, len(lab)), replace=False)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centers = cv2.kmeans(lab[idx], k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return centers


def _palette_distance(canvas_bgr, centers):
    lab = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.min([np.linalg.norm(lab - c, axis=2) for c in centers], axis=0)
    return d


def analyse(img, quad, aspect, dets, paint_hue):
    """Return dict(status, pct, obstructions, quality_issues, confidence, reason, mask_canvas, canvas, H)."""
    canvas, Hm, (cw, ch) = warp_to_canvas(img, quad, aspect, width=640)
    area = float(cw * ch)
    obstr_mask = np.zeros((ch, cw), np.uint8)
    types = {}

    def add(mask, label, min_frac=0.004):
        mask = (mask > 0).astype(np.uint8)
        frac = mask.sum() / area
        if frac >= min_frac:
            obstr_mask[mask > 0] = 1
            types[label] = types.get(label, 0.0) + frac

    # palette of the painting = k-means on the central canvas; use it to ignore paint pixels inside boxes
    centers = _paint_palette(canvas)
    dist = _palette_distance(canvas, centers)
    off_palette = dist > 14

    # 1) detections projected into the canvas
    for d in dets:
        if d["cls"] not in VEHICLES:
            continue
        x0, y0, x1, y1 = d["box"]
        box = np.zeros(img.shape[:2], np.uint8)
        cv2.rectangle(box, (int(x0), int(y0)), (int(x1), int(y1)), 1, -1)
        bc = cv2.warpPerspective(box, Hm, (cw, ch), flags=cv2.INTER_NEAREST)
        if bc.sum() < 0.002 * area:
            continue
        m = (bc > 0) & off_palette
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        add(m, VEHICLES[d["cls"]])

    # 2) vegetation (only when the painting itself is not green)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    painting_green = 35 <= paint_hue <= 90
    if not painting_green:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 3)
        veg = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 40) & off_palette & (tex > 4)
        veg = cv2.morphologyEx(veg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        veg = cv2.morphologyEx(veg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        add(veg, "vegetation", 0.01)

    # 3) poles / cables / trunks: dark, low-chroma structures that CONTINUE beyond the painting edges
    pad = int(0.35 * ch)
    ext = warp_to_canvas_ext(img, Hm, cw, ch, pad)
    ev = cv2.cvtColor(ext, cv2.COLOR_BGR2HSV)
    dark = ((ev[..., 2] < 95) | ((ev[..., 1] < 60) & (ev[..., 2] < 140))).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        top_ext, bot_ext = (y < pad - 0.04 * ch), (y + h > pad + ch + 0.04 * ch)
        if not (top_ext or bot_ext):
            continue
        # must reach into the painting by a good margin and be thin/elongated and away from the side borders
        inside_h = min(y + h, pad + ch) - max(y, pad)
        if inside_h < 0.45 * ch or w > 0.18 * cw or h < 2.5 * w:
            continue
        if x < 0.03 * cw or x + w > 0.97 * cw:
            continue
        cm = (lab[pad:pad + ch, :] == i).astype(np.uint8)
        cm = cv2.dilate(cm, np.ones((3, 3), np.uint8))
        add(cm & off_palette.astype(np.uint8) if w < 0.04 * cw else cm, "pole" if w < 0.06 * cw else "tree_trunk", 0.002)

    pct = float(100.0 * obstr_mask.sum() / area)
    status = "clear" if pct < 5 else ("partially_obstructed" if pct < 30 else "heavily_obstructed")

    # quality issues -----------------------------------------------------------------------------
    issues = []
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    soft = cv2.GaussianBlur(v, (0, 0), 25)
    glare = ((soft > 225) & (cv2.GaussianBlur(s, (0, 0), 25) < 70)).mean()
    if glare > 0.06 and not painting_green:
        issues.append("glare")
    med_v = np.median(v)
    shadow = ((cv2.GaussianBlur(v, (0, 0), 20) < 0.55 * np.percentile(v, 85)) & (s > 60)).mean()
    if shadow > 0.15:
        issues.append("heavy_shadow")

    # confidence: higher when detector ran and evidence is unambiguous (far from a threshold)
    margin = min(abs(pct - 5), abs(pct - 30)) / 25.0
    conf = float(np.clip(0.55 + 0.35 * margin, 0.35, 0.9))
    reason = ";".join(sorted(types)) if types else "no_obstruction_evidence"
    return dict(status=status, pct=round(pct, 1), obstructions=sorted(types), quality_issues=issues,
                confidence=round(conf, 2), reason=reason, mask=obstr_mask, canvas=canvas, H=Hm)


def warp_to_canvas_ext(img, Hm, cw, ch, pad):
    """Warp with `pad` rows of context above and below the rectified painting."""
    T = np.array([[1, 0, 0], [0, 1, pad], [0, 0, 1]], np.float64)
    return cv2.warpPerspective(img, T @ Hm, (cw, ch + 2 * pad), flags=cv2.INTER_LINEAR)
