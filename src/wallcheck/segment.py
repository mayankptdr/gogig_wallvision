"""Painting localisation (classical CV, no training data).

Idea: wall ads are flat, strongly saturated rectangles of paint. We
  1. build a "paint-likeness" mask = high Lab chroma (and/or flat + moderately
     saturated, to catch dull paint) so grass/foliage (textured) is rejected,
  2. close the mask so text, logos and white boxes inside the ad are absorbed,
  3. keep the best connected component (area x rectangularity, merged with
     same-hue neighbours that sit in the same horizontal band = multi-panel walls),
  4. fit a quadrilateral from four robustly fitted edge lines (works for
     perspective trapezoids and tolerates ragged / partially occluded edges).
"""
from __future__ import annotations

import cv2
import numpy as np


def _paint_mask(img: np.ndarray):
    sm = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_s = cv2.GaussianBlur(grad, (0, 0), 4)
    # Vertical-ridge tolerant flatness (corrugated shutters have strong horizontal
    # gradient only in one direction); use the *smaller* directional response.
    gx_s = cv2.GaussianBlur(np.abs(gx), (0, 0), 5)
    gy_s = cv2.GaussianBlur(np.abs(gy), (0, 0), 5)
    flat_dir = np.minimum(gx_s, gy_s)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    # Blue paint has low Lab chroma (~40) but very high HSV saturation (>200); sand/dust is low-saturation,
    # foliage is textured. So: strong chroma OR (very saturated AND flat).
    sat_hi = (hsv[..., 1] > 175) & (hsv[..., 2] > 70)
    strong = chroma > 50
    flat = ((chroma > 44) | sat_hi) & (grad_s < 30)
    ridged = ((chroma > 46) | sat_hi) & (flat_dir < 16)
    m = (strong | flat | ridged).astype(np.uint8)
    return m, hsv, chroma


def _robust_line(pts: np.ndarray):
    """Fit a line (vx, vy, x0, y0) with a Huber loss."""
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return float(vx), float(vy), float(x0), float(y0)


def _intersect(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    b = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, b)
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def _line_isect(p1, p2, p3, p4):
    """Intersection of line p1-p2 with line p3-p4 (None if parallel)."""
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def reduce_polygon(poly: np.ndarray, n: int = 4) -> np.ndarray:
    """Shrink a convex polygon to an enclosing n-gon, always removing the edge whose
    removal adds the least area (extend its two neighbours until they meet)."""
    pts = [p.astype(np.float64) for p in poly]
    while len(pts) > n:
        best = None
        m = len(pts)
        for i in range(m):
            a, b = pts[i], pts[(i + 1) % m]
            pa, nb = pts[(i - 1) % m], pts[(i + 2) % m]
            x = _line_isect(pa, a, b, nb)
            if x is None:
                continue
            # the new vertex must lie outside the removed edge (convex growth)
            cross = (b[0] - a[0]) * (x[1] - a[1]) - (b[1] - a[1]) * (x[0] - a[0])
            if cross > 0 and False:
                continue
            cost = 0.5 * abs((a[0] - x[0]) * (b[1] - x[1]) - (a[1] - x[1]) * (b[0] - x[0]))
            if best is None or cost < best[0]:
                best = (cost, i, x)
        if best is None:
            break
        _, i, x = best
        j = (i + 1) % m
        pts[i] = x
        pts.pop(j)
    return np.array(pts)


def _order_quad(q: np.ndarray) -> np.ndarray:
    """Order as TL, TR, BR, BL."""
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]            # clockwise in image coords starting from the left
    s = q.sum(axis=1)
    tl = int(np.argmin(s))
    q = np.roll(q, -tl, axis=0)
    return q


def fit_quad_from_mask(mask: np.ndarray):
    """Return quad (TL, TR, BR, BL) as float array, or None."""
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 500:
        return None
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    # remove thin spurs (tails towards a far end / poles): open with a tall, then a wide, line
    kv = max(3, int(0.22 * bh)) | 1
    kh = max(3, int(0.04 * bw)) | 1
    m2 = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv)))
    m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh, 1)))
    if m2.sum() > 0.6 * m.sum():
        m = m2
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)[:, 0, :].astype(np.float64)
    if len(hull) < 4:
        return None
    # light simplification first so reduce_polygon stays fast
    approx = cv2.approxPolyDP(hull.astype(np.float32).reshape(-1, 1, 2), 0.004 * cv2.arcLength(hull.astype(np.float32).reshape(-1, 1, 2), True), True)[:, 0, :]
    if len(approx) < 4:
        approx = hull
    quad = reduce_polygon(approx, 4)
    if len(quad) != 4:
        return None
    return _order_quad(quad)


def _quad_area(q):
    return 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))


def find_painting(img: np.ndarray, min_area_frac: float = 0.012):
    """Return dict(mask, quad, rectangularity, score, hue) or None when nothing paint-like is found."""
    H, W = img.shape[:2]
    raw, hsv, chroma = _paint_mask(img)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    hue_img = hsv[..., 0]
    # hue classes (OpenCV hue 0..180): red/brown, yellow/orange, green, blue, purple
    classes = [((0, 9), (171, 180)), ((10, 38),), ((39, 85),), ((86, 132),), ((133, 170),)]
    comps = []
    for cls in classes:
        sel = np.zeros_like(raw, dtype=bool)
        for lo, hi in cls:
            sel |= (hue_img >= lo) & (hue_img <= hi)
        mc = (raw.astype(bool) & sel).astype(np.uint8)
        mc = cv2.morphologyEx(mc, cv2.MORPH_CLOSE, k)
        mc = cv2.morphologyEx(mc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mc)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 0.003 * H * W:            # small pieces are kept so they can be merged (thin frames, call-outs)
                continue
            cm = (labels == i)
            cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cnts, key=cv2.contourArea)
            hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            solidity = area / hull_area
            sel2 = cm & (chroma > 45)
            hue = float(np.median(hue_img[sel2])) if sel2.sum() > 50 else float(np.median(hue_img[cm]))
            score = area * (0.4 + 0.6 * solidity)
            comps.append(dict(i=i, area=area, solidity=solidity, hue=hue, score=score, cm=cm, bbox=stats[i, :4]))
    if not comps:
        return None
    big = [c for c in comps if c["area"] >= min_area_frac * H * W]
    if not big:
        return None
    best = max(big, key=lambda c: c["score"])
    # merge same-hue components sharing the vertical band (multi-panel wall / shutters)
    bx, by, bw, bh = best["bbox"]
    merged = best["cm"].copy()
    n_merged = 1
    for c in comps:
        if c is best:
            continue
        dh = min(abs(c["hue"] - best["hue"]), 180 - abs(c["hue"] - best["hue"]))
        cx, cy, cw, ch = c["bbox"]
        overlap = max(0, min(by + bh, cy + ch) - max(by, cy)) / max(1, min(bh, ch))
        gap = max(0, max(bx, cx) - min(bx + bw, cx + cw))
        if dh < 12 and overlap > 0.5 and c["area"] > 0.03 * best["area"] and gap < 0.25 * max(bw, cw, 1):
            merged |= c["cm"]
            n_merged += 1
    # fill the gap between merged panels
    if n_merged > 1:
        merged = cv2.morphologyEx(merged.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (61, 15))) > 0
    mask = merged.astype(np.uint8)
    # fill holes (text, logos, white call-out boxes inside the ad)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    quad = fit_quad_from_mask(filled)
    if quad is None:
        return None
    qa = _quad_area(quad)
    rectangularity = float(filled.sum() / max(qa, 1.0))
    return dict(mask=filled, quad=quad, rectangularity=rectangularity,
                hue=best["hue"], area_frac=float(filled.sum() / (H * W)), n_panels=n_merged,
                solidity=best["solidity"])
