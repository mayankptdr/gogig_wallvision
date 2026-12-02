"""Metric scale from scene cues.

Every cue produces ONE number: lambda = metres per plane-unit (see geometry.Plane). We assume the cue
object stands at the wall's depth (its foot ray is intersected with the wall plane) - that is the main
source of error and is why each cue carries a generous log-sigma. Cues are fused in log space.

Cue reliability (log-sigma = rough relative std-dev of the resulting size estimate):
  person      1.60 m +/- 6 % (adult mix, pose), depth-assumption dominates   -> sigma 0.25
  car         1.50 m height (hatchback/sedan; SUVs break it)                  -> sigma 0.30
  motorcycle  1.10 m to handlebar (parked) / rider breaks it                  -> sigma 0.38
  bicycle     1.00 m                                                          -> sigma 0.40
  aruco       known printed size, measured on the wall plane                  -> sigma 0.03 (not used on samples)
  cam_height  camera 1.45 m above ground, painting bottom 0.4 m above ground  -> sigma 0.70 (WEAK prior)
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Plane

CUE_HEIGHT_M = {"person": 1.60, "car": 1.50, "motorcycle": 1.10, "bicycle": 1.00}
CUE_SIGMA = {"person": 0.25, "car": 0.30, "motorcycle": 0.38, "bicycle": 0.40, "aruco": 0.03, "cam_height": 0.70}
CAM_HEIGHT_M, BOTTOM_EDGE_M = 1.45, 0.40


def cues_from_detections(plane: Plane, dets, img_wh):
    """Return list of dict(source, lam, sigma, det) for detections that plausibly stand on the wall plane."""
    W, H = img_wh
    out = []
    for d in dets:
        if d["cls"] not in CUE_HEIGHT_M or d["conf"] < 0.40:
            continue
        x0, y0, x1, y1 = d["box"]
        if (y1 - y0) < 0.07 * H or y1 > H - 4 or y0 < 3:           # tiny or truncated
            continue
        xf, yf = (x0 + x1) / 2.0, y1
        s, P = plane.standing_object_height_units(xf, yf, y0)
        if s is None:
            continue
        a, v = plane.wall_coords(P)
        # must stand roughly in front of the wall: inside its horizontal span and near/below its bottom edge
        if not (-0.25 <= a <= 1.25 and -2.0 <= v <= 0.35):
            continue
        lam = CUE_HEIGHT_M[d["cls"]] / s
        out.append(dict(source=d["cls"], lam=lam, sigma=CUE_SIGMA[d["cls"]], det=d))
    return out


def camera_height_prior(plane: Plane):
    """Weak prior: bottom edge of the painting BOTTOM_EDGE_M above ground, camera CAM_HEIGHT_M above ground."""
    m = plane.m_bottom_up
    # ill-posed when the bottom edge is not clearly below eye level (denominator -> 0, size explodes):
    # require it to be at least 4 degrees below the camera's horizontal plane
    if plane.bottom_elev_deg > -4.0:
        return None
    return dict(source="cam_height", lam=(BOTTOM_EDGE_M - CAM_HEIGHT_M) / m, sigma=CUE_SIGMA["cam_height"])


def fuse(cues):
    """Inverse-variance fusion in log space. Returns (lam, sigma_total, spread) or None."""
    if not cues:
        return None
    logs = np.array([math.log(c["lam"]) for c in cues])
    w = np.array([1.0 / c["sigma"] ** 2 for c in cues])
    mu = float((logs * w).sum() / w.sum())
    sig = float(math.sqrt(1.0 / w.sum()))
    spread = float(logs.max() - logs.min()) if len(cues) > 1 else 0.0
    return math.exp(mu), sig, spread
