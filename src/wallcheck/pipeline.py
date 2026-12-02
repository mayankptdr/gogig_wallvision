"""End-to-end analysis of ONE photo -> the JSON required by the assignment (+ a few extra fields)."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

from . import clarity as clarity_mod
from . import scale as scale_mod
from . import surroundings as surr_mod
from .detectors import Detector
from .geometry import FT_PER_M, Plane, intrinsics
from .marker import detect_marker_scale
from .segment import find_painting

WORK_LONG_SIDE = 1280          # internal working resolution (thresholds are tuned for this)
MAX_PIXELS = 50_000_000        # refuse absurd inputs before decoding into memory (decompression-bomb guard)

_DETECTOR = None


def get_detector() -> Detector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = Detector()
    return _DETECTOR


def decode_image(data: bytes) -> np.ndarray:
    """bytes -> BGR image, with guards for empty / corrupt / absurdly large inputs (raises ValueError)."""
    if not data:
        raise ValueError("empty_file")
    try:                                   # header-only read: reject huge images before allocating pixels
        from PIL import Image
        import io
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
    except Exception:
        raise ValueError("not_a_decodable_image")
    if w * h > MAX_PIXELS:
        raise ValueError("image_too_large")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not_a_decodable_image")
    if min(img.shape[:2]) < 64:
        raise ValueError("image_too_small")
    return img


def _null_result(reason, extra=None):
    r = dict(painting_found=False, dimensions=None, painting_clarity=None, surroundings=None,
             debug_image_url=None, reason=reason)
    if extra:
        r.update(extra)
    return r


def _has_ink(img, seg) -> bool:
    """A finished ad has lettering / logos: pixels inside the painted region that differ from its main colour."""
    m = seg["mask"] > 0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[m]
    if len(px) < 500:
        return False
    med = np.median(px, axis=0)
    far = np.linalg.norm(px - med, axis=1) > 45
    return float(far.mean()) > 0.05


def analyze_image(img_bgr: np.ndarray, name: str = "image", out_dir: str | None = None,
                  marker_side_m: float | None = None, allow_prior: bool = False) -> dict:
    """allow_prior=False (default, honest mode): never report feet unless a real scale reference was found."""
    H0, W0 = img_bgr.shape[:2]
    s = WORK_LONG_SIDE / max(H0, W0)
    img = cv2.resize(img_bgr, (int(round(W0 * s)), int(round(H0 * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    H, W = img.shape[:2]

    seg = find_painting(img)
    if seg is None or seg["area_frac"] < 0.012 or not _has_ink(img, seg):
        res = _null_result("no_finished_painting_detected")
        if out_dir:
            res["debug_image_url"] = _save_debug(img, None, res, name, out_dir, s)
        return res

    quad = seg["quad"]
    K = intrinsics(W, H)
    plane = Plane(quad, K)
    dets = get_detector()(img)
    notes = []

    # ------------------------------------------------------------------ 1. dimensions
    dims = dict(height_ft=None, width_ft=None, corners_px=[[round(float(x / s), 1), round(float(y / s), 1)] for x, y in quad],
                scale_source=None, confidence=0.0, reason="")
    quad_ok = plane.valid and 0.75 <= seg["rectangularity"] <= 1.35 and seg["solidity"] > 0.8
    cues, marker_boxes = [], []
    if plane.valid:
        dims["aspect_ratio_w_over_h"] = round(plane.aspect, 3)
        dims["obliquity_deg"] = round(plane.obliquity_deg, 1)
        if marker_side_m:
            mk, marker_boxes = detect_marker_scale(img, plane, marker_side_m)
            if mk:
                cues.append(mk)
        cues += scale_mod.cues_from_detections(plane, dets, (W, H))
    ref_cues = list(cues)
    prior = scale_mod.camera_height_prior(plane) if plane.valid else None
    fused_ref = scale_mod.fuse(ref_cues)
    fused_all = scale_mod.fuse(ref_cues + ([prior] if prior else []))

    def _fill(fused, source):
        lam, sig, spread = fused
        return (round(lam * plane.h_u * FT_PER_M, 1), round(lam * plane.w_u * FT_PER_M, 1), sig, spread, source)

    if not plane.valid:
        dims["reason"] = "degenerate_quad"
    elif not quad_ok:
        dims["reason"] = f"unreliable_outline(rect={seg['rectangularity']:.2f},solidity={seg['solidity']:.2f})"
        if fused_all:
            h_ft, w_ft, *_ = _fill(fused_all, "n/a")
            dims["weak_prior_estimate_ft"] = dict(height=h_ft, width=w_ft)
    elif fused_ref:
        h_ft, w_ft, sig, spread, _ = _fill(fused_ref, "")
        best = min(ref_cues, key=lambda c: c["sigma"])
        dims.update(height_ft=h_ft, width_ft=w_ft, scale_source="+".join(sorted({c["source"] for c in ref_cues})))
        qual = 0.9 if seg["n_panels"] == 1 else 0.75
        conf = qual * math.exp(-sig) * math.exp(-1.5 * spread) * (1.0 if plane.obliquity_deg < 65 else 0.6)
        dims["confidence"] = round(float(np.clip(conf, 0.05, 0.95)), 2)
        dims["reason"] = f"scale_from_{dims['scale_source']};n_cues={len(ref_cues)};spread={spread:.2f}"
    elif fused_all:
        h_ft, w_ft, sig, spread, _ = _fill(fused_all, "cam_height")
        dims["weak_prior_estimate_ft"] = dict(height=h_ft, width=w_ft)
        if allow_prior:
            dims.update(height_ft=h_ft, width_ft=w_ft, scale_source="camera_height_prior",
                        confidence=round(float(0.25 * math.exp(-0.0)), 2))
            dims["reason"] = "weak_prior_only"
        else:
            dims["reason"] = "no_scale_reference(only_weak_camera_height_prior)"
    else:
        dims["reason"] = "no_scale_reference"
    if dims["height_ft"] is None:
        dims["confidence"] = 0.0

    # ------------------------------------------------------------------ 2. clarity
    aspect = plane.aspect if (plane.valid and 0.15 < plane.aspect < 40) else (np.linalg.norm(quad[1] - quad[0]) / max(np.linalg.norm(quad[3] - quad[0]), 1))
    cl = clarity_mod.analyse(img, quad, float(aspect), dets, seg["hue"])
    clarity = dict(status=cl["status"], obstructed_pct=cl["pct"], obstructions=cl["obstructions"],
                   quality_issues=cl["quality_issues"], confidence=cl["confidence"], reason=cl["reason"])
    if not quad_ok:                    # an unreliable outline makes the % unreliable too
        clarity["confidence"] = round(min(clarity["confidence"], 0.4), 2)
        clarity["reason"] += ";outline_uncertain"

    # ------------------------------------------------------------------ 3. surroundings
    sr = surr_mod.analyse(img, quad, dets, seg["hue"])
    surroundings = dict(status=sr["status"], hindrances=sr["hindrances"], confidence=sr["confidence"], reason=sr["reason"])

    res = dict(painting_found=True, dimensions=dims, painting_clarity=clarity, surroundings=surroundings, debug_image_url=None)
    if out_dir:
        res["debug_image_url"] = _save_debug(img, dict(seg=seg, plane=plane, dims=dims, cl=cl, sr=sr, dets=dets,
                                                         marker_boxes=marker_boxes), res, name, out_dir, s)
    return res


# ---------------------------------------------------------------------------------- debug image
def _put(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _save_debug(img, ctx, res, name, out_dir, s):
    os.makedirs(out_dir, exist_ok=True)
    vis = img.copy()
    H, W = vis.shape[:2]
    if ctx:
        seg, dims, cl, sr = ctx["seg"], ctx["dims"], ctx["cl"], ctx["sr"]
        # surroundings zones (blue = corridor, cyan = margin ring)
        zone = np.zeros_like(vis)
        zone[sr["corridor"] > 0] = (255, 120, 0)
        zone[sr["ring"] > 0] = (200, 200, 0)
        vis = cv2.addWeighted(vis, 1.0, zone, 0.18, 0)
        # obstruction mask (red) mapped back from the rectified canvas
        inv = np.linalg.inv(cl["H"])
        om = cv2.warpPerspective(cl["mask"], inv, (W, H), flags=cv2.INTER_NEAREST)
        red = np.zeros_like(vis)
        red[om > 0] = (0, 0, 255)
        vis = cv2.addWeighted(vis, 1.0, red, 0.55, 0)
        for d in ctx["dets"]:
            x0, y0, x1, y1 = [int(v) for v in d["box"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), 2)
            _put(vis, f"{d['cls']} {d['conf']:.2f}", (x0, max(14, y0 - 4)), 0.5, (0, 255, 0), 1)
        for b in ctx["marker_boxes"]:
            cv2.polylines(vis, [b.astype(np.int32)], True, (255, 0, 255), 3)
        cv2.polylines(vis, [seg["quad"].astype(np.int32)], True, (0, 255, 255), 4)
        for i, (x, y) in enumerate(seg["quad"]):
            cv2.circle(vis, (int(x), int(y)), 7, (0, 0, 255), -1)
            _put(vis, "TL TR BR BL".split()[i], (int(x) + 8, int(y) - 8), 0.55, (0, 255, 255), 1)
        c = seg["quad"].mean(axis=0).astype(int)
        h_ft, w_ft = dims["height_ft"], dims["width_ft"]
        size = f"{w_ft:.1f} x {h_ft:.1f} ft ({dims['scale_source']})" if h_ft else f"size: null [{dims['reason'][:46]}]"
        _put(vis, size, (max(8, c[0] - 190), c[1]), 0.8, (0, 255, 255))
        if "aspect_ratio_w_over_h" in dims:
            _put(vis, f"aspect w/h = {dims['aspect_ratio_w_over_h']:.2f}", (max(8, c[0] - 190), c[1] + 28), 0.65, (255, 255, 255), 1)
        banner = [f"clarity: {cl['status']} {cl['pct']}% {','.join(cl['obstructions']) or '-'}",
                  f"surroundings: {sr['status']} {','.join(sr['hindrances']) or '-'}"]
    else:
        banner = ["no finished painting found: " + str(res.get("reason", ""))]
    cv2.rectangle(vis, (0, 0), (W, 12 + 26 * len(banner)), (0, 0, 0), -1)
    for i, t in enumerate(banner):
        _put(vis, t, (8, 24 + 26 * i), 0.7, (255, 255, 255), 2)
    path = os.path.join(out_dir, os.path.splitext(os.path.basename(name))[0] + "_annotated.jpg")
    cv2.imwrite(path, vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path
