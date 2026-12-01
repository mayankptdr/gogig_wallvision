
import os
import sys
import time

import cv2
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from scale_calibration import calibrate_dimensions

MODEL_PATH = os.path.join(
    ROOT, "runs", "wallvision", "segmentation_v2",
    "weights", "best.pt"
)

app = FastAPI(
    title="WallVision AI API",
    description="Wall painting detection and measurement API",
    version="1.0.0"
)

model = None


@app.on_event("startup")
def load_model():
    global model

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    model = YOLO(MODEL_PATH)
    print("WallVision YOLO V2 loaded successfully.")


def order_points(points):
    points = np.asarray(points, dtype=np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]

    return ordered


def extract_corners(mask):
    _, binary = cv2.threshold(
        mask, 127, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_OPEN, kernel
    )

    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 100:
        return None, None

    perimeter = cv2.arcLength(contour, True)

    candidate = None
    method = "contour_approximation"

    for ratio in [
        0.01, 0.015, 0.02, 0.025, 0.03,
        0.04, 0.05, 0.06, 0.08
    ]:
        approx = cv2.approxPolyDP(
            contour, ratio * perimeter, True
        )

        if len(approx) == 4 and cv2.isContourConvex(approx):
            candidate = approx.reshape(4, 2)
            break

    if candidate is None:
        rect = cv2.minAreaRect(contour)
        candidate = cv2.boxPoints(rect)
        method = "minimum_area_rectangle_fallback"

    return order_points(candidate), method


@app.get("/")
def home():
    return {
        "name": "WallVision AI",
        "version": "1.0.0",
        "status": "running",
        "endpoint": "POST /analyze"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/analyze")
async def analyze_wall(image: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    if image.content_type not in [
        "image/jpeg", "image/png", "image/webp"
    ]:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG or WEBP image."
        )

    start = time.perf_counter()

    try:
        contents = await image.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(contents) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Maximum image size is 15 MB."
            )

        image_array = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(
            image_array, cv2.IMREAD_COLOR
        )

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file."
            )

        height, width = frame.shape[:2]

        prediction = model.predict(
            source=frame,
            conf=0.26,
            iou=0.50,
            imgsz=640,
            device="cpu",
            verbose=False
        )[0]

        if (
            prediction.masks is None
            or len(prediction.masks.xy) == 0
        ):
            return {
                "success": True,
                "painting_detected": False,
                "painting_clarity": "no_painting_candidate",
                "surroundings_visibility": "needs_review",
                "physical_dimensions": {
                    "width_ft": None,
                    "height_ft": None
                },
                "processing_time_ms": round(
                    (time.perf_counter() - start) * 1000, 2
                )
            }

        scores = prediction.boxes.conf.cpu().numpy()
        best_index = int(np.argmax(scores))
        confidence = float(scores[best_index])

        polygon = prediction.masks.xy[best_index]

        if len(polygon) < 3:
            raise HTTPException(
                status_code=422,
                detail="Invalid segmentation polygon."
            )

        mask = np.zeros(
            (height, width), dtype=np.uint8
        )

        cv2.fillPoly(
            mask,
            [np.round(polygon).astype(np.int32)],
            255
        )

        corners, corner_method = extract_corners(mask)

        if corners is None:
            raise HTTPException(
                status_code=422,
                detail="Painting detected but corner extraction failed."
            )

        tl, tr, br, bl = corners

        pixel_width = int(round(max(
            np.linalg.norm(tr - tl),
            np.linalg.norm(br - bl)
        )))

        pixel_height = int(round(max(
            np.linalg.norm(bl - tl),
            np.linalg.norm(br - tr)
        )))

        if pixel_width < 2 or pixel_height < 2:
            raise HTTPException(
                status_code=422,
                detail="Invalid painting geometry."
            )

        destination = np.array([
            [0, 0],
            [pixel_width - 1, 0],
            [pixel_width - 1, pixel_height - 1],
            [0, pixel_height - 1]
        ], dtype=np.float32)

        homography = cv2.getPerspectiveTransform(
            corners, destination
        )

        rectified = cv2.warpPerspective(
            frame, homography,
            (pixel_width, pixel_height)
        )

        physical = calibrate_dimensions(
            image=frame,
            painting_corners=corners,
            marker_size_cm=20.0,
            expected_marker_id=0
        )

        corner_names = ["TL", "TR", "BR", "BL"]

        corner_result = {
            name: [
                round(float(point[0]), 2),
                round(float(point[1]), 2)
            ]
            for name, point in zip(corner_names, corners)
        }

        processing_ms = round(
            (time.perf_counter() - start) * 1000, 2
        )

        return {
            "success": True,
            "painting_detected": True,
            "detection_confidence": round(confidence, 4),

            "image": {
                "width_px": width,
                "height_px": height
            },

            "corners": corner_result,

            "geometry": {
                "pixel_width": pixel_width,
                "pixel_height": pixel_height,
                "corner_method": corner_method,
                "perspective_corrected": True
            },

            "physical_dimensions": {
                "width_ft": physical["width_ft"],
                "height_ft": physical["height_ft"],
                "scale_source": physical["scale_source"],
                "confidence": physical["confidence"],
                "reason": physical.get("reason")
            },

            "painting_clarity": "needs_review",
            "surroundings_visibility": "needs_review",

            "processing_time_ms": processing_ms
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(exc)}"
        )
