
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from ultralytics import YOLO


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "wallvision"
    / "segmentation_v2"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = ROOT_DIR / "outputs" / "api_debug"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEBUG_IMAGE_PATH = OUTPUT_DIR / "latest_analysis.jpg"

CONFIDENCE_THRESHOLD = 0.26
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 640
MAX_UPLOAD_SIZE = 15 * 1024 * 1024

CM_PER_FOOT = 30.48

model = None


# ---------------------------------------------------------
# PROJECT MODULES
# ---------------------------------------------------------

try:
    from scale_calibration import calibrate_dimensions
except ImportError:
    from src.scale_calibration import calibrate_dimensions


try:
    from visibility_analysis import analyze_visibility
except ImportError:
    try:
        from src.visibility_analysis import analyze_visibility
    except ImportError:
        analyze_visibility = None


# ---------------------------------------------------------
# FASTAPI APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="WallVision-AI",
    description="AI-powered wall painting detection and analysis API",
    version="1.0.0"
)


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

@app.on_event("startup")
def load_model():
    global model

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return

    try:
        model = YOLO(str(MODEL_PATH))
        print("[INFO] WallVision YOLO model loaded successfully.")
    except Exception as exc:
        print(f"[ERROR] Model loading failed: {exc}")
        model = None


# ---------------------------------------------------------
# GEOMETRY HELPERS
# ---------------------------------------------------------

def order_points(points):
    """
    Orders four points as:
    Top-left, Top-right, Bottom-right, Bottom-left.
    """

    points = np.asarray(points, dtype=np.float32).reshape(4, 2)

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


def extract_corners(mask):
    """
    Extracts four approximate corners from a segmentation mask.
    Returns corners in TL, TR, BR, BL order.
    """

    if mask is None:
        return None

    binary = (mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 100:
        return None

    perimeter = cv2.arcLength(contour, True)

    approximation = cv2.approxPolyDP(
        contour,
        0.02 * perimeter,
        True
    )

    if len(approximation) == 4:
        corners = approximation.reshape(4, 2)
    else:
        rectangle = cv2.minAreaRect(contour)
        corners = cv2.boxPoints(rectangle)

    return order_points(corners)


def calculate_pixel_geometry(corners):
    """
    Calculates perspective-aware pixel width and height.
    These are pixel measurements, not physical dimensions.
    """

    points = np.asarray(corners, dtype=np.float32)

    top_width = np.linalg.norm(points[1] - points[0])
    bottom_width = np.linalg.norm(points[2] - points[3])

    left_height = np.linalg.norm(points[3] - points[0])
    right_height = np.linalg.norm(points[2] - points[1])

    width_px = (top_width + bottom_width) / 2
    height_px = (left_height + right_height) / 2

    return {
        "pixel_width": round(float(width_px), 2),
        "pixel_height": round(float(height_px), 2)
    }


# ---------------------------------------------------------
# VISIBILITY ANALYSIS
# ---------------------------------------------------------

def get_visibility_analysis(image, mask):
    """
    Uses the project's visibility analysis module when available.
    Does not claim semantic obstruction detection.
    """

    if analyze_visibility is not None:
        try:
            result = analyze_visibility(image, mask)

            if isinstance(result, dict):
                return {
                    "painting_clarity": result.get(
                        "painting_clarity"
                    ),
                    "surroundings": result.get(
                        "surroundings"
                    ),
                    "image_metrics": result.get(
                        "image_metrics", {}
                    )
                }

        except Exception as exc:
            print(f"[WARNING] Visibility analysis failed: {exc}")

    return {
        "painting_clarity": {
            "status": "needs_review",
            "obstructed_pct": None,
            "obstructions": [],
            "quality_issues": [
                "Automatic visibility analysis unavailable."
            ],
            "confidence": 0.0
        },
        "surroundings": {
            "status": "needs_review",
            "hindrances": [],
            "confidence": 0.0
        },
        "image_metrics": {}
    }


# ---------------------------------------------------------
# PHYSICAL DIMENSION CALIBRATION
# ---------------------------------------------------------

def get_physical_dimensions(image, corners):
    """
    Physical dimensions are returned only when the configured
    reference marker is successfully detected by calibration.
    """

    unavailable = {
        "height_ft": None,
        "width_ft": None,
        "scale_source": None,
        "confidence": 0.0,
        "reason": "No valid physical scale reference detected."
    }

    try:
        calibration = calibrate_dimensions(
            image,
            corners,
            marker_size_cm=20,
            expected_marker_id=0
        )

        if not isinstance(calibration, dict):
            return unavailable

        width_ft = calibration.get("width_ft")
        height_ft = calibration.get("height_ft")

        if width_ft is None or height_ft is None:
            return {
                **unavailable,
                "reason": calibration.get(
                    "reason",
                    "Expected reference marker was not detected."
                )
            }

        return {
            "height_ft": round(float(height_ft), 2),
            "width_ft": round(float(width_ft), 2),
            "scale_source": calibration.get(
                "scale_source",
                "20cm_reference_marker"
            ),
            "confidence": calibration.get(
                "confidence",
                0.0
            ),
            "reason": None
        }

    except Exception as exc:
        print(f"[WARNING] Dimension calibration failed: {exc}")

        return {
            **unavailable,
            "reason": str(exc)
        }


# ---------------------------------------------------------
# DEBUG IMAGE
# ---------------------------------------------------------

def save_debug_image(image, corners=None, confidence=None):
    debug = image.copy()

    if corners is not None:
        points = np.asarray(
            corners,
            dtype=np.int32
        ).reshape(-1, 1, 2)

        cv2.polylines(
            debug,
            [points],
            True,
            (0, 255, 0),
            3
        )

        for point in corners:
            x, y = map(int, point)

            cv2.circle(
                debug,
                (x, y),
                6,
                (0, 0, 255),
                -1
            )

    if confidence is not None:
        cv2.putText(
            debug,
            f"Detection confidence: {confidence:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imwrite(str(DEBUG_IMAGE_PATH), debug)


# ---------------------------------------------------------
# ROOT ENDPOINT
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "WallVision-AI",
        "status": "running",
        "version": "1.0.0",
        "endpoints": [
            "/health",
            "/analyze",
            "/debug-image"
        ]
    }


# ---------------------------------------------------------
# HEALTH ENDPOINT
# ---------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "device": "cpu"
    }


# ---------------------------------------------------------
# MAIN ANALYSIS ENDPOINT
# ---------------------------------------------------------

@app.post("/analyze")
async def analyze_image(
    image: UploadFile = File(...)
):

    global model

    start_time = time.perf_counter()

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="YOLO model is not loaded. Check model path."
        )

    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    contents = await image.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 15 MB upload limit."
        )

    np_image = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        np_image,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode uploaded image."
        )

    image_height, image_width = frame.shape[:2]

    # -----------------------------------------------------
    # YOLO INFERENCE
    # -----------------------------------------------------

    try:
        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"YOLO inference failed: {str(exc)}"
        )

    result = results[0]

    # -----------------------------------------------------
    # NO PAINTING DETECTED
    # -----------------------------------------------------

    if (
        result.boxes is None
        or len(result.boxes) == 0
        or result.masks is None
    ):

        save_debug_image(frame)

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "painting_found": False,
            "dimensions": None,
            "painting_clarity": None,
            "surroundings": None,
            "debug_image_url": "/debug-image",
            "detection_confidence": None,
            "image": {
                "width_px": image_width,
                "height_px": image_height
            },
            "geometry": None,
            "image_metrics": {},
            "processing_time_ms": round(
                processing_time,
                2
            )
        }

    # -----------------------------------------------------
    # SELECT BEST DETECTION
    # -----------------------------------------------------

    confidences = (
        result.boxes.conf.detach().cpu().numpy()
    )

    best_index = int(np.argmax(confidences))

    detection_confidence = float(
        confidences[best_index]
    )

    raw_mask = (
        result.masks.data[best_index]
        .detach()
        .cpu()
        .numpy()
    )

    mask = cv2.resize(
        raw_mask,
        (image_width, image_height),
        interpolation=cv2.INTER_NEAREST
    )

    mask = (mask > 0.5).astype(np.uint8)

    # -----------------------------------------------------
    # CORNER EXTRACTION
    # -----------------------------------------------------

    corners = extract_corners(mask)

    if corners is None:

        save_debug_image(
            frame,
            confidence=detection_confidence
        )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "painting_found": True,
            "dimensions": {
                "height_ft": None,
                "width_ft": None,
                "corners_px": [],
                "scale_source": None,
                "confidence": 0.0,
                "reason": "Painting detected but corners could not be extracted."
            },
            "painting_clarity": {
                "status": "needs_review",
                "obstructed_pct": None,
                "obstructions": [],
                "quality_issues": [
                    "Painting boundary could not be reliably extracted."
                ],
                "confidence": 0.0
            },
            "surroundings": {
                "status": "needs_review",
                "hindrances": [],
                "confidence": 0.0
            },
            "debug_image_url": "/debug-image",
            "detection_confidence": round(
                detection_confidence,
                4
            ),
            "image": {
                "width_px": image_width,
                "height_px": image_height
            },
            "geometry": None,
            "image_metrics": {},
            "processing_time_ms": round(
                processing_time,
                2
            )
        }

    # -----------------------------------------------------
    # GEOMETRY AND PHYSICAL DIMENSIONS
    # -----------------------------------------------------

    pixel_geometry = calculate_pixel_geometry(corners)

    physical_dimensions = get_physical_dimensions(
        frame,
        corners
    )

    dimensions = {
        "height_ft": physical_dimensions["height_ft"],
        "width_ft": physical_dimensions["width_ft"],
        "corners_px": [
            [int(x), int(y)]
            for x, y in corners
        ],
        "scale_source": physical_dimensions["scale_source"],
        "confidence": physical_dimensions["confidence"],
        "reason": physical_dimensions.get("reason")
    }

    # -----------------------------------------------------
    # VISIBILITY ANALYSIS
    # -----------------------------------------------------

    visibility = get_visibility_analysis(
        frame,
        mask
    )

    painting_clarity = visibility["painting_clarity"]
    surroundings = visibility["surroundings"]
    image_metrics = visibility["image_metrics"]

    # -----------------------------------------------------
    # SAVE DEBUG IMAGE
    # -----------------------------------------------------

    save_debug_image(
        frame,
        corners,
        detection_confidence
    )

    # -----------------------------------------------------
    # FINAL RESPONSE
    # -----------------------------------------------------

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "painting_found": True,

        "dimensions": dimensions,

        "painting_clarity": painting_clarity,

        "surroundings": surroundings,

        "debug_image_url": "/debug-image",

        "detection_confidence": round(
            detection_confidence,
            4
        ),

        "image": {
            "width_px": image_width,
            "height_px": image_height
        },

        "geometry": {
            "pixel_width": pixel_geometry["pixel_width"],
            "pixel_height": pixel_geometry["pixel_height"],
            "corner_method": "segmentation_contour",
            "perspective_corrected": False
        },

        "image_metrics": image_metrics,

        "processing_time_ms": round(
            processing_time,
            2
        )
    }


# ---------------------------------------------------------
# DEBUG IMAGE ENDPOINT
# ---------------------------------------------------------

@app.get("/debug-image")
def get_debug_image():

    if not DEBUG_IMAGE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No debug image available. Run /analyze first."
        )

    return FileResponse(
        path=str(DEBUG_IMAGE_PATH),
        media_type="image/jpeg",
        filename="wallvision_debug.jpg"
    )
