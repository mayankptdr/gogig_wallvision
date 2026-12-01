
import cv2
import numpy as np


def calculate_image_metrics(image, mask=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    metrics = {
        "blur_score": round(blur, 3),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3)
    }

    if mask is not None:
        binary = mask > 0
        area = int(np.count_nonzero(binary))

        metrics["mask_area_px"] = area
        metrics["mask_coverage_ratio"] = round(
            area / max(image.shape[0] * image.shape[1], 1), 5
        )

        if area:
            ys, xs = np.where(binary)
            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()

            roi = gray[y1:y2 + 1, x1:x2 + 1]

            metrics["painting_region_blur_score"] = round(
                float(cv2.Laplacian(roi, cv2.CV_64F).var()), 3
            )

            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            saturation = hsv[:, :, 1][binary]

            metrics["painting_mean_saturation"] = round(
                float(np.mean(saturation)), 3
            )

            metrics["painting_bbox"] = [
                int(x1), int(y1), int(x2), int(y2)
            ]

    return metrics


def analyze_visibility(image, mask=None):
    metrics = calculate_image_metrics(image, mask)

    blur = metrics["blur_score"]
    brightness = metrics["brightness"]
    contrast = metrics["contrast"]

    issues = []

    if blur < 35:
        issues.append("low_image_sharpness")

    if brightness < 45:
        issues.append("low_lighting")

    elif brightness > 220:
        issues.append("overexposure")

    if contrast < 20:
        issues.append("low_image_contrast")

    if mask is None or np.count_nonzero(mask) == 0:
        return {
            "painting_clarity": None,
            "surroundings": None,
            "image_metrics": metrics
        }

    painting_blur = metrics.get(
        "painting_region_blur_score", blur
    )

    if painting_blur < 25 or brightness < 35 or brightness > 230:
        clarity_status = "needs_review"
        clarity_confidence = 0.30

    elif painting_blur < 60 or contrast < 25:
        clarity_status = "partially_obstructed"
        clarity_confidence = 0.40

    else:
        clarity_status = "clear"
        clarity_confidence = 0.35

    # Image-quality metrics cannot identify semantic obstacles
    # such as vehicles, trees, people or poles.
    surroundings_status = "needs_review"

    return {
        "painting_clarity": {
            "status": clarity_status,
            "obstructed_pct": None,
            "obstructions": [],
            "quality_issues": issues,
            "confidence": clarity_confidence
        },
        "surroundings": {
            "status": surroundings_status,
            "hindrances": [],
            "confidence": 0.0
        },
        "image_metrics": metrics
    }
