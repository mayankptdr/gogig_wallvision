import cv2
import numpy as np


CM_PER_FOOT = 30.48


def order_points(points):
    """Order four points as TL, TR, BR, BL."""
    points = np.asarray(points, dtype=np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]

    return ordered


def get_rectification(corners):
    """Create painting-plane homography and output dimensions."""
    tl, tr, br, bl = order_points(corners)

    width = int(round(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl)
    )))

    height = int(round(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr)
    )))

    if width < 2 or height < 2:
        raise ValueError("Invalid painting dimensions in pixels.")

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    homography = cv2.getPerspectiveTransform(
        np.array([tl, tr, br, bl], dtype=np.float32),
        destination
    )

    return homography, width, height


def detect_aruco_marker(image, expected_marker_id=0,
                        dictionary_id=cv2.aruco.DICT_4X4_50):
    """Detect the requested ArUco marker in a BGR or grayscale image."""
    if image is None:
        raise ValueError("Input image is empty.")

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3 else image
    )

    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is None:
        return None

    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) == int(expected_marker_id):
            return marker_corners.reshape(4, 2).astype(np.float32)

    return None


def calibrate_dimensions(
    image,
    painting_corners,
    marker_size_cm=20.0,
    expected_marker_id=0
):
    """
    Estimate painting dimensions using a known-size ArUco marker.

    Requirements:
    - Marker and painting must be on the same flat physical plane.
    - marker_size_cm must be the measured outside black-square size.
    - painting_corners order: TL, TR, BR, BL.

    Returns null dimensions when the marker is unavailable.
    """
    if marker_size_cm <= 0:
        raise ValueError("Marker size must be positive.")

    homography, rect_width, rect_height = get_rectification(
        painting_corners
    )

    marker_corners = detect_aruco_marker(
        image, expected_marker_id=expected_marker_id
    )

    if marker_corners is None:
        return {
            "height_ft": None,
            "width_ft": None,
            "scale_source": None,
            "confidence": "unavailable",
            "reason": "Expected ArUco marker was not detected.",
            "rectified_width_px": rect_width,
            "rectified_height_px": rect_height
        }

    # Map marker corners into the same rectified plane as the painting.
    marker_rectified = cv2.perspectiveTransform(
        marker_corners.reshape(1, 4, 2),
        homography
    )[0]

    edge_lengths = np.array([
        np.linalg.norm(marker_rectified[1] - marker_rectified[0]),
        np.linalg.norm(marker_rectified[2] - marker_rectified[1]),
        np.linalg.norm(marker_rectified[3] - marker_rectified[2]),
        np.linalg.norm(marker_rectified[0] - marker_rectified[3])
    ])

    marker_px = float(np.mean(edge_lengths))

    if not np.isfinite(marker_px) or marker_px < 2:
        return {
            "height_ft": None,
            "width_ft": None,
            "scale_source": None,
            "confidence": "unavailable",
            "reason": "Invalid marker geometry after perspective transform.",
            "rectified_width_px": rect_width,
            "rectified_height_px": rect_height
        }

    pixels_per_cm = marker_px / marker_size_cm

    width_ft = rect_width / pixels_per_cm / CM_PER_FOOT
    height_ft = rect_height / pixels_per_cm / CM_PER_FOOT

    edge_spread = float(
        np.std(edge_lengths) / max(np.mean(edge_lengths), 1e-6)
    )

    return {
        "height_ft": round(float(height_ft), 2),
        "width_ft": round(float(width_ft), 2),
        "scale_source": "aruco_marker",
        "confidence": "provisional",
        "marker_id": int(expected_marker_id),
        "marker_size_cm": float(marker_size_cm),
        "marker_size_rectified_px": round(marker_px, 2),
        "pixels_per_cm": round(float(pixels_per_cm), 4),
        "marker_edge_relative_spread": round(edge_spread, 4),
        "rectified_width_px": rect_width,
        "rectified_height_px": rect_height,
        "validation_note": (
            "Provisional estimate. Confirm marker and painting are "
            "coplanar and marker physical size is measured correctly."
        )
    }
