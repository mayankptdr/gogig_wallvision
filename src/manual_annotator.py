
import cv2
import os
import shutil
import numpy as np

ROOT = os.getcwd()
IMAGE_DIR = os.path.join(
    ROOT, "data", "wall-painting-assignment-samples", "images"
)
LABEL_DIR = os.path.join(ROOT, "data", "training", "yolo_seg", "labels")

# Start with sample 07, whose existing polygon needs correction.
FILES = ["sample_04.jpg", "sample_08.jpg"]

current_index = 0
points = []
display_image = None
original_image = None
scale = 1.0


def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((int(x / scale), int(y / scale)))
        redraw()


def redraw():
    global display_image

    canvas = original_image.copy()

    for point in points:
        cv2.circle(canvas, point, 5, (0, 255, 0), -1)

    if len(points) > 1:
        cv2.polylines(
            canvas,
            [np.array(points, dtype=np.int32)],
            False,
            (0, 255, 0),
            2
        )

    if len(points) >= 3:
        overlay = canvas.copy()
        cv2.fillPoly(
            overlay,
            [np.array(points, dtype=np.int32)],
            (0, 180, 0)
        )
        canvas = cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0)

    h, w = canvas.shape[:2]
    display_image = cv2.resize(
        canvas,
        (int(w * scale), int(h * scale))
    )

    cv2.imshow("Manual Advertisement Annotation", display_image)


def save_annotation(image_name, image):
    h, w = image.shape[:2]
    label_name = os.path.splitext(image_name)[0] + ".txt"

    label_path = None
    for split in ["train", "val"]:
        candidate = os.path.join(LABEL_DIR, split, label_name)
        if os.path.exists(candidate):
            label_path = candidate
            break

    if label_path is None:
        print("ERROR: Existing YOLO label not found:", label_name)
        return

    # Preserve original label before replacing it.
    backup_path = label_path + ".backup"
    if not os.path.exists(backup_path):
        shutil.copy2(label_path, backup_path)

    normalized = []
    for x, y in points:
        normalized.extend([
            max(0, min(1, x / w)),
            max(0, min(1, y / h))
        ])

    line = "0 " + " ".join(f"{v:.6f}" for v in normalized)

    with open(label_path, "w", encoding="utf-8") as f:
        f.write(line + "\n")

    print("Saved corrected annotation:", label_path)
    print("Polygon points:", len(points))


def main():
    global original_image, scale, points, current_index

    cv2.namedWindow("Manual Advertisement Annotation")
    cv2.setMouseCallback(
        "Manual Advertisement Annotation",
        mouse_callback
    )

    while current_index < len(FILES):
        image_name = FILES[current_index]
        image_path = os.path.join(IMAGE_DIR, image_name)

        original_image = cv2.imread(image_path)

        if original_image is None:
            print("Cannot read:", image_path)
            break

        points = []

        h, w = original_image.shape[:2]
        scale = min(1200 / w, 750 / h, 1.0)

        redraw()

        print("\nImage:", image_name)
        print("LEFT CLICK: Add polygon points")
        print("S: Save annotation")
        print("R: Reset polygon")
        print("ESC: Exit without saving")

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key == ord("r"):
                points = []
                redraw()

            elif key == ord("s"):
                if len(points) < 3:
                    print("At least 3 points required.")
                    continue

                save_annotation(image_name, original_image)
                current_index += 1
                break

            elif key == 27:
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("\nAnnotation session completed.")


if __name__ == "__main__":
    main()
