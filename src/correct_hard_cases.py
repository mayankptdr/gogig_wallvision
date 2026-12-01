
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
DATASET_DIR = ROOT / "data/training/yolo_seg"

TARGETS = ["sample_04.jpg", "sample_08.jpg", "sample_25.jpg"]

points = []
display_image = None
scale = 1.0
current_image = None


def mouse_callback(event, x, y, flags, param):
    global points, display_image

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN and points:
        points.pop()
        redraw()


def redraw():
    global display_image

    display_image = original_display.copy()

    for point in points:
        cv2.circle(display_image, point, 5, (0, 0, 255), -1)

    if len(points) > 1:
        cv2.polylines(
            display_image,
            [np.array(points, dtype=np.int32)],
            False,
            (0, 255, 0),
            2
        )

    if len(points) >= 3:
        cv2.line(
            display_image,
            points[-1],
            points[0],
            (255, 0, 0),
            1
        )

    cv2.imshow("Hard Case Annotation", display_image)


def get_label_path(filename):
    stem = Path(filename).stem

    for split in ["train", "val"]:
        path = DATASET_DIR / "labels" / split / f"{stem}.txt"
        if path.exists():
            return path

    raise FileNotFoundError(f"YOLO label not found for {filename}")


for filename in TARGETS:
    image_path = IMAGE_DIR / filename
    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", filename)
        continue

    height, width = image.shape[:2]

    label_path = get_label_path(filename)

    # Sample 25 is a negative image.
    if filename == "sample_25.jpg":
        label_path.write_text("", encoding="utf-8")
        print("Saved negative annotation:", filename)
        continue

    points = []

    max_width = 1100
    max_height = 700

    scale = min(max_width / width, max_height / height, 1.0)

    display_width = int(width * scale)
    display_height = int(height * scale)

    original_display = cv2.resize(
        image,
        (display_width, display_height)
    )

    current_image = filename

    print("\nAnnotating:", filename)
    print("Left click: add boundary point")
    print("Right click: undo last point")
    print("S: save polygon")
    print("R: reset points")
    print("Q: quit")

    cv2.namedWindow("Hard Case Annotation")
    cv2.setMouseCallback("Hard Case Annotation", mouse_callback)

    redraw()

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key == ord("r"):
            points = []
            redraw()

        elif key == ord("s"):
            if len(points) < 3:
                print("At least 3 points required.")
                continue

            normalized = []

            for x, y in points:
                original_x = min(width - 1, max(0, int(x / scale)))
                original_y = min(height - 1, max(0, int(y / scale)))

                normalized.extend([
                    original_x / width,
                    original_y / height
                ])

            line = "0 " + " ".join(
                f"{value:.6f}" for value in normalized
            )

            label_path.write_text(line + "\n", encoding="utf-8")

            print("Saved corrected polygon:", filename)
            break

        elif key == ord("q"):
            print("Annotation cancelled.")
            cv2.destroyAllWindows()
            raise SystemExit

    cv2.destroyAllWindows()

print("\nHard case corrections completed.")
