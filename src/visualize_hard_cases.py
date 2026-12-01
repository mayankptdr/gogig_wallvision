
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "runs/wallvision/segmentation_v1/weights/best.pt"
IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"
OUTPUT_DIR = ROOT / "outputs/hard_case_review"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

for filename in ["sample_04.jpg", "sample_08.jpg", "sample_25.jpg"]:
    image_path = IMAGE_DIR / filename

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.01,
        iou=0.50,
        max_det=20,
        verbose=False
    )[0]

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", filename)
        continue

    detections = []

    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            confidence = float(box.conf[0])
            coords = box.xyxy[0].cpu().numpy().astype(int)
            detections.append((confidence, coords, i))

    detections.sort(key=lambda x: x[0], reverse=True)
    detections = detections[:3]

    for confidence, coords, index in detections:
        x1, y1, x2, y2 = coords.tolist()

        # Overlay predicted segmentation mask
        if result.masks is not None and index < len(result.masks.data):
            mask = result.masks.data[index].cpu().numpy()
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0])
            )
            binary = mask > 0.5

            green = np.zeros_like(image)
            green[:, :, 1] = 255

            image[binary] = cv2.addWeighted(
                image, 0.55, green, 0.45, 0
            )[binary]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            image,
            f"Painting {confidence:.3f}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    output_path = OUTPUT_DIR / filename.replace(".jpg", "_review.jpg")
    cv2.imwrite(str(output_path), image)

    print("Saved:", output_path)
    print("Top detections:", [round(x[0], 4) for x in detections])

print("\nVisual review images generated.")
