
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL = ROOT / "runs/wallvision/segmentation_v1/weights/best.pt"
IMAGE_DIR = ROOT / "data/wall-painting-assignment-samples/images"

model = YOLO(str(MODEL))

for filename in ["sample_04.jpg", "sample_08.jpg", "sample_25.jpg"]:
    image_path = IMAGE_DIR / filename

    print(f"\n========== {filename} ==========")

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.01,
        iou=0.50,
        max_det=20,
        verbose=False
    )

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        print("No detections even at confidence 0.01")
        continue

    detections = []

    for box, confidence in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy()
    ):
        detections.append((float(confidence), box.tolist()))

    detections.sort(reverse=True, key=lambda x: x[0])

    for index, (confidence, box) in enumerate(detections, 1):
        print(
            f"Detection {index}: "
            f"confidence={confidence:.4f}, "
            f"box={[round(v, 1) for v in box]}"
        )
