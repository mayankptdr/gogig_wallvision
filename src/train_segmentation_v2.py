
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "data/training/yolo_seg/data.yaml"

# Start from the existing best V2 model.
START_WEIGHTS = (
    ROOT / "runs/wallvision/segmentation_v2/weights/best.pt"
)

PROJECT_DIR = ROOT / "runs/wallvision"

if not DATA_YAML.exists():
    raise FileNotFoundError(DATA_YAML)

if not START_WEIGHTS.exists():
    raise FileNotFoundError(START_WEIGHTS)

print("====================================")
print(" WALLVISION SEGMENTATION V3")
print("====================================")
print("Starting checkpoint:", START_WEIGHTS)
print("Dataset:", DATA_YAML)
print("Device: CPU")
print("Corrected sample_07 annotation will be used.")

model = YOLO(str(START_WEIGHTS))

results = model.train(
    data=str(DATA_YAML),
    epochs=15,
    imgsz=640,
    batch=2,
    device="cpu",
    workers=0,

    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=1,

    patience=6,
    cos_lr=True,
    amp=False,
    cache=False,

    hsv_h=0.01,
    hsv_s=0.3,
    hsv_v=0.2,
    degrees=2.0,
    translate=0.05,
    scale=0.2,
    fliplr=0.5,
    flipud=0.0,
    mosaic=0.2,
    close_mosaic=3,

    project=str(PROJECT_DIR),
    name="segmentation_v3",
    exist_ok=False,

    plots=True,
    save=True,
    seed=42,
    verbose=True
)

best_weights = (
    PROJECT_DIR / "segmentation_v3" / "weights" / "best.pt"
)

print("\n========== V3 TRAINING COMPLETE ==========")
print("Best checkpoint:", best_weights)
print("Checkpoint exists:", best_weights.exists())
print("==========================================")
