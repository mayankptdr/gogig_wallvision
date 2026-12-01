
from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "data/training/yolo_seg/data.yaml"
PROJECT_DIR = ROOT / "runs/wallvision"

print("====================================")
print(" WALLVISION SEGMENTATION TRAINING")
print("====================================")
print("Device: CPU")
print("PyTorch:", torch.__version__)
print("Dataset:", DATA_YAML)

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset config missing: {DATA_YAML}")

# Load pretrained segmentation model
model = YOLO("yolo11n-seg.pt")

# Fine-tune on our wall painting dataset
results = model.train(
    data=str(DATA_YAML),
    epochs=50,
    imgsz=640,
    batch=2,
    device="cpu",
    workers=0,
    patience=15,
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,
    warmup_epochs=2,
    cos_lr=True,
    amp=False,
    cache=False,
    project=str(PROJECT_DIR),
    name="segmentation_v1",
    exist_ok=True,
    plots=True,
    save=True,
    seed=42,
    verbose=True
)

best_weights = (
    PROJECT_DIR / "segmentation_v1" / "weights" / "best.pt"
)

print("\n========== TRAINING COMPLETE ==========")
print("Best model:", best_weights)
print("Model exists:", best_weights.exists())
print("=======================================")
