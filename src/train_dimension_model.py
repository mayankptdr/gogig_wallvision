import os
import pickle
import warnings
import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "wall-painting-assignment-samples", "labels.csv")
IMAGES = os.path.join(ROOT, "data", "wall-painting-assignment-samples", "images")
WEIGHTS = os.path.join(ROOT, "runs", "wallvision", "segmentation_v2", "weights", "best.pt")
OUT = os.path.join(ROOT, "runs", "wallvision", "dimension_model")
os.makedirs(OUT, exist_ok=True)

print("Loading labels and segmentation model...")
df = pd.read_csv(CSV)
model = YOLO(WEIGHTS)

X, Y, names = [], [], []

for _, row in df.iterrows():
    name = str(row["file"])
    clarity = str(row.get("draft_painting_clarity", "")).lower()

    if clarity == "no_painting":
        print(f"SKIP no-painting: {name}")
        continue

    width_ft = pd.to_numeric(row["width_ft_entered"], errors="coerce")
    height_ft = pd.to_numeric(row["height_ft_entered"], errors="coerce")

    if pd.isna(width_ft) or pd.isna(height_ft) or width_ft <= 0 or height_ft <= 0:
        print(f"SKIP invalid dimensions: {name}")
        continue

    path = os.path.join(IMAGES, name)
    image = cv2.imread(path)

    if image is None:
        print(f"SKIP missing image: {name}")
        continue

    h, w = image.shape[:2]
    result = model.predict(image, conf=0.001, verbose=False)[0]

    if result.masks is None or len(result.masks.data) == 0:
        print(f"SKIP no segmentation: {name}")
        continue

    scores = result.boxes.conf.cpu().numpy()
    best = int(np.argmax(scores))
    mask = result.masks.data[best].cpu().numpy()
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5

    ys, xs = np.where(mask)
    if len(xs) < 10:
        print(f"SKIP invalid mask: {name}")
        continue

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    bw, bh = x2 - x1, y2 - y1
    area = float(mask.sum())

    features = [
        w, h, w / max(h, 1),
        bw, bh, bw / max(bh, 1),
        bw / max(w, 1), bh / max(h, 1),
        area / max(w * h, 1),
        x1 / max(w, 1), y1 / max(h, 1),
        (x1 + x2) / (2 * max(w, 1)),
        (y1 + y2) / (2 * max(h, 1)),
        float(scores[best])
    ]

    X.append(features)
    Y.append([float(width_ft), float(height_ft)])
    names.append(name)
    print(f"FEATURES: {name} | label={width_ft} x {height_ft} ft")

if len(X) < 8:
    raise RuntimeError(
        f"Only {len(X)} usable training samples. Need at least 8; "
        "inspect segmentation results before training."
    )

X = np.asarray(X, dtype=np.float32)
Y = np.asarray(Y, dtype=np.float32)

regressor = RandomForestRegressor(
    n_estimators=300,
    max_depth=5,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

print(f"\nTraining samples: {len(X)}")
print("Running Leave-One-Out validation...")

pred = cross_val_predict(regressor, X, Y, cv=LeaveOneOut())

width_mae = mean_absolute_error(Y[:, 0], pred[:, 0])
height_mae = mean_absolute_error(Y[:, 1], pred[:, 1])
width_mape = np.mean(np.abs((Y[:, 0] - pred[:, 0]) / Y[:, 0])) * 100
height_mape = np.mean(np.abs((Y[:, 1] - pred[:, 1]) / Y[:, 1])) * 100

print("\n===== DIMENSION MODEL VALIDATION =====")
print(f"Width MAE:  {width_mae:.2f} ft")
print(f"Height MAE: {height_mae:.2f} ft")
print(f"Width MAPE: {width_mape:.2f}%")
print(f"Height MAPE: {height_mape:.2f}%")

report = pd.DataFrame({
    "image": names,
    "actual_width_ft": Y[:, 0],
    "predicted_width_ft": pred[:, 0],
    "actual_height_ft": Y[:, 1],
    "predicted_height_ft": pred[:, 1]
})
report.to_csv(os.path.join(OUT, "loo_validation.csv"), index=False)

regressor.fit(X, Y)

artifact = {
    "model": regressor,
    "feature_names": [
        "image_width", "image_height", "image_aspect",
        "bbox_width", "bbox_height", "bbox_aspect",
        "bbox_width_ratio", "bbox_height_ratio",
        "mask_area_ratio", "x_min_ratio", "y_min_ratio",
        "center_x_ratio", "center_y_ratio", "detection_confidence"
    ],
    "training_images": names,
    "validation": {
        "width_mae_ft": float(width_mae),
        "height_mae_ft": float(height_mae),
        "width_mape": float(width_mape),
        "height_mape": float(height_mape)
    }
}

model_path = os.path.join(OUT, "dimension_regressor.pkl")
with open(model_path, "wb") as f:
    pickle.dump(artifact, f)

print("\nSaved model:", model_path)
print("Saved validation:", os.path.join(OUT, "loo_validation.csv"))
print("\nIMPORTANT: This is a small-data baseline. Do not treat its predictions as calibrated measurements.")
