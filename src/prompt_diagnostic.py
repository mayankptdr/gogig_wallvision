from pathlib import Path
import torch
from groundingdino.util.inference import load_model, load_image, predict

ROOT = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")

model = load_model(
    str(ROOT / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"),
    str(ROOT / "models/grounding_dino/groundingdino_swint_ogc.pth"),
    device="cpu"
)

captions = [
    "painted wall advertisement",
    "painted wall mural",
    "painted shop facade advertisement",
    "hand painted commercial advertisement on a wall",
    "large outdoor wall painting advertisement"
]

files = ["sample_08.jpg", "sample_15.jpg", "sample_26.jpg"]

for filename in files:
    print(f"\n{'='*65}\n{filename}")
    _, image = load_image(str(ROOT / "data/wall-painting-assignment-samples/images" / filename))

    for caption in captions:
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=caption,
            box_threshold=0.25,
            text_threshold=0.20,
            device="cpu"
        )

        if len(boxes):
            order = torch.argsort(logits, descending=True)[:3]
            detections = [
                (str(phrases[i]), round(float(logits[i]), 3))
                for i in order
            ]
        else:
            detections = []

        print(f"{caption:48} -> {detections}")
