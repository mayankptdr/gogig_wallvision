from pathlib import Path
import cv2
import torch
import numpy as np

from groundingdino.util.inference import load_model, load_image, predict

ROOT = Path(r"C:\Users\ASUS\Desktop\WallVision-AI")
OUT = ROOT / "outputs/debug/prompt_comparison"
OUT.mkdir(parents=True, exist_ok=True)

model = load_model(
    str(ROOT / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"),
    str(ROOT / "models/grounding_dino/groundingdino_swint_ogc.pth"),
    device="cpu"
)

prompts = [
    "painted wall advertisement",
    "painted wall mural",
    "painted shop facade advertisement",
    "large outdoor wall painting advertisement"
]

for filename in ["sample_08.jpg", "sample_15.jpg", "sample_26.jpg"]:
    image_path = ROOT / "data/wall-painting-assignment-samples/images" / filename
    source, image = load_image(str(image_path))
    h, w = source.shape[:2]
    panels = []

    for prompt in prompts:
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=prompt,
            box_threshold=0.25,
            text_threshold=0.20,
            device="cpu"
        )

        canvas = cv2.cvtColor(source.copy(), cv2.COLOR_RGB2BGR)

        for i in range(len(boxes)):
            cx, cy, bw, bh = boxes[i].detach().cpu().numpy()
            x1 = int((cx-bw/2)*w)
            y1 = int((cy-bh/2)*h)
            x2 = int((cx+bw/2)*w)
            y2 = int((cy+bh/2)*h)

            cv2.rectangle(canvas, (x1,y1), (x2,y2), (0,255,0), 2)
            label = f"{float(logits[i]):.2f}"
            cv2.putText(canvas, label, (x1,max(20,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        canvas = cv2.resize(canvas, (640, 360))
        cv2.putText(canvas, prompt[:48], (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,0,0), 2)
        panels.append(canvas)

    sheet = np.vstack([
        np.hstack(panels[:2]),
        np.hstack(panels[2:])
    ])

    path = OUT / f"{Path(filename).stem}_prompts.jpg"
    cv2.imwrite(str(path), sheet)
    print("Saved:", path)

print("Prompt comparison complete.")
