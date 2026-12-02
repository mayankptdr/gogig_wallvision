"""COCO object detector (YOLOv8n, ONNX, CPU) used for scale cues and obstruction/hindrance masks.

Model: Ultralytics YOLOv8n COCO weights exported to ONNX (AGPL-3.0). Runs on onnxruntime, no torch.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MODEL_PATH = os.environ.get(
    "WALLCHECK_YOLO", os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n.onnx"))


class Detector:
    def __init__(self, path: str = MODEL_PATH, conf: float = 0.30, iou: float = 0.5):
        self.sess = None
        self.conf, self.iou = conf, iou
        if os.path.exists(path):
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 1))
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name

    @property
    def available(self) -> bool:
        return self.sess is not None

    def __call__(self, img: np.ndarray):
        """Return list of dict(cls, conf, box=[x0,y0,x1,y1]) in the pixel frame of `img`."""
        if not self.available:
            return []
        h, w = img.shape[:2]
        s = 640 / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = canvas[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0].T          # (8400, 84)
        boxes, scores, cls = out[:, :4], out[:, 4:], None
        keep_cls = list(COCO)
        sc = scores[:, keep_cls]
        cid = sc.argmax(1)
        conf = sc.max(1)
        m = conf > self.conf
        boxes, conf, cid = boxes[m], conf[m], np.array(keep_cls)[cid[m]]
        if len(boxes) == 0:
            return []
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1) / s
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
                               conf.tolist(), self.conf, self.iou)
        res = []
        for i in np.array(idx).flatten():
            x0, y0, x1, y1 = xyxy[i]
            res.append(dict(cls=COCO[int(cid[i])], conf=float(conf[i]),
                            box=[float(max(0, x0)), float(max(0, y0)), float(min(w - 1, x1)), float(min(h - 1, y1))]))
        return res
