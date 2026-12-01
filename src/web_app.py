
import json
import cv2
import numpy as np

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

WEIGHTS = (
    ROOT / "runs" / "wallvision" / "segmentation_v2"
    / "weights" / "best.pt"
)

if not WEIGHTS.exists():
    raise FileNotFoundError(f"Model not found: {WEIGHTS}")

app = FastAPI(title="WallVision AI")
model = YOLO(str(WEIGHTS))

CM_PER_FOOT = 30.48
PAPER_CM = 20.0
PIXELS_PER_CM = 10.0

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEBUG_IMAGE = OUTPUT_DIR / "measurement_debug.jpg"


HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WallVision AI</title>

<style>
* { box-sizing:border-box; }

body {
    margin:0;
    background:#f3f5f9;
    color:#172033;
    font-family:Arial,sans-serif;
}

header {
    background:#111c35;
    color:white;
    padding:22px 7%;
    font-size:24px;
    font-weight:bold;
}

main {
    max-width:1050px;
    margin:30px auto;
    padding:0 18px;
}

.card {
    background:white;
    border-radius:14px;
    padding:24px;
    margin-bottom:20px;
    box-shadow:0 3px 15px #0000000b;
}

h2 { margin-top:0; }

p {
    color:#596579;
    line-height:1.5;
}

button {
    background:#2457d6;
    color:white;
    border:0;
    padding:12px 20px;
    border-radius:8px;
    cursor:pointer;
    font-size:15px;
    margin:4px;
}

button:disabled {
    opacity:.5;
    cursor:not-allowed;
}

canvas {
    max-width:100%;
    height:auto;
    border:1px solid #dce1ea;
    border-radius:8px;
    display:block;
    margin-top:18px;
    cursor:crosshair;
}

#status {
    margin-top:15px;
    font-weight:bold;
}

#result {
    display:none;
    margin-top:20px;
    background:#eef8f1;
    padding:20px;
    border-radius:10px;
}

.metrics {
    display:flex;
    gap:25px;
    flex-wrap:wrap;
}

.metric {
    font-size:27px;
    font-weight:bold;
    color:#146b38;
}

.small {
    font-size:13px;
    color:#68758a;
}

#debugImage {
    display:none;
    width:100%;
    max-width:900px;
    margin-top:15px;
    border:1px solid #ddd;
    border-radius:10px;
}
</style>
</head>

<body>

<header>
WallVision AI
<span style="font-size:14px;font-weight:normal">
| Poster Measurement
</span>
</header>

<main>

<div class="card">
<h2>1. Upload wall photograph</h2>

<p>
Upload a clear photograph containing the advertisement
and a flat 20 × 20 cm reference sheet.
</p>

<input type="file" id="photo" accept="image/*">
</div>


<div class="card">

<h2>2. Select the reference sheet</h2>

<p>
Select four outer corners in this order:
<strong>
top-left → top-right → bottom-right → bottom-left
</strong>
</p>

<p class="small">
Select the actual outer corners of the 20 × 20 cm sheet,
not the inner printed marker.
</p>

<canvas id="canvas"></canvas>

<p id="counter">Selected corners: 0 / 4</p>

<button id="undo" type="button">Undo last corner</button>
<button id="reset" type="button">Reset selection</button>

<button id="analyze" type="button" disabled>
Calculate dimensions
</button>

<div id="status"></div>

<div id="result">

<h2>Measurement result</h2>

<div class="metrics">

<div>
<div class="small">Width</div>
<div class="metric" id="width"></div>
</div>

<div>
<div class="small">Height</div>
<div class="metric" id="height"></div>
</div>

</div>

<p id="cmresult"></p>
<p id="confidence"></p>

</div>
</div>


<div class="card">

<h2>3. YOLO segmentation preview</h2>

<p class="small">
Green = detected advertisement mask.
Red = selected reference sheet corners.
</p>

<img id="debugImage" alt="YOLO segmentation preview">

</div>

</main>


<script>

const photo = document.getElementById('photo');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

const points = [];
let image = null;


function redraw() {

    if (!image) return;

    ctx.clearRect(0,0,canvas.width,canvas.height);

    ctx.drawImage(image,0,0,canvas.width,canvas.height);

    points.forEach((p,i)=>{

        ctx.beginPath();

        ctx.arc(
            p.x,
            p.y,
            Math.max(5,canvas.width/180),
            0,
            Math.PI*2
        );

        ctx.fillStyle = '#ff2d55';
        ctx.fill();

        ctx.fillStyle = 'white';
        ctx.font = 'bold 18px Arial';

        ctx.fillText(String(i+1),p.x+8,p.y-8);

    });


    if(points.length > 1) {

        ctx.beginPath();

        ctx.moveTo(points[0].x,points[0].y);

        points.slice(1).forEach(p=>{
            ctx.lineTo(p.x,p.y);
        });

        if(points.length === 4) {
            ctx.closePath();
        }

        ctx.strokeStyle = '#00a86b';
        ctx.lineWidth = 3;
        ctx.stroke();

    }


    document.getElementById('counter').textContent =
        `Selected corners: ${points.length} / 4`;

    document.getElementById('analyze').disabled =
        points.length !== 4;

}


photo.addEventListener('change',()=>{

    const file = photo.files[0];

    if(!file) return;

    image = new Image();

    image.onload = ()=>{

        const scale = Math.min(1,1100/image.width);

        canvas.width = Math.round(image.width*scale);
        canvas.height = Math.round(image.height*scale);

        points.length = 0;

        redraw();

        document.getElementById('result').style.display = 'none';

        document.getElementById('debugImage').style.display = 'none';

        document.getElementById('status').textContent = '';

    };

    image.src = URL.createObjectURL(file);

});


canvas.addEventListener('click',e=>{

    if(!image || points.length >= 4) return;

    const r = canvas.getBoundingClientRect();

    points.push({

        x:(e.clientX-r.left)*canvas.width/r.width,

        y:(e.clientY-r.top)*canvas.height/r.height

    });

    redraw();

});


document.getElementById('undo').onclick = ()=>{

    points.pop();
    redraw();

};


document.getElementById('reset').onclick = ()=>{

    points.length = 0;
    redraw();

};


document.getElementById('analyze').onclick = async ()=>{

    const file = photo.files[0];

    if(!file) return;

    const scaleX = image.width/canvas.width;
    const scaleY = image.height/canvas.height;

    const originalPoints = points.map(p=>[
        p.x*scaleX,
        p.y*scaleY
    ]);

    const fd = new FormData();

    fd.append('file',file);

    fd.append('corners',JSON.stringify(originalPoints));

    const status = document.getElementById('status');

    status.textContent = 'Analysing image...';

    document.getElementById('analyze').disabled = true;

    try {

        const response = await fetch('/measure',{
            method:'POST',
            body:fd
        });

        const data = await response.json();

        if(!response.ok) {
            throw new Error(data.detail || 'Measurement failed');
        }

        document.getElementById('width').textContent =
            data.width_ft.toFixed(2)+' ft';

        document.getElementById('height').textContent =
            data.height_ft.toFixed(2)+' ft';

        document.getElementById('cmresult').textContent =
            `Physical size: ${data.width_cm.toFixed(1)} × ${data.height_cm.toFixed(1)} cm`;

        document.getElementById('confidence').textContent =
            data.message;

        document.getElementById('result').style.display = 'block';

        document.getElementById('debugImage').src =
            '/debug-image?t='+Date.now();

        document.getElementById('debugImage').style.display = 'block';

        status.textContent = 'Measurement completed.';

    }

    catch(err) {

        status.textContent = 'Error: '+err.message;

    }

    finally {

        document.getElementById('analyze').disabled =
            points.length !== 4;

    }

};

</script>

</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


@app.get("/debug-image")
def debug_image():

    if not DEBUG_IMAGE.exists():
        raise HTTPException(
            404,
            "Debug image not generated yet."
        )

    return FileResponse(
        DEBUG_IMAGE,
        media_type="image/jpeg"
    )


@app.post("/measure")
async def measure(
    file: UploadFile = File(...),
    corners: str = Form(...)
):

    raw = await file.read()

    image_array = np.frombuffer(raw,np.uint8)

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(400,"Could not read image.")

    try:

        pts = np.asarray(
            json.loads(corners),
            dtype=np.float32
        )

    except Exception:

        raise HTTPException(
            400,
            "Invalid reference coordinates."
        )


    if pts.shape != (4,2) or not np.isfinite(pts).all():

        raise HTTPException(
            400,
            "Select exactly four valid corners."
        )


    h,w = image.shape[:2]

    if (
        np.any(pts[:,0] < 0)
        or np.any(pts[:,0] >= w)
        or np.any(pts[:,1] < 0)
        or np.any(pts[:,1] >= h)
    ):

        raise HTTPException(
            400,
            "Reference corners outside image."
        )


    if abs(cv2.contourArea(pts)) < 100:

        raise HTTPException(
            400,
            "Invalid or overlapping reference corners."
        )


    # Reference sheet calibration

    side = PAPER_CM * PIXELS_PER_CM

    destination = np.array([
        [0,0],
        [side,0],
        [side,side],
        [0,side]
    ],dtype=np.float32)

    H = cv2.getPerspectiveTransform(
        pts,
        destination
    )


    # YOLO inference

    result = model.predict(
        image,
        conf=0.001,
        verbose=False
    )[0]


    if result.masks is None or len(result.masks.data) == 0:

        raise HTTPException(
            422,
            "No advertisement detected by YOLO."
        )


    scores = result.boxes.conf.cpu().numpy()

    # Reference area mask, used to reject detections
    # that mostly overlap the reference sheet.

    reference_mask = np.zeros((h,w),dtype=np.uint8)

    cv2.fillConvexPoly(
        reference_mask,
        pts.astype(np.int32),
        1
    )


    candidates = []

    for i in range(len(result.masks.data)):

        current_mask = result.masks.data[i].cpu().numpy()

        current_mask = cv2.resize(
            current_mask,
            (w,h),
            interpolation=cv2.INTER_NEAREST
        )

        current_mask = current_mask > 0.5

        area = int(current_mask.sum())

        if area < 100:
            continue

        overlap = int(
            np.logical_and(
                current_mask,
                reference_mask > 0
            ).sum()
        )

        overlap_ratio = overlap / max(area,1)

        # Ignore masks mostly covering the reference sheet.
        if overlap_ratio > 0.20:
            continue

        candidates.append({
            "index":i,
            "mask":current_mask,
            "score":float(scores[i]),
            "area":area
        })


    # Debug canvas: show all model detections.
    debug = image.copy()

    # Draw reference selection in red.
    cv2.polylines(
        debug,
        [pts.astype(np.int32)],
        True,
        (0,0,255),
        4
    )

    for i,point in enumerate(pts.astype(int)):

        cv2.circle(
            debug,
            tuple(point),
            8,
            (0,0,255),
            -1
        )

        cv2.putText(
            debug,
            str(i+1),
            tuple(point),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,255),
            2
        )


    if not candidates:

        cv2.imwrite(str(DEBUG_IMAGE),debug)

        return {
            "detail":"No valid advertisement mask found. Reference-overlapping detections were rejected."
        }


    # Highest confidence valid detection.

    best_candidate = max(
        candidates,
        key=lambda item:item["score"]
    )

    mask_bool = best_candidate["mask"]

    mask = mask_bool.astype(np.uint8)*255


    # Green mask overlay.

    green = np.zeros_like(image)

    green[:,:] = (0,255,0)

    overlay = cv2.addWeighted(
        image,
        0.50,
        green,
        0.50,
        0
    )

    debug[mask_bool] = overlay[mask_bool]


    # Extract external contours.

    contours,_ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        raise HTTPException(
            422,
            "Advertisement mask is empty."
        )


    contour = max(
        contours,
        key=cv2.contourArea
    )


    if cv2.contourArea(contour) < 100:

        raise HTTPException(
            422,
            "Advertisement area too small."
        )


    # Draw YOLO boundary.

    cv2.drawContours(
        debug,
        [contour],
        -1,
        (0,255,0),
        4
    )


    # Draw reference corners again on top.

    cv2.polylines(
        debug,
        [pts.astype(np.int32)],
        True,
        (0,0,255),
        4
    )


    cv2.imwrite(
        str(DEBUG_IMAGE),
        debug
    )


    # Perspective transformation.

    transformed = cv2.perspectiveTransform(
        contour.astype(np.float32),
        H
    ).reshape(-1,2)


    if not np.isfinite(transformed).all():

        raise HTTPException(
            422,
            "Perspective transformation failed."
        )


    x_min,y_min = transformed.min(axis=0)

    x_max,y_max = transformed.max(axis=0)


    width_cm = float(
        (x_max-x_min)/PIXELS_PER_CM
    )

    height_cm = float(
        (y_max-y_min)/PIXELS_PER_CM
    )


    if (
        width_cm <= 0
        or height_cm <= 0
        or width_cm > 3000
        or height_cm > 3000
    ):

        raise HTTPException(
            422,
            "Unreliable physical measurement."
        )


    return {

        "painting_detected":True,

        "width_cm":width_cm,

        "height_cm":height_cm,

        "width_ft":width_cm/CM_PER_FOOT,

        "height_ft":height_cm/CM_PER_FOOT,

        "detection_confidence":best_candidate["score"],

        "message":"Reference calibrated estimate. Same-plane assumption applies."

    }
