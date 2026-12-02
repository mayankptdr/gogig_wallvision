
import json
import os
import sys
import time
import cv2
import numpy as np
import pickle

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault(
    "WALLCHECK_YOLO",
    str(ROOT / "models" / "yolov8n.onnx")
)

from wallcheck.pipeline import analyze_image as analyze_reference_image

LOCAL_WEIGHTS = (
    ROOT / "runs" / "wallvision" / "segmentation_v2"
    / "weights" / "best.pt"
)

MODEL_CACHE = ROOT / "model_cache"
MODEL_CACHE.mkdir(parents=True, exist_ok=True)
WEIGHTS = LOCAL_WEIGHTS if LOCAL_WEIGHTS.exists() else MODEL_CACHE / "best.pt"

# Download private model weights from Hugging Face when not available locally.
if not WEIGHTS.exists():
    from huggingface_hub import hf_hub_download

    HF_TOKEN = os.getenv("HF_TOKEN")
    MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "mayankptdr/wallvision-model")

    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN environment variable is required to download the private model.")

    print("Downloading WallVision model weights from Hugging Face...")
    downloaded_weights = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename="best.pt",
        token=HF_TOKEN,
    )
    WEIGHTS = Path(downloaded_weights)
    print("WallVision model weights downloaded successfully.")

if not WEIGHTS.exists():
    raise FileNotFoundError(
        "YOLO weights not found. Set MODEL_WEIGHTS_URL or place best.pt at "
        "runs/wallvision/segmentation_v2/weights/best.pt"
    )

REGRESSOR_PATH = (
    ROOT / "runs" / "wallvision" / "dimension_model"
    / "dimension_regressor.pkl"
)

# Download the optional dimension regressor from the private Hugging Face repo.
if not REGRESSOR_PATH.exists():
    HF_TOKEN = os.getenv("HF_TOKEN")
    MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "mayankptdr/wallvision-model")

    if HF_TOKEN:
        try:
            from huggingface_hub import hf_hub_download

            print("Downloading WallVision dimension regressor...")
            REGRESSOR_PATH = Path(
                hf_hub_download(
                    repo_id=MODEL_REPO_ID,
                    filename="dimension_regressor.pkl",
                    token=HF_TOKEN,
                )
            )
            print("Dimension regressor downloaded successfully.")
        except Exception as exc:
            print(f"WARNING: Dimension regressor download failed: {exc}")

if not WEIGHTS.exists():
    raise FileNotFoundError(f"YOLO weights not found: {WEIGHTS}")

app = FastAPI(title="GoGig WallVision")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

yolo = YOLO(str(WEIGHTS))

regressor_artifact = None
if REGRESSOR_PATH.exists():
    with open(REGRESSOR_PATH, "rb") as f:
        regressor_artifact = pickle.load(f)

CM_PER_FOOT = 30.48
PAPER_CM = 20.0
PIXELS_PER_CM = 10.0

OUTPUT_DIR = ROOT / "outputs" / "website"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YOLO_DEBUG = OUTPUT_DIR / "yolo_debug.jpg"
MANUAL_DEBUG = OUTPUT_DIR / "manual_debug.jpg"


HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WallVision AI</title>

<style>
:root {
    --navy: #101a2e;
    --blue: #4169e1;
    --blue-dark: #3154c5;
    --bg: #f4f6fb;
    --text: #172238;
    --muted: #718096;
    --border: #e5eaf2;
    --green: #16865b;
}
* { box-sizing: border-box; }
body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}
header {
    background: linear-gradient(120deg,#101a2e,#1c3155);
    color: white;
    padding: 27px max(5%, calc((100% - 1180px)/2));
    font-size: 27px;
    font-weight: 750;
    letter-spacing: -.6px;
    box-shadow: 0 5px 22px #101a2e20;
}
header span {
    display: inline-block;
    margin-top: 7px;
    color: #bdcbe3;
    font-size: 13px;
    font-weight: 400;
    letter-spacing: .2px;
}
main {
    max-width: 1180px;
    margin: 35px auto;
    padding: 0 22px 50px;
}
.card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px #17223808;
}
h2 {
    margin: 10px 0 9px;
    font-size: 22px;
    letter-spacing: -.4px;
}
h3 {
    margin-top: 25px;
    font-size: 16px;
}
p {
    color: #647187;
    line-height: 1.65;
    font-size: 14px;
}
.section-number {
    display: inline-block;
    background: #edf2ff;
    color: var(--blue-dark);
    padding: 6px 11px;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}
input[type=file] {
    display: block;
    width: 100%;
    max-width: 520px;
    margin: 20px 0 13px;
    padding: 13px;
    background: #f8faff;
    border: 1px dashed #bdc9dc;
    border-radius: 10px;
    color: #526078;
    font-size: 13px;
}
button {
    background: var(--blue);
    color: white;
    border: 0;
    padding: 12px 20px;
    border-radius: 9px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 650;
    margin: 5px 5px 5px 0;
    transition: .2s ease;
}
button:hover {
    background: var(--blue-dark);
    transform: translateY(-1px);
}
button:disabled {
    opacity: .45;
    cursor: not-allowed;
    transform: none;
}
canvas {
    max-width: 100%;
    height: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    display: block;
    margin-top: 15px;
    cursor: crosshair;
    background: #f8faff;
}
.small {
    font-size: 12px;
    color: var(--muted);
}
.status {
    margin-top: 16px;
    font-size: 13px;
    font-weight: 650;
    color: var(--blue-dark);
}
.result {
    display: none;
    margin-top: 24px;
    background: #f7f9ff;
    border: 1px solid #e2e9fb;
    padding: 23px;
    border-radius: 13px;
}
.metricrow {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    margin: 20px 0;
}
.metricrow > div {
    flex: 1;
    min-width: 145px;
    background: white;
    padding: 17px;
    border: 1px solid var(--border);
    border-radius: 12px;
}
.metric {
    margin-top: 8px;
    font-size: 27px;
    font-weight: 750;
    color: var(--green);
    letter-spacing: -.8px;
}
.pill {
    display: inline-block;
    background: #e9efff;
    color: #234caa;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 650;
}
.warning {
    background: #fff8e9;
    border: 1px solid #f3e2b9;
    padding: 14px 16px;
    border-radius: 10px;
    color: #805b16;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 18px;
}
.preview {
    display: none;
    width: 100%;
    max-width: 950px;
    margin-top: 16px;
    border: 1px solid var(--border);
    border-radius: 12px;
}
#referenceCount, #posterCount {
    font-weight: 650;
    color: var(--blue-dark);
    margin: 10px 0;
}
@media(max-width:650px) {
    header { padding: 23px 20px; font-size: 23px; }
    main { margin: 20px auto; padding: 0 12px 30px; }
    .card { padding: 20px 16px; border-radius: 14px; }
    .metric { font-size: 23px; }
    .metricrow { gap: 10px; }
}
</style>

<style>
:root {
  color-scheme: dark;
  --bg:#090909; --panel:#151515; --panel2:#1d1d1d;
  --orange:#ff6a00; --text:#f5f5f5; --muted:#a5a5a5;
}
* { box-sizing:border-box; }
body {
  margin:0!important; background:var(--bg)!important;
  color:var(--text)!important; font-family:Inter,Arial,sans-serif!important;
}
header.gogig-header {
  display:flex; align-items:center; justify-content:space-between;
  gap:20px; padding:16px 5%; background:#101010;
  border-bottom:1px solid #292929; position:sticky; top:0; z-index:99;
}
.gogig-brand {display:flex;align-items:center;gap:14px;font-weight:800;font-size:21px;}
.gogig-brand img {width:115px;height:auto;object-fit:contain;}
.gogig-tag {color:var(--orange);font-size:12px;letter-spacing:2px;}
button {
  background:var(--orange)!important;color:#fff!important;
  border:0!important;border-radius:9px!important;padding:11px 18px!important;
  font-weight:700!important;cursor:pointer;
}
button:hover {filter:brightness(1.12);}
input,select,textarea {
  background:#202020!important;color:white!important;
  border:1px solid #444!important;border-radius:8px!important;padding:10px!important;
}
section, .card, .panel, .result, .metric, .upload-box {
  background:var(--panel)!important;color:var(--text)!important;
  border-color:#303030!important;border-radius:14px!important;
}
h1,h2,h3,h4 {color:#fff!important;}
p,label,small {color:var(--muted);}
a {color:var(--orange);}
img {max-width:100%;}
#yoloPreview,#manualPreview {border-radius:12px;border:1px solid #333;}
</style>


<style id="gogig-visual-polish">
.gogig-header { display:none!important; }
body { background:#080808!important; color:#f5f5f5!important; }
.gogig-landing { min-height:100vh!important; padding-top:55px!important; }
.gogig-landing img { width:min(300px,72vw)!important; margin-bottom:28px!important; }
.gogig-landing h1 { font-size:clamp(42px,7vw,68px)!important; letter-spacing:7px!important; }
.gogig-landing .sub { margin-bottom:42px!important; }

.gogig-screen { max-width:1180px!important; margin:28px auto!important; }
.gogig-screen .card {
  background:linear-gradient(145deg,#171717,#101010)!important;
  border:1px solid #303030!important; border-radius:18px!important;
  padding:28px!important; box-shadow:0 12px 35px #0008!important;
}
.gogig-screen h2,.gogig-screen h3 { color:#fff!important; }
.gogig-screen .section-number {
  background:#ff6a00!important;color:#fff!important;
  padding:7px 12px!important;border-radius:6px!important;
}
.gogig-screen .metricrow {
  display:grid!important;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))!important;
  gap:16px!important;margin:20px 0!important;
}
.gogig-screen .metricrow > div {
  background:#202020!important;border:1px solid #393939!important;
  border-radius:13px!important;padding:18px!important;
}
.gogig-screen .metric {
  background:#292929!important;color:#ff8a32!important;
  border:0!important;border-left:3px solid #ff6a00!important;
  border-radius:8px!important;padding:12px!important;
  font-size:24px!important;font-weight:800!important;
}
.gogig-screen .small { color:#aaa!important; }
.gogig-screen .result {
  background:#141414!important;border:1px solid #343434!important;
  border-radius:15px!important;padding:22px!important;margin-top:22px!important;
}
.gogig-screen .warning {
  background:#24190e!important;color:#ffc18e!important;
  border:1px solid #75400f!important;border-radius:10px!important;
  padding:15px!important;
}
.gogig-screen .gogig-json {
  background:#111!important;border:1px solid #ff6a00!important;
  border-radius:14px!important;padding:22px!important;margin-top:25px!important;
}
.gogig-screen .gogig-json pre {
  background:#080808!important;color:#b7f7c7!important;
  border:1px solid #333!important;border-radius:10px!important;
  padding:18px!important;font-size:13px!important;
}
.gogig-screen button { border-radius:9px!important; }
.gogig-screen .preview { border-radius:12px!important;border:1px solid #444!important; }
@media(max-width:600px) {
 .gogig-screen .card {padding:17px!important;}
 .gogig-landing {padding:30px 14px!important;}
}
</style>


<style id="gogig-final-landing">
body {background:#070707!important;color:#fff!important}
.gogig-header {display:none!important}
#gogig-landing {
 min-height:100vh!important;width:100%!important;margin:0!important;
 padding:65px 20px 80px!important;
 display:flex!important;flex-direction:column!important;
 align-items:center!important;justify-content:center!important;
 text-align:center!important;box-sizing:border-box!important;
 background:radial-gradient(ellipse at 50% 35%,#25201c 0%,#111 38%,#070707 75%)!important;
}
#gogig-landing img {
 width:min(340px,75vw)!important;height:auto!important;
 max-height:180px!important;object-fit:contain!important;
 margin:0 auto 28px!important;
 filter:drop-shadow(0 12px 28px #ff6a0030)!important;
}
#gogig-landing h1 {
 color:#fff!important;font-size:clamp(44px,7vw,76px)!important;
 font-weight:900!important;letter-spacing:8px!important;
 margin:0!important;line-height:1.1!important;
}
#gogig-landing .sub {
 color:#ff7418!important;font-size:12px!important;
 letter-spacing:5px!important;margin:16px 0 55px!important;
}
#gogig-landing h2 {
 color:#bdbdbd!important;font-size:17px!important;
 font-weight:500!important;margin:0 0 22px!important;
}
#gogig-landing .gogig-choice {
 width:min(620px,92vw)!important;min-height:105px!important;
 margin:10px auto!important;padding:22px 28px!important;
 display:flex!important;flex-direction:column!important;
 justify-content:center!important;align-items:flex-start!important;
 text-align:left!important;gap:10px!important;
 background:linear-gradient(110deg,#1b1b1b,#111)!important;
 border:1px solid #393939!important;border-left:4px solid #ff6a00!important;
 border-radius:14px!important;box-shadow:0 10px 30px #0007!important;
 transition:transform .2s,border-color .2s,background .2s!important;
}
#gogig-landing .gogig-choice:hover {
 transform:translateY(-4px)!important;border-color:#ff6a00!important;
 background:linear-gradient(110deg,#292019,#151515)!important;
}
#gogig-landing .gogig-choice strong {
 color:#ff791f!important;font-size:19px!important;font-weight:800!important;
}
#gogig-landing .gogig-choice span {
 color:#b8b8b8!important;font-size:13px!important;
}
@media(max-width:600px) {
 #gogig-landing {padding:45px 15px!important}
 #gogig-landing .sub {letter-spacing:3px!important;margin-bottom:38px!important}
 #gogig-landing .gogig-choice {min-height:95px!important;padding:18px!important}
}
</style>


<style id="gogig-professional-final">
/* Hide all legacy navigation/header elements */
.gogig-header { display:none!important; }

/* Each selected model becomes its own full-screen application view */
.gogig-screen {
  position:fixed!important;
  inset:0!important;
  z-index:99999!important;
  width:100vw!important;
  height:100vh!important;
  height:100dvh!important;
  max-width:none!important;
  margin:0!important;
  padding:28px 20px 60px!important;
  overflow-y:auto!important;
  overflow-x:hidden!important;
  box-sizing:border-box!important;
  background:radial-gradient(ellipse at top,#21170f 0%,#0b0b0b 42%,#070707 100%)!important;
}
.gogig-screen > .card {
  width:min(1100px,100%)!important;
  margin:18px auto!important;
  padding:30px!important;
  background:#141414!important;
  border:1px solid #333!important;
  border-radius:18px!important;
  box-shadow:0 18px 55px #0009!important;
}
.gogig-screen > button.gogig-back {
  position:sticky!important;
  top:0!important;
  z-index:5!important;
  display:block!important;
  margin:0 auto 18px max(calc((100% - 1100px)/2),0px)!important;
  background:#252525!important;
  border:1px solid #444!important;
  color:#ff8a35!important;
}
.gogig-screen h2,.gogig-screen h3 {color:#fff!important}
.gogig-screen p {line-height:1.65}

/* Professional result metric cards */
.gogig-screen .result {
  background:#101010!important;
  border:1px solid #343434!important;
  border-radius:16px!important;
  padding:24px!important;
  margin-top:24px!important;
}
.gogig-screen .metricrow {
  display:grid!important;
  grid-template-columns:repeat(auto-fit,minmax(190px,1fr))!important;
  gap:16px!important;
}
.gogig-screen .metricrow > div {
  background:linear-gradient(145deg,#242424,#171717)!important;
  border:1px solid #393939!important;
  border-radius:12px!important;
  padding:18px!important;
}
.gogig-screen .metric {
  background:#292929!important;
  color:#ff913e!important;
  border-left:3px solid #ff6a00!important;
  border-radius:8px!important;
  padding:12px!important;
  font-size:24px!important;
  font-weight:800!important;
}

/* Image preview cards */
.gogig-screen #yoloPreviewSection,
.gogig-screen #manualPreviewSection {
  margin-top:25px!important;
  padding:22px!important;
  background:#111!important;
  border:1px solid #383838!important;
  border-radius:16px!important;
}
.gogig-screen #yoloPreview,
.gogig-screen #manualPreview {
  display:block!important;
  width:100%!important;
  max-width:900px!important;
  max-height:620px!important;
  height:auto!important;
  object-fit:contain!important;
  margin:18px auto 0!important;
  padding:10px!important;
  background:#080808!important;
  border:1px solid #444!important;
  border-radius:12px!important;
}

/* JSON result viewer */
.gogig-screen .gogig-json {
  margin-top:26px!important;
  padding:24px!important;
  background:#111!important;
  border:1px solid #ff6a00!important;
  border-radius:16px!important;
}
.gogig-screen .gogig-json pre {
  max-height:500px!important;
  overflow:auto!important;
  white-space:pre-wrap!important;
  overflow-wrap:anywhere!important;
  background:#080808!important;
  color:#b8f7c7!important;
  border:1px solid #333!important;
  border-radius:10px!important;
  padding:20px!important;
  font-size:13px!important;
  line-height:1.65!important;
}
.gogig-screen input[type=file] {
  width:min(100%,650px)!important;
  padding:14px!important;
  background:#202020!important;
  border:1px solid #444!important;
  border-radius:10px!important;
}
.gogig-screen canvas {
  max-width:100%!important;
  height:auto!important;
  border:1px solid #444!important;
  border-radius:12px!important;
}
.gogig-screen button {
  border-radius:9px!important;
}
@media(max-width:650px) {
  .gogig-screen {padding:15px 10px 40px!important}
  .gogig-screen > .card {padding:17px!important}
  .gogig-screen .result {padding:15px!important}
  .gogig-screen .gogig-json {padding:14px!important}
}
</style>

</head>

<body>

<header class="gogig-header">
  <div class="gogig-brand">
    <img src="/static/images/gogig-logo.png?v=final" alt="GoGig">
    <div>WALLVISION <div class="gogig-tag">AI WALL ANALYSIS</div></div>
  </div>
  <div style="display:flex;gap:10px;flex-wrap:wrap">
    <button onclick="document.getElementById('yoloFile').scrollIntoView({behavior:'smooth'})">MODEL 1 · AI Analysis</button>
    <button onclick="document.getElementById('manualFile').scrollIntoView({behavior:'smooth'})">MODEL 2 · Manual Measure</button>
  </div>
</header>

<header>
WallVision AI
<br><span>Wall Painting Measurement & Visibility Analysis</span>
</header>

<main>

<!-- MODE 1: YOLO -->
<div class="card">
<span class="section-number">MODE 01</span>
<h2>Automatic AI Analysis — YOLO</h2>
<p>Upload one of the supplied assignment photographs. YOLO automatically detects and segments the wall advertisement.</p>

<input type="file" id="yoloFile" accept="image/*">
<br>
<button id="runYolo">Run YOLO Analysis</button>

<div id="yoloStatus" class="status"></div>

<div id="yoloResult" class="result">
<h2>YOLO Analysis Result</h2>

<div class="metricrow">
<div>
<div class="small">Detection confidence</div>
<div class="metric" id="detConfidence"></div>
</div>
<div>
<div class="small">Experimental width estimate</div>
<div class="metric" id="expWidth"></div>
</div>
<div>
<div class="small">Experimental height estimate</div>
<div class="metric" id="expHeight"></div>
</div>
</div>

<p id="dimensionConfidence"></p>
<p id="scaleStatus"></p>
<div class="warning" id="regressionWarning"></div>
</div>

<div id="yoloPreviewSection" style="display:none">
<h3>YOLO segmentation preview</h3>
<p class="small">Green overlay = predicted painting mask. Detection confidence is the model score, not measurement accuracy.</p>
<img id="yoloPreview" class="preview" alt="YOLO debug image">
</div>
</div>


<!-- MODE 2: MANUAL REFERENCE -->
<div class="card">
<span class="section-number">MODE 02</span>
<h2>Reference-Based Measurement — Proposed Workflow</h2>

<p>Upload a photograph containing a physical 20 × 20 cm reference sheet and an advertisement.</p>

<input type="file" id="manualFile" accept="image/*">

<h3>Step A — Select reference sheet corners</h3>
<p class="small">Click the four outer corners in order: top-left, top-right, bottom-right, bottom-left.</p>

<canvas id="referenceCanvas"></canvas>
<p id="referenceCount" class="small">Reference corners: 0 / 4</p>
<button id="undoReference">Undo</button>
<button id="resetReference">Reset</button>

<h3>Step B — Select advertisement corners</h3>
<p class="small">After selecting the reference corners, click the four outer corners of the advertisement in the same order.</p>

<canvas id="posterCanvas"></canvas>
<p id="posterCount" class="small">Poster corners: 0 / 4</p>
<button id="undoPoster">Undo</button>
<button id="resetPoster">Reset</button>

<br>
<button id="runManual" disabled>Calculate physical dimensions</button>

<div id="manualStatus" class="status"></div>

<div id="manualResult" class="result">
<h2>Reference-calibrated measurement</h2>
<div class="metricrow">
<div>
<div class="small">Width</div>
<div class="metric" id="manualWidth"></div>
</div>
<div>
<div class="small">Height</div>
<div class="metric" id="manualHeight"></div>
</div>
</div>
<p id="manualCm"></p>
<p id="manualConfidence"></p>
</div>

<div id="manualPreviewSection" style="display:none">
<h3>Reference and poster annotation</h3>
<img id="manualPreview" class="preview" alt="Manual measurement debug image">
</div>

<div class="warning">
The reference sheet and advertisement must lie on the same approximately flat wall plane. Select the actual physical outer boundaries accurately. This mode is a geometry-based workflow, not a second trained ML model.
</div>
</div>

</main>


<script>
function setupCanvas(canvasId, countId, maxPoints=4) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext('2d');
    const points = [];
    let image = null;
    let scaleX = 1;
    let scaleY = 1;

    function redraw() {
        if (!image) return;

        ctx.clearRect(0,0,canvas.width,canvas.height);
        ctx.drawImage(image,0,0,canvas.width,canvas.height);

        points.forEach((p,i)=>{
            ctx.beginPath();
            ctx.arc(p.x,p.y,Math.max(5,canvas.width/180),0,Math.PI*2);
            ctx.fillStyle='#ff2d55';
            ctx.fill();
            ctx.fillStyle='white';
            ctx.font='bold 18px Arial';
            ctx.fillText(String(i+1),p.x+8,p.y-8);
        });

        if(points.length > 1) {
            ctx.beginPath();
            ctx.moveTo(points[0].x,points[0].y);
            points.slice(1).forEach(p=>ctx.lineTo(p.x,p.y));
            if(points.length===4) ctx.closePath();
            ctx.strokeStyle='#00a86b';
            ctx.lineWidth=3;
            ctx.stroke();
        }

        document.getElementById(countId).textContent =
            `Selected corners: ${points.length} / 4`;
    }

    function loadFile(file) {
        return new Promise((resolve,reject)=>{
            if(!file) return reject(new Error('Please select an image.'));
            image = new Image();
            image.onload=()=>{
                const scale=Math.min(1,1100/image.width);
                canvas.width=Math.round(image.width*scale);
                canvas.height=Math.round(image.height*scale);
                scaleX=image.width/canvas.width;
                scaleY=image.height/canvas.height;
                points.length=0;
                redraw();
                resolve();
            };
            image.onerror=()=>reject(new Error('Could not load image.'));
            image.src=URL.createObjectURL(file);
        });
    }

    canvas.addEventListener('click',e=>{
        if(!image || points.length>=maxPoints) return;
        const r=canvas.getBoundingClientRect();
        points.push({
            x:(e.clientX-r.left)*canvas.width/r.width,
            y:(e.clientY-r.top)*canvas.height/r.height
        });
        redraw();
        updateManualButton();
    });

    function originalPoints() {
        return points.map(p=>[p.x*scaleX,p.y*scaleY]);
    }

    function reset() {
        points.length=0;
        redraw();
        updateManualButton();
    }

    function undo() {
        points.pop();
        redraw();
        updateManualButton();
    }

    function ready() {
        return points.length===4;
    }

    return {loadFile,originalPoints,reset,undo,ready,redraw};
}


function renderGogigJSON(card, mode, data) {
    let panel = document.getElementById(mode + 'JsonPanel');
    if (!panel) {
        panel = document.createElement('div');
        panel.id = mode + 'JsonPanel';
        panel.className = 'gogig-json';
        panel.innerHTML = `
          <h3>JSON Response</h3>
          <p class="small">Machine-readable response returned by this analysis.</p>
          <button type="button" class="copy-json">Copy JSON</button>
          <button type="button" class="download-json">Download JSON</button>
          <pre></pre>`;
        card.appendChild(panel);
        panel.querySelector('.copy-json').onclick = async () => {
            await navigator.clipboard.writeText(panel.dataset.json);
            panel.querySelector('.copy-json').textContent = 'Copied!';
        };
        panel.querySelector('.download-json').onclick = () => {
            const blob = new Blob([panel.dataset.json], {type:'application/json'});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href=url;
            a.download='wallvision_' + mode + '_result.json';
            a.click();
            URL.revokeObjectURL(url);
        };
    }
    const formatted = JSON.stringify(data, null, 2);
    panel.dataset.json = formatted;
    panel.querySelector('pre').textContent = formatted;
    panel.style.display = 'block';
}

const refUI=setupCanvas('referenceCanvas','referenceCount');
const posterUI=setupCanvas('posterCanvas','posterCount');

const manualFile=document.getElementById('manualFile');

function updateManualButton() {
    document.getElementById('runManual').disabled =
        !(refUI.ready() && posterUI.ready());
}

manualFile.addEventListener('change',async()=>{
    const file=manualFile.files[0];
    if(!file) return;

    try {
        await refUI.loadFile(file);
        await posterUI.loadFile(file);
        document.getElementById('manualResult').style.display='none';
        document.getElementById('manualPreviewSection').style.display='none';
        document.getElementById('manualStatus').textContent='';
    } catch(e) {
        document.getElementById('manualStatus').textContent=e.message;
    }
});

document.getElementById('undoReference').onclick=()=>refUI.undo();
document.getElementById('resetReference').onclick=()=>refUI.reset();
document.getElementById('undoPoster').onclick=()=>posterUI.undo();
document.getElementById('resetPoster').onclick=()=>posterUI.reset();


document.getElementById('runYolo').onclick=async()=>{
    const file=document.getElementById('yoloFile').files[0];
    const status=document.getElementById('yoloStatus');

    if(!file) {
        status.textContent='Please upload an image first.';
        return;
    }

    status.textContent='Running YOLO inference...';
    document.getElementById('runYolo').disabled=true;

    try {
        const fd=new FormData();
        fd.append('file',file);

        const response=await fetch('/analyze-yolo',{
            method:'POST',
            body:fd
        });

        const data=await response.json();
        renderGogigJSON(document.getElementById('yoloFile').closest('.card'),'yolo',data);
        if(!response.ok) throw new Error(data.detail||'YOLO analysis failed.');

        document.getElementById('yoloResult').style.display='block';

        document.getElementById('detConfidence').textContent =
            data.detection_confidence===null ? 'Unavailable' :
            (data.detection_confidence*100).toFixed(1)+'%';

        document.getElementById('expWidth').textContent =
            data.experimental_prediction ?
            data.experimental_prediction.width_ft.toFixed(2)+' ft' : 'Unavailable';

        document.getElementById('expHeight').textContent =
            data.experimental_prediction ?
            data.experimental_prediction.height_ft.toFixed(2)+' ft' : 'Unavailable';

        document.getElementById('dimensionConfidence').textContent =
            'Dimension model validation: width MAPE '+
            data.regression_validation.width_mape.toFixed(1)+'%, height MAPE '+
            data.regression_validation.height_mape.toFixed(1)+'%.';

        document.getElementById('scaleStatus').textContent =
            'Official physical dimensions: '+(data.dimensions.width_ft===null ?
            'Unavailable — no known physical scale reference.' : 'Scale reference available.');

        document.getElementById('regressionWarning').textContent =
            data.experimental_prediction ?
            'Experimental label-prior estimate only. This regression model has high validation error and must not be treated as a verified physical measurement.' :
            'No experimental dimension estimate available.';

        if(data.debug_image_url) {
            document.getElementById('yoloPreview').src =
                data.debug_image_url+'?t='+Date.now();
            document.getElementById('yoloPreview').style.display='block';
            document.getElementById('yoloPreviewSection').style.display='block';
        }

        status.textContent=data.painting_found ?
            'YOLO analysis completed.' : 'No painting detected.';

    } catch(e) {
        status.textContent='Error: '+e.message;
    } finally {
        document.getElementById('runYolo').disabled=false;
    }
};


document.getElementById('runManual').onclick=async()=>{
    const file=manualFile.files[0];
    const status=document.getElementById('manualStatus');

    if(!file || !refUI.ready() || !posterUI.ready()) return;

    status.textContent='Calculating calibrated dimensions...';
    document.getElementById('runManual').disabled=true;

    try {
        const fd=new FormData();
        fd.append('file',file);
        fd.append('reference_corners',JSON.stringify(refUI.originalPoints()));
        fd.append('poster_corners',JSON.stringify(posterUI.originalPoints()));

        const response=await fetch('/measure-manual',{
            method:'POST',
            body:fd
        });

        const data=await response.json();
        renderGogigJSON(document.getElementById('manualFile').closest('.card'),'manual',data);
        if(!response.ok) throw new Error(data.detail||'Measurement failed.');

        document.getElementById('manualWidth').textContent =
            data.width_ft.toFixed(2)+' ft';

        document.getElementById('manualHeight').textContent =
            data.height_ft.toFixed(2)+' ft';

        document.getElementById('manualCm').textContent =
            'Physical size: '+data.width_cm.toFixed(1)+' × '+
            data.height_cm.toFixed(1)+' cm';

        document.getElementById('manualConfidence').textContent =
            data.message;

        document.getElementById('manualResult').style.display='block';

        document.getElementById('manualPreview').src =
            data.debug_image_url+'?t='+Date.now();

        document.getElementById('manualPreview').style.display='block';
        document.getElementById('manualPreviewSection').style.display='block';

        status.textContent='Reference-based measurement completed.';

    } catch(e) {
        status.textContent='Error: '+e.message;
    } finally {
        updateManualButton();
    }
};
</script>

<style>
body {background:#080808!important;color:#f5f5f5!important}
.gogig-landing {
 min-height:calc(100vh - 30px);display:flex;flex-direction:column;
 justify-content:center;align-items:center;text-align:center;padding:35px 20px;
 background:radial-gradient(ellipse at center,#202020 0%,#090909 65%);
}
.gogig-landing img {width:min(260px,65vw);height:auto;object-fit:contain;margin-bottom:25px}
.gogig-landing h1 {font-size:clamp(36px,6vw,62px);letter-spacing:5px;margin:0;color:white!important}
.gogig-landing .sub {color:#ff6a00;letter-spacing:4px;font-size:12px;margin:12px 0 48px}
.gogig-landing h2 {font-size:17px;color:#aaa!important;font-weight:400;margin-bottom:24px}
.gogig-choice {
 width:min(560px,92vw);padding:23px!important;margin:10px auto!important;
 display:flex;flex-direction:column;gap:9px;text-align:left;
 background:#151515!important;border:1px solid #393939!important;
 border-radius:15px!important;transition:.2s;
}
.gogig-choice:hover {border-color:#ff6a00!important;transform:translateY(-2px)}
.gogig-choice strong {font-size:19px;color:#ff6a00}
.gogig-choice span {font-size:13px;color:#aaa}
.gogig-back {margin:22px 0!important;background:#292929!important}
.gogig-json {
 margin-top:24px;padding:18px;background:#101010;border:1px solid #383838;
 border-radius:12px;color:white;
}
.gogig-json pre {
 white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;
 background:#050505;color:#b8f7c5;padding:16px;border-radius:8px;
 font-size:12px;line-height:1.5;
}
.gogig-json button {margin:5px 8px 5px 0}
.gogig-screen {max-width:1150px;margin:25px auto;padding:0 16px}
.gogig-screen .card {width:100%}
</style>
<script id="gogig-screen-controller">
(function(){
 const main=document.querySelector('main');
 const header=document.querySelector('.gogig-header');
 if(!main) return;

 const yolo=document.getElementById('yoloFile')?.closest('.card');
 const manual=document.getElementById('manualFile')?.closest('.card');
 if(!yolo || !manual) return;

 const landing=document.createElement('section');
 landing.id='gogig-landing';
 landing.className='gogig-landing';
 landing.innerHTML=`
   <img src="/static/images/gogig-logo.png?v=final" alt="GoGig Logo">
   <h1>WALLVISION</h1>
   <div class="sub">AI WALL PAINTING ANALYSIS</div>
   <h2>Select a model to get started</h2>
   <button class="gogig-choice" id="choose-yolo">
     <strong>01 &nbsp; AI Analysis</strong>
     <span>Automatic painting detection and segmentation using YOLO</span>
   </button>
   <button class="gogig-choice" id="choose-manual">
     <strong>02 &nbsp; Reference-Based Measurement</strong>
     <span>Measure physical dimensions using a 20 × 20 cm reference sheet</span>
   </button>
 `;
 main.parentNode.insertBefore(landing,main);
 main.style.display='none';
 if(header) header.style.display='none';

 const yoloScreen=document.createElement('section');
 yoloScreen.className='gogig-screen';
 yoloScreen.id='gogig-yolo-screen';
 yoloScreen.style.display='none';

 const manualScreen=document.createElement('section');
 manualScreen.className='gogig-screen';
 manualScreen.id='gogig-manual-screen';
 manualScreen.style.display='none';

 function backButton(){
   const b=document.createElement('button');
   b.className='gogig-back';
   b.textContent='← Back to model selection';
   b.onclick=()=>{
     yoloScreen.style.display='none';
     manualScreen.style.display='none';
     landing.style.display='flex';
     window.scrollTo({top:0,behavior:'smooth'});
   };
   return b;
 }

 yoloScreen.appendChild(backButton());
 yoloScreen.appendChild(yolo);
 manualScreen.appendChild(backButton());
 manualScreen.appendChild(manual);

 main.parentNode.insertBefore(yoloScreen,main.nextSibling);
 main.parentNode.insertBefore(manualScreen,yoloScreen.nextSibling);

 document.getElementById('choose-yolo').onclick=()=>{
   landing.style.display='none';
   manualScreen.style.display='none';
   yoloScreen.style.display='block';
   window.scrollTo(0,0);
 };
 document.getElementById('choose-manual').onclick=()=>{
   landing.style.display='none';
   yoloScreen.style.display='none';
   manualScreen.style.display='block';
   window.scrollTo(0,0);
 };
})();
</script>


<script id="gogig-remove-old-hero">
(function(){
  document.querySelectorAll('h1,h2,h3').forEach(function(el){
    if(el.textContent.trim().toLowerCase()==='wallvision ai'){
      let parent=el.parentElement;
      if(parent && !parent.closest('.gogig-landing') && !parent.closest('.gogig-screen')){
        parent.style.display='none';
      }
    }
  });
})();
</script>


<script id="gogig-hide-legacy-hero">
(function(){
 const landing=document.getElementById('gogig-landing');
 if(!landing) return;

 // Hide every old visible page section located before the new landing page.
 let previous=landing.previousElementSibling;
 while(previous){
   const tag=previous.tagName;
   if(tag!=='SCRIPT' && tag!=='STYLE' && tag!=='LINK'){
     previous.style.setProperty('display','none','important');
     previous.style.setProperty('height','0','important');
     previous.style.setProperty('min-height','0','important');
     previous.style.setProperty('margin','0','important');
     previous.style.setProperty('padding','0','important');
   }
   previous=previous.previousElementSibling;
 }

 // Remove any remaining legacy blue hero/header containing the old title.
 document.querySelectorAll('body *').forEach(el=>{
   if(el===landing || landing.contains(el) || el.closest('#gogig-landing')) return;
   if(el.children.length>5) return;
   const t=(el.innerText||'').trim().toLowerCase();
   if(t.startsWith('wallvision ai') &&
      (t.includes('wall painting measurement') || t.length<100)){
      el.style.setProperty('display','none','important');
   }
 });
})();
</script>

</body>
</html>
"""


def extract_features(image, mask, confidence):
    h, w = image.shape[:2]

    ys, xs = np.where(mask)

    if len(xs) < 10:
        return None

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    bw = x2 - x1
    bh = y2 - y1
    area = float(mask.sum())

    return [
        w, h, w / max(h, 1),
        bw, bh, bw / max(bh, 1),
        bw / max(w, 1), bh / max(h, 1),
        area / max(w * h, 1),
        x1 / max(w, 1), y1 / max(h, 1),
        (x1 + x2) / (2 * max(w, 1)),
        (y1 + y2) / (2 * max(h, 1)),
        float(confidence)
    ]


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


@app.get("/debug/{mode}")
def get_debug(mode: str):
    path = YOLO_DEBUG if mode == "yolo" else MANUAL_DEBUG if mode == "manual" else None

    if path is None or not path.exists():
        raise HTTPException(404, "Debug image not found.")

    return FileResponse(path, media_type="image/jpeg")


@app.post("/analyze-yolo")
async def analyze_yolo(file: UploadFile = File(...)):
    start = time.perf_counter()

    raw = await file.read()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Could not read uploaded image.")

    reference_result = None
    reference_debug = None
    try:
        reference_result = analyze_reference_image(
            image,
            name=file.filename or "upload",
            out_dir=str(OUTPUT_DIR / "reference"),
            allow_prior=False
        )

        reference_debug = reference_result.get("debug_image_url")
        if reference_debug and Path(reference_debug).exists():
            debug_image = cv2.imread(reference_debug)
            if debug_image is not None:
                cv2.imwrite(str(YOLO_DEBUG), debug_image)

    except Exception as exc:
        print(f"Reference visibility analysis warning: {exc}")

    h, w = image.shape[:2]

    # Use the production baseline threshold, not the diagnostic 0.001.
    result = yolo.predict(image, conf=0.26, verbose=False)[0]

    if result.masks is None or len(result.masks.data) == 0:
        if reference_result and reference_result.get("painting_found"):
            return {
                **reference_result,
                "detection_confidence": None,
                "debug_image_url": "/debug/yolo",
                "processing_time_seconds": round(time.perf_counter() - start, 3)
            }

        debug = image.copy()
        cv2.putText(debug, "NO PAINTING DETECTED", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imwrite(str(YOLO_DEBUG), debug)

        return {
            "painting_found": False,
            "detection_confidence": None,
            "dimensions": {
                "width_ft": None,
                "height_ft": None,
                "confidence": 0.0,
                "scale_source": None,
                "reason": "No painting detection."
            },
            "experimental_prediction": None,
            "regression_validation": {
                "width_mape": 50.84,
                "height_mape": 55.48
            },
            "debug_image_url": "/debug/yolo",
            "processing_time_seconds": round(time.perf_counter() - start, 3)
        }

    scores = result.boxes.conf.cpu().numpy()
    best = int(np.argmax(scores))
    detection_confidence = float(scores[best])

    mask = result.masks.data[best].cpu().numpy()
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_bool = mask > 0.5

    ys, xs = np.where(mask_bool)

    if len(xs) < 10:
        raise HTTPException(422, "Detected mask is too small.")

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    contour_input = mask_bool.astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        contour_input, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    debug = image.copy()

    overlay = image.copy()
    overlay[mask_bool] = (0, 220, 0)
    debug = cv2.addWeighted(image, 0.55, overlay, 0.45, 0)

    if contours:
        cv2.drawContours(debug, contours, -1, (0, 255, 0), 3)

    cv2.rectangle(debug, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(
        debug,
        f"YOLO confidence: {detection_confidence:.3f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imwrite(str(YOLO_DEBUG), debug)

    if reference_debug and Path(reference_debug).exists():
        reference_image = cv2.imread(reference_debug)
        if reference_image is not None:
            cv2.imwrite(str(YOLO_DEBUG), reference_image)

    experimental_prediction = None

    if regressor_artifact is not None:
        features = extract_features(image, mask_bool, detection_confidence)

        if features is not None:
            prediction = regressor_artifact["model"].predict(
                np.asarray([features], dtype=np.float32)
            )[0]

            experimental_prediction = {
                "width_ft": round(float(prediction[0]), 2),
                "height_ft": round(float(prediction[1]), 2),
                "confidence": "low",
                "type": "experimental_label_prior"
            }

    validation = {
        "width_mape": 50.84,
        "height_mape": 55.48
    }

    if regressor_artifact is not None:
        validation = regressor_artifact.get("validation", validation)
        validation = {
            "width_mape": float(validation["width_mape"]),
            "height_mape": float(validation["height_mape"])
        }

    return {
        "painting_found": True,
        "detection_confidence": round(detection_confidence, 4),
        "corners_px_bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "dimensions": (
            reference_result.get("dimensions")
            if reference_result and reference_result.get("dimensions")
            else {
                "width_ft": None,
                "height_ft": None,
                "confidence": 0.0,
                "scale_source": None,
                "reason": "No reliable physical scale reference. Dimensions withheld."
            }
        ),
        "experimental_prediction": experimental_prediction,
        "regression_validation": validation,
        "painting_clarity": (
            reference_result.get("painting_clarity")
            if reference_result else None
        ),
        "surroundings": (
            reference_result.get("surroundings")
            if reference_result else None
        ),
        "reference_dimensions": (
            reference_result.get("dimensions")
            if reference_result else None
        ),
        "debug_image_url": "/debug/yolo",
        "processing_time_seconds": round(time.perf_counter() - start, 3)
    }


@app.post("/measure-manual")
async def measure_manual(
    file: UploadFile = File(...),
    reference_corners: str = Form(...),
    poster_corners: str = Form(...)
):
    raw = await file.read()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Could not read uploaded image.")

    try:
        ref = np.asarray(json.loads(reference_corners), dtype=np.float32)
        poster = np.asarray(json.loads(poster_corners), dtype=np.float32)
    except Exception:
        raise HTTPException(400, "Invalid corner coordinates.")

    if (
        ref.shape != (4, 2)
        or poster.shape != (4, 2)
        or not np.isfinite(ref).all()
        or not np.isfinite(poster).all()
    ):
        raise HTTPException(400, "Both selections require exactly four valid corners.")

    h, w = image.shape[:2]

    for points in (ref, poster):
        if (
            np.any(points[:, 0] < 0)
            or np.any(points[:, 0] >= w)
            or np.any(points[:, 1] < 0)
            or np.any(points[:, 1] >= h)
        ):
            raise HTTPException(400, "Selected corners are outside the image.")

        if abs(cv2.contourArea(points)) < 100:
            raise HTTPException(400, "Invalid or overlapping corner selection.")

    side_px = PAPER_CM * PIXELS_PER_CM

    destination = np.array([
        [0, 0],
        [side_px, 0],
        [side_px, side_px],
        [0, side_px]
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(ref, destination)

    transformed = cv2.perspectiveTransform(
        poster.reshape(1, 4, 2), H
    )[0]

    # Average opposite edges after rectification.
    top = np.linalg.norm(transformed[1] - transformed[0])
    bottom = np.linalg.norm(transformed[2] - transformed[3])
    left = np.linalg.norm(transformed[3] - transformed[0])
    right = np.linalg.norm(transformed[2] - transformed[1])

    width_cm = float(((top + bottom) / 2) / PIXELS_PER_CM)
    height_cm = float(((left + right) / 2) / PIXELS_PER_CM)

    if (
        not np.isfinite([width_cm, height_cm]).all()
        or width_cm <= 0
        or height_cm <= 0
        or width_cm > 3000
        or height_cm > 3000
    ):
        raise HTTPException(422, "Unreliable measurement. Recheck selected corners.")

    debug = image.copy()

    cv2.polylines(debug, [ref.astype(np.int32)], True, (0, 0, 255), 4)
    cv2.polylines(debug, [poster.astype(np.int32)], True, (0, 255, 0), 4)

    for i, point in enumerate(ref.astype(int)):
        cv2.circle(debug, tuple(point), 7, (0, 0, 255), -1)
        cv2.putText(debug, f"R{i+1}", tuple(point),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    for i, point in enumerate(poster.astype(int)):
        cv2.circle(debug, tuple(point), 7, (0, 255, 0), -1)
        cv2.putText(debug, f"P{i+1}", tuple(point),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(
        debug,
        f"{width_cm / CM_PER_FOOT:.2f} ft x {height_cm / CM_PER_FOOT:.2f} ft",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 0, 0),
        2
    )

    cv2.imwrite(str(MANUAL_DEBUG), debug)

    return {
        "width_cm": round(width_cm, 2),
        "height_cm": round(height_cm, 2),
        "width_ft": round(width_cm / CM_PER_FOOT, 2),
        "height_ft": round(height_cm / CM_PER_FOOT, 2),
        "scale_source": "user_selected_20x20_cm_reference",
        "confidence": "geometry_calibrated_provisional",
        "message": "Provisional geometry-based estimate. Accuracy depends on corner selection, known sheet size and coplanarity.",
        "debug_image_url": "/debug/manual"
    }

