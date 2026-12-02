import json
import os
import sys
import io
import time
import uuid
import pickle
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WALLCHECK_YOLO", str(ROOT / "models" / "yolov8n.onnx"))

from wallcheck.pipeline import analyze_image as analyze_reference_image

st.set_page_config(page_title="GoGig | WallVision", page_icon="🟠", layout="wide")

# ---------- THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  color-scheme: dark;
  --bg: #0b0d10;
  --surface: #14181d;
  --surface-raised: #1a2027;
  --border: #2a323b;
  --text: #f3f5f7;
  --muted: #a3adb8;
  --accent: #f2a65a;
  --accent-hover: #ffb86f;
  --accent-soft: #302419;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: "DM Sans", sans-serif !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.block-container {
  max-width: 1160px !important;
  padding: .55rem 2rem 3.2rem !important;
}
h1, h2, h3, h4 {
  color: var(--text) !important;
  font-family: "Manrope", sans-serif !important;
  letter-spacing: -.025em !important;
}
p, label, [data-testid="stCaptionContainer"] {
  color: var(--muted);
  font-family: "DM Sans", sans-serif !important;
}
hr { border-color: var(--border) !important; }

/* Upload area */
div[data-testid="stFileUploader"] section {
  background: var(--surface) !important;
  border: 1px dashed #46515d !important;
  border-radius: 13px !important;
}
div[data-testid="stFileUploader"] section * { color: #dce2e8 !important; }

/* Buttons: warm amber, high-contrast labels */
.stButton > button, .stDownloadButton > button {
  min-height: 44px !important;
  padding: .68rem 1.15rem !important;
  border: 1px solid transparent !important;
  border-radius: 10px !important;
  background: var(--accent) !important;
  color: #17130f !important;
  font-family: "DM Sans", sans-serif !important;
  font-size: .92rem !important;
  font-weight: 800 !important;
  box-shadow: 0 5px 16px rgba(242,166,90,.10) !important;
  transition: background .18s ease, transform .18s ease, box-shadow .18s ease !important;
}
.stButton > button p, .stButton > button span,
.stDownloadButton > button p, .stDownloadButton > button span {
  color: #17130f !important;
  font-weight: 800 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(242,166,90,.18) !important;
}
.stButton > button:focus, .stDownloadButton > button:focus {
  box-shadow: 0 0 0 3px rgba(242,166,90,.24) !important;
}
/* Secondary navigation buttons */
.st-key-back_yolo button, .st-key-back_manual button,
.st-key-ref_points_undo button, .st-key-ref_points_reset button,
.st-key-poster_points_undo button, .st-key-poster_points_reset button {
  background: #202830 !important;
  border: 1px solid #394550 !important;
  color: #e7edf2 !important;
  box-shadow: none !important;
}
.st-key-back_yolo button p, .st-key-back_manual button p,
.st-key-ref_points_undo button p, .st-key-ref_points_reset button p,
.st-key-poster_points_undo button p, .st-key-poster_points_reset button p {
  color: #e7edf2 !important;
}

/* Metrics and feedback */
div[data-testid="stMetric"] {
  background: linear-gradient(145deg, #1b2229, #14191f) !important;
  border: 1px solid var(--border) !important;
  border-top: 2px solid var(--accent) !important;
  border-radius: 13px !important;
  padding: 16px 18px !important;
}
div[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
div[data-testid="stMetricValue"] { color: var(--accent-hover) !important; }
div[data-testid="stAlert"] { border-radius: 11px !important; }
[data-testid="stCode"] { border: 1px solid var(--border); border-radius: 12px; }

/* Landing page */
.gogig-landing {
  width: 100%;
  min-height: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 1.2rem 1rem .4rem;
  background: radial-gradient(ellipse at 50% 5%, #1c2229 0%, #0b0d10 62%);
  border-radius: 22px;
}
.gogig-logo {
  color: #f5f6f7;
  font-family: "Manrope", sans-serif;
  font-size: clamp(2.9rem, 6.5vw, 5.1rem);
  line-height: 1.04;
  font-weight: 800;
  letter-spacing: .12em;
  margin: .1rem 0 0;
}
.gogig-sub {
  color: var(--accent) !important;
  font-size: .72rem;
  font-weight: 800;
  letter-spacing: .42em;
  margin: .9rem 0 1.5rem;
}
.gogig-prompt {
  color: #c1c9d1 !important;
  font-size: 1rem;
  font-weight: 500;
  margin: 0 0 .4rem;
}
.gogig-choice {
  min-height: 116px;
  height: 100%;
  padding: 23px 24px;
  background: linear-gradient(145deg, #1a2026, #14191e);
  border: 1px solid #303943;
  border-left: 3px solid var(--accent);
  border-radius: 14px;
  box-shadow: 0 12px 30px rgba(0,0,0,.18);
}
.gogig-choice b {
  color: var(--accent-hover);
  display: block;
  font-family: "Manrope", sans-serif;
  font-size: 1.08rem;
  font-weight: 800;
  margin-bottom: 9px;
}
.gogig-choice small {
  display: block;
  color: #aeb8c2;
  font-size: .84rem;
  line-height: 1.55;
}
.gogig-card {
  background: linear-gradient(145deg, #191f25, #13181d);
  border: 1px solid var(--border);
  border-radius: 17px;
  padding: 25px;
  margin: 8px 0 20px;
}
.mode-tag {
  display: inline-block;
  background: var(--accent-soft);
  color: var(--accent-hover);
  border: 1px solid #61452d;
  padding: 6px 11px;
  border-radius: 7px;
  font-size: .7rem;
  font-weight: 800;
  letter-spacing: .1em;
}
.gogig-muted { color: #aeb8c2; font-size: .9rem; line-height: 1.7; }
.gogig-json {
  background: #12171c;
  border: 1px solid #46515d;
  border-radius: 14px;
  padding: 18px;
}
@media (max-width: 700px) {
  .block-container { padding: .35rem .85rem 2rem !important; }
  .gogig-landing { padding: .7rem .4rem .2rem; }
  .gogig-sub { letter-spacing: .24em; }
  .gogig-choice { min-height: 0; padding: 18px; }
  .gogig-card { padding: 17px; }
}
</style>
""", unsafe_allow_html=True)

# ---------- MODEL LOADING ----------
@st.cache_resource(show_spinner=False)
def load_models():
    from ultralytics import YOLO
    local = ROOT / "runs" / "wallvision" / "segmentation_v2" / "weights" / "best.pt"
    cache = ROOT / "model_cache"
    cache.mkdir(parents=True, exist_ok=True)
    weights = local if local.exists() else cache / "best.pt"
    if not weights.exists():
        from huggingface_hub import hf_hub_download
        token = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN"))
        repo = st.secrets.get("MODEL_REPO_ID", os.getenv("MODEL_REPO_ID", "mayankptdr/wallvision-model"))
        if not token:
            raise RuntimeError("Set HF_TOKEN in Streamlit Secrets to download the private best.pt model.")
        weights = Path(hf_hub_download(repo_id=repo, filename="best.pt", token=token))
    model = YOLO(str(weights))
    regressor = None
    reg_path = ROOT / "runs" / "wallvision" / "dimension_model" / "dimension_regressor.pkl"
    if reg_path.exists():
        with open(reg_path, "rb") as f:
            regressor = pickle.load(f)
    else:
        token = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN"))
        repo = st.secrets.get("MODEL_REPO_ID", os.getenv("MODEL_REPO_ID", "mayankptdr/wallvision-model"))
        if token:
            try:
                from huggingface_hub import hf_hub_download
                p = hf_hub_download(repo_id=repo, filename="dimension_regressor.pkl", token=token)
                with open(p, "rb") as f:
                    regressor = pickle.load(f)
            except Exception:
                pass
    return model, regressor

def extract_features(image, mask, confidence):
    h, w = image.shape[:2]
    ys, xs = np.where(mask)
    if len(xs) < 10:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max()+1, ys.min(), ys.max()+1
    bw, bh = x2-x1, y2-y1
    return [w,h,w/max(h,1),bw,bh,bw/max(bh,1),bw/max(w,1),bh/max(h,1),
            float(mask.sum())/max(w*h,1),x1/max(w,1),y1/max(h,1),
            (x1+x2)/(2*max(w,1)),(y1+y2)/(2*max(h,1)),float(confidence)]

def decode_upload(upload):
    raw = upload.getvalue()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not read this image.")
    if frame.shape[0] * frame.shape[1] > 50_000_000:
        raise ValueError("Image resolution is too large (over 50 megapixels).")
    return raw, frame

def show_json(data, filename):
    st.markdown('<div class="gogig-json">', unsafe_allow_html=True)
    st.subheader("Complete JSON Response")
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    st.code(payload, language="json")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button("Download JSON", payload, filename, "application/json", use_container_width=True)
    with c2:
        st.button("Copy JSON", key=f"copy_{filename}", on_click=lambda: st.session_state.update({"copy_payload": payload}))
    if st.session_state.get("copy_payload") == payload:
        st.caption("JSON ready in the code panel above; use the copy icon in its toolbar.")
    st.markdown("</div>", unsafe_allow_html=True)

def run_yolo(frame, filename):
    start = time.perf_counter()
    out = ROOT / "outputs" / "streamlit"
    out.mkdir(parents=True, exist_ok=True)
    ref_result = None
    ref_debug = None
    try:
        ref_result = analyze_reference_image(frame, name=filename, out_dir=str(out / "reference"), allow_prior=False)
        ref_debug = ref_result.get("debug_image_url")
    except Exception as exc:
        st.warning(f"Reference clarity pipeline warning: {exc}")
    model, regressor = load_models()
    h, w = frame.shape[:2]
    pred = model.predict(frame, conf=0.26, verbose=False)[0]
    if pred.masks is None or len(pred.masks.data) == 0:
        if ref_result and ref_result.get("painting_found"):
            result = dict(ref_result)
            result.update({"detection_confidence":None,"debug_image_url":ref_debug,
                           "processing_time_seconds":round(time.perf_counter()-start,3)})
            return result, ref_debug
        debug = frame.copy()
        cv2.putText(debug,"NO PAINTING DETECTED",(25,45),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        debug_path = out / "yolo_no_detection.jpg"
        cv2.imwrite(str(debug_path),debug)
        result = {"painting_found":False,"detection_confidence":None,
          "dimensions":{"width_ft":None,"height_ft":None,"confidence":0.0,"scale_source":None,"reason":"No painting detection."},
          "experimental_prediction":None,"regression_validation":{"width_mape":50.84,"height_mape":55.48},
          "debug_image_url":str(debug_path),"processing_time_seconds":round(time.perf_counter()-start,3)}
        return result, str(debug_path)
    scores = pred.boxes.conf.cpu().numpy()
    best = int(np.argmax(scores))
    confidence = float(scores[best])
    mask = pred.masks.data[best].cpu().numpy()
    mask = cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST) > .5
    ys,xs = np.where(mask)
    if len(xs)<10:
        raise ValueError("Detected mask is too small.")
    x1,x2,y1,y2 = int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
    overlay = frame.copy()
    overlay[mask]=(0,220,0)
    debug=cv2.addWeighted(frame,.55,overlay,.45,0)
    contours,_=cv2.findContours(mask.astype(np.uint8)*255,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours: cv2.drawContours(debug,contours,-1,(0,255,0),3)
    cv2.rectangle(debug,(x1,y1),(x2,y2),(255,0,0),2)
    cv2.putText(debug,f"YOLO confidence: {confidence:.3f}",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
    debug_path=out/"yolo_debug.jpg"
    cv2.imwrite(str(debug_path),debug)
    if ref_debug and Path(ref_debug).exists():
        ref_img=cv2.imread(ref_debug)
        if ref_img is not None:
            cv2.imwrite(str(debug_path),ref_img)
    experimental=None
    if regressor is not None:
        features=extract_features(frame,mask,confidence)
        if features is not None:
            values=regressor["model"].predict(np.asarray([features],dtype=np.float32))[0]
            experimental={"width_ft":round(float(values[0]),2),"height_ft":round(float(values[1]),2),
                          "confidence":"low","type":"experimental_label_prior"}
    validation=(regressor.get("validation",{}) if regressor else {})
    validation={"width_mape":float(validation.get("width_mape",50.84)),
                "height_mape":float(validation.get("height_mape",55.48))}
    dims=ref_result.get("dimensions") if ref_result else None
    if not dims:
        dims={"width_ft":None,"height_ft":None,"confidence":0.0,"scale_source":None,
              "reason":"No reliable physical scale reference. Dimensions withheld."}
    result={"painting_found":True,"detection_confidence":round(confidence,4),
      "corners_px_bbox":[[x1,y1],[x2,y1],[x2,y2],[x1,y2]],"dimensions":dims,
      "experimental_prediction":experimental,"regression_validation":validation,
      "painting_clarity":ref_result.get("painting_clarity") if ref_result else None,
      "surroundings":ref_result.get("surroundings") if ref_result else None,
      "reference_dimensions":ref_result.get("dimensions") if ref_result else None,
      "debug_image_url":str(debug_path),"processing_time_seconds":round(time.perf_counter()-start,3)}
    return result,str(debug_path)

def calculate_manual(frame, ref_points, poster_points):
    CM_PER_FOOT=30.48
    ref=np.asarray(ref_points,dtype=np.float32)
    poster=np.asarray(poster_points,dtype=np.float32)
    h,w=frame.shape[:2]
    if ref.shape!=(4,2) or poster.shape!=(4,2):
        raise ValueError("Select exactly four corners for both the reference sheet and painting.")
    for pts in (ref,poster):
        if not np.isfinite(pts).all() or np.any(pts[:,0]<0) or np.any(pts[:,0]>=w) or np.any(pts[:,1]<0) or np.any(pts[:,1]>=h):
            raise ValueError("A selected point is outside the image.")
        if abs(cv2.contourArea(pts))<100:
            raise ValueError("Invalid or overlapping corner selection.")
    # The four reference corners are ordered TL, TR, BR, BL.
    destination=np.array([[0,0],[200,0],[200,200],[0,200]],dtype=np.float32)
    transform=cv2.getPerspectiveTransform(ref,destination)
    corrected=cv2.perspectiveTransform(poster.reshape(1,4,2),transform)[0]
    top=np.linalg.norm(corrected[1]-corrected[0]); bottom=np.linalg.norm(corrected[2]-corrected[3])
    left=np.linalg.norm(corrected[3]-corrected[0]); right=np.linalg.norm(corrected[2]-corrected[1])
    width_cm=float((top+bottom)/2/10); height_cm=float((left+right)/2/10)
    if not np.isfinite([width_cm,height_cm]).all() or min(width_cm,height_cm)<=0 or max(width_cm,height_cm)>3000:
        raise ValueError("Unreliable measurement. Recheck the selected corners.")
    debug=frame.copy()
    cv2.polylines(debug,[ref.astype(np.int32)],True,(0,0,255),4)
    cv2.polylines(debug,[poster.astype(np.int32)],True,(0,255,0),4)
    for i,p in enumerate(ref.astype(int)):
        cv2.circle(debug,tuple(p),7,(0,0,255),-1);cv2.putText(debug,f"R{i+1}",tuple(p),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
    for i,p in enumerate(poster.astype(int)):
        cv2.circle(debug,tuple(p),7,(0,255,0),-1);cv2.putText(debug,f"P{i+1}",tuple(p),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
    cv2.putText(debug,f"{width_cm/CM_PER_FOOT:.2f} ft x {height_cm/CM_PER_FOOT:.2f} ft",(20,40),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,0,0),2)
    out=ROOT/"outputs"/"streamlit";out.mkdir(parents=True,exist_ok=True)
    debug_path=out/"manual_debug.jpg";cv2.imwrite(str(debug_path),debug)
    result={"width_cm":round(width_cm,2),"height_cm":round(height_cm,2),
      "width_ft":round(width_cm/CM_PER_FOOT,2),"height_ft":round(height_cm/CM_PER_FOOT,2),
      "scale_source":"user_selected_20x20_cm_reference","confidence":"geometry_calibrated_provisional",
      "message":"Provisional geometry-based estimate. Accuracy depends on corner selection, known sheet size and coplanarity.",
      "debug_image_url":str(debug_path)}
    return result,str(debug_path)

def image_with_points(raw, points, color):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    draw=ImageDraw.Draw(im)
    for i,(x,y) in enumerate(points):
        draw.ellipse((x-9,y-9,x+9,y+9),fill=color,outline="white",width=2)
        draw.text((x+10,y-16),str(i+1),fill=color,stroke_width=2,stroke_fill="black")
    if len(points)>1:
        draw.line(points,fill=color,width=3)
    if len(points)==4:
        draw.line([points[-1],points[0]],fill=color,width=3)
    return im

def corner_picker(label, raw, key, color):
    st.markdown(f"**{label}**")
    pts=st.session_state.setdefault(key,[])
    st.caption(f"Click corners in order: top-left → top-right → bottom-right → bottom-left. Selected: {len(pts)}/4")
    base = Image.open(io.BytesIO(raw)).convert("RGB")
    display_width=min(850,base.width)
    scale=base.width/display_width
    preview=image_with_points(raw,pts,color)
    click=streamlit_image_coordinates(preview,width=display_width,key=f"{key}_canvas")
    if click is not None:
        marker=(int(round(click["x"]*scale)),int(round(click["y"]*scale)))
        event_key=f"{key}_last_click"
        if st.session_state.get(event_key)!=marker and len(pts)<4:
            pts.append(marker)
            st.session_state[event_key]=marker
            st.rerun()
    a,b=st.columns(2)
    with a:
        if st.button("Undo last point",key=f"{key}_undo",use_container_width=True) and pts:
            pts.pop();st.session_state.pop(f"{key}_last_click",None);st.rerun()
    with b:
        if st.button("Reset points",key=f"{key}_reset",use_container_width=True):
            st.session_state[key]=[];st.session_state.pop(f"{key}_last_click",None);st.rerun()
    return pts

# ---------- NAVIGATION ----------
if "screen" not in st.session_state: st.session_state.screen="home"
if "copy_payload" not in st.session_state: st.session_state.copy_payload=None

if st.session_state.screen=="home":
    logo=ROOT/"static"/"images"/"gogig-logo.png"
    st.markdown('<div class="gogig-landing">', unsafe_allow_html=True)
    if logo.exists():
        st.image(str(logo), width=190)
    st.markdown(
        '<div class="gogig-logo">WALLVISION</div>'
        '<div class="gogig-sub">AI WALL PAINTING ANALYSIS</div>'
        '<div class="gogig-prompt">Select a workflow to get started</div>',
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    a,b=st.columns(2, gap="large")
    with a:
        st.markdown(
            '<div class="gogig-choice"><b>01&nbsp;&nbsp; AI Analysis</b>'
            '<small>Automatic painting detection and segmentation using the trained YOLO model, with clarity and surroundings analysis.</small></div>',
            unsafe_allow_html=True
        )
        if st.button("Open AI Analysis  →", key="go_yolo", use_container_width=True):
            st.session_state.screen="yolo"
            st.rerun()
    with b:
        st.markdown(
            '<div class="gogig-choice"><b>02&nbsp;&nbsp; Reference-Based Measurement</b>'
            '<small>Calculate physical dimensions by selecting the four corners of a known 20 × 20 cm reference sheet and the painting.</small></div>',
            unsafe_allow_html=True
        )
        if st.button("Open Manual Measurement  →", key="go_manual", use_container_width=True):
            st.session_state.screen="manual"
            st.rerun()
    st.markdown(
        '<div style="text-align:center;color:#697580;font-size:12px;margin-top:22px;">'
        'GOGIG&nbsp;&nbsp;·&nbsp;&nbsp; WALLVISION AI&nbsp;&nbsp;·&nbsp;&nbsp; PAINTING INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

elif st.session_state.screen=="yolo":
    if st.button("← Back to model selection",key="back_yolo"): st.session_state.screen="home";st.rerun()
    st.markdown('<div class="gogig-card"><span class="mode-tag">MODE 01</span><h2>Automatic AI Analysis — YOLO</h2><p class="gogig-muted">Upload an outdoor wall advertisement photograph. The trained YOLO segmentation model detects the painting, while the reference pipeline evaluates clarity and surroundings.</p></div>',unsafe_allow_html=True)
    upload=st.file_uploader("Upload image",type=["jpg","jpeg","png","webp"],key="yolo_upload")
    if upload:
        raw=upload.getvalue()
        st.image(raw,caption="Uploaded image",use_container_width=True)
        if st.button("Run YOLO Analysis",type="primary",use_container_width=True):
            try:
                _,frame=decode_upload(upload)
                with st.spinner("Loading model and analyzing image..."):
                    result,debug_path=run_yolo(frame,upload.name)
                st.session_state.yolo_result=result;st.session_state.yolo_debug=debug_path
            except Exception as e:
                st.error(f"Analysis failed: {e}")
    result=st.session_state.get("yolo_result")
    if result:
        st.divider();st.subheader("YOLO Analysis Result")
        if not result.get("painting_found"): st.warning("No painting detected in this image.")
        c=result.get("detection_confidence")
        dims=result.get("dimensions") or {}
        exp=result.get("experimental_prediction") or {}
        val=result.get("regression_validation") or {}
        m1,m2,m3=st.columns(3)
        m1.metric("Detection confidence",f"{c:.3f}" if c is not None else "Unavailable")
        m2.metric("Experimental width",f"{exp['width_ft']:.2f} ft" if exp.get("width_ft") is not None else "Unavailable")
        m3.metric("Experimental height",f"{exp['height_ft']:.2f} ft" if exp.get("height_ft") is not None else "Unavailable")
        st.caption(f"Regression validation error: width MAPE {val.get('width_mape','N/A')}% · height MAPE {val.get('height_mape','N/A')}%. Experimental estimates are not verified physical measurements.")
        if dims.get("width_ft") is not None:
            st.success(f"Physical dimensions: {dims['width_ft']} ft × {dims['height_ft']} ft")
        else:
            st.warning("Verified physical dimensions unavailable — no reliable physical scale reference was found.")
        cl=result.get("painting_clarity") or {};sur=result.get("surroundings") or {}
        x1,x2,x3=st.columns(3)
        x1.metric("Painting clarity",str(cl.get("status","Unknown")).replace("_"," ").title())
        x2.metric("Obstruction",f"{cl.get('obstructed_pct')}%" if cl.get("obstructed_pct") is not None else "Unknown")
        x3.metric("Surroundings",str(sur.get("status","Unknown")).title())
        st.markdown("**Painting clarity details**")
        st.write({"obstructions":cl.get("obstructions"),"quality_issues":cl.get("quality_issues"),"confidence":cl.get("confidence")})
        st.markdown("**Surroundings details**")
        st.write({"hindrances":sur.get("hindrances"),"confidence":sur.get("confidence")})
        st.caption(f"Processing time: {result.get('processing_time_seconds','N/A')} seconds")
        if st.session_state.get("yolo_debug") and Path(st.session_state.yolo_debug).exists():
            st.subheader("Annotated Debug Image");st.image(st.session_state.yolo_debug,use_container_width=True)
        show_json(result,"wallvision_yolo_analysis.json")

elif st.session_state.screen=="manual":
    if st.button("← Back to model selection",key="back_manual"): st.session_state.screen="home";st.rerun()
    st.markdown('<div class="gogig-card"><span class="mode-tag">MODE 02</span><h2>Reference-Based Measurement</h2><p class="gogig-muted">Upload one photograph containing a known 20 × 20 cm reference sheet and the wall painting. Select four corners of each object in TL → TR → BR → BL order. This is a geometry-calibration workflow, not a separately trained ML model.</p></div>',unsafe_allow_html=True)
    upload=st.file_uploader("Upload image",type=["jpg","jpeg","png","webp"],key="manual_upload")
    if upload:
        raw=upload.getvalue()
        try:
            _,frame=decode_upload(upload)
            if st.session_state.get("manual_file")!=upload.name:
                st.session_state.manual_file=upload.name
                st.session_state.ref_points=[];st.session_state.poster_points=[]
                st.session_state.pop("manual_result",None)
            st.image(raw,caption="Uploaded image",use_container_width=True)
            st.info("Select each set of four corners in clockwise order, starting at the top-left.")
            ref=corner_picker("STEP A — Reference sheet corners (20 × 20 cm)",raw,"ref_points",(255,70,70))
            poster=corner_picker("STEP B — Painting / poster corners",raw,"poster_points",(30,230,90))
            st.caption(f"Reference: {len(ref)}/4 points · Painting: {len(poster)}/4 points")
            if st.button("Calculate calibrated dimensions",type="primary",disabled=(len(ref)!=4 or len(poster)!=4),use_container_width=True):
                result,debug_path=calculate_manual(frame,ref,poster)
                st.session_state.manual_result=result;st.session_state.manual_debug=debug_path
        except Exception as e:
            st.error(str(e))
    result=st.session_state.get("manual_result")
    if result:
        st.divider();st.subheader("Reference-Based Measurement Result")
        a,b,c=st.columns(3)
        a.metric("Width",f"{result['width_ft']:.2f} ft")
        b.metric("Height",f"{result['height_ft']:.2f} ft")
        c.metric("Physical size",f"{result['width_cm']:.1f} × {result['height_cm']:.1f} cm")
        st.info(result["message"])
        if st.session_state.get("manual_debug") and Path(st.session_state.manual_debug).exists():
            st.subheader("Annotated Debug Image");st.image(st.session_state.manual_debug,use_container_width=True)
        show_json(result,"wallvision_manual_measurement.json")
