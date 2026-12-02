
# gOGig WallVision
**Wall-painting detection, visibility analysis and reference-assisted measurement**

WallVision-AI is an experimental computer-vision system for analysing outdoor wall advertisements photographed on mobile phones. It focuses on three assignment outputs: painting dimensions, painting clarity, and visibility of the surrounding area.

## 1. Approach

The system separates painting analysis from physical measurement. The reason is simple: detecting a painting and measuring its actual size are two different computer-vision problems. A model can identify the painting boundary, but image pixels alone cannot establish its real-world dimensions without a reliable scale reference.

WallVision provides two workflows:

### Workflow 01 — AI Analysis

This workflow uses a fine-tuned YOLO11n-seg model for automatic painting detection and segmentation.

1. **Image input:** The user uploads a photograph of an outdoor wall advertisement captured using a mobile phone.
2. **Painting detection:** The trained YOLO11n-seg model identifies the painting region and generates a segmentation mask.
3. **Painting clarity:** The supporting `wallcheck` analysis pipeline evaluates whether the painted surface is visible or obstructed.
4. **Surroundings visibility:** The system separately analyses the area around the painting to identify possible visibility hindrances.
5. **Result generation:** The application returns structured analysis results and an annotated debug image.

The two visibility outputs are intentionally separate:

- **Painting clarity:** Checks the painting surface itself. Objects such as poles, cables, people, branches and vehicles covering the painting count as obstructions. Glare, shadows and faded paint are treated as separate quality issues.
- **Surroundings visibility:** Checks the area outside the painting boundary. Trees, gates, awnings, construction and parked vehicles in the viewing area can make a painting difficult to see even when the painting itself is unobstructed.

The system also distinguishes between a detected painting and a painting that can be measured reliably. A segmentation mask provides image coordinates, not physical dimensions. Without a defensible scale reference, verified dimensions should remain unavailable.

### Workflow 02 — Reference-Based Measurement

This is a separate geometry-based workflow, not another trained AI model.

It provides an alternative way to estimate physical dimensions when a known-size reference sheet is available.

1. The user selects the four corners of a known **20 × 20 cm reference sheet**.
2. The user selects the four corners of the painting.
3. The selected points are ordered consistently: top-left, top-right, bottom-right and bottom-left.
4. A perspective transformation (homography) is applied to rectify the selected plane.
5. The known physical dimensions of the reference sheet are used to estimate the painting's real-world width and height.

The interface supports undo and reset while selecting points, allowing the user to correct inaccurate selections.

This workflow was added because automatic AI predictions can sometimes be inaccurate. A separate geometry-based measurement route gives the user another way to estimate dimensions when the reference sheet is visible and its corners can be selected correctly.

**Important:** The supplied 26 sample photographs do not need to contain an ArUco marker. The system does not require one. The 20 × 20 cm reference sheet is a proposed improvement to future photo-capture workflows and is used by the separate reference-based measurement workflow.

### Overall Architecture

```mermaid
flowchart TD
    A[Upload Wall Painting Image] --> B[Image Validation]
    B --> C[YOLO11n-seg Detection]
    C --> D{Painting Found?}
    D -- No --> E[Return painting_found: false]
    D -- Yes --> F[Painting Segmentation Mask]
    F --> G[Painting Clarity Analysis]
    F --> H[Surroundings Visibility Analysis]
    F --> I{Reliable Scale Available?}
    I -- Yes --> J[Perspective Correction]
    I -- No --> K[Dimensions Unavailable]
    J --> L[Physical Dimension Estimation]
    G --> M[Structured JSON Response]
    H --> M
    K --> M
    L --> M
```

## 2. Models and Licenses

Open-source and pretrained models were explored at different stages. The table distinguishes the final application components from earlier experiments.

| Model / Checkpoint | How It Is Used | License |
|---|---|---|
| **Ultralytics YOLO11n-seg** (`best.pt`, fine-tuned) | Main painting detection and instance segmentation model | AGPL-3.0 |
| **Ultralytics YOLOv8n** (COCO ONNX checkpoint) | Supporting object detection in the `wallcheck` analysis pipeline | AGPL-3.0 |
| **Grounding DINO Swin-T OGC** (`groundingdino_swint_ogc.pth`) | Earlier open-vocabulary detection experiment | Apache-2.0 |
| **SAM 2.1 Hiera Tiny** | Earlier prompt-based segmentation experiment | Apache-2.0 |
| **BERT base uncased** (`google-bert/bert-base-uncased`) | Text encoder dependency used during the Grounding DINO experiment | Apache-2.0 |

### Model Selection and Experimentation

We explored multiple model families before selecting a compact, task-specific segmentation model.

**Grounding DINO:** Initially explored for open-vocabulary painting detection. It allowed text-prompt-based candidate localization, but required additional prompt and candidate tuning.

**SAM 2.1:** Evaluated alongside Grounding DINO to convert detected candidate regions into segmentation masks. Although flexible, this multi-stage approach increased inference complexity and processing time.

**YOLO11n-seg:** Selected for the main painting segmentation workflow. It provides detection and segmentation in a single model inference stage and was fine-tuned using the provided wall-painting dataset.

The recorded Grounding DINO + SAM 2.1 CPU experiment took approximately **12.53 seconds**, exceeding the assignment's 10-second target. This was one of the reasons for moving towards a compact, task-specific YOLO segmentation model.

This is a practical speed and complexity trade-off, not a claim that a larger model is universally less accurate.

**License note:** Ultralytics offers AGPL-3.0 and Enterprise licensing routes. Review the applicable terms before proprietary or commercial deployment. The licenses above refer to the named upstream projects/checkpoints; third-party dependencies may have their own terms.

Model references:

- [Ultralytics licensing](https://www.ultralytics.com/license)
- [Grounding DINO repository and license](https://github.com/IDEA-Research/GroundingDINO)
- [SAM 2 repository and license](https://github.com/facebookresearch/sam2)
- [BERT base uncased model card](https://huggingface.co/google-bert/bert-base-uncased)

## 3. Perspective and Missing-Reference Handling

A photograph taken at an angle changes the apparent shape and pixel dimensions of a painting. A front-facing photograph and an oblique photograph of the same wall can produce very different pixel measurements.

In Reference-Based Measurement, four reference-sheet corners and four painting corners define the perspective transformation.

The known 20 × 20 cm sheet supplies the physical scale. A homography is used to correct perspective before estimating the painting's physical dimensions.

### Scale Estimation Without a Reference

A single uncalibrated photograph does not establish real-world size.

Possible scene-based scale cues include:

- Standard door and shutter heights.
- Brick courses and masonry dimensions.
- Vehicles and people.
- Road widths.
- Monocular depth estimation.

However, these cues have different reliability levels. Door and shutter dimensions vary, vehicles and people have different sizes, road widths are inconsistent, and monocular depth does not automatically provide accurate metric scale.

Therefore, a segmentation mask or bounding box alone is not treated as a physical measurement.

If no reliable scale is available, verified `width_ft` and `height_ft` remain unavailable. Any experimental regression estimate is clearly separated from a verified measurement.

### Missing-Reference Case

The supplied sample set does not contain a required ArUco marker. The system does not require one.

A standardized, known-size printed reference sheet is proposed as a future improvement to the field-photo capture process.

A 20 × 20 cm reference sheet placed on the same plane as the painting could provide a known physical measurement and reduce scale ambiguity. A printed ArUco marker could additionally make automatic corner detection easier.

The expected improvement must be measured against tape-measured dimensions before claiming a specific accuracy gain.

## 4. Evaluation and Results

The primary assignment dataset contains **26 Android-phone field photographs** and the supplied `labels.csv`.

The CSV includes:

- `width_ft_entered`
- `height_ft_entered`
- `draft_painting_clarity`
- `draft_surroundings`

Entered dimensions are treated as noisy reference values, not unquestionable ground truth. Some values may be rounded, swapped or incorrect.

### Segmentation Validation

The recorded YOLO11n-seg v2 run used 20 training images and 6 validation images.

| Metric | Validation Result |
|---|---:|
| Box mAP50 | 0.967 |
| Box mAP50–95 | 0.504 |
| Mask mAP50–95 | 0.570 |

This is a very small validation split and should not be interpreted as expected performance on unseen field photographs.

### Experimental Dimension Regression

| Metric | Recorded Error |
|---|---:|
| Width MAPE | 50.84% |
| Height MAPE | 55.48% |

These errors are high and do **not** meet the assignment's under-20% dimension-accuracy target.

The regression estimate is experimental; reliable scale-based measurement is the preferred route.

The segmentation validation metrics and regression errors measure different tasks and must not be combined into one accuracy score.

## 5. Observed Failure Cases

The following examples are actual qualitative outputs from the `batch_pilot_t030` prediction run. They demonstrate some of the challenges encountered during model evaluation.

### Sample 15 — Over-segmentation

The predicted mask spreads across much of the building facade instead of isolating only the painted advertisement panels.

![Sample 15 original and prediction](docs/failure_cases/sample_15_comparison.jpg)

### Sample 25 — False Positive

The supplied label is `no_painting`, but the model highlights an unpainted building wall.

![Sample 25 original and prediction](docs/failure_cases/sample_25_comparison.jpg)

### Sample 26 — False Positive

The supplied label is `no_painting`, but the model highlights a distant structure in a hazy scene.

![Sample 26 original and prediction](docs/failure_cases/sample_26_comparison.jpg)

These are selected qualitative examples, not a complete failure-rate estimate.

## 6. Running Locally

The commands below assume the repository contains `requirements.txt` and `src/streamlit_app.py`.

### Installation

```bash
git clone https://github.com/mayankptdr/gogig_wallvision.git
cd gogig_wallvision

conda create -n wallvision python=3.11 -y
conda activate wallvision

pip install -r requirements.txt
```

### Run Streamlit Application

```bash
streamlit run src/streamlit_app.py
```

The application provides two workflows:

- **AI Analysis:** Automatic painting detection and segmentation using the trained YOLO model.
- **Reference-Based Measurement:** Physical dimension estimation using the known-size reference sheet and selected painting corners.

### Hugging Face Model Access

The trained checkpoint is hosted in a private Hugging Face repository.

Configure the following environment variables locally, or add them under **App settings → Secrets** in Streamlit Community Cloud:

```toml
HF_TOKEN = "hugging-face token"
MODEL_REPO_ID = "mayankptdr/wallvision-model"
```

`abc` is a placeholder value for documentation only. Replace it with an authorized Hugging Face token in your local environment or deployment secrets.

Never commit actual access tokens or credentials to GitHub.

### HTTP API

The repository also includes a FastAPI implementation with `POST /analyze`.

The endpoint accepts an uploaded image and returns a structured analysis response.

Run the API from the repository root:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8002
```

The API implementation also exposes:

- `/health`
- `/debug-image`

### Batch Evaluation

The project includes an API evaluation script that processes the supplied images and generates normalized JSON outputs.

Run the API first, then execute:

```bash
python src/evaluate_api.py
```

The generated results are saved under:

```text
outputs/final_results/
```

## 7. Deployment Decision

**Streamlit Community Cloud** was selected for the interactive application because the user interface is built in Streamlit and can be launched directly from the GitHub repository.

Render can also host Streamlit or FastAPI, but would require configuring and maintaining the corresponding web service(s). Streamlit Community Cloud therefore offered the more direct deployment path for the current interactive application.

The FastAPI implementation remains available separately in the repository.

The trained model is hosted outside the Git repository in a private Hugging Face repository. `HF_TOKEN` and `MODEL_REPO_ID` are configured through deployment secrets. Credentials are never committed to source control.

## 8. What I Would Improve With Two More Weeks

1. **Collect better ground truth:** Obtain tape-measured dimensions and reviewed clarity/surroundings labels for a larger and more diverse set of field photographs.
2. **Improve scale calibration:** Add a standardized 20 × 20 cm reference sheet to the capture workflow, validate corner quality, and reject unreliable measurements.
3. **Improve segmentation:** Add hard examples for distant paintings, partial obstruction, complex facades, ridged shutters and wrapped corners; retrain and evaluate on a held-out split.
4. **Improve visibility analysis:** Report obstruction percentage, obstruction/hindrance types and quality issues separately, with confidence and machine-readable reasons.
5. **Benchmark end-to-end latency:** Measure cold-start and per-image inference on CPU and a consumer GPU, then optimize model loading and image resolution.
6. **Validate generalization:** Test on photographs not used for development and report dimension error, painting-clarity accuracy and surroundings accuracy separately.

---

## 9. Limitations and Future Considerations

- **Limited dataset:** The current assignment dataset contains only 26 photographs. More diverse and accurately labelled samples are needed to improve generalization.
- **Dimension accuracy:** Experimental regression errors remain high. Physical measurement requires a reliable scale reference.
- **Perspective and surface geometry:** A single homography assumes a sufficiently planar surface. Corner-wrapped paintings and ridged shutters require more advanced geometric handling.
- **Occlusion and image quality:** Poles, wires, trees, vehicles, shadows, glare and low-resolution photographs can affect detection and visibility analysis.
- **Small validation split:** The six-image segmentation validation set is too small to establish performance on unseen field photographs.
- **Inference time:** The earlier Grounding DINO + SAM 2.1 CPU pipeline exceeded the 10-second target. End-to-end performance of the final application should continue to be benchmarked.
- **Future calibration:** Automatic detection of a standardized reference sheet and confidence-based rejection of unreliable measurements are useful next steps.


*gOGig WallVision — because pixels are great at seeing walls, but not always great at measuring them.*

## 10. Latest Hybrid Pipeline Evaluation

The hybrid evaluation was run on all 26 supplied Android-phone sample photographs.

| Metric | Result |
|---|---:|
| Images processed | 26 |
| Painting detection accuracy | 92.31% |
| Average processing time | 0.54 seconds |
| Maximum processing time | 1.84 seconds |
| Images with physical dimension estimates | 1 / 26 |

The pipeline generated an individual JSON result and annotated image for each sample, along with `hybrid_comparison.csv`.

**Dimension limitation:** Metric dimensions were available for only one sample because the remaining photographs did not provide a sufficiently reliable scale reference. Missing dimensions are intentionally returned as unavailable rather than fabricated.

These are results from the hybrid evaluation script and should not be interpreted as YOLO11n-seg validation metrics.
