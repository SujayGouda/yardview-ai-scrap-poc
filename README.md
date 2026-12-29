# YardView AI | Mixed Scrap Inspection POC

Real local zero-shot object detection and transparent depth-derived volume estimation for mixed truck loads.

## What is implemented

- **Detection**: Grounding DINO tiny, a pretrained open-vocabulary detector, executes in PyTorch on the local server. No scrap-specific fine-tuning has been performed.
- **Inputs**: 12 generated truck examples (top and rear views) and operator-provided JPEG/PNG/WebP images. Unlike a harmonized stereo pair, generated views are independent; their counts are not fused.
- **Outputs**: Actual model-derived boxes, grounded label strings and scores. Both views can run separately. No hardcoded boxes or fallback predictions.
- **Volume**: geometric integration from aligned, orthorectified empty-bed and loaded-bed 16-bit PNG depth maps (mm, 0 invalid). Pixel area is the truck-bed footprint divided by pixel count. A positive height mask is computed from the depth difference. A synthetic depth fixture is explicitly provided only for demonstrating the calculation.
- **Mass**: observed volume × operator-provided bulk density. It is not a weighbridge reading.

## Installation (Python 3.10–3.12)

Using a fresh environment, install CPU PyTorch first. On a supported NVIDIA GPU, install the corresponding CUDA build first using the official PyTorch installation guide.

Linux / macOS:

    python -m venv .venv
    source .venv/bin/activate
    pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    python app.py

Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:8000. The first detection loads (and if necessary downloads) pinned model weights from Hugging Face. An accessible internet connection is required only for package and model downloads; RGB images are processed locally. No API key required. CPU defaults to a 480-pixel short edge for latency; CUDA defaults to 800. Set `YARDVIEW_INPUT_EDGE` between 320 and 1200 to trade resolution against runtime. No guarantee of detection accuracy at any resolution.

Optional pre-download of model files:

    python scripts/fetch_model.py

Then set environment variable `YARDVIEW_MODEL_DIR` to the printed directory before running the app. This permits inference without network access after dependency installation.

## Model provenance

- Model: [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- Pinned revision: `a2bb814dd30d776dcf7e30523b00659f4f141c71`
- Model card declares Apache-2.0; consult the upstream license and dependency licenses before commercial redistribution.
- Architecture reference: [Grounding DINO](https://arxiv.org/abs/2303.05499). This repository does not claim its published benchmark as performance on mixed scrap.

## Tests

    python tests/test_api.py
    python tests/test_api.py --real-model

The first command assesses data validation, deterministic depth integration and API routing; the second also runs inference on both sample views and exports the original-model outputs plus JSON. An empty detection set is valid; there is no fabricated output. This is not accuracy validation.

## Deployment

Use [DEPLOYMENT.md](DEPLOYMENT.md) to run the private GitHub-ready CPU/GPU container. The authenticated Gunicorn entry point is separate from the local Flask development entry point. GitHub Pages cannot execute this Python inference service. Keep the service on loopback until approved HTTPS or VPN access is in place.

## Limitations and validation

- The model predicts visible objects from textual categories; it cannot infer hidden material, total inventory, purity, or material composition solely from RGB.
- AI-generated sample images are visual demonstration inputs only, not labeled training or evaluation data. Acquire real field images with independent annotations; measure per-class precision, recall and AP before production.
- No absolute metric volume from uncalibrated RGB, generic monocular depth or generated images. Actual depth PNGs must already be rectified to a common metric footprint. Calibration, occlusions, pose, sensor noise, air gaps and invalid depth affect the estimate. Incomplete valid coverage yields an observed-only estimate, not a full-load extrapolation.
- Bulk density is a user assumption; compare weight to actual weighbridge and volume to surveyed reference measurements.

## Cargo/detail inference

Select a cargo region independently for each image using four percentages (left, top, right, bottom); the output displays the region boundary. The 12 generated top-view examples use rough cargo-region presets, not model labels. Uploaded images start with the full image selected.

- **Cargo region**: one real model pass on the selected region.
- **Tiled detail**: one global cargo pass and four overlapping local tiles; results are translated back into original coordinates and merged by IoU. Smaller regions appear larger to the detector. This is slower on CPUs.
- **Baseline**: original model-card phrase decoder for comparison.

The detail mode aggregates actual model token probabilities for each requested class phrase. This avoids displaying ad hoc combinations of words, but the score is not calibrated. It uses a different post-processing rule than the baseline. `YARDVIEW_TILE_EDGE` controls tile resolution (320 on CPU, 640 on CUDA). Test with `python tests/test_detail.py`.

The evaluation comparison uses two previously inspected, non-paired truck photos and manually outlined groups. Its category-agnostic one-to-one region overlap is an exploratory localization check, **not precision, recall, mAP, or a held-out benchmark**. No manual annotation is used to produce detections.

The optional tile cleanup removes boxes that are likely crop-window artifacts (large boxes touching at least three tile edges), plus near-identical overlapping predictions even across different categories. This is a heuristic, not a learned classifier. Switch it off to see less filtered outputs. Tile mode uses considerably more compute than a single cargo pass; a CUDA GPU is recommended for responsive client demonstrations.
