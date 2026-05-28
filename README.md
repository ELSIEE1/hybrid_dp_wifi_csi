# Hybrid-DP for Privacy-Preserving WiFi CSI Diffusion

[![Paper Companion](https://img.shields.io/badge/type-IEEE%20companion-blue)](https://github.com/ELSIEE1/hybrid_dp_wifi_csi)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c2c)](https://pytorch.org)
[![Topic](https://img.shields.io/badge/topic-WiFi%20CSI%20%2B%20DP-green)](#overview)

Official companion repository for **Hybrid-DP**: differentially private, diffusion-based **synthetic WiFi CSI generation** for privacy-preserving human sensing.

**Repository:** [github.com/ELSIEE1/hybrid_dp_wifi_csi](https://github.com/ELSIEE1/hybrid_dp_wifi_csi)

---

## Overview

Wireless Channel State Information (CSI) enables fine-grained human sensing, but generative models can **memorize** training subjects. This project proposes **Hybrid-DP**—a diffusion framework that:

1. **Pretrains** a CSI noise predictor (MLP or UNet) on real tensors `(1 × 250 × 90)`
2. **Fine-tunes** with **selective DP-SGD** on high-leakage submodules (encoder / bottleneck)
3. **Generates** synthetic CSI for augmentation and downstream sensing
4. **Evaluates** privacy–utility with **FID**, **SSIM**, and **membership-inference (MIA)** audits

<p align="center">
  <img src="assets/framework/hybrid_dp_pipeline.png" alt="Hybrid-DP pipeline" width="900"/>
</p>

| Capability | Description |
|------------|-------------|
| **Diffusion-based CSI generation** | DDPM-style MLP / UNet generators for WiFi sensing tensors |
| **Hybrid-DP** | Selective noise injection vs. full-model DP and non-private baselines |
| **Privacy-preserving AI** | Formal (ε, δ) budgets with MIA validation |
| **Generative sensing** | Synthetic CSI for activity recognition pipelines |
| **Inference release** | Load checkpoints and export `.npy` batches via CLI |

---

## Framework

### Hybrid-DP diffusion + selective privacy

Hybrid-DP applies **DP-SGD only to sensitive layers** (encoder, bottleneck), freezing low-risk parameters. This targets a better **privacy–utility–efficiency** point than full-model DP.

| Stage | Module | Output |
|-------|--------|--------|
| Pretrain | `ComplexDDPM_MLP` / `ComplexDDPM_UNet` | Noise predictor on real CSI |
| Fine-tune | Selective Opacus DP-SGD | DP modes: `none`, `full`, `hybrid`, `hybrid_no_denoiser` |
| Generate | `model.generate()` | Synthetic CSI tensors |
| Audit | FID · SSIM · MIA AUC / TPR@1%FPR | Privacy–utility curves |

**DP modes studied:** `none` (baseline), `full` (global DP), `hybrid` (selective DP), `hybrid_no_denoiser` (MLP fast path).

### Model architectures

| Class | File | Role |
|-------|------|------|
| `UNet` | `src/models/unet.py` | Spatial encoder–decoder for CSI maps |
| `ComplexDDPM_UNet` | `src/models/diffusion.py` | UNet diffusion generator |
| `ComplexDDPM_MLP` | `src/models/diffusion.py` | Lightweight noise predictor + `generate()` |
| `compute_ssim` | `src/metrics.py` | Batch structural-similarity metric |

### Synthetic CSI visualization

<p align="center">
  <img src="assets/experiments/synthetic_csi/csi_tensor_preview.png" alt="Real vs synthetic CSI tensors" width="820"/>
</p>

*Representative amplitude maps: real CSI, Hybrid-DP synthetic CSI, and residual (demo visualization).*

---

## Experimental Results

**Dataset:** UT-HAR CSI, shape `1×250×90` · **Privacy budget:** ε = 4, δ = 10⁻⁵ · **Backbone:** MLP (UNet trends consistent)

### FID / SSIM — generative fidelity

<p align="center">
  <img src="assets/experiments/fidelity/fid_ssim_dp_modes.png" alt="FID and SSIM across DP modes" width="720"/>
</p>

| DP mode | SSIM ↑ | FID ↓ | Fine-tune time (s) |
|---------|--------|-------|---------------------|
| No DP | 0.0065 | 372.48 | 55.4 |
| **Hybrid-DP** | 0.0043 | **372.44** | **26.5** |
| Full DP | 0.0043 | 372.96 | 30.3 |

Hybrid-DP matches full-DP fidelity with **~2× faster** selective fine-tuning.

### MIA evaluation — privacy

Membership-inference attack success vs. privacy budget ε:

<p align="center">
  <img src="assets/experiments/mia/auc_mlp_dp_modes.png" alt="MIA AUC MLP" width="400"/>
  <img src="assets/experiments/mia/tpr_mlp_dp_modes.png" alt="TPR@1%FPR MLP" width="400"/>
</p>

<p align="center">
  <img src="assets/experiments/mia/auc_hybrid_dp_modes.png" alt="Hybrid-DP MIA AUC" width="420"/>
  <img src="assets/experiments/mia/tpr_hybrid_dp_modes.png" alt="Hybrid-DP TPR" width="420"/>
</p>

**UNet backbone** — same ε-sweep protocol:

<p align="center">
  <img src="assets/experiments/mia/auc_unet_dp_modes.png" alt="MIA AUC UNet" width="400"/>
  <img src="assets/experiments/mia/tpr_unet_dp_modes.png" alt="TPR UNet" width="400"/>
</p>

### Utility under DP

<p align="center">
  <img src="assets/experiments/utility/acc_mlp_dp_modes.png" alt="Utility MLP" width="400"/>
  <img src="assets/experiments/utility/acc_hybrid_dp_modes.png" alt="Utility Hybrid-DP" width="400"/>
</p>

Numeric summary: [`results/metrics_summary.json`](results/metrics_summary.json)

| Metric | Role |
|--------|------|
| **FID** | Distribution distance (Inception-v3); lower is better |
| **SSIM** | Structural match on CSI maps; higher is better |
| **LPIPS** | Perceptual similarity (extended evaluation) |
| **MIA AUC** | Attack separability; ≈ 0.5 indicates stronger privacy |

---

## Inference Demo

Generate synthetic CSI batches from trained weights (or random init for architecture testing):

```bash
python demo/inference.py --arch mlp --batch-size 8 --device cpu
python demo/inference.py --arch unet --checkpoint path/to/model.pt --batch-size 16
```

| Flag | Default | Description |
|------|---------|-------------|
| `--arch` | `mlp` | `mlp` or `unet` |
| `--batch-size` | `8` | Samples per run |
| `--checkpoint` | — | `.pt` / `.pth` weights |
| `--output-dir` | `results/samples` | Output `.npy` path |
| `--device` | `cuda` | `cuda` or `cpu` |

**API**

```python
import torch
from src.models.diffusion import ComplexDDPM_MLP

model = ComplexDDPM_MLP().eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
with torch.no_grad():
    csi = model.generate(batch_size=4, device=device)  # (4, 1, 250, 90)
```

Smoke test: `python examples/quickstart.py` · Config: [`configs/demo.yaml`](configs/demo.yaml)

---

## Installation

```bash
git clone https://github.com/ELSIEE1/hybrid_dp_wifi_csi.git
cd hybrid_dp_wifi_csi
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch: [pytorch.org/get-started](https://pytorch.org/get-started/locally/) (CUDA optional).

Regenerate paper figures locally:

```bash
pip install matplotlib
python scripts/generate_paper_figures.py
```

---

## Repository Structure

```
hybrid_dp_wifi_csi/
├── assets/
│   ├── framework/           # Hybrid-DP pipeline diagram
│   └── experiments/
│       ├── fidelity/        # FID / SSIM plots
│       ├── mia/             # Membership-inference curves
│       ├── utility/         # Downstream utility under DP
│       └── synthetic_csi/   # CSI tensor visualizations
├── src/models/              # UNet + diffusion generators
├── demo/inference.py        # Synthetic CSI generation
├── scripts/                 # Figure regeneration
├── results/metrics_summary.json
└── configs/demo.yaml
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{hybrid_dp_wifi_csi,
  title   = {Hybrid-Differential Privacy for WiFi CSI Diffusion Models},
  author  = {ELSIEE1},
  year    = {2025},
  howpublished = {\url{https://github.com/ELSIEE1/hybrid_dp_wifi_csi}}
}
```

---

## Acknowledgments

CSI tensor format and baseline sensing context follow the public **SenseFi** WiFi-CSI benchmark ([Yang et al., Patterns 2023](https://arxiv.org/abs/2207.07859)). DP training uses [Opacus](https://opacus.ai/). This repository releases **inference code, architectures, and published experiment figures** from the Hybrid-DP study.

---

## License

MIT — see [`LICENSE`](LICENSE).
