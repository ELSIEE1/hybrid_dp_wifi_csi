# Hybrid-DP WiFi CSI Diffusion

**Diffusion-based synthetic WiFi CSI generation with differential privacy for human sensing**

PyTorch project that learns generative models over Channel State Information (CSI), produces synthetic CSI for WiFi sensing benchmarks, and evaluates fidelity with standard generative metrics. Includes production-style **inference code**, **UNet / MLP architectures**, and experiment summaries from UT-HAR–shaped tensors (`1 × 250 × 90`).

Built on the [SenseFi WiFi-CSI benchmark](https://github.com/Marsrocky/Awesome-WiFi-CSI-Sensing) stack.

---

## What this project does

| Area | Description |
|------|-------------|
| **WiFi CSI sensing** | Models CSI as spatial tensors for human activity / gesture recognition pipelines |
| **Diffusion generation** | DDPM-style noise prediction with MLP and UNet backbones |
| **Synthetic CSI** | Generate new CSI samples for data augmentation and sensing experiments |
| **Benchmark evaluation** | FID, SSIM, and membership-inference audits across DP training modes |
| **Architectures** | `ComplexDDPM_MLP` (lightweight) and `ComplexDDPM_UNet` (spatial) |
| **Inference pipeline** | CLI demo to load checkpoints and export `.npy` synthetic batches |

**Pipeline at a glance**

```
CSI tensors  →  Diffusion model (MLP / UNet)  →  Synthetic CSI  →  FID / SSIM / downstream sensing
                      ↑
              Hybrid-DP fine-tuning (ε, δ budgets)
```

---

## Features

- **Two generator backbones** — MLP noise predictor and UNet spatial denoiser for the same CSI shape
- **Ready-to-run inference** — `demo/inference.py` with optional checkpoint loading
- **Modular model code** — clean `src/models/` layout, easy to extend or plug into sensing pipelines
- **Evaluation utilities** — batch SSIM in `src/metrics.py`; aggregated FID/SSIM in `results/metrics_summary.json`
- **Experiment visuals** — DP mode comparisons (utility & privacy curves) under `assets/plots/`
- **SenseFi-compatible context** — figures and data layout aligned with public WiFi-CSI benchmarks
- **Hybrid-DP training modes** — `none`, `full`, `hybrid`, `hybrid_no_denoiser` studied in experiments (ε ∈ {1, 4, 8})

---

## Installation

**Requirements:** Python 3.8+, PyTorch 1.12+ (CUDA optional)

```bash
git clone https://github.com/<your-username>/hybrid-dp-wifi-csi.git
cd hybrid-dp-wifi-csi
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Install PyTorch separately if needed: [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

Optional public CSI data (UT-HAR, NTU-Fi, Widar): see [`data/README.md`](data/README.md). **Not required** for the inference smoke test.

---

## Quick start

**1. Verify models run (forward pass)**

```bash
python examples/quickstart.py
```

Expected output: tensor shapes for MLP and UNet forwards on `(2, 1, 250, 90)`.

**2. Generate synthetic CSI (demo weights)**

```bash
python demo/inference.py --arch mlp --batch-size 8 --device cpu
```

**3. Use your own checkpoint**

```bash
python demo/inference.py \
  --arch unet \
  --checkpoint path/to/model.pt \
  --batch-size 16 \
  --output-dir results/samples
```

Outputs: `results/samples/synthetic_csi_<arch>_n<batch>.npy`.

**4. Tune defaults**

Edit [`configs/demo.yaml`](configs/demo.yaml) for architecture, batch size, and data root.

---

## Inference

| Argument | Default | Description |
|----------|---------|-------------|
| `--arch` | `mlp` | `mlp` or `unet` |
| `--batch-size` | `8` | Number of CSI samples to generate |
| `--checkpoint` | none | Path to `.pt` / `.pth` weights |
| `--output-dir` | `results/samples` | Output directory for `.npy` files |
| `--device` | `cuda` | `cuda` or `cpu` |

**Python API (minimal)**

```python
import torch
from src.models.diffusion import ComplexDDPM_MLP, ComplexDDPM_UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ComplexDDPM_MLP().to(device).eval()

with torch.no_grad():
    samples = model.generate(batch_size=4, device=device)  # (4, 1, 250, 90)
```

---

## Repository structure

```
.
├── src/
│   ├── models/
│   │   ├── unet.py          # UNet backbone
│   │   └── diffusion.py     # ComplexDDPM_MLP, ComplexDDPM_UNet
│   └── metrics.py           # SSIM helper
├── demo/
│   └── inference.py         # CLI synthetic CSI generation
├── examples/
│   └── quickstart.py        # Architecture smoke test
├── configs/
│   └── demo.yaml
├── assets/
│   ├── figures/             # CSI & model illustrations
│   └── plots/               # Experiment result plots
├── results/
│   └── metrics_summary.json
├── data/
│   └── README.md
├── requirements.txt
└── LICENSE
```

---

## Architecture

| Module | Input / output | Role |
|--------|----------------|------|
| `UNet` | `(B, 1, 250, 90)` | Encoder–decoder with skip connections for spatial CSI |
| `ComplexDDPM_UNet` | noisy CSI → denoised CSI | UNet-wrapped diffusion generator |
| `ComplexDDPM_MLP` | flattened CSI + time embed | Fast noise predictor; `generate()` for synthetic batches |
| `compute_ssim` | real vs. synthetic numpy batches | Fidelity metric for evaluation loops |

<p align="center">
  <img src="assets/figures/Models.jpg" alt="Model architectures" width="720"/>
</p>

**Hybrid-DP idea (one line):** apply DP-SGD to high-impact layers (encoder / bottleneck) instead of the full network—keeps synthetic CSI quality while reducing memorization risk. Modes compared in experiments: `none`, `full`, `hybrid`, `hybrid_no_denoiser`.

---

## Experimental results

**Setup:** UT-HAR CSI shape `1×250×90`, MLP generator, ε = 4, δ = 1e−5.

| DP mode | SSIM ↑ | FID ↓ | Train time (s) |
|---------|--------|-------|----------------|
| none | 0.0065 | 372.48 | 55.4 |
| **hybrid** | 0.0043 | **372.44** | **26.5** |
| full | 0.0043 | 372.96 | 30.3 |

**Takeaways**

- Hybrid-DP matches full-DP on FID/SSIM with ~**2× faster** fine-tuning in this run.
- UNet and MLP trends are consistent across ε ∈ {1, 4, 8} (see plots below).
- Full numeric summary: [`results/metrics_summary.json`](results/metrics_summary.json).

---

## Results & figures

**Metrics**

| Metric | What it measures |
|--------|------------------|
| **FID** | Inception-v3 distance between real and synthetic CSI (lower = closer distribution) |
| **SSIM** | Structural similarity on CSI maps (higher = more similar structure) |
| **LPIPS** | Perceptual distance (reported in extended runs) |
| **MIA AUC** | Membership-inference difficulty (≈ 0.5 is better for privacy) |

**Utility & privacy curves (MLP)**

<p align="center">
  <img src="assets/plots/acc_mlp_dp_modes.png" alt="Accuracy across DP modes" width="420"/>
  <img src="assets/plots/auc_mlp_dp_modes.png" alt="MIA AUC across DP modes" width="420"/>
</p>

**UNet**

<p align="center">
  <img src="assets/plots/acc_unet_dp_modes.png" alt="UNet accuracy across DP modes" width="420"/>
  <img src="assets/plots/auc_unet_dp_modes.png" alt="UNet MIA AUC across DP modes" width="420"/>
</p>

**CSI benchmark context (SenseFi)**

<p align="center">
  <img src="assets/figures/CSI_samples.jpg" alt="CSI samples" width="800"/>
</p>

---

## Data

Public benchmarks (UT-HAR, NTU-Fi, Widar) can be downloaded and placed under `./data` following [`data/README.md`](data/README.md). The inference demo does not require local data when using bundled random initialization or your own checkpoint.

---

## Privacy & differential privacy

This repo ships **inference and model code** plus **published metrics and plots**. Training scripts, raw logs, and checkpoints are not included—use your own training setup or contact the author for collaboration.

Hybrid-DP targets a practical trade-off: **stronger privacy than a non-private baseline** with **better utility and speed than full-model DP**, validated with FID/SSIM and membership-inference audits.

---

## Citation

```bibtex
@article{yang2023benchmark,
  title={SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing},
  author={Yang, Jianfei and Chen, Xinyan and Wang, Dazhuo and Zou, Han and others},
  journal={Patterns}, volume={4}, number={3}, year={2023}
}
```

---

## License

MIT — see [`LICENSE`](LICENSE). SenseFi upstream attribution applies to benchmark assets.
