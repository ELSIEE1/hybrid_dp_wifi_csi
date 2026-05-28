# Items intentionally excluded from `public_release`

The parent research workspace remains **unchanged**. Only copies listed in the public tree are published.

| Path (private repo) | Status | Reason |
|---------------------|--------|--------|
| `hybrid_dp_diffusion.py` | **KEEP PRIVATE** | Full training pipeline, selective DP (`pick_hybrid_params`, `selective_dp_finetune`), Opacus wiring, FID/MIA loops, unpublished methodology |
| `run_with_dp.py` | **KEEP PRIVATE** | End-to-end DP-SGD classifier training |
| `run.py`, `self_supervised.py` | **KEEP PRIVATE** | Full SenseFi supervised/self-supervised training pipelines |
| `mia_exps.py`, `mia_unet.py`, `mia_plot_results.py` | **KEEP PRIVATE** | Membership inference attack implementations; exposes vulnerability analysis and local paths |
| `analyze_IV_results.py`, `phase_VII_analyze_efficiency.py` | **KEEP PRIVATE** | Phase IV/VII ablation and efficiency post-processing |
| `restore_dp_history.py`, `merge.py`, `cross_domain.py` | **KEEP PRIVATE** | Experimental utilities and cross-domain unpublished sweeps |
| `env_check.py` | **KEEP PRIVATE** | Local machine/GPU diagnostics |
| `dataset.py`, `util.py` | **KEEP PRIVATE** | Data loaders with hardcoded paths; ties to full benchmark training |
| `*_model.py`, `self_supervised_model.py` | **KEEP PRIVATE** | Full model zoo training code (SenseFi baseline, not needed for DP portfolio) |
| `Data/` | **KEEP PRIVATE** | Raw/processed CSI including Widar captures — privacy & licensing |
| `checkpoints/` | **KEEP PRIVATE** | Trained weights; memorization risk |
| `venv/`, `__pycache__/`, `.idea/` | **KEEP PRIVATE** | Environment and IDE artifacts |
| `outputs/`, `results/mia_results.csv` | **KEEP PRIVATE** | Raw experiment logs |
| `*.csv` (root) | **KEEP PRIVATE** | `results_summary.csv`, `dp_efficiency_results.csv`, `phaseIII_*.csv` — granular MIA thresholds, seeds, GPU power traces |
| `plots/phase III_*` | **KEEP PRIVATE** | Detailed unpublished phase-III MIA figures (curated subset copied without phase labels) |
| `results_unet.txt` | **KEEP PRIVATE** | Raw run output |

## Included in public release

- `src/models/unet.py`, `diffusion.py` — architecture only
- `src/metrics.py` — SSIM helper
- `demo/inference.py`, `examples/quickstart.py` — inference/demo
- `configs/demo.yaml` — sanitized config
- `assets/figures/`, `assets/plots/` — portfolio visuals
- `results/metrics_summary.json` — rounded summary only
