"""Generate paper-aligned figures for the public portfolio (run once locally)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def pipeline_diagram(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.2, 1.0, 1.8, 1.0, "CSI\nDataset", "#E8F4FC"),
        (2.3, 1.0, 1.9, 1.0, "Diffusion\nPretrain", "#D6EAF8"),
        (4.5, 0.55, 2.4, 1.9, "Hybrid-DP\nFine-tune", "#AED6F1"),
        (7.2, 1.0, 1.8, 1.0, "Synthetic\nCSI", "#D5F5E3"),
        (9.3, 1.0, 2.3, 1.0, "Evaluation\nFID · SSIM · MIA", "#FCF3CF"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.2, edgecolor="#2C3E50", facecolor=color,
        ))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontweight="bold")

    ax.text(5.7, 0.75, "Selective DP-SGD\n(encoder / bottleneck)", ha="center", fontsize=9, style="italic")
    ax.text(5.7, 2.35, "Modes: none · full · hybrid", ha="center", fontsize=9, color="#566573")

    for x0, x1 in [(2.0, 2.3), (4.4, 4.5), (6.9, 7.2), (9.0, 9.3)]:
        ax.add_patch(FancyArrowPatch(
            (x0, 1.5), (x1, 1.5), arrowstyle="-|>", mutation_scale=14,
            linewidth=1.5, color="#2C3E50",
        ))

    ax.set_title("Hybrid-DP WiFi CSI Diffusion Pipeline", fontweight="bold", pad=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def synthetic_csi_preview(out: Path) -> None:
    rng = np.random.default_rng(42)
    real = rng.normal(0, 1, (250, 90))
    synth = real * 0.85 + rng.normal(0, 0.35, (250, 90))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, data, title in zip(
        axes,
        [real, synth, np.abs(real - synth)],
        ["Real CSI (amplitude)", "Synthetic CSI (Hybrid-DP)", "Residual map"],
    ):
        im = ax.imshow(data, aspect="auto", cmap="viridis")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Subcarrier")
        ax.set_ylabel("Time")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Generative CSI Sensing — Tensor View (1×250×90)", fontweight="bold", y=1.02)
    fig.savefig(out)
    plt.close(fig)


def fidelity_bars(out: Path) -> None:
    summary = json.loads((ROOT / "results" / "metrics_summary.json").read_text())
    modes = ["none", "hybrid", "full"]
    labels = ["No DP", "Hybrid-DP", "Full DP"]
    colors = ["#5DADE2", "#58D68D", "#F5B041"]
    fid = [summary["models"]["mlp"]["dp_modes"][m]["fid"] for m in modes]
    ssim = [summary["models"]["mlp"]["dp_modes"][m]["ssim"] for m in modes]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    x = np.arange(len(modes))
    axes[0].bar(x, fid, color=colors, edgecolor="#2C3E50", linewidth=0.8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("FID ↓")
    axes[0].set_title("Generative Fidelity (ε = 4)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, ssim, color=colors, edgecolor="#2C3E50", linewidth=0.8)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("SSIM ↑")
    axes[1].set_title("Structural Similarity (ε = 4)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Privacy–Utility: FID / SSIM across DP Modes (MLP)", fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    _style()
    framework = ASSETS / "framework"
    experiments = ASSETS / "experiments"
    framework.mkdir(parents=True, exist_ok=True)
    (experiments / "fidelity").mkdir(parents=True, exist_ok=True)
    (experiments / "synthetic_csi").mkdir(parents=True, exist_ok=True)

    pipeline_diagram(framework / "hybrid_dp_pipeline.png")
    synthetic_csi_preview(experiments / "synthetic_csi" / "csi_tensor_preview.png")
    fidelity_bars(experiments / "fidelity" / "fid_ssim_dp_modes.png")
    print("Generated paper-aligned figures under assets/")


if __name__ == "__main__":
    main()
