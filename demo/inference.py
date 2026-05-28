"""
Portfolio-safe inference demo for WiFi CSI diffusion generators.

Loads a user-provided checkpoint (optional) and generates synthetic CSI tensors.
Training, DP fine-tuning, and membership-inference code are intentionally excluded
from this public release.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.diffusion import ComplexDDPM_MLP, ComplexDDPM_UNet  # noqa: E402


def build_model(arch: str) -> torch.nn.Module:
    if arch == "mlp":
        return ComplexDDPM_MLP(in_channels=1, hidden_dim=64, timesteps=1000)
    if arch == "unet":
        return ComplexDDPM_UNet(in_channels=1, hidden_dim=64, timesteps=1000)
    raise ValueError(f"Unknown architecture: {arch}. Choose 'mlp' or 'unet'.")


def load_checkpoint(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {checkpoint}")


@torch.no_grad()
def run_inference(
    arch: str,
    batch_size: int,
    checkpoint: Path | None,
    output_dir: Path,
    device: str,
) -> Path:
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model = build_model(arch).to(dev).eval()

    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        load_checkpoint(model, checkpoint, dev)
    else:
        print("No checkpoint provided — running with randomly initialized weights (demo only).")

    samples = model.generate(batch_size, device=dev) if arch == "mlp" else model.generate(batch_size)
    samples_np = samples.detach().cpu().numpy()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"synthetic_csi_{arch}_n{batch_size}.npy"
    np.save(out_path, samples_np)
    print(f"Saved {samples_np.shape} synthetic CSI batch to {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid-DP CSI diffusion inference demo")
    parser.add_argument("--arch", choices=["mlp", "unet"], default="mlp", help="Generator backbone")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of CSI samples to generate")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional .pt/.pth weights (not included in this repository)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "samples",
        help="Directory for .npy outputs",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        arch=args.arch,
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device=args.device,
    )
