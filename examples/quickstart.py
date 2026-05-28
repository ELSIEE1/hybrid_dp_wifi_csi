"""Minimal quick-start: instantiate models and run one forward pass."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.diffusion import ComplexDDPM_MLP, ComplexDDPM_UNet  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 1, 250, 90, device=device)
    t = torch.zeros(2, dtype=torch.long, device=device)

    for name, model in [("MLP", ComplexDDPM_MLP()), ("UNet", ComplexDDPM_UNet())]:
        model = model.to(device).eval()
        with torch.no_grad():
            y = model(x, t) if name == "MLP" else model(x)
        print(f"{name} output shape: {tuple(y.shape)}")


if __name__ == "__main__":
    main()
