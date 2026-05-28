# Data

Hybrid-DP experiments use **UT-HAR** CSI tensors (`1 × 250 × 90`). This repository does not ship raw recordings.

## Optional download

Place processed CSI under `./data/UT_HAR/` following your institution’s data agreement. Public UT-HAR references are cited in the main README acknowledgments.

## Inference without data

`demo/inference.py` runs with random initialization or a user-provided checkpoint—no local dataset required.
