"""Slide 30: |·|² and the running sum in PyTorch, compiled for the GPU.

    ../.venv/bin/python slide30-gpu.py      (in slides/)

It's the step of slide 21 that torch.compile fuses. Needs PyTorch and NumPy,
which ../requirements-gpu.txt installs, and runs on the CPU if there's no GPU.
The sum of 50 random correlations is checked against NumPy's.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import numpy as np

# ---- slide 30: PyTorch, for the GPU --------------------------------------

import torch

@torch.compile
def add_power(total, corr):     # whole arrays
    return (total + corr.real.square()
                  + corr.imag.square())

# ---- the check -----------------------------------------------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(33)
    corr = rng.normal(size=(50, 11, 141, 2048, 2)).astype(np.float32).view(np.complex64)[..., 0]
    total = torch.zeros(corr.shape[1:], device=device)
    for ms in corr:
        total = add_power(total, torch.from_numpy(ms).to(device))
    expected = (np.abs(corr.astype(np.complex128)) ** 2).sum(axis=0)
    error = np.abs(total.cpu().numpy() / expected - 1).max()
    assert error < 1e-5, error
    print(f"{device}: {total.numel():,} sums of {len(corr)}, within {error:.1e} of NumPy's")
