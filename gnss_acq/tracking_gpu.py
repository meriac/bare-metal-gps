# Copyright 2026 Milosch Meriac <milosch@meriac.com>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
#
# The correlations of the tracking channels on the GPU (optional, PyTorch).

"""The heavy part of tracking.py, the early/prompt/late sums, on a GPU.

What runs where
---------------
  GPU, every superframe   tracking.correlate_block for all running channels and all 50
                          frames at once: carrier wipe-off, code replica, three sums.
                          [13 channels, 50 frames, 2048 samples] in one go.
  CPU, every superframe   everything else in Tracker: latching, the reference oscillator
                          of each channel (float64), and the loops (FLL, PLL, DLL, lock)
                          on the 50 prompt vectors. They need float64, which Apple's MPS
                          does not have, and they are a few thousand small numbers:
                          faster on the CPU than a round trip to the GPU.

Per superframe the GPU receives the block (0.8 MB) and the reference phases and code
positions (float32), and sends back three [channels, 50] complex sums. Done once per
millisecond instead, the round trips alone would cost more than the CPU version.

There is no second copy of the correlation: this class only keeps what the GPU needs
(the chip table and the sample ramps) and calls tracking.correlate_block with
xp = torch. If anything fails on the GPU, Tracker continues with numpy.
"""

import numpy as np
from numpy.typing import NDArray

from .tracking import chip_table, correlate_block

try:
    import torch
except Exception:                          # not installed, or missing native libraries
    torch = None


class GpuBlockCorrelator:
    """tracking.correlate_block on a GPU, for the channels of one Tracker."""

    def __init__(self, prns: list[int], samples_per_frame: int, device: str):
        if torch is None:
            raise RuntimeError("PyTorch is not available")
        self.device = device
        self.chips = torch.from_numpy(chip_table(prns)).to(device)          # [prns, 4092]
        self.t = torch.arange(samples_per_frame, dtype=torch.float32, device=device)
        self.t_ext = torch.arange(-1, samples_per_frame + 1, dtype=torch.float32,
                                  device=device)

    def correlate(self, block: NDArray[np.complex64], channels: NDArray[np.int64],
                  start_phase, phase_step, code_start, code_step):
        """Like correlate_block (same arguments, as numpy arrays) for `channels`, the
        indices of the running channels. returns: early, prompt, late, each
        [channels, frames] complex64 numpy arrays."""
        upload = lambda array: torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
        rows = torch.from_numpy(np.asarray(channels, np.int64)).to(self.device)
        sums = correlate_block(upload(block), upload(start_phase), upload(phase_step),
                               upload(code_start), upload(code_step), self.chips[rows],
                               self.t, self.t_ext, torch)
        return tuple(torch.stack(sums).cpu().numpy())
