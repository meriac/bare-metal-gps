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
# The superframe picture painted on the GPU (template kept in GPU memory).

"""The superframe picture of bitmap.py, painted on the GPU.

What runs where
---------------
  CPU, once at start-up   SuperframeImage draws everything that never changes into a
                          template: PRN labels, Doppler and chip scales, separators, SNR
                          bar outlines (drawing text is slow).
  GPU, once               the template and the grid-line mask are copied to the GPU.
  GPU, every superframe   copy the template, colour the stripes (normalize, quantize to
                          the palette, flip, grid lines), fill the SNR bars, paste the SNR
                          values (small pre-drawn text sprites) and draw the red markers.
  CPU, every superframe   copy the finished 8-bit picture back (5.7 MB with 11 PRNs) and
                          write the BMP; or, for the live view window, look up the
                          palette on the GPU (to_bgra) and copy back 32-bit BGRA pixels.

The superframes never leave the GPU: GpuCorrelator.acquire hands them over as a tensor
[prns, bins, n], so only the finished picture is copied back, not 12.7 MB of float32.

There is no second copy of the painting: the stripes are coloured by
SuperframeImage.paint_stripes and the bars, values and markers are drawn by
SuperframeImage.draw_overlays, both written so that they work on numpy arrays and on torch
tensors. This class only keeps what the GPU needs for it: the template, the grid mask, the
palette and the text sprites in GPU memory. With the same superframes the linear picture
is byte-identical to the CPU one (tested). With `logarithmic = true` the
GPU's log10 differs from numpy's in the last bit, which moves a handful of pixels (8 of
1.5 million in the test) by one of the 249 colour levels.
"""

import numpy as np

from .bitmap import Receiver, SuperframeImage
from .correlator_gpu import torch       # the optional import (None without PyTorch)


class GpuSuperframeImage:
    """SuperframeImage.save for superframes that are on the GPU (from GpuCorrelator)."""

    def __init__(self, image: SuperframeImage, device: str):
        self.image = image                      # layout, template, palette, sprites
        self.device = device
        self.prns = image.prns
        self.template = torch.from_numpy(image.template).to(device)       # [height, width]
        self.grid_mask = torch.from_numpy(image.grid_mask).to(device)     # [bins, n]
        self.palette_bgra = torch.from_numpy(image.palette_bgra.view(np.int32)).to(device)
        self._labels = {}                                                  # texts -> sprite

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape

    def snr_label(self, texts: tuple[str, ...]):
        """SuperframeImage.snr_label, copied to the GPU once per different label."""
        if texts not in self._labels:
            self._labels[texts] = torch.from_numpy(self.image.snr_label(texts)).to(self.device)
        return self._labels[texts]

    def save(self, superframes, path, peaks: dict) -> None:
        """superframes: [prns, bins, n] float32 on the GPU, in the order of `prns`."""
        self.write_bmp(self.render([Receiver(superframes, peaks)]), path)

    def render(self, receivers: list[Receiver], time_s: float | None = None,
               preambles: list | None = None, origin_ms: int = 0, clock_text: str | None = None):
        """SuperframeImage.render on the GPU: the finished picture [height, width] uint8
        (palette indices), still on the GPU, for write_bmp() and/or to_bgra(). The same
        arguments, but each Receiver's superframes are one tensor [prns, bins, n] on the GPU
        (from GpuCorrelator) and its peaks must be given."""
        superframes = [receiver.superframes for receiver in receivers]
        assert all(len(powers) == len(self.prns) for powers in superframes), \
            "superframes and PRN list differ"
        canvas = self.template.clone()
        # The same function as on the CPU, here on tensors in GPU memory.
        self.image.paint_stripes(canvas, superframes, time_s, self.grid_mask, torch)
        peaks = [receiver.peaks for receiver in receivers]
        snr_db = [{prn: found[prn].snr_db for prn in self.prns} for found in peaks]
        # IQ windows and data-bit sweeps are drawn on the CPU (where the tracking loops
        # keep the prompts; on the GPU it would save well under a millisecond) and copied
        # here, each set in one piece.
        # The time stamp too (a new text every picture, drawn by Pillow on the CPU).
        on_cpu = list(self.image.history_sprites([receiver.history for receiver in receivers],
                                                 preambles, origin_ms))
        on_cpu.append(self.image.time_sprite(clock_text) if clock_text else None)
        sprites = [None if sprite is None else torch.from_numpy(sprite).to(self.device)
                   for sprite in on_cpu]
        self.image.draw_overlays(canvas, snr_db, peaks, self.snr_label, *sprites)
        return canvas

    def write_bmp(self, canvas, path) -> None:
        """Copy the finished 8-bit picture back (5.7 MB with 11 PRNs) and write the BMP."""
        self.image.write_bmp(canvas.cpu().numpy(), path)

    def to_bgra(self, canvas) -> np.ndarray:
        """SuperframeImage.to_bgra with the palette lookup on the GPU: uint32
        [height, width] (bytes B, G, R, A) for the live view window. The GPU has no
        uint32 arithmetic on every platform, so the palette is an int32 tensor with the
        same bits and the result is viewed as uint32 again (render + this: ~1.6 ms with
        11 PRNs on an M3 Max)."""
        return self.palette_bgra[canvas.long()].cpu().numpy().view(np.uint32)
