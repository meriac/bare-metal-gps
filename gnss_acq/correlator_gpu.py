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
# The same acquisition on a GPU with PyTorch (CUDA or MPS),
# plus the GPU detection with fallback to the CPU.

"""The same acquisition as correlator.py, run on a GPU with PyTorch.

Why a GPU?
----------
For every 1 ms frame the search needs 141 forward and 11 x 141 = 1551 inverse FFTs of
2048 points (with 11 PRNs), plus the same number of multiplies and |.|^2 over 2048
samples: about 1.7 million FFTs per second of signal. Even with all cores (correlator.py
runs groups of frames in threads) the CPU needs ~1.3 ms per 1 ms frame, a little slower
than real time. A GPU does all of it in parallel and faster than real time (measured on
an Apple M3 Max: ~0.38 ms per frame).

The steps are exactly those of Correlator.superframes() and Correlator.find_peak(), with
torch instead of numpy:

  numpy (correlator.py)                     torch (this file)
  scipy.fft.fft(mixer.mix(frame))           torch.fft.fft(waveforms * frame)
  np.multiply(spectrum, code_fft)           spectrum * code_fft   (all PRNs at once)
  scipy.fft.ifft(...)                       torch.fft.ifft(..., norm="forward")
                                            (the 1/n is already in code_fft, see below)
  superframe += real^2 + imag^2             superframe += real^2 + imag^2

The results are the same to float32 rounding (peaks identical; metric and SNR differ
by about 1e-6, tested). The peak search on the GPU (find_peaks) only delivers raw numbers;
correlator.make_peak turns them into a Peak for both versions.

Device selection (detect_gpu)
-----------------------------
gnss-acq uses the GPU whenever it can and silently needs nothing extra when it cannot:
  1. PyTorch with CUDA          -> "cuda" (NVIDIA, Linux/Windows)
  2. PyTorch with MPS           -> "mps"  (Apple silicon GPU, macOS)
  3. otherwise (PyTorch missing, broken install, no GPU) -> None = numpy/scipy CPU path.
PyTorch on the *CPU* is never used: it measured slower than numpy/scipy (60-70 ms).
The environment variable GNSS_ACQ_DEVICE (cpu, cuda or mps) overrides the detection,
e.g. GNSS_ACQ_DEVICE=cpu to compare against the CPU path.

Performance notes (Apple M3 Max, 11 PRNs, 141 Doppler bins)
-----------------------------------------------------------
* torch.compile fuses the multiply by the code spectrum, |.|^2 and the sum into the
  inverse FFT's neighbours, so the [prns, bins, 2048] intermediate is not written and
  read back several times: 6.4 ms -> 3.7 ms per 10 frames. If compiling fails on a
  system, the plain (uncompiled) version is used.
* One frame at a time (like the CPU version): each frame's [prns, bins, n] complex
  intermediate (25 MB) stays in the GPU's cache.
* Only the peak table [prns, 5] goes back to the CPU. With pictures, the superframes stay
  on the GPU and GpuSuperframeImage (bitmap_gpu.py) paints the picture there, so only the
  finished picture is copied back.
* The inverse FFT's 1/n is folded into the code spectrum (code_fft / n, computed once)
  and the inverse FFT runs with norm="forward" (no scaling). torch.fft.ifft would
  otherwise scale its whole [prns, bins, n] result in a separate pass. n = 2048 is a
  power of two, so dividing by it is exact in floating point and the results stay
  bit-identical. On a Jetson Orin Nano (little memory bandwidth) this made the
  acquisition 1.3x faster (131.8 -> 100.1 s for 30 s, 11 PRNs); on an RTX 4090 no
  measurable change.
* Left as it is: the inverse FFTs already move data at the GPU's memory bandwidth
  (~358 GB/s measured), so there is little left to gain without hand-written kernels.
"""

import os
import warnings

import numpy as np
from numpy.typing import NDArray

from .correlator import code_spectrum, make_peak
from .doppler_mixer import DopplerMixer
from .gps_ca_code import CHIP_RATE_HZ

try:
    import torch
except Exception as error:                 # not installed, or missing native libraries
    torch = None
    TORCH_IMPORT_ERROR = f"{type(error).__name__}: {error}"


def detect_gpu() -> tuple[str | None, str]:
    """Pick the compute device: ("cuda" | "mps" | None, explanation for the user).

    None means: use the numpy/scipy CPU path (Correlator). Every failure falls back to
    it, so gnss-acq always runs.
    """
    requested = os.environ.get("GNSS_ACQ_DEVICE", "auto").strip().lower()
    if requested == "cpu":
        return None, "numpy/scipy on the CPU (GNSS_ACQ_DEVICE=cpu)"
    if torch is None:
        return None, f"numpy/scipy on the CPU (PyTorch not available: {TORCH_IMPORT_ERROR})"

    candidates = [requested] if requested in ("cuda", "mps") else ["cuda", "mps"]
    reasons = []
    for device in candidates:
        try:
            available = (torch.cuda.is_available() if device == "cuda"
                         else torch.backends.mps.is_available())
            if not available:
                reasons.append(f"no {device}")
                continue
            # A tiny FFT proves the driver and PyTorch really work together.
            torch.fft.fft(torch.ones(8, dtype=torch.complex64, device=device)).cpu()
        except Exception as error:
            reasons.append(f"{device} failed: {type(error).__name__}: {error}")
            continue
        name = (torch.cuda.get_device_name(0) if device == "cuda" else "Apple GPU (Metal)")
        return device, f"{device}: {name}, PyTorch {torch.__version__}"
    return None, (f"numpy/scipy on the CPU (PyTorch {torch.__version__}: "
                  f"{', '.join(reasons)})")


# Frames handed to the GPU in one compiled call. Fixed, so every superframe (and the
# 100-frame prns = auto search) re-uses the same compiled kernel.
FRAMES_PER_CALL = 10


def frame_power(frame, waveforms, code_fft):
    """|correlation|^2 of one 1 ms frame for every PRN and Doppler bin.

    frame:     [n]          received samples (complex64)
    waveforms: [bins, n]    Doppler downmix waveforms (DopplerMixer.waveforms)
    code_fft:  [prns, n]    conj(FFT(replica)) / n per PRN (the inverse FFT's 1/n)
    returns:   [prns, bins, n] float32
    """
    spectrum = torch.fft.fft(waveforms * frame, dim=-1)                      # [bins, n]
    # norm="forward": no 1/n here, it is already in code_fft (one pass over 25 MB less)
    corr = torch.fft.ifft(spectrum[None, :, :] * code_fft[:, None, :], dim=-1,
                          norm="forward")
    return corr.real.square() + corr.imag.square()


def summed_power(frames, waveforms, code_fft):
    """Sum of frame_power over several frames (non-coherent integration).

    frames:  [frames, n]  ->  returns [prns, bins, n] float32
    One frame at a time, like the CPU version: each frame's intermediate (25 MB) stays in
    the GPU's cache. Compiled as a whole, this loop is 1.35x faster than compiling
    frame_power alone and calling it per frame (fewer calls, the sum is fused in).
    """
    total = torch.zeros((code_fft.shape[0], waveforms.shape[0], waveforms.shape[1]),
                        dtype=torch.float32, device=frames.device)
    for index in range(frames.shape[0]):
        total += frame_power(frames[index], waveforms, code_fft)
    return total


def find_peaks(superframes, samples_per_chip: float):
    """Correlator.find_peak + snr_db_of for all PRNs at once, on the device.

    superframes: [prns, bins, n] float32
    returns:     [prns, 5] float32: bin index, sample index, peak, second peak, mean power

    Same rules as the CPU version: the peak is the maximum (first one on ties, like
    numpy); the second peak is the highest value in the same Doppler row that is more
    than one chip away, measured around the circle (the code phase wraps at n samples).
    """
    n_prns, _, n = superframes.shape
    flat_index = superframes.reshape(n_prns, -1).argmax(dim=1)                # [prns]
    bin_index = flat_index // n
    sample_index = flat_index % n

    rows = superframes[torch.arange(n_prns, device=superframes.device), bin_index]  # [prns, n]
    peak = rows.gather(1, sample_index[:, None])[:, 0]

    offset = (torch.arange(n, device=superframes.device)[None, :] - sample_index[:, None]).abs()
    circular_distance = torch.minimum(offset, n - offset)
    outside_peak = circular_distance > samples_per_chip
    minus_infinity = torch.tensor(-torch.inf, device=superframes.device)
    second = torch.where(outside_peak, rows, minus_infinity).amax(dim=1)

    mean = superframes.mean(dim=(1, 2))
    return torch.stack([bin_index.float(), sample_index.float(), peak, second, mean], dim=1)


class GpuCorrelator:
    """Drop-in replacement for Correlator: same methods, same results, on a GPU."""

    def __init__(self, mixer: DopplerMixer, prns: list[int], sample_rate_hz: float,
                 samples_per_frame: int, device: str):
        self.mixer = mixer
        self.prns = list(prns)
        self.sample_rate_hz = sample_rate_hz
        self.samples_per_frame = samples_per_frame
        self.samples_per_chip = sample_rate_hz / CHIP_RATE_HZ
        self.device = device

        # Precomputed once, exactly as in Correlator, then copied to the GPU. The inverse
        # FFT's 1/n is applied here once instead of to every result (see frame_power);
        # n is a power of two, so this is exact.
        code_fft = [code_spectrum(prn, sample_rate_hz, samples_per_frame) for prn in self.prns]
        code_fft = np.stack(code_fft) / np.float32(samples_per_frame)
        self.code_fft = torch.from_numpy(code_fft).to(device)                   # [prns, n]
        self.waveforms = torch.from_numpy(mixer.waveforms).to(device)          # [bins, n]

        # On its first compile, PyTorch warns that it cannot generate fused code for the
        # complex-number steps and that this "may be worse than eager". Measured, it is not:
        # the real-valued steps around them are still fused (3.7 ms vs 6.4 ms uncompiled
        # on an M3 Max), so the warning would only confuse.
        warnings.filterwarnings("ignore", message=".*does not support code generation for "
                                                  "complex operators.*")
        # Compile in this process instead of a pool of worker processes: starting the pool
        # and shutting it down at the end cost ~4 s per run on a Jetson Orin Nano and ~1 s
        # on a desktop, and our one small kernel gains nothing from it.
        from torch._inductor import config as inductor_config
        inductor_config.compile_threads = 1
        self.compiled = True
        self._compiled_summed_power = torch.compile(summed_power)

    def _summed_power(self, frames):
        """summed_power, compiled when possible. Compiling happens on the first call; if
        it fails (no compiler toolchain, unsupported GPU), carry on uncompiled."""
        if self.compiled:
            try:
                return self._compiled_summed_power(frames, self.waveforms, self.code_fft)
            except Exception as error:
                print(f"Compute   : torch.compile failed ({type(error).__name__}); "
                      f"continuing uncompiled (about 2x slower)", flush=True)
                self.compiled = False
        return summed_power(frames, self.waveforms, self.code_fft)

    def _superframes_on_device(self, block: NDArray[np.complex64]):
        """block [frames, n] -> superframes [prns, bins, n] float32, kept on the GPU."""
        frames = torch.from_numpy(np.ascontiguousarray(block)).to(self.device)
        superframes = torch.zeros((len(self.prns), self.mixer.n_bins, self.samples_per_frame),
                                  dtype=torch.float32, device=self.device)
        for chunk in frames.split(FRAMES_PER_CALL):   # non-coherent sum of the frame powers
            superframes += self._summed_power(chunk)
        return superframes

    def superframes(self, block: NDArray[np.complex64]) -> dict[int, NDArray[np.float32]]:
        """Same as Correlator.superframes: {prn: superframe [bins, n]} as numpy float32."""
        on_device = self._superframes_on_device(block).cpu().numpy()
        return dict(zip(self.prns, on_device))

    def acquire(self, block: NDArray[np.complex64], threshold: float,
                keep_superframes: bool = True):
        """Like Correlator.acquire, but the peak search runs on the GPU too: only a small
        [prns, 5] table comes back to the CPU.

        returns: (superframes or None, {prn: Peak}). The superframes stay on the GPU as
        one tensor [prns, bins, n] (in the order of `prns`) for GpuSuperframeImage, which
        paints the picture there; use superframes() for numpy arrays.
        """
        on_device = self._superframes_on_device(block)
        table = find_peaks(on_device, self.samples_per_chip).cpu().numpy()
        # The same make_peak as the CPU search: one place decides what "detected" means.
        peaks = {prn: make_peak(self.mixer, self.sample_rate_hz, threshold,
                                int(bin_index), int(sample_index), peak, second, mean)
                 for prn, (bin_index, sample_index, peak, second, mean)
                 in zip(self.prns, table)}
        return (on_device if keep_superframes else None), peaks
