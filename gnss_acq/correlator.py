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
# Code-phase search by FFT correlation, superframes (summed frame powers), peak search
# and the automatic search over all 32 PRNs (numpy/scipy on the CPU).

"""Code-phase search by FFT correlation: frames and superframes.

The problem
-----------
After downmixing (doppler_mixer.py) we still do not know *where* in the 1 ms block the
satellite's code starts: the code phase. The direct approach slides the local PRN
replica over all 2048 possible shifts and computes a dot product each time:

    corr[k] = sum_n  x[n] * conj(c[n - k])        (indices taken modulo 2048)

That is 2048 x 2048 multiplications per Doppler bin.

The FFT trick (circular correlation theorem)
--------------------------------------------
Because the C/A code repeats every millisecond, the shift is *circular*, and

    corr = IFFT( FFT(x) * conj(FFT(c)) )

computes all 2048 shifts at once in O(n log n). The peak index k of |corr|^2 is the
code phase in samples (k * 1.023 MHz / 2.048 MHz gives chips).

Frames and superframes
----------------------
  frame      = |corr|^2 for one 1 ms code period, for every Doppler bin   [bins, 2048]
  superframe = sum of `frames_per_superframe` consecutive frames           [bins, 2048]
               (default 50 = 50 ms; 10 ms is enough for strong satellites, the weak
               ones need the longer sum)

Adding *powers* (non-coherent integration) lets the satellite's peak, which sits at
the same place in every frame, grow linearly, while the noise only grows as its mean
plus fluctuations that average out. Summing complex values instead (coherent
integration) would be even better, but GPS data bits flip the sign every 20 ms and the
Doppler slowly changes the phase, so powers are the robust, easy-to-explain choice.

Performance notes (measured on the recording: 11 PRNs, 141 Doppler bins)
------------------------------------------------------------------------
* What is precomputed once per Correlator: the downmix waveforms (DopplerMixer) and
  conj(FFT(replica)) for every PRN. Per frame only the signal's FFT is new, and it is
  shared by all PRNs.
* Single precision everywhere (complex64 / float32): 2.4x faster than complex128.
* Frame by frame, not a whole block of frames at once: one frame is a [141, 2048]
  complex64 array (2.3 MB) and stays in the CPU cache; a block of frames has to stream
  through main memory again for every step (1.6x slower).
* Threads across frames: the frames of a superframe do not depend on each other, so
  groups of frames are correlated in parallel threads and their powers are added at the
  end (numpy and scipy release Python's global lock while they compute, so threads really
  run in parallel). One 50 ms superframe on an Apple M3 Max (12 fast + 4 slow cores):
      1 thread 265 ms | 6: 88 | 8: 70 | 10: 57 | 12: 62 | 16: 68 ms
  That is 4.7x faster with 10 threads (N_THREADS: about two thirds of the cores).
* |corr|^2 squared in place, without temporary arrays: 15 % faster once several threads
  compete for memory (67 -> 57 ms).
* FFT length is the native 2048 samples of one code period (2^11, ideal for the FFT);
  upsampling to 4096 would double the work.
* Tried and rejected: shifting by a whole kHz is an exact circular shift of the 1 ms
  FFT bins (bin spacing = 1/1 ms = 1 kHz). So only the fine offsets 0..900 Hz would
  need mixing + FFT, and the other bins are shifted copies. That is exact, but copying
  the shifted rows costs more than the small FFTs it saves.
* Tried and rejected: several superframes in parallel *processes* (slower: every
  process needs its own copy of the samples and results).
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.fft
from numpy.typing import NDArray

from .doppler_mixer import DopplerMixer
from .gps_ca_code import CHIP_RATE_HZ, gps_ca_chips, sample_code

# Threads that correlate groups of frames in parallel: about two thirds of the cores
# measured fastest (see the performance notes above). One pool for all Correlators.
N_THREADS = max(1, round(0.65 * (os.cpu_count() or 1)))
_pool = ThreadPoolExecutor(N_THREADS, thread_name_prefix="gnss-acq correlator")


@dataclass
class Peak:
    """The strongest point of a superframe, i.e. our best guess for the satellite."""
    doppler_hz: float
    code_phase_chips: float
    metric: float            # peak / second-highest peak (in the same Doppler row)
    detected: bool
    bin_index: int           # where the peak is in the superframe matrix [bins, n]
    sample_index: int
    snr_db: float            # peak / mean power of the superframe, in dB (snr_db_of)


def code_spectrum(prn: int, sample_rate_hz: float,
                  samples_per_frame: int) -> NDArray[np.complex64]:
    """conj(FFT(replica)) for one PRN: the code's half of the correlation.

    It never changes, so the CPU and the GPU correlator compute it once per PRN.
    returns: [n] complex64
    """
    replica = sample_code(gps_ca_chips(prn), sample_rate_hz, samples_per_frame)
    return np.conj(scipy.fft.fft(replica)).astype(np.complex64)


class Correlator:
    """Turns a block of samples into one superframe per PRN."""

    def __init__(self, mixer: DopplerMixer, prns: list[int], sample_rate_hz: float,
                 samples_per_frame: int):
        self.mixer = mixer
        self.sample_rate_hz = sample_rate_hz
        self.samples_per_frame = samples_per_frame
        self.code_fft: dict[int, NDArray[np.complex64]] = {
            prn: code_spectrum(prn, sample_rate_hz, samples_per_frame) for prn in prns}

    def frames_power(self, frames: NDArray[np.complex64]) -> NDArray[np.float32]:
        """Correlate some frames with every PRN and add up their powers.

        This plain double loop is the whole acquisition; superframes() only runs it on
        several groups of frames at the same time.

        frames:  [frames, n]       one row per 1 ms code period (complex64)
        returns: [prns, bins, n]   summed |correlation|^2 (float32), PRNs in listed order
        """
        n_bins, n = self.mixer.n_bins, self.samples_per_frame
        power = np.zeros((len(self.code_fft), n_bins, n), np.float32)
        # Scratch buffer for the per-PRN product, re-used for every frame and PRN.
        product = np.empty((n_bins, n), np.complex64)

        for frame in frames:                                  # one 1 ms code period
            # Downmix to every Doppler bin and go to the frequency domain. This does
            # not depend on the PRN, so it is done once per frame and shared.
            spectrum = scipy.fft.fft(self.mixer.mix(frame), axis=-1)

            for k, code_fft in enumerate(self.code_fft.values()):
                # FFT(x) * conj(FFT(c)) for all Doppler bins (broadcast over rows) ...
                np.multiply(spectrum, code_fft, out=product)
                # ... and back to the time domain: each row is now the correlation
                # for all 2048 code phases.
                corr = scipy.fft.ifft(product, axis=-1, overwrite_x=True)
                # This frame's power |corr|^2 = real^2 + imag^2, added to the sum
                # (non-coherent integration). A complex64 array is literally pairs of
                # float32 (real, imag): view them as such and square them in place, so
                # no temporary arrays are needed.
                parts = corr.view(np.float32).reshape(n_bins, n, 2)
                np.square(parts, out=parts)
                power[k] += parts[..., 0]
                power[k] += parts[..., 1]

        return power

    def superframes(self, block: NDArray[np.complex64]) -> dict[int, NDArray[np.float32]]:
        """Correlate all frames of a superframe with every PRN.

        block:   [frames, n]  one row per 1 ms code period (complex64)
        returns: {prn: superframe [bins, n]} (float32), the summed frame powers

        The frames do not depend on each other and powers simply add up, so the frames
        are split into groups that are correlated in parallel threads (frames_power).
        """
        groups = np.array_split(block, max(1, min(N_THREADS, len(block))))
        partial_sums = list(_pool.map(self.frames_power, groups))
        power = partial_sums[0]
        for partial_sum in partial_sums[1:]:
            power += partial_sum
        return dict(zip(self.code_fft, power))

    def acquire(self, block: NDArray[np.complex64], threshold: float,
                keep_superframes: bool = True
                ) -> tuple[dict[int, NDArray[np.float32]] | None, dict[int, Peak]]:
        """One superframe from start to finish: correlate every PRN and find its peak.

        block:   [frames, n]  one row per 1 ms code period (complex64)
        returns: ({prn: superframe [bins, n]} or None if not keep_superframes,
                  {prn: Peak})
        GpuCorrelator (correlator_gpu.py) has the same method, so gnss-acq does not need
        to know which one it uses. The superframes go to the matching picture class:
        SuperframeImage here, GpuSuperframeImage for the GPU version.
        """
        superframes = self.superframes(block)
        peaks = {prn: self.find_peak(superframe, threshold)
                 for prn, superframe in superframes.items()}
        return (superframes if keep_superframes else None), peaks

    def find_peak(self, superframe: NDArray[np.float32], threshold: float) -> Peak:
        """Locate the maximum and judge whether it is a real satellite.

        Metric: highest peak divided by the second-highest value in the *same* Doppler
        row, ignoring +/-1 chip around the peak (the correlation peak of a code is about
        two chips wide, so its own shoulders must not count as "second peak").
        Pure noise gives a ratio close to 1, a satellite gives a clearly larger value.
        """
        bin_index, sample_index = np.unravel_index(np.argmax(superframe), superframe.shape)
        row = superframe[bin_index]

        samples_per_chip = self.sample_rate_hz / CHIP_RATE_HZ
        offset = np.arange(row.size) - sample_index
        circular_distance = np.minimum(np.abs(offset), row.size - np.abs(offset))
        outside_peak = circular_distance > samples_per_chip

        return make_peak(self.mixer, self.sample_rate_hz, threshold, bin_index, sample_index,
                         peak=row[sample_index], second=row[outside_peak].max(),
                         mean=superframe.mean())


def make_peak(mixer: DopplerMixer, sample_rate_hz: float, threshold: float,
              bin_index: int, sample_index: int, peak: np.float32, second: np.float32,
              mean: np.float32) -> Peak:
    """Turn the raw numbers of a peak search into a Peak.

    The CPU search (Correlator.find_peak) and the GPU search (correlator_gpu.find_peaks)
    both end here, so "detected", the metric and the SNR are computed in one place only.

    bin_index, sample_index: where the strongest point is in the superframe [bins, n]
    peak, second, mean:      its power, the second-highest power in the same Doppler row
                             (more than one chip away) and the superframe's mean power
    """
    metric = float(peak / second)
    return Peak(doppler_hz=float(mixer.doppler_hz[bin_index]),
                code_phase_chips=float(sample_index / (sample_rate_hz / CHIP_RATE_HZ)),
                metric=metric,
                detected=metric >= threshold,
                bin_index=int(bin_index),
                sample_index=int(sample_index),
                snr_db=ratio_db(peak, mean))


def ratio_db(peak: np.float32, mean: np.float32) -> float:
    """Peak power divided by mean power, in dB (the SNR shown next to each stripe)."""
    return float(10 * np.log10(peak / max(float(mean), np.finfo(np.float32).tiny)))


def snr_db_of(superframe: NDArray[np.float32]) -> float:
    """Strongest point divided by the average power of a superframe, in dB."""
    return ratio_db(superframe.max(), superframe.mean())


def search_all_prns(block: NDArray[np.complex64], correlator) -> list[tuple[int, float, Peak]]:
    """Which satellites are visible? Correlate all 32 GPS PRNs over a longer stretch.

    block:      [frames, n]  e.g. 100 frames = 100 ms (`[search] prns_auto_search_s`)
    correlator: a Correlator (or GpuCorrelator) set up for all 32 PRNs (ALL_GPS_PRNS)
    returns:    [(prn, snr_db, peak)] for PRN 1..32, in PRN order

    This is the same search as for a superframe, just over all PRNs and twice as many
    frames: acquire() adds up the power of however many frames it is given. The longer
    the sum, the smoother the noise (its largest value moves closer to its average), while
    a satellite's peak keeps its height relative to that average.
    Measured on a 15-minute recording over 100 ms: absent PRNs reach at most 3.4 dB SNR
    (peak / mean power), the weakest satellite a full receiver tracked 6.2 dB, so a
    threshold of 6 dB (`prns_auto_min_snr_db`) separates them. The margin is thin: a
    setting satellite at 5.7-7.4 dB passed at some start times and not at others.

    Only satellites visible at the start are found; one that rises later in the run is not
    added - list PRNs by hand for that.
    """
    # The threshold is irrelevant here: we only want the peak's position, metric and SNR.
    _, peaks = correlator.acquire(block, threshold=np.inf, keep_superframes=False)
    results = [(prn, peak.snr_db, peak) for prn, peak in peaks.items()]
    return sorted(results, key=lambda result: result[0])
