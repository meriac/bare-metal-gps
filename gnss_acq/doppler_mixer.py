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
# Doppler search: precomputed complex waveforms that mix every Doppler bin down to 0 Hz.

"""Doppler search: a bank of complex IQ downmix waveforms.

Why do we need to search in frequency?
--------------------------------------
GPS satellites move at about 3.9 km/s. Relative to a receiver on Earth that motion
shifts the 1575.42 MHz carrier by up to roughly +/-5 kHz (Doppler effect); the cheap
crystal in an RTL-SDR adds a few hundred Hz more. The correlation with the PRN code
only works if the signal sits (almost) exactly at 0 Hz, because over one 1 ms code
period a residual frequency error of f makes the phasor rotate by f * 1 ms turns.
At 1 kHz that is a full turn, and the correlation sum cancels itself out. At 500 Hz,
half a turn, it has already lost 4 dB of its power.

So we simply try every frequency: for each candidate Doppler f_D we multiply the
signal with the complex exponential

    w(t) = exp(-j * 2*pi * (f_IF + f_D) * t)

which rotates a signal at +f_D back to 0 Hz ("downmixing" to baseband). With the
default +/-7 kHz in 100 Hz steps that gives 141 waveforms, one per Doppler bin
(satellite motion gives up to about +/-5 kHz; the margin covers the RTL-SDR's crystal error).

How fine must the steps be? A 1 ms correlation responds to a frequency error f like
sinc(f * 1 ms): the main lobe is about +/-1 kHz wide. With 100 Hz steps the true Doppler
is never more than 50 Hz from a bin, which costs less than 1 % of the peak power.

Each waveform is exactly one code period long (2048 samples). The waveforms are computed
once (in __init__) and re-used for every frame, always starting at t = 0. That restarts the
oscillator's phase every millisecond, which is harmless: afterwards we only look at
the *power* |correlation|^2, which does not depend on the carrier phase. Tracking
(tracking.py), which does need the phase, runs its own continuous oscillator per
satellite.
"""

import numpy as np
from numpy.typing import NDArray


class DopplerMixer:
    """Precomputed downmix waveforms for every Doppler bin."""

    def __init__(self, doppler_min_hz: float, doppler_max_hz: float, doppler_step_hz: float,
                 sample_rate_hz: float, samples_per_frame: int,
                 intermediate_freq_hz: float = 0.0):
        # The Doppler bins: -7000, -6900, ..., +7000 Hz (the "+ step / 2" just makes sure
        # np.arange includes the upper end despite floating point rounding).
        self.doppler_hz = np.arange(doppler_min_hz, doppler_max_hz + doppler_step_hz / 2,
                                    doppler_step_hz)

        # Sample times within one code period: 0, 1/fs, 2/fs, ... (shape [n])
        t = np.arange(samples_per_frame) / sample_rate_hz

        # Outer product via broadcasting: frequencies as a column [bins, 1] times times as
        # a row [1, n] gives the full matrix of phases [bins, n] in one step.
        mix_freq_hz = intermediate_freq_hz + self.doppler_hz
        phase = 2 * np.pi * mix_freq_hz[:, np.newaxis] * t[np.newaxis, :]
        self.waveforms = np.exp(-1j * phase).astype(np.complex64)

    @property
    def n_bins(self) -> int:
        return self.doppler_hz.size

    def mix(self, frame: NDArray[np.complex64]) -> NDArray[np.complex64]:
        """Downmix one frame (one 1 ms code period) with every Doppler waveform.

        frame:   [n]          received samples
        returns: [bins, n]    baseband signal, one row per Doppler bin

        Broadcasting multiplies the same frame with all waveforms (141 by default) at once:
            [bins, n] * [n]  ->  [bins, n]
        Both operands are complex64, so the result stays single precision.
        """
        return self.waveforms * frame
