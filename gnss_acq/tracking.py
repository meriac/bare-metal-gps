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
# Tracking channels: latch onto an acquired satellite, follow its code (early/prompt/late)
# and its carrier (FLL, then Costas PLL), and keep the 1 ms prompt vectors for the IQ view.

"""Tracking: from "a satellite is there" to following it millisecond by millisecond.

Acquisition (correlator.py) answers a coarse question: which code phase (to about half a
chip) and which 100 Hz Doppler bin. It looks only at power, so it can sum frames
without caring about the carrier phase. A real receiver then *tracks* each satellite:
it keeps a local copy of the code and of the carrier exactly in step with the received
signal. Then the satellite's data bits become visible. This module does that, one
"channel" per PRN, with the textbook loops (Kaplan & Hegarty, "Understanding GPS/GNSS",
chapter 8).

Latch
-----
When acquisition detects a PRN, a channel starts at the acquired Doppler (bin centre, up
to +-50 Hz off) and code phase (the peak's sample). Its carrier oscillator (NCO) starts
with the phase an oscillator at that frequency would have if it had run since sample 0
of the recording. From then on its phase is carried from millisecond to millisecond and
from superframe to superframe: one continuous, globally coherent oscillator per
satellite, unlike the acquisition mixer (doppler_mixer.py), which restarts every 1 ms.

Every 1 ms frame
----------------
1. Carrier wipe-off: multiply by exp(-j psi), psi = theta + 2 pi f n / fs. A correct f
   and theta turn the satellite's carrier into a constant phase.
2. Code wipe-off: multiply by the +-1 replica of the PRN code at the tracked code phase.
   Every chip where the satellite sent -1 is negated back, so all 2048 samples of the
   millisecond point the same way and add up coherently (despreading).
3. Three sums (correlators), with the replica one sample (half a chip) early, on time
   (prompt) and late:
       E, P, L = sum over the millisecond of  baseband * replica(early, prompt, late)
   P is one complex number per millisecond: the "prompt vector".
4. Delay lock loop (DLL), 1st order: if the replica is late, the early sum is
   stronger. The normalised difference D = 0.5 (|E| - |L|) / (|E| + |L|) estimates the
   code error in chips, and a small part of it corrects the code phase. The code rate
   itself follows the carrier: the code Doppler is the carrier Doppler / 1540
   (1575.42 MHz / 1.023 MHz), so the DLL only has to correct the small rest (carrier
   aiding).
5. Carrier loop, two stages:
   * Frequency lock loop (FLL), the first FLL_PULL_IN_MS after the latch: the angle
     between two consecutive prompt vectors is 2 pi * (frequency error) * 1 ms.
     atan(cross / dot) instead of atan2 folds a data-bit flip (a jump by 180 degrees)
     back, so bit flips do not disturb it, and its range is +-250 Hz.
   * Costas phase lock loop (PLL), 2nd order, after that: the phase error is
     atan(Q / I). It is zero both for P on the +I axis and on the -I axis, so the loop
     does not care which data bit is being sent. When it is locked, all prompt vectors
     lie on the I axis: +A for one data bit value, -A for the other.
6. Lock indicator: (I^2 - Q^2) / (I^2 + Q^2) averaged over ~20 ms. It is the cosine of
   twice the phase error: near 1 when locked, near 0 for noise or a spinning phase.

One superframe at a time: a reference oscillator, corrections on the results
--------------------------------------------------------------------------
Steps 1-3 are the heavy part (2048 samples per channel and millisecond); the loops only
need the three sums. Done millisecond by millisecond, the many small steps cost more
than the arithmetic. So for each superframe, every channel correlates all 50 frames in
one go (correlate_block) against a *reference*: its carrier and code as they are at the
start of the superframe, running on unchanged. Only then do the loops walk through the
50 prompt vectors. Whatever the PLL changes in between (a frequency f instead of the
reference f_ref) it applies to the result, not to the samples: rotating every sample of
a millisecond by the same angle is the same as rotating their sum, so

    p = P_reference * exp(-j (delta + pi (f - f_ref) T)),    delta += 2 pi (f - f_ref) T

where delta is the phase the loop has added so far in this superframe (and pi (f - f_ref)
T the mean of the ramp inside the millisecond). What this leaves out is the small loss of
a sum whose phase turns by (f - f_ref) T during the millisecond: 0.4 % at 50 Hz, during
the pull-in, nothing once locked. The DLL, with its 2 Hz bandwidth, corrects the code
once per superframe from the mean of the 50 discriminator values. correlate_block is
written so that numpy and torch can both run it: on a GPU (tracking_gpu.py) it does all
channels and frames at once.

Gaps: coasting
--------------
Live, a superframe can be dropped when the computer is too slow. Its samples are lost,
but how many is known exactly. So a channel does not start again: it "coasts" through
the gap, moving its carrier phase and its code phase on by the missing samples at its
current frequencies, and keeps its loops, its lock and its IQ history. What it cannot
know is how the Doppler changed meanwhile (about 1 Hz per second at most): the phase
is then a little off, which the PLL removes within milliseconds (should it end up 180
degrees off, the two clusters simply swap places). Only a gap longer than MAX_COAST_S,
or a jump backwards, starts every channel again.

The data bits (50 bit/s) change only at the start of a code period. The integration here
runs over the receiver's own 1 ms frames, not over code periods. So when a bit changes,
one prompt sums part of the old and part of the new bit, and lands between the two
clusters (about 1 frame in 40). These points show where the bit edges are.

History: one subframe, in signal time
-------------------------------------
Every channel keeps the prompt vectors of the last HISTORY_MS = 6 s: one GPS navigation
subframe (300 data bits of 20 ms). The ring buffer is indexed by the signal's own
millisecond: entry p holds the millisecond with t mod 6 s = p ms. So the picture can
draw the data bits as an oscilloscope sweep (bitmap.py) without reordering: entry p is
column p, and the newest entry is where the sweep's cursor is. The IQ window and the
tracked Doppler use only the last second of it.

Tracked Doppler
---------------
The PLL's frequency (its integrator, without the fast phase corrections) is the carrier
Doppler to a fraction of a Hz. Averaged over the locked milliseconds of the last
second (LAST_SECOND_MS) it is the "tracked Doppler", reported next to the coarse 100 Hz
bin of the acquisition.

Precision
---------
All per-sample arrays are float32 / complex64 like the rest of the signal path. The
loop state is a handful of float64 numbers per channel: the PLL changes the frequency by
fractions of a mHz per millisecond, below the resolution of a float32 at 7 kHz. The
oscillator phase is wrapped to [0, 2 pi) every superframe, so it stays exact for hours.
"""

import numpy as np
from numpy.typing import NDArray

from .gps_ca_code import CHIP_RATE_HZ, CODE_LENGTH, gps_ca_chips

CODE_PER_CARRIER = 1.0 / 1540.0  # chip rate / carrier frequency: 1.023 MHz / 1575.42 MHz
FLL_PULL_IN_MS = 50              # first 50 ms after the latch: FLL, then the PLL
FLL_GAIN = 0.06                  # FLL: 4 * B * T with B = 15 Hz noise bandwidth
PLL_BANDWIDTH_HZ = 15.0          # Costas PLL noise bandwidth (10 Hz lost weak satellites)
PLL_DAMPING = 0.707              # PLL damping ratio (the usual choice)
DLL_GAIN = 0.008                 # DLL: 4 * B * T with B = 2 Hz, per millisecond
LOCK_AVERAGE = 1.0 / 20.0        # lock indicator: running average over ~20 ms
LOCK_ON = 0.6                    # locked when the indicator exceeds this ...
LOCK_MIN_PLL_MS = 20             # ... after at least 20 ms in the PLL
LOCK_OFF = 0.3                   # lost when it stays below this ...
LOCK_LOST_MS = 200               # ... for 200 ms
GIVE_UP_MS = 500                 # not locked 500 ms after the latch: start again
CODE_DISAGREE_CHIPS = 1.0        # acquisition and tracking disagree by more than a chip ...
CODE_DISAGREE_SUPERFRAMES = 2    # ... in two superframes in a row: latch again
MAX_COAST_S = 1.0                # a gap (dropped superframes) up to 1 s is coasted through
HISTORY_MS = 6000                # prompts kept: one GPS subframe (300 bits x 20 ms) = 6 s
LAST_SECOND_MS = 1000            # the IQ window and the tracked Doppler use the last second
CODE_COPIES = 4                  # chip_table: the code four times in a row (see there)


def chip_table(prns: list[int]) -> NDArray[np.complex64]:
    """The +-1 chips of every PRN, four code periods in a row: [prns, 4 * 1023] complex64.

    A replica sample is chips[floor(position)], with the position in chips. Starting the
    positions one code period in (1023 .. 2046) and running at most one more code period
    (2049 samples of half a chip) keeps every position inside the table, so the lookup
    needs no modulo. Complex (imaginary part 0) because numpy and torch then both multiply
    and sum it with the complex samples in one einsum.
    """
    chips = np.stack([gps_ca_chips(prn) for prn in prns])
    return np.tile(chips, CODE_COPIES).astype(np.complex64)


def correlate_block(block, start_phase, phase_step, code_start, code_step, chips, t, t_ext,
                    xp=np):
    """Early, prompt and late sums of every frame of a superframe, for several channels,
    against each channel's reference oscillator and code. No loop state: this is the
    heavy, parallel part of tracking.

    block:       [frames, n]        complex64 samples
    start_phase: [channels, frames] float32 carrier phase at each frame's sample 0 [rad]
    phase_step:  [channels]         float32 carrier phase per sample [rad]
    code_start:  [channels, frames] float32 code position at each frame's sample 0,
                                    in chips, 1023 <= ... < 2046 (see chip_table)
    code_step:   [channels]         float32 chips per sample
    chips:       [channels, 4092]   complex64 chip_table rows of these channels
    t, t_ext:    [n], [n + 2]       float32 sample numbers 0 .. n-1 and -1 .. n
    returns:     early, prompt, late, each [channels, frames] complex64

    Written with calls that numpy and torch have under the same name (like
    SuperframeImage.paint_stripes), so the GPU runs the very same code (tracking_gpu.py).
    """
    channels = start_phase.shape[0]
    # 1. Carrier wipe-off, every frame of every channel: [channels, frames, n].
    psi = start_phase[:, :, None] + phase_step[:, None, None] * t
    baseband = block * unit_phasor(-psi, xp)
    # 2. Code replica, one sample longer on each side: [channels, frames, n + 2]. The
    # positions are positive, so cutting off the fraction is the floor.
    position = code_start[:, :, None] + code_step[:, None, None] * t_ext
    index = position.long() if xp is not np else position.astype(np.int32)
    row = (xp.arange(channels) * chips.shape[1])[:, None, None]
    if xp is not np:
        row = row.to(index.device)
    replica = chips.reshape(-1)[index + row]
    # 3. Shifted by one sample (half a chip) the replica is early or late.
    early = xp.einsum("cfn,cfn->cf", baseband, replica[:, :, 2:])
    prompt = xp.einsum("cfn,cfn->cf", baseband, replica[:, :, 1:-1])
    late = xp.einsum("cfn,cfn->cf", baseband, replica[:, :, :-2])
    return early, prompt, late


def unit_phasor(angle, xp=np):
    """exp(j angle) as complex64, from cos and sin: numpy's complex exp is four times
    slower (it also computes exp of the real part, here always 0)."""
    if xp is not np:
        return xp.complex(xp.cos(angle), xp.sin(angle))
    phasor = np.empty(angle.shape, np.complex64)
    np.cos(angle, out=phasor.real)
    np.sin(angle, out=phasor.imag)
    return phasor


class Tracker:
    """One tracking channel per PRN; latches onto detected satellites by itself."""

    def __init__(self, prns: list[int], sample_rate_hz: float, samples_per_frame: int,
                 intermediate_freq_hz: float = 0.0, gpu=None):
        """gpu: a GpuBlockCorrelator (tracking_gpu.py) that runs correlate_block on a GPU,
        or None for numpy. Any GPU error falls back to numpy for the rest of the run."""
        self.prns = list(prns)
        self.sample_rate_hz = sample_rate_hz
        self.n = samples_per_frame
        self.frame_s = samples_per_frame / sample_rate_hz            # T = 1 ms
        self.intermediate_freq_hz = intermediate_freq_hz
        self.samples_per_chip = sample_rate_hz / CHIP_RATE_HZ
        self.gpu = gpu
        self.chips = chip_table(self.prns)                            # [channels, 4092]
        self.t = np.arange(samples_per_frame, dtype=np.float32)          # n = 0 .. 2047
        self.t_ext = np.arange(-1, samples_per_frame + 1, dtype=np.float32)  # -1 .. 2048
        # 2nd-order PLL: natural frequency from the noise bandwidth, wn = B / 0.53.
        self.pll_wn = PLL_BANDWIDTH_HZ / 0.53

        count = len(self.prns)
        self.active = np.zeros(count, bool)              # channel is tracking
        self.locked = np.zeros(count, bool)              # PLL lock (with hysteresis)
        self.theta = np.zeros(count)                     # carrier NCO phase [rad]
        self.freq_hz = np.zeros(count)                   # carrier NCO frequency (incl. IF)
        self.pll_int = np.zeros(count)                   # PLL integrator [rad/s]
        self.code_phase = np.zeros(count)                # chip number at sample 0 of a frame
        self.ms_since_latch = np.zeros(count, int)
        self.low_ms = np.zeros(count, int)               # ms with the indicator below LOCK_OFF
        self.lock_dot = np.zeros(count)                  # running average of I^2 - Q^2
        self.lock_power = np.zeros(count)                # running average of I^2 + Q^2
        self.previous = np.zeros(count, complex)         # last prompt (for the FLL) ...
        self.has_previous = np.zeros(count, bool)        # ... if there is one (not after a gap)
        self.disagree = np.zeros(count, int)             # superframes with code disagreement
        # The last 6 s (one subframe), for the IQ view, the data-bit sweep and the
        # tracked Doppler (a ring buffer).
        self.prompts = np.zeros((count, HISTORY_MS), np.complex64)
        self.doppler_history = np.zeros((count, HISTORY_MS))
        self.valid = np.zeros((count, HISTORY_MS), bool)   # entry belongs to the current latch
        self.locked_history = np.zeros((count, HISTORY_MS), bool)
        self.ms = 0                                        # frames processed so far
        self.last_index = None                             # superframe index of the last call

    # --- the public part ---------------------------------------------------------------

    def track(self, index: int, block: NDArray[np.complex64],
              peaks: dict) -> dict[int, float | None]:
        """Follow every satellite through one superframe.

        index:   superframe number; a jump means superframes were dropped (live): up to
                 MAX_COAST_S the channels coast through the gap, beyond it they start again
        block:   [frames, n] the superframe's samples (complex64), one row per 1 ms
        peaks:   {prn: Peak} from acquisition of the same block (correlator.acquire)
        returns: {prn: tracked Doppler [Hz] or None}: the PLL's frequency averaged over the
                 locked milliseconds of the last second; None while not locked
        """
        if self.last_index is not None and index != self.last_index + 1:
            missing_frames = (index - self.last_index - 1) * block.shape[0]
            if 0 < missing_frames * self.frame_s <= MAX_COAST_S:
                self._coast(missing_frames)
            else:
                self._stop(np.flatnonzero(self.active))   # too long, or backwards: start over
        self.last_index = index
        first_sample = index * block.shape[0] * self.n
        self.ms = index * block.shape[0]       # the signal's millisecond: ring position

        self._check_code_agreement(peaks)
        for channel, prn in enumerate(self.prns):
            peak = peaks.get(prn)
            if not self.active[channel] and peak is not None and peak.detected:
                self._latch(channel, peak, first_sample)

        channels = np.flatnonzero(self.active)
        if channels.size == 0:
            self._skip_history(block.shape[0])
        else:
            early, prompt, late = self._correlate(block, channels)
            self._run_loops(channels, early, prompt, late)

        return {prn: self._tracked_doppler(channel) for channel, prn in enumerate(self.prns)}

    def history(self) -> tuple[NDArray[np.complex64], NDArray[np.bool_], int]:
        """The prompt vectors of the last subframe (6 s), for the IQ windows and the data-
        bit sweep of the picture: (prompts [prns, 6000] complex64, valid [prns, 6000]
        bool, ms). PRNs in listed order; entry p is the signal millisecond t with
        t mod 6000 = p; `ms` is the next millisecond to come, so the newest entry is
        (ms - 1) mod 6000. valid marks the entries since the channel's latch."""
        return self.prompts, self.valid, self.ms

    def _last_second(self) -> NDArray[np.int64]:
        """Ring positions of the last second, oldest first."""
        return (self.ms - LAST_SECOND_MS + np.arange(LAST_SECOND_MS)) % HISTORY_MS

    # --- channel life cycle ------------------------------------------------------------

    def _chips_per_sample(self, freq_hz):
        """Code rate in chips per sample: 1.023 MHz plus the code Doppler (carrier Doppler
        / 1540; carrier aiding)."""
        return (CHIP_RATE_HZ + (freq_hz - self.intermediate_freq_hz) * CODE_PER_CARRIER) \
            / self.sample_rate_hz

    def _latch(self, channel: int, peak, first_sample: int) -> None:
        """Start a channel at the acquired Doppler and code phase."""
        freq_hz = peak.doppler_hz + self.intermediate_freq_hz
        self.active[channel] = True
        self.locked[channel] = False
        self.freq_hz[channel] = freq_hz
        self.pll_int[channel] = 2 * np.pi * freq_hz
        # The phase an oscillator at freq_hz has after running since sample 0. With whole
        # Hz and a whole sample rate this is exact: (f * n mod fs) / fs turns.
        turns = (round(freq_hz) * first_sample) % round(self.sample_rate_hz)
        self.theta[channel] = 2 * np.pi * turns / round(self.sample_rate_hz)
        # The code starts (chip 0) at sample `sample_index` of the frame, so at sample 0
        # the replica is at chip -sample_index / samples_per_chip.
        self.code_phase[channel] = (-peak.sample_index / self.samples_per_chip) % CODE_LENGTH
        self.ms_since_latch[channel] = 0
        self.has_previous[channel] = False
        self.low_ms[channel] = 0
        self.lock_dot[channel] = self.lock_power[channel] = 0.0
        self.disagree[channel] = 0
        self.valid[channel] = False                      # the IQ view starts afresh

    def _coast(self, missing_frames: int) -> None:
        """Carry every channel over a gap of `missing_frames` lost milliseconds: advance
        carrier and code phase as if the signal had been tracked meanwhile."""
        missing_samples = missing_frames * self.n
        channels = np.flatnonzero(self.active)
        freq_hz = self.freq_hz[channels]
        self.theta[channels] = (self.theta[channels] + 2 * np.pi * freq_hz * missing_samples
                                / self.sample_rate_hz) % (2 * np.pi)
        self.code_phase[channels] = ((self.code_phase[channels] + missing_samples
                                      * self._chips_per_sample(freq_hz)) % CODE_LENGTH)
        # The prompt before the gap says nothing about the phase after it: the FLL waits
        # for a new one.
        self.has_previous[channels] = False
        # The IQ history keeps real time: the lost milliseconds are empty entries, so the
        # window still shows the last second.
        self._skip_history(missing_frames)

    def _skip_history(self, frames: int) -> None:
        """Milliseconds without prompts (no channel running, or a gap): empty entries."""
        for _ in range(min(frames, HISTORY_MS)):
            self.valid[:, self.ms % HISTORY_MS] = False
            self.ms += 1
        self.ms += max(0, frames - HISTORY_MS)

    def _stop(self, channels) -> None:
        """Stop channels (lost, given up, or not continuous); they latch again when
        acquisition detects them."""
        self.active[channels] = False
        self.locked[channels] = False
        self.valid[channels] = False

    def _check_code_agreement(self, peaks: dict) -> None:
        """A channel that follows the wrong code phase (e.g. it slipped onto a side peak)
        disagrees with acquisition. After CODE_DISAGREE_SUPERFRAMES in a row: stop it,
        so it latches again on the acquired position."""
        for channel, prn in enumerate(self.prns):
            peak = peaks.get(prn)
            if not self.active[channel] or peak is None or not peak.detected:
                continue
            # Where chip 0 is in the frame, in samples, according to the tracker.
            tracked = (-self.code_phase[channel] * self.samples_per_chip) % self.n
            difference = abs(tracked - peak.sample_index)
            difference = min(difference, self.n - difference) / self.samples_per_chip
            self.disagree[channel] = (self.disagree[channel] + 1
                                      if difference > CODE_DISAGREE_CHIPS else 0)
            if self.disagree[channel] >= CODE_DISAGREE_SUPERFRAMES:
                self._stop([channel])

    def _tracked_doppler(self, channel: int) -> float | None:
        if not self.locked[channel]:
            return None
        last = self._last_second()
        use = self.valid[channel, last] & self.locked_history[channel, last]
        return float(self.doppler_history[channel, last][use].mean()) if use.any() else None

    # --- one superframe ----------------------------------------------------------------

    def _correlate(self, block, channels):
        """correlate_block for the running channels, against their reference oscillator
        and code: the state at the start of the superframe, running on unchanged. The
        reference values are computed in float64 and wrapped, then handed over as float32.
        returns: early, prompt, late, each [channels, frames] complex64 (numpy)"""
        frames = block.shape[0]
        k = np.arange(frames)
        freq_hz = self.freq_hz[channels]
        start_phase = (self.theta[channels][:, None]
                       + 2 * np.pi * freq_hz[:, None] * self.n * k / self.sample_rate_hz
                       ) % (2 * np.pi)
        phase_step = 2 * np.pi * freq_hz / self.sample_rate_hz
        code_step = self._chips_per_sample(freq_hz)
        code_start = ((self.code_phase[channels][:, None] + code_step[:, None] * self.n * k)
                      % CODE_LENGTH + CODE_LENGTH)
        reference = (start_phase.astype(np.float32), phase_step.astype(np.float32),
                     code_start.astype(np.float32), code_step.astype(np.float32))
        if self.gpu is not None:
            try:
                return self.gpu.correlate(block, channels, *reference)
            except Exception as error:     # whatever the GPU does, tracking goes on
                print(f"Tracking  : GPU failed ({type(error).__name__}: {error}); "
                      f"continuing on the CPU", flush=True)
                self.gpu = None
        # On the CPU one channel at a time: its [frames, n] arrays (0.8 MB each) stay in
        # the cache; all channels at once would not (measured 28 vs 13 ms for 13 channels).
        sums = [correlate_block(block, *(part[c:c + 1] for part in reference),
                                self.chips[channels[c:c + 1]], self.t, self.t_ext)
                for c in range(channels.size)]
        return tuple(np.concatenate([one[j] for one in sums]) for j in range(3))

    def _run_loops(self, channels, early, prompt, late) -> None:
        """Walk the loops through the superframe's prompts, millisecond by millisecond, all
        running channels at once; then move carrier and code on to the next superframe."""
        frames = prompt.shape[1]
        t = self.frame_s
        wn, zeta = self.pll_wn, PLL_DAMPING
        f_ref = self.freq_hz[channels].copy()            # the reference of correlate_block
        freq, pll_int = f_ref.copy(), self.pll_int[channels]
        previous, has_previous = self.previous[channels], self.has_previous[channels]
        since, low, locked = self.ms_since_latch[channels], self.low_ms[channels], \
            self.locked[channels]
        dot_avg, power_avg = self.lock_dot[channels], self.lock_power[channels]
        delta = np.zeros(channels.size)                  # phase the loop added so far [rad]

        for k in range(frames):                          # one deliberate loop: 1 ms
            position = self.ms % HISTORY_MS
            self.ms += 1
            self.valid[:, position] = False
            # The loop's own frequency differs from the reference by freq - f_ref: turn the
            # reference prompt by the phase that difference has built up (see the module
            # docstring), so p is the prompt of the loop's oscillator.
            offset = 2 * np.pi * (freq - f_ref) * t
            p = prompt[:, k] * np.exp(-1j * (delta + offset / 2))
            delta += offset
            i, q = p.real, p.imag

            # FLL first ...
            cross = previous.real * q - previous.imag * i
            dot = previous.real * i + previous.imag * q
            # atan(cross / dot), written so that dot = 0 is no problem; ignores bit flips.
            freq_error = np.arctan2(cross * np.sign(dot), np.abs(dot)) / (2 * np.pi * t)
            in_fll = since < FLL_PULL_IN_MS
            freq = np.where(in_fll & has_previous, freq + FLL_GAIN * freq_error, freq)
            # ... then the Costas PLL; at the switch its integrator takes the FLL's frequency.
            starting = since == FLL_PULL_IN_MS
            pll_int = np.where(starting, 2 * np.pi * freq, pll_int)
            phase_error = np.arctan2(q * np.sign(i), np.abs(i))           # atan(Q / I)
            pll = ~in_fll
            pll_int = np.where(pll, pll_int + wn * wn * t * phase_error, pll_int)
            freq = np.where(pll, (pll_int + 2 * zeta * wn * phase_error) / (2 * np.pi), freq)

            # Lock indicator (only in the PLL), with hysteresis.
            dot_avg = np.where(starting, 0.0, dot_avg)
            power_avg = np.where(starting, 0.0, power_avg)
            dot_avg = np.where(pll, dot_avg + LOCK_AVERAGE * (i * i - q * q - dot_avg), dot_avg)
            power_avg = np.where(pll, power_avg + LOCK_AVERAGE * (i * i + q * q - power_avg),
                                 power_avg)
            indicator = dot_avg / np.maximum(power_avg, 1e-30)
            locked = locked | (pll & (since - FLL_PULL_IN_MS >= LOCK_MIN_PLL_MS)
                               & (indicator > LOCK_ON))
            low = np.where(locked & (indicator < LOCK_OFF), low + 1, 0)

            # Remember this millisecond: the prompt for the IQ view and the next FLL step,
            # the PLL's frequency (without the fast phase term) for the tracked Doppler.
            self.prompts[channels, position] = p
            self.doppler_history[channels, position] = (pll_int / (2 * np.pi)
                                                        - self.intermediate_freq_hz)
            self.locked_history[channels, position] = locked
            self.valid[channels, position] = True
            previous, has_previous, since = p, np.ones(channels.size, bool), since + 1

        # DLL, once per superframe: the mean code error of the 50 milliseconds, with the
        # gain that DLL_GAIN per millisecond adds up to over them.
        early_abs, late_abs = np.abs(early).astype(float), np.abs(late).astype(float)
        code_error = 0.5 * (early_abs - late_abs) / np.maximum(early_abs + late_abs, 1e-30)
        block_gain = 1 - (1 - DLL_GAIN) ** frames
        samples = frames * self.n
        self.code_phase[channels] = ((self.code_phase[channels]
                                      + samples * self._chips_per_sample(f_ref)
                                      + block_gain * code_error.mean(axis=1)) % CODE_LENGTH)
        # The carrier: the reference ran on at f_ref; the loop added delta on top.
        self.theta[channels] = (self.theta[channels]
                                + 2 * np.pi * f_ref * samples / self.sample_rate_hz
                                + delta) % (2 * np.pi)
        self.freq_hz[channels], self.pll_int[channels] = freq, pll_int
        self.previous[channels], self.has_previous[channels] = previous, has_previous
        self.ms_since_latch[channels], self.low_ms[channels] = since, low
        self.locked[channels] = locked
        self.lock_dot[channels], self.lock_power[channels] = dot_avg, power_avg

        # Lost (indicator low for too long) or never locked: stop, latch again later.
        lost = locked & (low >= LOCK_LOST_MS)
        gave_up = ~locked & (since >= GIVE_UP_MS)
        self._stop(channels[lost | gave_up])
