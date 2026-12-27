#!/usr/bin/env python3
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
# Tests: tracking channels on a synthetic satellite with data bits: lock, tracked
# Doppler, code phase, data bits, re-latching and single precision.

"""Tracking a synthetic satellite whose code phase, Doppler and data bits we know."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnss_acq.correlator import Peak  # noqa: E402
from gnss_acq.gps_ca_code import CHIP_RATE_HZ, CODE_LENGTH, gps_ca_chips  # noqa: E402
from gnss_acq.tracking import (CODE_PER_CARRIER, Tracker, chip_table,  # noqa: E402
                               correlate_block)

FS = 2.048e6
N = 2048                      # samples per 1 ms frame
FRAMES = 50                   # 50 ms superframes
PRN = 7
DOPPLER_HZ = 1237.0           # 37 Hz away from the 1200 Hz bin acquisition would report
DELAY_SAMPLES = 600.3         # where chip 0 starts at t = 0 (not on a whole sample)
AMPLITUDE = 0.1               # ~43 dB-Hz with unit noise, like test_correlator.py
DURATION_MS = 500
SAMPLES_PER_CHIP = FS / CHIP_RATE_HZ


def code_position(n):
    """Chip position of the received code at sample n (fractional, not wrapped). The code
    runs a little faster than 1.023 MHz: code Doppler = carrier Doppler / 1540."""
    code_rate = CHIP_RATE_HZ + DOPPLER_HZ * CODE_PER_CARRIER
    return (n - DELAY_SAMPLES) * code_rate / FS


def make_signal(seed=3, duration_ms=DURATION_MS, noise=True, first_ms=0):
    """[duration_ms, N] complex64: PRN 7 with Doppler, code Doppler and 50 bit/s data bits
    (they change at code-period starts, every 20 code periods), plus unit noise, from
    signal time first_ms on (the same satellite signal whatever piece is asked for).
    returns: (frames, bits per frame [duration_ms], True where a bit edge is in the frame)"""
    rng = np.random.default_rng(seed)
    bits = rng.choice([-1, 1], size=1000)                        # 20 s of data bits
    n = first_ms * N + np.arange(duration_ms * N)
    position = code_position(n)
    chips = gps_ca_chips(PRN)[np.floor(position).astype(np.int64) % CODE_LENGTH]
    bit_number = np.floor(position / (20 * CODE_LENGTH)).astype(np.int64)
    data = bits[bit_number % bits.size]
    carrier = np.exp(1j * (2 * np.pi * DOPPLER_HZ * n / FS + 0.7))
    signal = AMPLITUDE * data * chips * carrier
    if noise:
        signal = signal + (rng.standard_normal(n.size)
                           + 1j * rng.standard_normal(n.size)) / np.sqrt(2)
    frame_data = data.reshape(duration_ms, N)
    edge = frame_data.min(axis=1) != frame_data.max(axis=1)
    return signal.astype(np.complex64).reshape(duration_ms, N), frame_data[:, -1], edge


def acquired(sample_index=round(DELAY_SAMPLES), detected=True):
    """What acquisition would report: the 1200 Hz bin and the peak's sample."""
    return {PRN: Peak(doppler_hz=1200.0, code_phase_chips=sample_index / SAMPLES_PER_CHIP,
                      metric=5.0, detected=detected, bin_index=0,
                      sample_index=sample_index, snr_db=10.0)}


def run(tracker, frames, first_index=0, peaks=None):
    """Feed [k * 50, N] frames as consecutive superframes; returns the tracked Dopplers."""
    results = []
    for k in range(len(frames) // FRAMES):
        block = frames[k * FRAMES:(k + 1) * FRAMES]
        results.append(tracker.track(first_index + k, block, peaks or acquired())[PRN])
    return results


@pytest.fixture(scope="module")
def signal():
    return make_signal()


@pytest.fixture(scope="module")
def tracked(signal):
    """A tracker that has followed the satellite for 500 ms (ten superframes)."""
    tracker = Tracker([PRN], FS, N)
    return tracker, run(tracker, signal[0])


def test_tracking_locks_and_measures_doppler(tracked):
    """Latched 37 Hz off at the 1200 Hz bin, the FLL and PLL lock within 200 ms (from
    the fourth superframe on there is a tracked Doppler), and the tracked Doppler is
    within 1 Hz of the truth."""
    _, results = tracked
    assert results[0] is None or abs(results[0] - DOPPLER_HZ) < 5
    assert all(value is not None for value in results[3:])
    assert abs(results[-1] - DOPPLER_HZ) < 1.0


def test_code_phase_error_below_a_tenth_chip(tracked):
    """The DLL follows the code, including its code Doppler (0.8 chips/s here)."""
    tracker, _ = tracked
    true = code_position(DURATION_MS * N) % CODE_LENGTH          # at the next frame's start
    error = abs(tracker.code_phase[0] - true)
    assert min(error, CODE_LENGTH - error) < 0.1


def test_prompt_signs_follow_the_bits(signal, tracked):
    """Once locked, the prompt vectors lie on the I axis and their sign is the data bit
    (up to one sign for all: the Costas loop cannot know which cluster is +1). Frames
    with a bit edge inside are left out: they sum half of each bit."""
    tracker, _ = tracked
    _, bits, edge = signal
    prompts = tracker.prompts[0][:DURATION_MS]                   # in time order (< 1000 ms)
    last = slice(DURATION_MS - 250, DURATION_MS)                 # the last 250 ms
    keep = ~edge[last]
    signs = np.sign(prompts[last].real[keep]) * bits[last][keep]
    assert abs(signs.mean()) == 1.0                              # all agree with one sign
    assert np.mean(np.abs(prompts[last].imag[keep])) < 0.3 * np.mean(np.abs(prompts[last].real[keep]))


def test_coasts_through_a_short_gap(signal):
    """Two dropped superframes (100 ms, live): the channel carries its carrier and code
    phase over the gap instead of starting again. It stays locked, keeps its IQ history
    (the lost milliseconds are empty), and the code and Doppler stay right."""
    tracker = Tracker([PRN], FS, N)
    frames, bits, edge = signal
    run(tracker, frames[:5 * FRAMES])                            # superframes 0..4
    assert tracker.locked[0]
    for index in (7, 8, 9):                                      # 5 and 6 are missing
        tracked = tracker.track(index, frames[index * FRAMES:(index + 1) * FRAMES],
                                acquired())[PRN]
        assert tracked is not None and abs(tracked - DOPPLER_HZ) < 1.0
    assert tracker.ms_since_latch[0] == 8 * FRAMES               # the same channel
    assert tracker.history()[1][0].sum() == 8 * FRAMES           # 100 ms empty in between
    true = code_position(DURATION_MS * N) % CODE_LENGTH
    error = abs(tracker.code_phase[0] - true)
    assert min(error, CODE_LENGTH - error) < 0.1
    # The data bits are still there after the gap (the sign may have swapped).
    after = slice(8 * FRAMES, DURATION_MS)
    keep = ~edge[after]
    signs = np.sign(tracker.prompts[0][after].real[keep]) * bits[after][keep]
    assert abs(signs.mean()) == 1.0


def test_history_is_one_subframe_in_signal_time(signal):
    """The tracker keeps 6 s of prompts (one GPS subframe), filed by the signal's own
    millisecond: entry p belongs to the millisecond t with t mod 6000 = p. Time is moved
    on here by gaps of one second (coasted through, no samples needed) until the sweep has
    wrapped around; the first superframes' entries are then gone, and the tracked Doppler
    and the IQ window only look at the last second."""
    tracker = Tracker([PRN], FS, N)
    frames = signal[0]
    run(tracker, frames[:4 * FRAMES])                            # 0 .. 199 ms
    prompts, valid, ms = tracker.history()
    assert prompts.shape == (1, 6000) and ms == 200
    assert valid[0, :200].all() and not valid[0, 200:].any()
    # Superframes 24, 44, ... 124: 1 s apart; the 950 ms between them are coasted.
    for index in range(24, 125, 20):
        block = make_signal(seed=index, duration_ms=FRAMES, first_ms=index * FRAMES)[0]
        tracked = tracker.track(index, block, acquired(detected=False))[PRN]
    # (each second only 50 ms of signal follow a coasted gap: the loop is still settling)
    prompts, valid, ms = tracker.history()
    assert ms == 125 * FRAMES                                    # 6250 ms of signal
    assert tracker.ms_since_latch[0] == 10 * FRAMES              # the same channel
    # Valid: the 50 ms of each of the six last superframes, at t mod 6000.
    expected = np.zeros(6000, bool)
    for index in range(24, 125, 20):
        expected[np.arange(index * FRAMES, (index + 1) * FRAMES) % 6000] = True
    assert np.array_equal(valid[0], expected)                    # 0 .. 199 ms: gone
    # The last second holds only the newest superframe (6200 .. 6249 ms).
    last = (ms - 1000 + np.arange(1000)) % 6000
    assert valid[0, last].sum() == FRAMES
    assert tracked is not None and abs(tracked - DOPPLER_HZ) < 5.0


def test_restarts_after_a_long_gap(signal):
    """A gap longer than a second (or a jump backwards): the channel starts again, with a
    fresh IQ history."""
    tracker = Tracker([PRN], FS, N)
    frames = signal[0]
    run(tracker, frames[:5 * FRAMES])                            # superframes 0..4
    tracker.track(40, frames[5 * FRAMES:6 * FRAMES], acquired())  # 35 missing = 1.75 s
    assert tracker.ms_since_latch[0] == FRAMES
    assert tracker.history()[1][0].sum() == FRAMES


def test_lost_satellite_unlocks(signal):
    """When the satellite disappears (noise only, acquisition no longer detects it), the
    lock indicator drops and the channel stops within a second: no tracked Doppler. (On
    noise the indicator's 20 ms average still rises above LOCK_OFF every ~160 ms, which
    restarts the 200 ms count; here it took 550 ms.)"""
    tracker = Tracker([PRN], FS, N)
    assert run(tracker, signal[0][:6 * FRAMES])[-1] is not None
    rng = np.random.default_rng(9)
    noise = ((rng.standard_normal((20 * FRAMES, N)) + 1j * rng.standard_normal((20 * FRAMES, N)))
             / np.sqrt(2)).astype(np.complex64)
    results = run(tracker, noise, first_index=6, peaks=acquired(detected=False))
    assert results[-1] is None and not tracker.active[0]


def test_relatch_on_code_disagreement(signal):
    """If acquisition sees the satellite at another code phase in two superframes in a
    row, the channel latches again there."""
    tracker = Tracker([PRN], FS, N)
    frames = signal[0]
    run(tracker, frames[:4 * FRAMES])
    elsewhere = acquired(sample_index=1500)
    tracker.track(4, frames[4 * FRAMES:5 * FRAMES], elsewhere)  # first disagreement
    assert tracker.ms_since_latch[0] == 5 * FRAMES               # still the old channel
    tracker.track(5, frames[5 * FRAMES:6 * FRAMES], elsewhere)  # second: latch again
    assert tracker.ms_since_latch[0] == FRAMES


def test_channels_restart_individually():
    """Each channel lives on its own: PRN 8 is not in the signal, but acquisition claims to
    see it (a false detection), so its channel latches onto noise, never locks and gives up
    and latches again. Meanwhile PRN 7's channel runs on undisturbed."""
    tracker = Tracker([PRN, 8], FS, N)
    peaks = {**acquired(), 8: Peak(doppler_hz=-500.0, code_phase_chips=100.0, metric=3.0,
                                   detected=True, bin_index=0, sample_index=200,
                                   snr_db=7.0)}
    frames = make_signal(duration_ms=600)[0]
    for index in range(600 // FRAMES):
        tracked = tracker.track(index, frames[index * FRAMES:(index + 1) * FRAMES], peaks)
    assert tracker.ms_since_latch[0] == 600                      # PRN 7: one channel, all along
    assert tracked[PRN] is not None and abs(tracked[PRN] - DOPPLER_HZ) < 1.0
    assert tracker.ms_since_latch[1] == 100                      # PRN 8: gave up at 500 ms,
    assert tracked[8] is None                                    #   latched again at 500 ms


def test_block_correlation_matches_direct_sum(signal):
    """correlate_block (all frames of a superframe at once, chip table without modulo)
    gives the textbook sums: per frame, sample by sample, carrier exp(-j psi) and the
    chip at floor(code position) mod 1023, half a chip early, on time and late. (The code
    positions are computed in float32 here too, so a sample right on a chip boundary
    falls on the same side.)"""
    frames = signal[0][:FRAMES]
    rng = np.random.default_rng(2)
    start_phase = rng.uniform(0, 2 * np.pi, (2, FRAMES)).astype(np.float32)
    phase_step = np.array([2 * np.pi * 1237 / FS, 2 * np.pi * -300 / FS], np.float32)
    code_start = rng.uniform(CODE_LENGTH, 2 * CODE_LENGTH, (2, FRAMES)).astype(np.float32)
    code_step = np.full(2, (CHIP_RATE_HZ + 1237 * CODE_PER_CARRIER) / FS, np.float32)
    chips = chip_table([PRN, 8])
    t, t_ext = np.arange(N, dtype=np.float32), np.arange(-1, N + 1, dtype=np.float32)
    sums = correlate_block(frames, start_phase, phase_step, code_start, code_step, chips,
                           t, t_ext)
    n = np.arange(N)
    for c, prn in enumerate([PRN, 8]):
        code = gps_ca_chips(prn)
        for f in (0, 17, FRAMES - 1):
            baseband = frames[f] * np.exp(-1j * (start_phase[c, f] + phase_step[c] * n))
            for shift, result in zip((1, 0, -1), sums):          # early, prompt, late
                position = code_start[c, f] + code_step[c] * (n + shift).astype(np.float32)
                replica = code[np.floor(position).astype(int) % CODE_LENGTH]
                assert np.isclose(result[c, f], np.sum(baseband * replica), rtol=1e-4,
                                  atol=1e-3 * np.sqrt(N))


def test_tracking_single_precision(signal, monkeypatch):
    """The per-sample arrays stay complex64 / float32 like the rest of the signal path
    (only the few loop numbers per channel are float64, by design)."""
    seen = []
    einsum = np.einsum

    def spy(subscripts, *operands, **kwargs):
        seen.extend(operand.dtype for operand in operands)
        return einsum(subscripts, *operands, **kwargs)

    monkeypatch.setattr(np, "einsum", spy)
    tracker = Tracker([PRN], FS, N)
    run(tracker, signal[0][:FRAMES])
    assert seen and set(seen) <= {np.dtype(np.complex64), np.dtype(np.float32)}
    assert tracker.history()[0].dtype == np.complex64


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
