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
# Tests: the real 250 ms sample recording that comes with gnss-acq (six satellites).

"""The sample recording: a real signal to check the code against, without an RTL-SDR.

recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8 is 250 ms (five 50 ms superframes) of GPS
L1, received with an RTL-SDR Blog V4 at 2.048 MS/s after a 10-minute warm-up. Six
satellites are in it. The other tests use a synthetic signal with one satellite; this one
shows that the same code finds real satellites, at the Doppler and code phase measured
when the sample was made.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnss_acq.config import ALL_GPS_PRNS, load_config  # noqa: E402
from gnss_acq.correlator import Correlator, search_all_prns  # noqa: E402
from gnss_acq.doppler_mixer import DopplerMixer  # noqa: E402
from gnss_acq.iq_file import IqFile  # noqa: E402
from gnss_acq.tracking import Tracker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "recording" / "data" / "gnss_2026-11-11_11-24-46-2048000Hz.cu8"
FS = 2.048e6                  # sample rate [Hz], as the file name says
N = 2048                      # samples per 1 ms code period
# What was measured when the sample was made: PRN -> (Doppler [Hz], code phase [chips]).
# The Doppler includes the stick's own frequency offset.
SATELLITES = {4: (-2900, 535.5), 7: (-2000, 918.1), 9: (-1100, 615.4),
              16: (-5700, 297.2), 21: (800, 944.1), 27: (-2100, 479.5)}


@pytest.fixture(scope="module")
def recording():
    return IqFile(str(SAMPLE), "cu8", FS)


def test_sample_is_250_ms_and_the_shipped_config_plays_it(recording):
    """1,024,000 bytes = 512,000 samples = five superframes of 50 ms; gnss_acq.conf points
    at it, so a fresh copy of the project runs without an RTL-SDR."""
    assert SAMPLE.stat().st_size == 1_024_000
    assert recording.duration_s == 0.25
    assert ROOT / load_config(str(ROOT / "gnss_acq.conf")).file == SAMPLE


def test_automatic_search_finds_the_six_satellites(recording):
    """prns = auto on the first 100 ms: exactly the six satellites pass 6 dB, each at its
    Doppler (within one 100 Hz bin) and code phase (within one chip)."""
    mixer = DopplerMixer(-7000, 7000, 100, FS, N)
    block = recording.read(0, 100 * N).reshape(100, N)
    results = search_all_prns(block, Correlator(mixer, ALL_GPS_PRNS, FS, N))
    found = {prn: peak for prn, snr, peak in results if snr >= 6.0}
    assert sorted(found) == sorted(SATELLITES)
    assert max(snr for prn, snr, _ in results if prn not in SATELLITES) < 4.0     # noise only
    for prn, (doppler_hz, code_phase_chips) in SATELLITES.items():
        assert abs(found[prn].doppler_hz - doppler_hz) <= 100
        assert abs(found[prn].code_phase_chips - code_phase_chips) <= 1.0


def test_every_superframe_detects_all_six(recording):
    """All five 50 ms superframes detect all six satellites, at a steady position."""
    mixer = DopplerMixer(-7000, 7000, 100, FS, N)
    correlator = Correlator(mixer, list(SATELLITES), FS, N)
    blocks = recording.superframes(recording.superframe_range(0.0, 0.0, 50 * N), 50, N)
    count = 0
    for _, _, block in blocks:
        _, peaks = correlator.acquire(block[0], threshold=2.5, keep_superframes=False)
        for prn, (doppler_hz, code_phase_chips) in SATELLITES.items():
            assert peaks[prn].detected
            assert abs(peaks[prn].doppler_hz - doppler_hz) <= 100
            assert abs(peaks[prn].code_phase_chips - code_phase_chips) <= 1.5
        count += 1
    assert count == 5


# Tracked Doppler [Hz] at the end of the sample (PLL frequency, last second averaged):
# measured when tracking was added; the coarse bins above are up to 51 Hz away.
TRACKED_DOPPLER_HZ = {4: -2924.1, 7: -2006.3, 9: -1140.7, 16: -5698.7, 21: 748.4,
                      27: -2134.9}


def test_tracking_locks_all_six(recording):
    """Every satellite gets a tracking channel in the first superframe; all six lock and
    report their tracked Doppler to within 3 Hz of the measured value."""
    mixer = DopplerMixer(-7000, 7000, 100, FS, N)
    correlator = Correlator(mixer, list(SATELLITES), FS, N)
    tracker = Tracker(list(SATELLITES), FS, N)
    for index, _, block in recording.superframes(
            recording.superframe_range(0.0, 0.0, 50 * N), 50, N):
        _, peaks = correlator.acquire(block[0], threshold=2.5, keep_superframes=False)
        tracked = tracker.track(index, block[0], peaks)
    for prn, doppler_hz in TRACKED_DOPPLER_HZ.items():
        assert tracked[prn] is not None and abs(tracked[prn] - doppler_hz) < 3.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
