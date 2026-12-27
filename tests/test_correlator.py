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
# Tests: acquisition of a synthetic satellite, single precision, pictures,
# PRN search, reading and config.

"""End-to-end check on a synthetic signal whose Doppler and code phase we know."""

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from matplotlib import colormaps
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnss_acq.bitmap import (BACKGROUND, DATA_LEVELS, DRAWING_COLOURS,  # noqa: E402
                             DUAL_LEVELS, GREEN, GRID, IQ_CELL, MAGENTA, MARKER, SNR_BAR_GAP,
                             SNR_BAR_WIDTH, SNR_DETECTED, SNR_LABEL_WIDTH, SNR_NOT_DETECTED,
                             SEPARATOR, SYNC, TEXT, WAVE, Receiver, SuperframeImage, bmp_size_bytes,
                             iq_half_width, make_palette, time_stamp_text)
from gnss_acq.navigation import Preamble  # noqa: E402
from gnss_acq.config import ALL_GPS_PRNS, load_config, parse_prn_list  # noqa: E402
from gnss_acq.correlator import Correlator, Peak, search_all_prns, snr_db_of  # noqa: E402
from gnss_acq.doppler_mixer import DopplerMixer  # noqa: E402
from gnss_acq.gps_ca_code import gps_ca_chips, sample_code  # noqa: E402
from gnss_acq.iq_file import IqFile, recording_start_utc  # noqa: E402

FS = 2.048e6
N = 2048                      # samples per 1 ms frame
FRAMES = 10
TRUE_PRN = 7
TRUE_DOPPLER_HZ = 1234.0
TRUE_DELAY_SAMPLES = 600      # = 299.7 chips (600 * 1.023 / 2.048)


def synthetic_block(seed=1, frames=FRAMES):
    """PRN 7, delayed and Doppler-shifted, buried in noise (SNR -20 dB per sample,
    roughly what a 43 dB-Hz satellite looks like at 2.048 MS/s)."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames * N) / FS
    code = np.tile(np.roll(sample_code(gps_ca_chips(TRUE_PRN), FS, N), TRUE_DELAY_SAMPLES), frames)
    signal = 0.1 * code * np.exp(2j * np.pi * TRUE_DOPPLER_HZ * t + 0.7j)
    noise = (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size)) / np.sqrt(2)
    return (signal + noise).astype(np.complex64).reshape(frames, N)


@pytest.fixture(scope="module")
def correlator():
    mixer = DopplerMixer(-6000, 6000, 50, FS, N)
    return Correlator(mixer, [7, 8], FS, N)


def test_finds_doppler_and_code_phase(correlator):
    superframe = correlator.superframes(synthetic_block())[TRUE_PRN]
    assert superframe.shape == (241, N)
    peak = correlator.find_peak(superframe, threshold=2.5)
    assert peak.detected
    assert abs(peak.doppler_hz - TRUE_DOPPLER_HZ) <= 50
    assert abs(peak.code_phase_chips - 300.0) <= 1.0
    assert peak.sample_index == TRUE_DELAY_SAMPLES
    assert correlator.mixer.doppler_hz[peak.bin_index] == peak.doppler_hz


def test_absent_prn_is_not_detected(correlator):
    superframe = correlator.superframes(synthetic_block())[8]
    assert not correlator.find_peak(superframe, threshold=2.5).detected


def test_acquire_matches_superframes_and_find_peak(correlator):
    """acquire() is superframes() + find_peak() in one call; without pictures it can skip
    returning the superframes."""
    block = synthetic_block()
    superframes, peaks = correlator.acquire(block, threshold=2.5)
    assert peaks[TRUE_PRN] == correlator.find_peak(superframes[TRUE_PRN], 2.5)
    assert peaks[TRUE_PRN].detected and not peaks[8].detected
    assert correlator.acquire(block, 2.5, keep_superframes=False)[0] is None


def test_superframe_beats_single_frame(correlator):
    """Summing 10 frames must give a clearer peak than a single frame."""
    block = synthetic_block()
    one_frame = correlator.find_peak(correlator.superframes(block[:1])[TRUE_PRN], 2.5)
    ten_frames = correlator.find_peak(correlator.superframes(block)[TRUE_PRN], 2.5)
    assert ten_frames.metric > one_frame.metric


def test_single_precision_throughout(correlator, tmp_path):
    """Every stage must stay complex64 / float32: one stray float64 would silently make
    the whole pipeline about 2.4x slower."""
    raw = tmp_path / "tiny.cs8"
    np.arange(-100, 100, dtype=np.int8).tofile(raw)
    assert IqFile(str(raw), "cs8", FS).read(0, 50).dtype == np.complex64
    assert IqFile(str(raw), "cu8", FS).read(0, 50).dtype == np.complex64
    block = synthetic_block()
    assert correlator.mixer.waveforms.dtype == np.complex64
    assert correlator.mixer.mix(block[0]).dtype == np.complex64
    assert all(c.dtype == np.complex64 for c in correlator.code_fft.values())
    assert all(s.dtype == np.float32 for s in correlator.superframes(block).values())


def test_superframe_image_order_orientation_and_size(tmp_path):
    """Stripes appear in the listed PRN order, the highest Doppler bin is the top row of
    each stripe, all stripes share one scale (the strongest spike of all PRNs), and the
    file is an 8-bit palette BMP of the expected size."""
    doppler_hz = np.arange(-6000, 6001, 100.0)                  # 121 bins
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    first = np.zeros((121, N), dtype=np.float32)
    first[-1, 5] = 1.0                                           # PRN 7: highest Doppler, sample 5
    second = np.zeros((121, N), dtype=np.float32)
    second[0, 50] = 0.5                                          # PRN 3: lowest Doppler, sample 50,
                                                                 #   half as strong as PRN 7
    path = tmp_path / "test.bmp"
    image.save({3: second, 7: first}, path, peaks={7: peak_at(120, 5, True),
                                                   3: peak_at(0, 50, False)})

    picture = Image.open(path)
    assert picture.mode == "P"
    assert picture.size == (image.shape[1], image.shape[0])
    assert path.stat().st_size == bmp_size_bytes(*image.shape)

    pixels = np.asarray(picture)
    brightest = DATA_LEVELS - 1
    stripe_7 = pixels[image.stripe_y[0]:image.stripe_y[0] + 121, image.data_x:image.data_x + N]
    stripe_3 = pixels[image.stripe_y[1]:image.stripe_y[1] + 121, image.data_x:image.data_x + N]
    assert list(zip(*np.nonzero(stripe_7 == brightest))) == [(0, 5)]
    # Global normalization: PRN 3's peak is half as bright, not its own "brightest".
    half = round(0.5 * brightest)
    assert list(zip(*np.nonzero(stripe_3 == half))) == [(120, 50)]
    assert not np.any(stripe_3 == brightest)

    # SNR bars on the right: green for the detected PRN 7, grey for PRN 3.
    bar_7 = pixels[image.stripe_y[0]:image.stripe_y[0] + 121, image.snr_x:]
    bar_3 = pixels[image.stripe_y[1]:image.stripe_y[1] + 121, image.snr_x:]
    assert np.any(bar_7 == SNR_DETECTED) and not np.any(bar_7 == SNR_NOT_DETECTED)
    assert np.any(bar_3 == SNR_NOT_DETECTED) and not np.any(bar_3 == SNR_DETECTED)


def test_recording_start_utc_from_the_file_name():
    """The UTC start time is read from the documented names (also with a sample
    counter after the time, and with a directory in front); names without a valid
    date and time give None."""
    utc = timezone.utc
    assert (recording_start_utc("recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8")
            == datetime(2026, 11, 11, 11, 24, 46, tzinfo=utc))
    assert (recording_start_utc("gnss_2026-11-20_14-34-30_7398604800-2048000Hz.cu8")
            == datetime(2026, 11, 20, 14, 34, 30, tzinfo=utc))
    assert (recording_start_utc("gnss_2026-11-20_14-34-30.cu8")
            == datetime(2026, 11, 20, 14, 34, 30, tzinfo=utc))
    for name in ("recording.cu8", "my_gnss_2026-11-20_14-34-30.cu8",
                 "gnss_2026-13-20_14-34-30-2048000Hz.cu8", "gnss_2026-11-20_14-34.cu8"):
        assert recording_start_utc(name) is None, name


def test_time_stamp_in_the_top_right_corner():
    """time_stamp_text gives the date and the time to 1/100 s in UTC (start + time in the
    signal, also across midnight). render(clock_text=...) draws it in text colour into
    the corner above the first IQ window and SNR bar, which is empty without it, and
    changes no other pixel."""
    start = datetime(2026, 11, 20, 23, 59, 59, tzinfo=timezone.utc)
    assert time_stamp_text(start, 0.25) == "2026-11-20\n23:59:59.25 UTC"
    assert time_stamp_text(start, 1.05) == "2026-11-21\n00:00:00.05 UTC"

    doppler_hz = np.arange(-7000, 7001, 100.0)
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    superframes = {7: np.ones((141, N), np.float32), 3: np.ones((141, N), np.float32)}
    plain = image.render([Receiver(superframes)])
    stamped = image.render([Receiver(superframes)], clock_text=time_stamp_text(start, 0.25))
    height, width = image.time_size
    corner = (slice(0, height), slice(image.iq_x, image.iq_x + width))
    assert (height, image.iq_x + width) == (image.stripe_y[0], image.shape[1])
    assert np.all(image.template[corner] == BACKGROUND)          # free in the template
    assert np.all(plain[corner] == BACKGROUND)
    assert np.count_nonzero(stamped[corner] == TEXT) > 200        # two lines of text
    outside = np.ones(plain.shape, dtype=bool)
    outside[corner] = False
    assert np.array_equal(plain[outside], stamped[outside])


def test_superframe_image_normalize_per_prn(tmp_path):
    """With normalize_per_prn = true every stripe has its own colour scale: the peak of
    the weaker PRN is as bright as the peak of the stronger one. (The default, one scale
    for all PRNs, is checked in the test above.) Logarithmic: each stripe runs from its
    own weakest to its own strongest value."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    brightest = DATA_LEVELS - 1
    for logarithmic in (False, True):
        image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, logarithmic=logarithmic,
                                normalize_per_prn=True)
        first = np.ones((121, N), dtype=np.float32)
        first[-1, 5] = 100.0                                     # PRN 7: strong
        second = np.ones((121, N), dtype=np.float32)
        second[0, 50] = 10.0                                     # PRN 3: ten times weaker
        second[1, 60] = 4.0
        pixels = image.render([Receiver({7: first, 3: second})])
        stripe_7 = pixels[image.stripe_y[0]:image.stripe_y[0] + 121, image.data_x:image.data_x + N]
        stripe_3 = pixels[image.stripe_y[1]:image.stripe_y[1] + 121, image.data_x:image.data_x + N]
        assert stripe_7[0, 5] == brightest
        assert stripe_3[120, 50] == brightest                    # its own strongest point
        # In between: 4 of 10 on the linear scale, log10(4) of log10(10) on the log scale.
        share = np.log10(4.0) if logarithmic else 0.4
        assert stripe_3[119, 60] == np.round(share * brightest)
        # The background (power 1) is the darkest value only on the log scale.
        assert stripe_3[60, 100] == (0 if logarithmic else np.round(0.1 * brightest))


def dot_levels(image, power_7, power_3, time_s, background=0.0):
    """Paint PRN 7 and PRN 3 with one dot each (of the given power, on `background`) at
    time_s -> the colour levels of (PRN 7's dot, PRN 3's dot, PRN 3's background)."""
    first = np.full((121, N), background, dtype=np.float32)
    first[-1, 5] = power_7
    second = np.full((121, N), background, dtype=np.float32)
    second[0, 50] = power_3
    pixels = image.render([Receiver({7: first, 3: second})], time_s=time_s)
    y7, y3 = image.stripe_y
    x0 = image.data_x
    return int(pixels[y7, x0 + 5]), int(pixels[y3 + 120, x0 + 50]), int(pixels[y3 + 60, x0 + 100])


def test_max_hold_keeps_the_colour_scale_for_one_second():
    """max_hold_s = 1: the colour scale ends at the strongest point of the last second of
    signal. A weaker superframe does not change the colours at once (no flicker), a
    stronger one does; after one second the old maximum is forgotten."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    full = DATA_LEVELS - 1                                  # of the 248 colour levels
    half, quarter, eighth = (round(full / k) for k in (2, 4, 8))

    # One scale for all PRNs: one held maximum.
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, max_hold_s=1.0)
    assert dot_levels(image, 1.0, 0.5, 0.00)[:2] == (full, half)
    assert dot_levels(image, 0.5, 0.25, 0.50)[:2] == (half, quarter)     # scale is held
    assert dot_levels(image, 0.5, 0.25, 0.95)[:2] == (half, quarter)     # ... for 1 s
    assert dot_levels(image, 0.5, 0.25, 1.00)[:2] == (full, half)        # t = 0 forgotten
    assert dot_levels(image, 2.0, 0.25, 1.05)[:2] == (full, eighth)      # stronger: at once
    # A picture without a time is a single picture with its own scale.
    assert dot_levels(image, 0.5, 0.25, None)[:2] == (full, half)
    # Time running backwards is a new run: the history is forgotten.
    assert dot_levels(image, 0.5, 0.25, 0.00)[:2] == (full, half)

    # One scale per PRN: every stripe holds its own maximum.
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, normalize_per_prn=True,
                            max_hold_s=1.0)
    assert dot_levels(image, 1.0, 0.5, 0.0)[:2] == (full, full)
    assert dot_levels(image, 0.5, 0.5, 0.5)[:2] == (half, full)

    # max_hold_s = 0: no hold, every picture has its own scale.
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, max_hold_s=0.0)
    assert dot_levels(image, 1.0, 0.5, 0.0)[:2] == (full, half)
    assert dot_levels(image, 0.5, 0.25, 0.5)[:2] == (full, half)

    # Logarithmic: the dark end (the weakest value) is held as well. Background power 1
    # (log10 = 0) at t = 0, then 10 (log10 = 1): it stays at the middle of the scale 0..2
    # instead of becoming the new darkest colour.
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, logarithmic=True,
                            max_hold_s=1.0)
    assert dot_levels(image, 100.0, 100.0, 0.0, background=1.0) == (full, full, 0)
    assert dot_levels(image, 100.0, 100.0, 0.5, background=10.0) == (full, full, half)
    assert dot_levels(image, 100.0, 100.0, 1.0, background=10.0) == (full, full, 0)


def peak_at(bin_index, sample_index, detected):
    """A Peak for the picture tests; only position and detection matter there."""
    return Peak(doppler_hz=0.0, code_phase_chips=0.0, metric=3.0 if detected else 1.0,
                detected=detected, bin_index=bin_index, sample_index=sample_index,
                snr_db=15.0)


def test_peak_markers_stay_outside_the_stripes(tmp_path):
    """A detected peak gets a red line on its Doppler axis (left of the stripe, at the
    peak's row) and a red tick in the gap under the stripe (at its code offset). An
    undetected PRN gets none, and no marker pixel lands inside a stripe."""
    doppler_hz = np.arange(-6000, 6001, 100.0)                  # 121 bins
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    first = np.zeros((121, N), dtype=np.float32)
    first[100, 700] = 1.0
    second = np.zeros((121, N), dtype=np.float32)
    second[10, 50] = 0.5
    superframes = {7: first, 3: second}
    with_markers, without = tmp_path / "with.bmp", tmp_path / "without.bmp"
    image.save(superframes, with_markers, peaks={7: peak_at(100, 700, True),
                                                 3: peak_at(10, 50, False)})
    image.save(superframes, without)
    marked = np.asarray(Image.open(with_markers))
    plain = np.asarray(Image.open(without))

    y7, y3 = image.stripe_y
    x0 = image.data_x
    # Doppler marker of PRN 7: left of the stripe, at image row 120 - 100 = 20.
    assert np.all(marked[y7 + 20, x0 - 8:x0] == MARKER)
    # Code marker of PRN 7: in the gap directly under the stripe, at column 700.
    assert np.all(marked[y7 + 121:y7 + 121 + 6, x0 + 700] == MARKER)
    # Undetected PRN 3: no red at all around its stripe.
    assert not np.any(marked[y3 - 2:y3 + 121 + 6] == MARKER)
    # The stripes themselves are untouched: identical with and without markers.
    for y in (y7, y3):
        stripe = (slice(y, y + 121), slice(x0, x0 + N))
        assert np.array_equal(marked[stripe], plain[stripe])
        assert not np.any(marked[stripe] == MARKER)


def test_iq_window_left_of_snr_bar():
    """Between each stripe and its SNR bar sits a square IQ window as high as the stripe.
    A locked satellite's prompts (two clusters at +-A on the I axis) light up left and
    right of the centre on the middle row; a PRN without prompts shows only the axes."""
    doppler_hz = np.arange(-6000, 6001, 100.0)                  # 121 bins
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    assert image.iq_x >= image.data_x + N and image.snr_x >= image.iq_x + 121
    superframes = {7: np.ones((121, N), np.float32), 3: np.ones((121, N), np.float32)}
    rng = np.random.default_rng(4)
    bits = rng.choice([-1.0, 1.0], 1000)
    prompts = np.zeros((2, 6000), np.complex64)                  # stripe order: 7, 3
    prompts[0, :1000] = 100 * bits + 3 * (rng.standard_normal(1000)
                                          + 1j * rng.standard_normal(1000))
    valid = np.zeros((2, 6000), bool)
    valid[0, :1000] = True                                       # PRN 3: not tracked
    picture = image.render([Receiver(superframes, history=(prompts, valid, 1000))])

    y7, y3 = image.stripe_y
    window_7 = picture[y7:y7 + 121, image.iq_x:image.iq_x + 121]
    window_3 = picture[y3:y3 + 121, image.iq_x:image.iq_x + 121]
    middle = np.where(window_7[55:66] == GRID, 0, window_7[55:66])   # rows around Q = 0
    left, right = middle[:, :60], middle[:, 61:]
    assert max(left.max(), right.max()) == DATA_LEVELS - 1
    assert left.max() > DATA_LEVELS // 2 and right.max() > DATA_LEVELS // 2
    # Nothing far above or below the I axis.
    assert window_7[:30][window_7[:30] != GRID].max() == 0
    # The empty window: only dark cells and the dotted axes.
    assert set(np.unique(window_3)) <= {0, GRID} and np.any(window_3 == GRID)
    # Without prompts the windows look like the empty one (template).
    plain = image.render([Receiver(superframes)])
    assert np.array_equal(plain[y7:y7 + 121, image.iq_x:image.iq_x + 121], window_3)


def test_iq_sprites_match_histogram2d():
    """All IQ windows are counted in one go (np.bincount); every one must equal the plain
    2-D histogram of its own valid prompts (np.histogram2d over +-1.6 x median length),
    also for PRNs with only a few or no valid prompts."""
    from gnss_acq.bitmap import IQ_CELL, IQ_RANGE
    doppler_hz = np.arange(-7000, 7001, 100.0)                  # 141 bins
    image = SuperframeImage([1, 2, 3, 4], doppler_hz, N, FS / 1.023e6)
    rng = np.random.default_rng(6)
    prompts = (rng.choice([-80.0, 80.0], (4, 1000))
               + 20 * (rng.standard_normal((4, 1000)) + 1j * rng.standard_normal((4, 1000))))
    prompts = prompts.astype(np.complex64)
    valid = np.ones((4, 1000), bool)
    valid[1, 400:] = False                                       # latched 400 ms ago
    valid[2, 3:] = False                                         # only three prompts
    valid[3] = False                                             # not tracked
    sprites = image.iq_sprites([(prompts, valid, iq_half_width(prompts, valid))])
    cells = 141 // IQ_CELL
    for k in range(4):
        values = prompts[k][valid[k]]
        counts = np.zeros((cells, cells))
        if values.size:
            half = IQ_RANGE * np.median(np.abs(values).astype(float))
            edges = np.linspace(-half, half, cells + 1)
            counts = np.histogram2d(values.real, values.imag, bins=(edges, edges))[0].T[::-1]
        levels = np.round((DATA_LEVELS - 1) * np.sqrt(counts / max(counts.max(), 1)))
        expected = np.repeat(np.repeat(levels, IQ_CELL, 0), IQ_CELL, 1)
        data = sprites[k] != GRID
        assert np.array_equal(sprites[k][data], expected[data]), f"window {k}"


def test_waveform_window_above_stripe():
    """Above each stripe: the data-bit sweep, 20 % of the stripe's height and as wide as
    it. Bits +-A (20 ms each) show as blue points above and below the zero line, at the
    same fraction of the half height as the clusters in the IQ window (one scale for
    both); the red cursor stands at the newest millisecond; entries from before the
    latch stay empty, and without a history the window shows only its zero line."""
    doppler_hz = np.arange(-7000, 7001, 100.0)                  # 141 bins
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    assert image.wave_height == 28
    for wave_y, stripe_y in zip(image.wave_y, image.stripe_y):
        assert wave_y + image.wave_height < stripe_y             # above, with its axis between
    superframes = {7: np.ones((141, N), np.float32), 3: np.ones((141, N), np.float32)}
    ms = 4321                                                    # signal time: 4.321 s
    prompts = np.zeros((2, 6000), np.complex64)
    valid = np.zeros((2, 6000), bool)
    bits = np.repeat(np.tile([1.0, -1.0], 50), 20)               # 2 s of alternating bits
    positions = np.arange(ms - 2000, ms) % 6000
    prompts[0, positions] = 100 * bits
    valid[0, positions] = True                                   # PRN 3: not tracked
    picture = image.render([Receiver(superframes, history=(prompts, valid, ms))])

    y = image.wave_y[0]
    sweep = picture[y:y + image.wave_height, image.data_x:image.data_x + N]
    centre = image.wave_height // 2
    # +A and -A: rows at the same fraction of the half height as in the IQ window.
    half = iq_half_width(prompts[:, positions[-1000:]], valid[:, positions[-1000:]])[0]
    offset = round(100 / half * (centre - 1))
    rows = np.nonzero((sweep == WAVE).any(axis=1))[0]
    assert set(rows) == {centre - offset, centre + offset}
    # Points only where the 2 s of bits are: columns of t mod 6000 in 2321 .. 4320 ms.
    columns = np.nonzero((sweep == WAVE).any(axis=0))[0]
    assert columns.min() == 2321 * N // 6000 and columns.max() <= 4320 * N // 6000
    # The red cursor: the newest millisecond, full height.
    cursor = (ms - 1) * N // 6000
    assert (sweep[:, cursor] == MARKER).all()
    assert np.array_equal(np.nonzero((sweep == MARKER).all(axis=0))[0], [cursor])
    # PRN 3 (no prompts) and the template: zero line and cursor / zero line only.
    other = picture[image.wave_y[1]:image.wave_y[1] + image.wave_height,
                    image.data_x:image.data_x + N]
    assert set(np.unique(other)) == {BACKGROUND, GRID, MARKER}
    plain = image.render([Receiver(superframes)])
    empty = plain[y:y + image.wave_height, image.data_x:image.data_x + N]
    assert set(np.unique(empty)) == {BACKGROUND, GRID}


def test_sweep_highlights_the_preamble():
    """A verified subframe start gets a faint dark-green backdrop over its 160 ms in the
    sweep, also when it wraps around the right edge; the blue points, the zero line and
    the cursor stay on top; a PRN without a preamble gets none."""
    doppler_hz = np.arange(-7000, 7001, 100.0)
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6)
    rng = np.random.default_rng(12)
    prompts = (rng.choice([-100.0, 100.0], (2, 6000))).astype(np.complex64)
    valid = np.zeros((2, 6000), bool)
    valid[0] = True
    ms = 12050                                                   # the cursor at 50 ms
    preambles = [[Preamble(start_ms=11950, subframe_id=3, tow=99)], []]  # 5950 .. 6109
    half = np.full(2, 160.0)
    sweeps = image.wave_sprites([(prompts, valid, half)], ms, preambles)
    span = np.arange(11950, 11950 + 160) % 6000                  # 5950 .. 5999, 0 .. 109
    columns = np.unique(span * N // 6000)
    green = np.nonzero((sweeps[0] == SYNC).any(axis=0))[0]
    assert np.array_equal(green, columns[columns != (ms - 1) % 6000 * N // 6000])
    assert green.min() == 0 and green.max() == N - 1             # both ends of the window
    inside = sweeps[0][:, columns]
    assert (inside == WAVE).any() and (inside == GRID).any() and not (inside == BACKGROUND).any()
    assert (sweeps[0][:, (ms - 1) % 6000 * N // 6000] == MARKER).all()
    assert not (sweeps[1] == SYNC).any()
    # Through render(): the same backdrop in the picture.
    superframes = {7: np.ones((141, N), np.float32), 3: np.ones((141, N), np.float32)}
    picture = image.render([Receiver(superframes, history=(prompts, valid, ms))],
                           preambles=preambles)
    y = image.wave_y[0]
    assert (picture[y:y + image.wave_height, image.data_x + columns[1]] == SYNC).any()


def test_sweep_draws_logic_one_upwards():
    """With a preamble's polarity known, the sweep is drawn with a logic 1 upwards: a
    channel that sees a 1 as -I is inverted, one that sees it as +I is not, and without a
    known polarity the bits are drawn as they come."""
    image = SuperframeImage([7, 3], np.arange(-7000, 7001, 100.0), N, FS / 1.023e6)
    prompts = np.full((2, 6000), 100.0, np.complex64)            # every bit +I
    valid = np.ones((2, 6000), bool)
    half = np.full(2, 160.0)
    centre = image.wave_height // 2

    def rows(polarity):
        start = Preamble(start_ms=3000, subframe_id=1, tow=1, polarity=polarity)
        sweeps = image.wave_sprites([(prompts, valid, half)], 6000, [[start], [start]])
        return set(np.nonzero((sweeps[0] == WAVE).any(axis=1))[0])

    upwards, downwards = rows(+1), rows(-1)
    assert all(row < centre for row in upwards)                  # +I is a logic 1: up
    assert all(row > centre for row in downwards)                # +I is a logic 0: down
    assert rows(0) == upwards                                    # unknown: as it comes


def test_sweep_origin_moves_the_subframe_start_to_the_left():
    """With the sweep's origin at the subframe start, the green band begins at the left
    edge; the points and the cursor are shifted by the same amount."""
    image = SuperframeImage([7], np.arange(-7000, 7001, 100.0), N, FS / 1.023e6)
    prompts = np.zeros((1, 6000), np.complex64)
    valid = np.zeros((1, 6000), bool)
    prompts[0, 4000] = 100                                       # one point at t mod 6 s = 4.0 s
    valid[0, 4000] = True
    start = [[Preamble(start_ms=12790, subframe_id=3, tow=9)]]  # 790 ms into the 6 s
    half = np.full(1, 160.0)
    plain = image.wave_sprites([(prompts, valid, half)], 13000, start)[0]
    aligned = image.wave_sprites([(prompts, valid, half)], 13000, start, origin_ms=790)[0]
    green = lambda sweep: np.nonzero((sweep == SYNC).any(axis=0))[0]
    assert green(plain).min() == 790 * N // 6000
    assert green(aligned).min() == 0
    point = lambda sweep: np.nonzero((sweep == WAVE).any(axis=0))[0][0]
    assert point(plain) == 4000 * N // 6000 and point(aligned) == (4000 - 790) * N // 6000
    cursor = lambda sweep: np.nonzero((sweep == MARKER).all(axis=0))[0][0]
    assert cursor(plain) == 999 * N // 6000                      # (13000 - 1) mod 6000
    assert cursor(aligned) == (999 - 790) * N // 6000


def test_snr_is_peak_over_mean_in_db():
    superframe = np.ones((10, 10), dtype=np.float32)
    superframe[0, 0] = 100.0 + 1.0                  # mean = (99 + 101) / 100 = 2.0
    assert abs(snr_db_of(superframe) - 10 * np.log10(101.0 / 2.0)) < 1e-4


def test_superframe_image_logarithmic_scale(tmp_path):
    """With logarithmic = true, log10(power) is mapped from the weakest to the strongest
    value of the superframe: power 1 -> darkest, 10 -> middle, 100 -> brightest."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    image = SuperframeImage([7, 3], doppler_hz, N, FS / 1.023e6, logarithmic=True)
    first = np.ones((121, N), dtype=np.float32)
    first[-1, 5] = 100.0                                         # log10 = 2 -> brightest
    second = np.ones((121, N), dtype=np.float32)
    second[0, 50] = 10.0                                         # log10 = 1 -> middle
    path = tmp_path / "log.bmp"
    image.save({7: first, 3: second}, path)

    pixels = np.asarray(Image.open(path))
    stripe_7 = pixels[image.stripe_y[0]:image.stripe_y[0] + 121, image.data_x:image.data_x + N]
    stripe_3 = pixels[image.stripe_y[1]:image.stripe_y[1] + 121, image.data_x:image.data_x + N]
    data_3 = stripe_3[stripe_3 < DATA_LEVELS]                    # ignore grid pixels
    assert stripe_7[0, 5] == DATA_LEVELS - 1
    assert stripe_3[120, 50] == np.round((DATA_LEVELS - 1) / 2)
    assert np.count_nonzero(data_3) == 1                         # power 1 everywhere else -> 0


def test_search_all_prns_finds_only_the_present_satellite():
    """prns = auto: 100 ms over all 32 PRNs, only PRN 7 reaches the 6 dB SNR threshold,
    at the right Doppler and code phase; the list comes back in PRN order."""
    mixer = DopplerMixer(-2000, 2000, 100, FS, N)              # small search: fast test
    results = search_all_prns(synthetic_block(frames=100), Correlator(mixer, ALL_GPS_PRNS, FS, N))
    assert [prn for prn, _, _ in results] == list(range(1, 33))
    found = [(prn, peak) for prn, snr, peak in results if snr >= 6.0]
    assert [prn for prn, _ in found] == [TRUE_PRN]
    peak = found[0][1]
    assert abs(peak.doppler_hz - TRUE_DOPPLER_HZ) <= 50
    assert abs(peak.code_phase_chips - 300.0) <= 1.0
    assert max(snr for prn, snr, _ in results if prn != TRUE_PRN) < 4.0


def test_config_prns_auto(tmp_path):
    shipped = (Path(__file__).resolve().parent.parent / "gnss_acq.conf").read_text()
    assert load_config(str(Path(__file__).resolve().parent.parent / "gnss_acq.conf")).prns is None
    manual = tmp_path / "manual.conf"
    manual.write_text(shipped.replace("prns = auto", "prns = 30, 7"))
    config = load_config(str(manual))
    assert config.prns == [30, 7]
    assert config.prns_auto_search_s == 0.1 and config.prns_auto_min_snr_db == 6.0
    # Older configs with a [gps] section get a clear message instead of silently "auto".
    old_style = tmp_path / "old.conf"
    old_style.write_text(shipped + "\n[gps]\nprns = 7\n")
    with pytest.raises(ValueError, match=r"\[search\]"):
        load_config(str(old_style))


def test_config_normalize_per_prn(tmp_path):
    """The shipped config selects a colour scale per PRN; without the key all PRNs share
    one scale."""
    shipped = Path(__file__).resolve().parent.parent / "gnss_acq.conf"
    assert load_config(str(shipped)).normalize_per_prn is True
    without = tmp_path / "without.conf"
    without.write_text("\n".join(line for line in shipped.read_text().splitlines()
                                 if not line.startswith("normalize_per_prn")))
    assert load_config(str(without)).normalize_per_prn is False


def test_config_max_hold(tmp_path):
    """The colour scale is held for 1 s, in the shipped config and without the key; a
    negative time is refused."""
    shipped = Path(__file__).resolve().parent.parent / "gnss_acq.conf"
    assert load_config(str(shipped)).max_hold_s == 1.0
    lines = shipped.read_text().splitlines()
    without = tmp_path / "without.conf"
    without.write_text("\n".join(line for line in lines if not line.startswith("max_hold_s")))
    assert load_config(str(without)).max_hold_s == 1.0
    negative = tmp_path / "negative.conf"
    negative.write_text("\n".join("max_hold_s = -1" if line.startswith("max_hold_s") else line
                                  for line in lines))
    with pytest.raises(ValueError, match="max_hold_s"):
        load_config(str(negative))


def test_config_time_stamp(tmp_path):
    """The time stamp is on in the shipped config and off without the key (older configs
    keep their pictures)."""
    shipped = Path(__file__).resolve().parent.parent / "gnss_acq.conf"
    assert load_config(str(shipped)).time_stamp is True
    without = tmp_path / "without.conf"
    without.write_text("\n".join(line for line in shipped.read_text().splitlines()
                                 if not line.startswith("time_stamp")))
    assert load_config(str(without)).time_stamp is False


def test_config_comments_stand_in_one_column():
    """In gnss_acq.conf and gnss_acq_live.conf every comment behind a setting (and its
    continuation lines) starts in the same column, and no line is longer than 100."""
    column = 34
    root = Path(__file__).resolve().parent.parent
    for name in ("gnss_acq.conf", "gnss_acq_live.conf"):
        found = 0
        for number, line in enumerate((root / name).read_text().splitlines(), start=1):
            where = f"{name}:{number}: {line}"
            assert len(line) <= 100, where
            setting = re.match(r"^;?\w+ = [^;]*", line)       # also a commented-out setting
            if setting and ";" in line[setting.end():]:
                assert setting.end() == column, where
            elif line.startswith(" "):                        # continuation of a comment
                assert line.index(";") == column and not line[:column].strip(), where
            else:
                continue
            found += 1
        assert found > 20, name


def test_iq_file_every_nth_reads_only_the_needed_superframes(tmp_path):
    """every_nth_superframe = 4: superframes 0, 4, 8, ... are yielded; the ones in between
    are never read (time-lapse of large files)."""
    raw = tmp_path / "tiny.cu8"
    np.full(2 * 4 * 18, 128, dtype=np.uint8).tofile(raw)       # 18 superframes of 4 samples
    iq = IqFile(str(raw), "cu8", 4000.0)                        # 4 samples per 1 ms frame
    read_at = []
    original_read = iq.read
    iq.read = lambda first, *rest: read_at.append(first) or original_read(first, *rest)
    every_fourth = iq.superframe_range(0, 0, 4, every_nth=4)
    assert len(every_fourth) == 5
    yielded = [(index, time_s) for index, time_s, _ in iq.superframes(every_fourth, 1, 4)]
    assert [index for index, _ in yielded] == [0, 4, 8, 12, 16]
    assert [time_s for _, time_s in yielded] == [0.0, 0.004, 0.008, 0.012, 0.016]
    assert read_at == [0, 16, 32, 48, 64]                       # only those samples read
    assert len(list(iq.superframes(iq.superframe_range(0, 0, 4), 1, 4))) == 18   # default


def test_iq_file_two_channels_cs16(tmp_path):
    """A two-channel cs16 recording: each instant channel 1's I and Q, then channel 2's.
    read() gives either channel; superframes() gives [channels, frames, n], channel 1 first,
    from a one-channel file too."""
    raw = tmp_path / "bench-rx12.cs16"
    n = 4 * 3                                                    # 3 superframes of 4 samples
    i1, q1 = np.arange(n), -np.arange(n)
    i2, q2 = 1000 + np.arange(n), 2000 + np.arange(n)
    np.stack([i1, q1, i2, q2], axis=1).astype("<i2").tofile(raw)
    iq = IqFile(str(raw), "cs16", 4000.0, channels=2)            # 4 samples per 1 ms frame
    assert iq.n_samples == n
    assert np.array_equal(iq.read(4, 4), (i1 + 1j * q1)[4:8])
    assert np.array_equal(iq.read(4, 4, channel=1), (i2 + 1j * q2)[4:8])
    assert iq.read(0, 4, channel=1).dtype == np.complex64
    blocks = list(iq.superframes(iq.superframe_range(0, 0, 4), 1, 4))
    assert [index for index, _, _ in blocks] == [0, 1, 2]
    assert blocks[1][2].shape == (2, 1, 4)
    assert np.array_equal(blocks[1][2][1, 0], (i2 + 1j * q2)[4:8])
    one = tmp_path / "one.cs16"
    np.stack([i1, q1], axis=1).astype("<i2").tofile(one)
    single = IqFile(str(one), "cs16", 4000.0)
    assert next(single.superframes(range(1), 1, 4))[2].shape == (1, 1, 4)
    with pytest.raises(ValueError, match="1 or 2 channels"):
        IqFile(str(raw), "cs16", 4000.0, channels=3)


@pytest.mark.parametrize("sample_format, channels, instant", [
    ("cu8", 1, 2), ("cs8", 1, 2), ("cs16", 1, 4), ("cs16", 2, 8)])
def test_iq_file_cut_short(tmp_path, sample_format, channels, instant):
    """A recording that was cut short (a full disk, an interrupted copy) opens wherever it
    ends: its whole instants count, the rest of the last one is left out."""
    path = tmp_path / "short"
    for extra in range(instant):
        path.write_bytes(bytes(5 * instant + extra))
        iq = IqFile(str(path), sample_format, 4000.0, channels)
        assert iq.n_samples == 5 and iq.read(0, 5, channels - 1).shape == (5,)


def test_config_channels_and_cs16(tmp_path):
    """channels: 1 without the key, 2 with format = cs16 accepted, 3 rejected; a live
    stick has one channel; an unknown format is rejected with its key."""
    shipped = (Path(__file__).resolve().parent.parent / "gnss_acq.conf").read_text()
    path = tmp_path / "test.conf"
    without = "\n".join(line for line in shipped.splitlines() if not line.startswith("channels"))
    path.write_text(without)
    assert load_config(str(path)).channels == 1
    path.write_text(without.replace("[input]", "[input]\nchannels = 2", 1)
                    .replace("format = cu8", "format = cs16"))
    config = load_config(str(path))
    assert (config.channels, config.sample_format) == (2, "cs16")
    for old, bad, key in (("[input]", "[input]\nchannels = 3", "channels"),
                          ("format = cu8", "format = cs32", "format")):
        path.write_text(without.replace(old, bad, 1))
        with pytest.raises(ValueError, match=key):
            load_config(str(path))
    live = (Path(__file__).resolve().parent.parent / "gnss_acq_live.conf").read_text()
    path.write_text(live.replace("\n[input]\n", "\n[input]\nchannels = 2\n", 1))
    with pytest.raises(ValueError, match="one channel"):
        load_config(str(path))


def test_two_channels_paint_green_magenta_and_white():
    """Two channels in one stripe: a dot only channel 1 has is green, one only channel 2
    has magenta, one both have white (the two added), both on one scale: channel 1's 10 is the
    brightest, so channel 2's 3 is 3/10 of it; the palette's data part is the 15 x 15 grid
    of their sums."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    image = SuperframeImage([7], doppler_hz, N, FS / 1.023e6, normalize_per_prn=True, n_receivers=2)
    first = np.zeros((121, N), dtype=np.float32)
    second = np.zeros((121, N), dtype=np.float32)
    # Dots off the dotted grid (bins 62, 32, 87; the grid lies on whole kHz).
    first[62, 101] = 10.0                                        # both: white
    second[62, 101] = 3.0
    first[32, 502] = 10.0                                        # channel 1 only: green
    second[87, 901] = 3.0                                        # channel 2 only: magenta
    pixels = image.render([Receiver({7: first}), Receiver({7: second})])
    y, x = image.stripe_y[0], image.data_x
    top = DUAL_LEVELS - 1
    magenta = round(0.3 * top)                                  # 3 of the brightest 10
    assert pixels[y + 120 - 62, x + 101] == top * DUAL_LEVELS + magenta
    assert pixels[y + 120 - 32, x + 502] == top * DUAL_LEVELS
    assert pixels[y + 120 - 87, x + 901] == magenta
    assert pixels[y + 1, x + 1] == 0
    rgb = np.frombuffer(image.palette, dtype=np.uint8).reshape(256, 3)
    assert rgb[top * DUAL_LEVELS + top].tolist() == [255, 255, 255]  # white
    assert rgb[top * DUAL_LEVELS].tolist() == [0, 255, 0]           # green: channel 1
    assert rgb[top].tolist() == [255, 0, 255]                       # magenta: channel 2
    assert rgb[GRID].tolist() == list(DRAWING_COLOURS[GRID - DATA_LEVELS])   # drawing colours kept


def test_one_receiver_keeps_the_colormap():
    """One receiver's data colours are the colormap's, cut to whole numbers."""
    levels = colormaps["viridis"](np.linspace(0.0, 1.0, DATA_LEVELS))[:, :3]
    palette, _ = make_palette("viridis")
    assert palette[:3 * DATA_LEVELS] == (levels * 255).astype(np.uint8).tobytes()


def test_silent_receiver_leaves_the_other_ones_picture_alone():
    """Logarithmic: a receiver that delivers only zeros (switched off, samples lost) stays
    dark, and the other one's noise and satellite look as they do beside a receiver with
    noise of the same strength, also within the max-hold; two silent ones are all dark."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    noise = np.random.default_rng(3).uniform(1, 2, (121, N)).astype(np.float32)
    sky = noise.copy()
    sky[62, 101] = 50.0                                          # off the dotted grid
    silent = np.zeros((121, N), np.float32)

    def stripe(image, first, second, time_s):
        pixels = image.render([Receiver({7: first}), Receiver({7: second})], time_s)
        y, x = image.stripe_y[0], image.data_x
        data = pixels[y:y + 121, x:x + N][~image.grid_mask]
        return np.divmod(data, DUAL_LEVELS)                      # green levels, magenta levels

    def picture():
        return SuperframeImage([7], doppler_hz, N, FS / 1.023e6, logarithmic=True,
                               normalize_per_prn=True, max_hold_s=1.0, n_receivers=2)

    expected, _ = stripe(picture(), sky, noise, 0.0)
    assert np.median(expected) < DUAL_LEVELS // 3 and expected.max() == DUAL_LEVELS - 1
    image = picture()
    for time_s, first, second in ((0.0, silent, silent), (0.05, sky, silent), (0.1, sky, noise)):
        green, magenta = stripe(image, first, second, time_s)
        assert np.array_equal(green, expected if first is sky else np.zeros_like(green))
        assert np.any(magenta) == (second is noise)


def test_two_channels_snr_bars_side_by_side():
    """Two channels: a bar each, side by side, channel 1's green and channel 2's magenta when
    detected, grey when not; the label column starts after the second bar."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    image = SuperframeImage([7], doppler_hz, N, FS / 1.023e6, n_receivers=2)
    assert image.bar_x[1] == image.bar_x[0] + SNR_BAR_WIDTH + SNR_BAR_GAP
    assert image.shape[1] == image.snr_x + 2 * SNR_BAR_WIDTH + SNR_BAR_GAP + SNR_LABEL_WIDTH
    one = np.ones((121, N), dtype=np.float32)
    one[60, 100] = 100.0                                         # 20 dB over the mean
    for detected, colours in ((True, (GREEN, MAGENTA)), (False, (SNR_NOT_DETECTED,) * 2)):
        peaks = {7: peak_at(60, 100, detected)}                 # 15 dB: the bar three-quarters full
        pixels = image.render([Receiver({7: one}, peaks)] * 2)
        bottom = image.stripe_y[0] + 121 - 2                     # inside the outline
        for bar_x, colour in zip(image.bar_x, colours):
            assert pixels[bottom, bar_x + SNR_BAR_WIDTH // 2] == colour


def test_two_channels_in_the_data_bit_sweep():
    """Two channels: a sweep each, stacked, channel 1's bits in green above channel 2's in
    magenta, a grey line between them, one cursor for both; channel 2's preambles are
    not looked for."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    image = SuperframeImage([7], doppler_hz, N, FS / 1.023e6, n_receivers=2)
    base = image.sweep_height
    assert image.wave_height == 2 * base + 1
    length = 6000
    ones = np.ones((1, length), bool)
    up = np.full((1, length), 1.0 + 0.0j, np.complex64)
    down = np.full((1, length), -1.0 + 0.0j, np.complex64)
    half = np.array([1.6])
    sweep = image.wave_sprites([(up, ones, half), (down, ones, half)], 3000)[0]
    assert sweep.shape == (2 * base + 1, N)
    centre = base // 2
    above = round((centre - 1) / 1.6)                            # +1 of +-1.6
    cursor = 2999 * N // length
    columns = np.arange(N) != cursor
    assert np.all(sweep[centre - above][columns] == GREEN)         # channel 1: +I
    assert np.all(sweep[base + 1 + centre + above][columns] == MAGENTA)   # channel 2
    assert np.all(sweep[base][columns] == SEPARATOR)             # the line between them
    assert np.all(sweep[:, cursor] == MARKER)                    # one cursor through both


def test_two_channels_in_the_iq_window():
    """Two channels: the IQ window shows channel 1's prompts in green and channel 2's in
    magenta; where both fall it is white."""
    doppler_hz = np.arange(-6000, 6001, 100.0)
    image = SuperframeImage([7], doppler_hz, N, FS / 1.023e6, n_receivers=2)
    k = 1000
    ones = np.ones((1, k), bool)
    right = np.full((1, k), 1.0 + 0.0j, np.complex64)           # channel 1: +I
    left = np.full((1, k), -1.0 + 0.0j, np.complex64)           # channel 2: -I
    half = np.array([1.6])
    sprites = image.iq_sprites([(right, ones, half), (left, ones, half)])[0]
    top = DUAL_LEVELS - 1
    centre = image.iq_size // 2
    cell = image.iq_size // IQ_CELL
    x_right = centre + round(cell * IQ_CELL / 3.2)               # +1 of +-1.6
    x_left = centre - round(cell * IQ_CELL / 3.2)
    assert np.any(sprites[centre - 2:centre + 3, x_right - 2:x_right + 3] == top * DUAL_LEVELS)
    assert np.any(sprites[centre - 2:centre + 3, x_left - 2:x_left + 3] == top)
    both = image.iq_sprites([(right, ones, half)] * 2)[0]
    assert np.any(both[centre - 2:centre + 3, x_right - 2:x_right + 3] == top * DUAL_LEVELS + top)


def test_config_every_nth_and_removed_keys(tmp_path):
    """Without the key: every superframe. 0 and the removed keys are rejected with a message
    that names the key. (Independent of the value the shipped config happens to have.)"""
    shipped = (Path(__file__).resolve().parent.parent / "gnss_acq.conf").read_text()
    without = "\n".join(line for line in shipped.splitlines()
                        if not line.startswith("every_nth_superframe"))
    path = tmp_path / "test.conf"
    path.write_text(without)
    assert load_config(str(path)).every_nth_superframe == 1     # default: every one
    for bad in ("every_nth_superframe = 0", "loop = true", "skip_superframes = 9"):
        path.write_text(without.replace("[input]", "[input]\n" + bad, 1))
        with pytest.raises(ValueError, match=bad.split()[0]):
            load_config(str(path))


def test_config_reports_missing_and_impossible_settings(tmp_path):
    """A missing section or required key, or a sample rate without a whole number of
    samples per millisecond, gives an error that names the problem."""
    shipped = (Path(__file__).resolve().parent.parent / "gnss_acq.conf").read_text()
    path = tmp_path / "bad.conf"
    for key in ("file", "sample_rate_hz", "doppler_step_hz", "detection_threshold"):
        path.write_text("\n".join(line for line in shipped.splitlines()
                                  if not line.startswith(key)))
        with pytest.raises(ValueError, match=f"'{key}' is missing"):
            load_config(str(path))
    path.write_text(shipped.replace("\n[output]\n", "\n[results]\n"))
    with pytest.raises(ValueError, match=r"\[output\] is missing"):
        load_config(str(path))
    path.write_text(shipped.replace("sample_rate_hz = 2048000", "sample_rate_hz = 2048500"))
    with pytest.raises(ValueError, match="whole number of samples"):
        load_config(str(path))


def test_prn_list_keeps_listed_order():
    assert parse_prn_list("30, 7, 1-3, 7") == [30, 7, 1, 2, 3]
    assert parse_prn_list("all") == list(range(1, 33))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
