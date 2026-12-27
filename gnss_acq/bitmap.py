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
# One annotated 8-bit picture per superframe: all PRNs as stripes,
# with scales, data-bit sweeps, IQ windows, SNR bars, peak markers and time stamp.

"""One annotated picture per superframe, with all PRNs stacked as stripes.

Layout (defaults: 141 Doppler bins x 2048 code-phase samples per stripe):

                                                                          2026-11-20
                                                                     14:34:30.25 UTC
                    +-------- data bits: I of the prompts --+  28 px (20 % of a stripe)
                  I |  .:''::..::''':..  (blue)   |  (red cursor = now)
                    +-0 s-----1 s-- ... ------5 s------6 s--+  seconds of the 6 s sweep
    +--------+--------+------------------ 2048 px ------------+--- 141 ---+-----+
    |  PRN   | +6 kHz |  stripe for the first PRN in `prns`    |     Q     | |#| | 15.8 dB
    |   07   |   0    |  1 pixel per Doppler bin (rows) and    |  ---+--- I| |#| |  SNR bar
    | (bold) | -6 kHz |  per sample (columns), dotted grid     |     |     | |#| |
    +--------+--------+-------------------- separator --------+-----------+-----+
    |                 |  <- red tick: code offset of the detected peak (in the gap)  |
    |  ...   next PRN ...                                                           |
    |                 0      200 ...                1000 chips   I/Q, 1 s   SNR     |
    +--------------------------------------------------------------------------------+

IQ window (square, as high as a stripe): where the tracking channel's 1 ms prompt
vectors of the last second lie (tracking.py), I to the right and Q upwards, as a density
(dark = none, bright = many). A locked satellite gives two clusters on the I axis, one
for each data bit value; a spinning or not yet locked carrier gives a ring; an untracked
PRN only shows the axes.

Data-bit sweep (above each stripe, as wide as it and 20 % of its height): the I part of
the same prompt vectors over one GPS subframe (6 s = 300 data bits), drawn like an
oscilloscope: blue points from left to right, and every 6 s of signal time the sweep
starts again at the left. The red cursor is where the newest millisecond went; right
of it the previous sweep is still visible. The vertical scale is that of the IQ window
(+-1.6 x the median prompt length), so the bits sit at the height of the two clusters.
A faint dark-green band marks a verified subframe preamble (navigation.py). Its bits
also tell the data's polarity (the PLL may lock with either sign): once known, the
sweep is drawn with every logic 1 upwards, so 10001011 reads high-low-low-low-high-low-
high-high in every satellite's sweep; until then the bits are drawn as they come.

Inside each stripe:
    top row       = highest Doppler bin  (+7000 Hz), bottom row = lowest (-7000 Hz)
    left -> right = code phase, sample 0 .. 2047  (0 .. 1023 chips)
    colour        = superframe power, viridis colormap, normalized per superframe to the
                    strongest correlation spike of ALL PRNs (dark = nothing, yellow = the
                    strongest satellite in this superframe). With `logarithmic = true` in
                    the config, log10 of the power is taken first and the colours run from
                    the weakest to the strongest log value of the superframe.

Two colour scales (`normalize_per_prn` in the config)
-----------------------------------------------------
  false: one scale for all stripes (the default of the code). The noise floor looks
         equally dark in every stripe and the brightness of a dot shows how strong that
         satellite is compared to the others (roughly its C/N0). Strong satellites give
         bright dots, weak ones dim dots, and absent PRNs only the dark noise floor.
  true:  every stripe has its own scale: its own strongest point is the brightest colour.
         A weak satellite's dot is then as bright as a strong one's, so it is easy to
         find; the price is that brightness no longer compares the satellites, and that
         the noise of a weak or absent PRN is stretched and looks brighter (its strongest
         point is only a few times its average). The SNR bar still tells them apart.

Max-hold: steady colours (`max_hold_s` in the config)
-----------------------------------------------------
The strongest point changes from one superframe to the next, and with it the whole colour
scale: the picture would flicker. So the scale does not end at the strongest point of the
current superframe but at the strongest one of the last `max_hold_s` seconds of signal
(hold_range): a stronger peak raises the scale at once, a weaker one lowers it only after
the stronger value is that old. With the shared scale one value is held, with a scale per
PRN one value per stripe. On the logarithmic scale the dark end (the weakest value) is
held the same way. The time is the signal's own time, not the clock on the wall, so the
pictures of a run are the same on a fast and a slow computer.

Time stamp (`time_stamp` in the config): the UTC date and time of the superframe's first
sample, right-aligned in the empty corner above the first IQ window and SNR bar
(time_sprite). It is the recording's start from its file name (iq_file.py,
recording_start_utc) or, live, the computer's clock at the start, plus the superframe's
time in the signal. One sprite per picture: every time is a different text.

Peak markers: for every *detected* PRN, a short red line on its Doppler axis (left of the
stripe, at the peak's row) and a short red tick in the gap under the stripe (at the peak's
code offset). They are drawn only outside the stripe, so they never hide a weak dot.

Palette images (8-bit BMP)
--------------------------
Instead of 3 bytes (red, green, blue) per pixel, the BMP stores one byte per pixel: an
index into a *palette* of 256 colours stored once in the file. That is 3x smaller and
much faster to write than RGB. We split the palette in two:

    indices 0..246   viridis colours for the data (247 brightness levels)
    indices 247..255 drawing colours: background, grid, text, separator,
                     SNR bar detected (green), SNR bar not detected (grey),
                     peak marker and sweep cursor (red), data-bit points (blue),
                     subframe preamble backdrop (faint dark green)

so data and annotations live in the same one-byte-per-pixel picture.

Two receivers in one stripe
---------------------------
A two-channel recording (`[input] channels = 2`) holds two receivers. Both are searched and
tracked, and each stripe shows both: the first in green, the second in magenta (red and blue
in equal parts, brighter than blue alone), on one colour scale for the two (the strongest
point of either is the brightest of both), added. Where both have a dot it is white; where
only one has, green or magenta. So two receivers that see a satellite at the same Doppler
and code offset give one white dot, and two that disagree give a green and a magenta one
side by side. The IQ windows show both receivers' prompts the same way; the SNR bars, their
values and the data-bit sweeps are one per receiver, in the same two colours. The palette's
data part is then a 15 x 15 grid (mix_levels: 15 x green level + magenta level, 15 levels
each) instead of the colormap's 247 levels. Everything that is painted takes a list with one
entry per receiver, so one receiver is simply a list of one.

Draw once, fill many times
--------------------------
Labels, scales and separators are identical in every superframe. SuperframeImage draws
them once into a template (_draw_template). For each superframe, render() only copies the
template, colours the stripes in (paint_stripes) and adds the SNR bars, their values and
the red markers (draw_overlays). Drawing text is slow; copying an array is not. Even the
SNR values ("15.8 dB") are drawn only once per different value, as small sprites that
are then pasted (snr_label).

The finished picture goes to a file (write_bmp; save() = render() + write_bmp()) and/or
to the live view window (to_bgra, live_view.py). On a GPU, GpuSuperframeImage
(bitmap_gpu.py) paints it there, with the template in GPU memory. It has no painting code
of its own: paint_stripes and draw_overlays are written so that the same code works on
numpy arrays and on torch tensors.
"""

import collections
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
from matplotlib import colormaps, font_manager
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from .correlator import Peak, snr_db_of
from .gps_ca_code import CODE_LENGTH
from .navigation import PREAMBLE_MS
from .tracking import HISTORY_MS, LAST_SECOND_MS

# Palette layout: data levels first, then nine reserved drawing colours.
DATA_LEVELS = 247
# Two receivers (a two-channel recording, iq_file.py): 15 levels each, the first green and the
# second magenta (red + blue), their 15 x 15 = 225 sums in place of the colormap's levels.
DUAL_LEVELS = 15
GREEN, MAGENTA = (DUAL_LEVELS - 1) * DUAL_LEVELS, DUAL_LEVELS - 1     # the brightest of each
(BACKGROUND, GRID, TEXT, SEPARATOR, SNR_DETECTED, SNR_NOT_DETECTED, MARKER,
 WAVE, SYNC) = range(247, 256)
DRAWING_COLOURS = [(0, 0, 0), (200, 200, 200), (255, 255, 255), (110, 110, 110),
                   (80, 200, 120), (130, 130, 130), (230, 30, 30), (70, 140, 255),
                   (0, 60, 25)]
# Each receiver's colours, by the number of receivers: its data bits, its SNR bar (when
# detected) and its SNR value. Two receivers have one colour each for all three.
RECEIVER_COLOURS = {1: [(WAVE, SNR_DETECTED, TEXT)], 2: [(GREEN,) * 3, (MAGENTA,) * 3]}

# Layout in pixels.
LABEL_WIDTH = 120          # empty margin with the big PRN number
SCALE_WIDTH = 80           # Doppler tick labels
SNR_GAP = 16               # space between the stripes and the IQ windows
IQ_GAP = 16                # space between the IQ windows and the SNR bars
IQ_CELL = 3                # IQ window: one density cell is 3 x 3 pixels ...
IQ_RANGE = 1.6             # ... and the edge is at 1.6 x the median prompt length
SNR_BAR_WIDTH = 18
SNR_BAR_GAP = 4            # two receivers: a bar each, side by side, this far apart
SNR_LABEL_WIDTH = 70       # room for the "15.8 dB" value next to each bar
SNR_LINE_HEIGHT = 18       # two receivers: their values one above the other
SNR_MAX_DB = 20.0          # a full bar; noise alone typically reaches 3-6 dB
TOP_MARGIN = 8
WAVE_SHARE = 0.2           # data-bit sweep: 20 % of a stripe's height ...
WAVE_AXIS_HEIGHT = 16      # ... with its seconds axis below it (ticks and labels)
SEPARATOR_HEIGHT = 16      # gap between stripes: code-offset marker, then the grey line
BOTTOM_HEIGHT = 48         # last stripe's marker, then the chip scale
MARKER_LENGTH = 6          # code-offset marker: 6 px tall, directly under the stripe
MARKER_WIDTH = 3           # ... and 3 px wide; the Doppler marker is 3 px tall ...
DOPPLER_MARKER_LENGTH = 8  # ... and 8 px long, in the tick area left of the stripe

DOPPLER_LABEL_MIN_SPACING_PX = 25
CHIP_GRID_STEP = 100       # vertical grid line every 100 chips
CHIP_LABEL_STEP = 200      # label every 200 chips
DOT_SPACING = 3            # grid lines are dotted: one pixel in three
TIME_FONT_SIZE = 18        # time stamp: two lines (date, time) in bold ...
TIME_LINE_SPACING = 4      # ... 4 px apart ...
TIME_RIGHT_MARGIN = 8      # ... right-aligned 8 px from the picture's right edge ...
TIME_TOP = 5               # ... and 5 px from the top: both fit above the first IQ window


def time_stamp_text(start_utc: datetime, time_s: float) -> str:
    """The time stamp's two lines: the date, then the time to 1/100 s with its zone, e.g.
    "2026-11-20\n14:34:30.25 UTC" for a recording that started at 14:34:30 UTC and a
    superframe 0.25 s into it. Hundredths, because a superframe is 50 ms long."""
    when = start_utc + timedelta(seconds=time_s)
    return f"{when:%Y-%m-%d}\n{when:%H:%M:%S}.{when.microsecond // 10000:02d} UTC"


def bmp_size_bytes(n_rows: int, n_cols: int) -> int:
    """File size of an 8-bit palette BMP: 54-byte header, 256 x 4-byte palette,
    then one byte per pixel with every row padded to a multiple of 4 bytes."""
    row_bytes = (n_cols + 3) // 4 * 4
    return 54 + 4 * 256 + row_bytes * n_rows


def font_path(bold: bool = False) -> str:
    """DejaVu Sans Mono ships with matplotlib, so no system font is needed. A fixed-width
    font: every digit is equally wide, so changing numbers (SNR values, the live view's
    status line) stay in place instead of jumping around."""
    return font_manager.findfont("DejaVu Sans Mono:bold" if bold else "DejaVu Sans Mono",
                                 fallback_to_default=False)


def _font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path(bold), size)


class Receiver(NamedTuple):
    """What one receiver contributes to a picture. A recording of two receivers on one clock
    (`[input] channels = 2`) has two of them; everything else has one."""
    superframes: dict[int, NDArray[np.float32]]     # {prn: [bins, n]}; on the GPU a tensor
    #                                                 [prns, bins, n] (bitmap_gpu.py)
    peaks: dict[int, Peak] = {}                     # Correlator.acquire()
    history: tuple | None = None                    # Tracker.history(); None: not tracked


def mix_levels(levels):
    """One picture's palette indices from each receiver's levels: one receiver's levels as they
    are; two receivers' as 15 x green level + magenta level, the palette's 15 x 15 sums."""
    mixed = levels[0]
    for more in levels[1:]:
        mixed = mixed * DUAL_LEVELS + more
    return mixed


def make_palette(colormap: str, n_receivers: int = 1) -> tuple[bytes, NDArray[np.uint32]]:
    """The picture's 256 colours: 247 colormap levels for the data + the 9 drawing colours;
    with two receivers the 15 x 15 sums of green (the first) and magenta (the second: red and
    blue alike) levels in place of the colormap's (indices: mix_levels; the rest black).

    returns: (palette, palette_bgra)
        palette:      256 x (R, G, B) bytes, for the BMP file
        palette_bgra: uint32 [256], one 32-bit word per colour with the bytes B, G, R, A in
                      memory. That is the screen's own pixel format (SDL ARGB8888 on
                      little-endian machines, Metal BGRA8Unorm, OpenGL GL_BGRA), so the
                      live view window uploads it unchanged.
    """
    if n_receivers == 2:
        green, magenta = np.divmod(np.arange(DATA_LEVELS), DUAL_LEVELS)
        data_rgb = np.round(np.stack([magenta, green, magenta], axis=1) * 255 / (DUAL_LEVELS - 1))
        data_rgb[DUAL_LEVELS * DUAL_LEVELS:] = 0                  # unused: black
    else:
        data_rgb = (colormaps[colormap](np.linspace(0.0, 1.0, DATA_LEVELS))[:, :3] * 255)
    palette = (data_rgb.astype(np.uint8).tobytes()
               + bytes(np.array(DRAWING_COLOURS, dtype=np.uint8).ravel()))
    rgb = np.frombuffer(palette, dtype=np.uint8).reshape(256, 3).astype(np.uint32)
    red, green, blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    palette_bgra = (np.uint32(255) << 24) | (red << 16) | (green << 8) | blue
    return palette, palette_bgra


def iq_half_width(prompts: NDArray[np.complex64],
                  valid: NDArray[np.bool_]) -> NDArray[np.float64]:
    """The scale of a PRN's IQ window and data-bit sweep: IQ_RANGE x the median length of
    its valid prompt vectors (the last second), so a locked satellite's two clusters (at
    +-A) always sit at about 60 % of the way to the edge, whatever its signal strength.

    prompts, valid: [prns, k]
    returns:        [prns] float64 (1.0 for a PRN without valid prompts)
    The median is taken with a sort (the invalid entries sorted to the end, then the
    middle one, or the mean of the middle two, like np.median) so that all PRNs are done
    at once and an empty row gives no warning.
    """
    count, length = prompts.shape
    n_valid = valid.sum(axis=1)
    ordered = np.sort(np.where(valid, np.abs(prompts).astype(float), np.inf), axis=1)
    rows = np.arange(count)
    low = ordered[rows, np.maximum(n_valid - 1, 0) // 2]
    high = ordered[rows, np.minimum(n_valid // 2, length - 1)]
    median = np.where(n_valid > 0, (low + high) / 2, 1.0)
    return IQ_RANGE * np.maximum(median, 1e-30)


class SuperframeImage:
    """Combined picture of all PRN superframes: template drawn once, stripes per call."""

    def __init__(self, prns: list[int], doppler_hz: NDArray[np.float64],
                 samples_per_frame: int, samples_per_chip: float,
                 colormap: str = "viridis", logarithmic: bool = False,
                 normalize_per_prn: bool = False, max_hold_s: float = 0.0, n_receivers: int = 1):
        self.prns = list(prns)
        self.n_receivers = n_receivers                # 2: the first green, the second magenta
        self.n_levels = DATA_LEVELS if n_receivers == 1 else DUAL_LEVELS    # of each receiver
        self.colours = RECEIVER_COLOURS[n_receivers]
        self.logarithmic = logarithmic
        self.normalize_per_prn = normalize_per_prn    # False: all stripes share one scale
        self.max_hold_s = max_hold_s                  # 0: every picture has its own scale
        self._held = collections.deque()              # (time_s, darkest, brightest values)
        self.n_bins = doppler_hz.size
        self.n_samples = samples_per_frame
        self.data_x = LABEL_WIDTH + SCALE_WIDTH        # left edge of the stripes
        # Above every stripe: its data-bit sweep and the sweep's seconds axis.
        # One sweep per receiver: two are stacked, a grey line between them.
        self.sweep_height = max(5, round(WAVE_SHARE * self.n_bins))     # 28 px
        self.wave_height = self.sweep_height * n_receivers + (n_receivers - 1)
        wave_block = self.wave_height + WAVE_AXIS_HEIGHT
        # Top row of every stripe and of its sweep, in the order the PRNs are listed.
        self.stripe_y = [TOP_MARGIN + wave_block
                         + k * (wave_block + self.n_bins + SEPARATOR_HEIGHT)
                         for k in range(len(self.prns))]
        self.wave_y = [y - wave_block for y in self.stripe_y]
        self.iq_x = self.data_x + self.n_samples + SNR_GAP      # left edge of the IQ windows
        self.iq_size = self.n_bins                              # square, as high as a stripe
        self.snr_x = self.iq_x + self.iq_size + IQ_GAP         # left edge of the SNR bars
        # One SNR bar per receiver, side by side: their left edges, and the room they take.
        self.bar_x = [self.snr_x + k * (SNR_BAR_WIDTH + SNR_BAR_GAP) for k in range(n_receivers)]
        self.bars_width = self.bar_x[-1] + SNR_BAR_WIDTH - self.snr_x
        self.palette, self.palette_bgra = make_palette(colormap, n_receivers)

        grid_rows, grid_hz, grid_chips, grid_cols = self._grid_positions(doppler_hz,
                                                                         samples_per_chip)
        self.grid_mask = np.zeros((self.n_bins, self.n_samples), dtype=bool)
        self.grid_mask[grid_rows, ::DOT_SPACING] = True          # dotted horizontal lines
        self.grid_mask[::DOT_SPACING, grid_cols] = True          # dotted vertical lines

        # Everything that never changes is drawn once; render() only fills it in.
        self.template = self._draw_template(grid_rows, grid_hz, grid_chips, grid_cols)
        self.value_font = _font(True, 13)
        self._labels: dict[tuple, NDArray[np.uint8]] = {}        # SNR texts -> sprite
        self.time_font = _font(True, TIME_FONT_SIZE)
        # The time stamp's corner: above the first stripe, from the IQ windows' left edge
        # to the picture's right edge (empty in the template; 52 x 245 px by default).
        self.time_size = (self.stripe_y[0] if self.prns else TOP_MARGIN,
                          self.template.shape[1] - self.iq_x)

    def _grid_positions(self, doppler_hz: NDArray[np.float64], samples_per_chip: float):
        """Where the grid lines and scale labels go inside a stripe.

        returns: (grid_rows, grid_hz, grid_chips, grid_cols)
            grid_rows, grid_hz:    image rows of the horizontal lines and their Doppler [Hz]
            grid_chips, grid_cols: chip values of the vertical lines and their image columns
        Image row r of a stripe shows Doppler bin (n_bins - 1 - r): highest at the top.
        """
        doppler_step = doppler_hz[1] - doppler_hz[0] if self.n_bins > 1 else 1.0
        label_step_hz = next((step for step in (500, 1000, 2000, 3000, 5000, 10000)
                              if step / doppler_step >= DOPPLER_LABEL_MIN_SPACING_PX), 10000)
        on_grid = np.isclose(np.mod(doppler_hz, label_step_hz), 0) | \
                  np.isclose(np.mod(doppler_hz, label_step_hz), label_step_hz)
        grid_rows = (self.n_bins - 1) - np.flatnonzero(on_grid)
        grid_chips = np.arange(0, CODE_LENGTH, CHIP_GRID_STEP)
        grid_cols = np.round(grid_chips * samples_per_chip).astype(int)
        return grid_rows, doppler_hz[on_grid], grid_chips, grid_cols

    def _draw_template(self, grid_rows, grid_hz, grid_chips, grid_cols) -> NDArray[np.uint8]:
        """Draw everything that is the same in every superframe: PRN labels, Doppler and
        chip scales, empty data-bit sweeps with their seconds axes, empty IQ windows, SNR
        bar outlines and separators.

        returns: [height, width] uint8 palette indices, the stripes still empty
        """
        stripes_bottom = self.stripe_y[-1] + self.n_bins
        width = self.snr_x + self.bars_width + SNR_LABEL_WIDTH
        height = stripes_bottom + BOTTOM_HEIGHT
        template = Image.new("P", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(template)
        small, scale_font, big = _font(False, 13), _font(False, 12), _font(True, 52)
        tiny = _font(False, 10)

        # Data-bit sweeps: a grey frame, "I" on the left, a tick and a label every second.
        sweep_s = HISTORY_MS // 1000
        for y in self.wave_y:
            bottom = y + self.wave_height
            draw.rectangle([(self.data_x - 1, y - 1), (self.data_x + self.n_samples, bottom)],
                           outline=SEPARATOR)
            for k in range(self.n_receivers):           # "I" beside each receiver's sweep
                middle = y + k * (self.sweep_height + 1) + self.sweep_height / 2
                draw.text((self.data_x - 9, middle), "I", font=scale_font, fill=TEXT,
                          anchor="rm")
            for second in range(sweep_s + 1):
                x = self.data_x + min(round(second * self.n_samples / sweep_s),
                                      self.n_samples - 1)
                draw.line([(x, bottom + 1), (x, bottom + 6)], fill=TEXT)
                # The label beside its tick (left of it for the last one, at the edge).
                last = second == sweep_s
                draw.text((x - 3 if last else x + 3, bottom + 3), f"{second} s", font=tiny,
                          fill=TEXT, anchor="rt" if last else "lt")

        for prn, y in zip(self.prns, self.stripe_y):
            centre_y = y + self.n_bins / 2
            # Big bold PRN number with a small "PRN" above it, centred in the left margin.
            draw.text((LABEL_WIDTH / 2, centre_y - 30), "PRN", font=small, fill=TEXT, anchor="mm")
            draw.text((LABEL_WIDTH / 2, centre_y + 12), f"{prn:02d}", font=big, fill=TEXT,
                      anchor="mm")
            # Doppler scale: a tick and a label at every grid row.
            for row, hz in zip(grid_rows, grid_hz):
                label = "0 Hz" if hz == 0 else f"{hz / 1000:+g} kHz"
                draw.line([(self.data_x - 6, y + row), (self.data_x - 1, y + row)], fill=TEXT)
                # Labels on the top/bottom edge are moved inside the stripe so they do
                # not run into the neighbouring stripe's labels.
                if row == 0:
                    anchor = "rt"
                elif row == self.n_bins - 1:
                    anchor = "rb"
                else:
                    anchor = "rm"
                draw.text((self.data_x - 9, y + row), label, font=scale_font, fill=TEXT,
                          anchor=anchor)

            # SNR bar outline(s) with a tick every 5 dB on the left (filled per superframe).
            for bar_x in self.bar_x:
                draw.rectangle([(bar_x, y), (bar_x + SNR_BAR_WIDTH - 1, y + self.n_bins - 1)],
                               outline=TEXT)
            for db in np.arange(5.0, SNR_MAX_DB, 5.0):
                tick_y = y + self.n_bins - 1 - round(db / SNR_MAX_DB * (self.n_bins - 1))
                draw.line([(self.snr_x - 4, tick_y), (self.snr_x - 1, tick_y)], fill=TEXT)

        # Separators: a grey line in the middle of each gap between two PRNs (between a
        # stripe and the next PRN's sweep).
        for y in self.wave_y[1:]:
            middle = y - SEPARATOR_HEIGHT // 2
            draw.line([(0, middle - 1), (width - 1, middle - 1)], fill=SEPARATOR)
            draw.line([(0, middle), (width - 1, middle)], fill=SEPARATOR)

        # Code-offset scale below the last stripe.
        scale_y = stripes_bottom + MARKER_LENGTH + 2       # below the last stripe's marker
        # The unit "chips" sits at the right end; a number that would run into it (e.g.
        # "1000" with 2048 samples per ms) keeps its tick but loses its label.
        unit_left = self.data_x + self.n_samples - draw.textlength("chips", font=small) - 2
        for chip, col in zip(grid_chips, grid_cols):
            labelled = chip % CHIP_LABEL_STEP == 0
            x = self.data_x + col
            draw.line([(x, scale_y), (x, scale_y + (9 if labelled else 5))], fill=TEXT)
            label_right = x + draw.textlength(f"{chip}", font=small) / 2
            if labelled and label_right < unit_left:
                draw.text((x, scale_y + 12), f"{chip}", font=small, fill=TEXT, anchor="mt")
        draw.text((self.data_x + self.n_samples, scale_y + 12), "chips", font=small,
                  fill=TEXT, anchor="rt")
        draw.text((self.iq_x + self.iq_size / 2, scale_y + 4), "I/Q", font=small, fill=TEXT,
                  anchor="mt")
        draw.text((self.iq_x + self.iq_size / 2, scale_y + 20), "last 1 s", font=scale_font,
                  fill=TEXT, anchor="mt")
        draw.text((self.snr_x + self.bars_width / 2, scale_y + 4), "SNR", font=small, fill=TEXT,
                  anchor="mt")
        draw.text((self.snr_x + self.bars_width / 2, scale_y + 20), f"0-{SNR_MAX_DB:g} dB",
                  font=scale_font, fill=TEXT, anchor="mt")

        pixels = np.asarray(template).copy()
        # Empty IQ windows and sweeps (only their axes); render() pastes the filled ones.
        nothing = (np.zeros((1, HISTORY_MS), np.complex64), np.zeros((1, HISTORY_MS), bool),
                   np.ones(1))
        empty_iq = self.iq_sprites([nothing] * self.n_receivers)[0]
        empty_wave = self.wave_sprites([nothing] * self.n_receivers, None)[0]
        for y, wave_y in zip(self.stripe_y, self.wave_y):
            pixels[y:y + self.n_bins, self.iq_x:self.iq_x + self.iq_size] = empty_iq
            pixels[wave_y:wave_y + self.wave_height,
                   self.data_x:self.data_x + self.n_samples] = empty_wave
        return pixels

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the picture in pixels."""
        return self.template.shape

    def save(self, superframes: dict[int, NDArray[np.float32]], path,
             peaks: dict[int, Peak] | None = None) -> None:
        """render() one receiver's picture and write it as an 8-bit BMP (write_bmp)."""
        self.write_bmp(self.render([Receiver(superframes, peaks or {})]), path)

    def render(self, receivers: list[Receiver], time_s: float | None = None,
               preambles: list | None = None, origin_ms: int = 0,
               clock_text: str | None = None) -> NDArray[np.uint8]:
        """Paint one superframe's picture: every PRN's superframe in its stripe, its
        data-bit sweep, its IQ window, its SNR bar (green if `peaks[prn].detected`, grey
        otherwise) with the value, red markers on the axes for each detected peak, and
        the time stamp.

        receivers: one Receiver, or two (as many as the picture was made for): two are
                 added in the stripes and IQ windows, the first in green, the second in
                 magenta, and have a sweep and an SNR bar each. The red markers are the
                 first's. A Receiver without peaks (tests) has its SNR computed here;
                 without a history its sweeps and IQ windows stay empty. A history is
                 (prompts [prns, 6000], valid [prns, 6000], ms), PRNs in the order of the
                 stripes.
        time_s:  when the superframe starts in the signal, for the max-hold of the colour
                 scale (hold_range). None = a single picture with its own scale.
        preambles: navigation.SubframeSync.update(*history) of the first receiver: per PRN
                 the verified subframe start, drawn as a faint green backdrop in the sweep
                 (None: none)
        origin_ms: the signal millisecond at the sweep's left edge (mod 6 s), e.g. the
                 subframe start once known (navigation.SubframeSync.origin_ms)
        clock_text: the time stamp (time_stamp_text) for the top-right corner; None =
                 none (the corner stays empty)
        returns: [height, width] uint8 palette indices, for write_bmp() and/or the live
                 view window (to_bgra())
        """
        image = self.template.copy()
        # One array [prns, bins, n] in the order of the stripes, as paint_stripes wants it.
        self.paint_stripes(image, [np.stack([receiver.superframes[prn] for prn in self.prns])
                                   for receiver in receivers], time_s)
        # SNR = strongest point / average power of the stripe, in dB. Noise alone already
        # has a maximum a few times above its average (typically 3.3 dB with 50 ms
        # superframes, 5.4 dB with 10 ms; measured), a satellite gives more.
        # find_peak has computed it already; without peaks (tests) compute it here.
        snr_db = [{prn: receiver.peaks[prn].snr_db if prn in receiver.peaks
                   else snr_db_of(receiver.superframes[prn]) for prn in self.prns}
                  for receiver in receivers]
        iq_sprites, wave_sprites = self.history_sprites(
            [receiver.history for receiver in receivers], preambles, origin_ms)
        time_sprite = self.time_sprite(clock_text) if clock_text else None
        self.draw_overlays(image, snr_db, [receiver.peaks for receiver in receivers],
                           self.snr_label, iq_sprites, wave_sprites, time_sprite)
        return image

    def history_sprites(self, histories: list, preambles=None, origin_ms: int = 0):
        """The IQ windows and data-bit sweeps of all PRNs, from each receiver's
        Tracker.history() (and the verified subframe starts, navigation.SubframeSync, as
        green backdrops): (iq [prns, n_bins, n_bins], wave [prns, wave_height, n_samples])
        uint8, or (None, None) without a history. Both share one scale per PRN and
        receiver, taken from the last second (iq_half_width), so the bits of the sweep sit
        at the height of the IQ window's clusters."""
        if histories[0] is None:
            return None, None
        last_second, whole = [], []          # (prompts, valid, half_width) of each receiver
        for prompts, valid, ms in histories:
            last = (ms - LAST_SECOND_MS + np.arange(LAST_SECOND_MS)) % prompts.shape[1]
            half_width = iq_half_width(prompts[:, last], valid[:, last])
            last_second.append((prompts[:, last], valid[:, last], half_width))
            whole.append((prompts, valid, half_width))
        # `ms`, the signal's next millisecond, is the same for all: they share one clock.
        return (self.iq_sprites(last_second),
                self.wave_sprites(whole, ms, preambles, origin_ms))

    def to_bgra(self, image: NDArray[np.uint8]) -> NDArray[np.uint32]:
        """Palette picture -> uint32 [height, width], one pixel per word with the bytes
        B, G, R, A: the live view window's texture format (live_view.py), 4 bytes per
        pixel instead of 16 for float RGBA."""
        return self.palette_bgra[image]

    def hold_range(self, time_s: float | None, low: list[float],
                   high: list[float]) -> tuple[list[float], list[float]]:
        """Max-hold for the colour scale, so the colours do not flicker.

        low, high: darkest and brightest value of this superframe, one entry per colour
                   scale (per stripe, or a single one). Plain numbers, so the CPU and the
                   GPU picture share this method.
        returns:   the smallest `low` and the largest `high` of the superframes painted in
                   the last `max_hold_s` seconds of signal, this one included.
        Without a time (a single picture) or with max_hold_s = 0 nothing is held.
        """
        if time_s is None or self.max_hold_s <= 0:
            return low, high
        if self._held and time_s < self._held[-1][0]:
            self._held.clear()                       # time ran backwards: a new run
        self._held.append((time_s, low, high))
        # Forget what is max_hold_s old or older: with 50 ms superframes and 1 s, the
        # current superframe and the 19 before it stay (20 x 50 ms = 1 s of signal).
        # The small tolerance keeps rounding in the time stamps from deciding that.
        while len(self._held) > 1 and self._held[0][0] <= time_s - self.max_hold_s + 1e-6:
            self._held.popleft()
        lows = [min(values) for values in zip(*(entry[1] for entry in self._held))]
        highs = [max(values) for values in zip(*(entry[2] for entry in self._held))]
        return lows, highs

    def paint_stripes(self, image, superframes: list, time_s: float | None = None,
                      grid_mask=None, xp=np) -> None:
        """Colour every PRN's superframe into its stripe of `image` (in place).

        superframes: per receiver [prns, bins, n] float32, in the order of the stripes; two
                     are painted on one scale and added (mix_levels)
        grid_mask:   [bins, n] bool, where the dotted grid lines go (default: our own)
        xp:          the array library that `image`, `superframes` and `grid_mask` belong to

        Like draw_overlays, this one function paints on the CPU (numpy arrays, xp = numpy)
        and on the GPU (torch tensors, xp = torch; GpuSuperframeImage calls it with its
        copies in GPU memory). It only uses what both libraries offer under the same name,
        so the colouring exists once and cannot differ between the two.
        """
        grid_mask = self.grid_mask if grid_mask is None else grid_mask
        values, low, high = self.colour_scale(superframes, time_s, xp)
        for k, y in enumerate(self.stripe_y):
            darkest, brightest = low[k % len(low)], high[k % len(high)]
            # Quantize to the palette's levels (0 = darkest, n_levels - 1 = strongest).
            scale = (self.n_levels - 1) / max(brightest - darkest, np.finfo(np.float32).tiny)
            levels = mix_levels([xp.round((v[k].clip(min=darkest) - darkest) * scale)
                                 for v in values])
            # Matrix row 0 is the lowest Doppler, image row 0 is the top: flip vertically.
            levels = xp.flip(levels, (0,))
            # Grid lines on top. Writing into the picture turns the levels into bytes.
            image[y:y + self.n_bins, self.data_x:self.data_x + self.n_samples] = \
                xp.where(grid_mask, GRID, levels)

    def colour_scale(self, superframes: list, time_s, xp):
        """The values that are coloured and their one scale: (values, one [prns, bins, n]
        per receiver; darkest per scale; brightest per scale). The scale is all receivers'
        together: the strongest point of any is the brightest colour of all, so a receiver
        with only noise stays dark next to one with a satellite."""
        tiny = np.finfo(np.float32).tiny
        if self.logarithmic:
            # Logarithmic scale: log10 squeezes the huge range between noise and a strong
            # peak (a factor of ~50) into a few units, so weak dots and the noise texture
            # become visible. The map runs from the weakest to the strongest log value
            # (typically a span of ~2.1, i.e. ~21 dB, with 50 ms superframes; ~26 dB
            # with 10 ms, whose noise varies more).
            values = [xp.log10(powers.clip(min=tiny)) for powers in superframes]
        else:
            values = superframes

        # Darkest and brightest value of the colour scale. normalize_per_prn: one pair per
        # stripe. Otherwise one pair shared by all stripes: the strongest correlation spike
        # of any PRN in this superframe becomes the brightest colour. Then the noise floor
        # looks the same in every stripe, and a dot's brightness compares satellites with
        # each other.
        rows = len(self.prns) if self.normalize_per_prn else 1
        high = [max(row) for row in zip(*(xp.amax(v.reshape(rows, -1), 1).tolist()
                                          for v in values))]
        # Linear scale: zero power is dark. Logarithmic: the weakest value is, but for zero
        # power, which has no logarithm: a receiver that delivers only zeros (switched off,
        # or its samples lost) stays dark and does not stretch the scale of the other.
        if self.logarithmic:
            low = [min(row) for row in zip(*(
                xp.amin(xp.where(powers > tiny, v, np.inf).reshape(rows, -1), 1).tolist()
                for powers, v in zip(superframes, values)))]
        else:
            low = [0.0] * len(high)
        # Max-hold: the scale follows the last second, not every single superframe.
        low, high = self.hold_range(time_s, low, high)
        # Nothing but zeros so far (low is still infinite): all dark.
        return values, [min(pair) for pair in zip(low, high)], high

    def snr_label(self, texts: tuple[str, ...]) -> NDArray[np.uint8]:
        """The receivers' SNR values (e.g. "15.8 dB"), one above the other in their colours,
        as a small picture [n_bins, SNR_LABEL_WIDTH] that is pasted next to the bars.
        Drawing text is slow, so every label is drawn only once and then re-used (one
        receiver has only a few hundred different ones)."""
        if texts not in self._labels:
            sprite = Image.new("P", (SNR_LABEL_WIDTH, self.n_bins), BACKGROUND)
            draw = ImageDraw.Draw(sprite)
            for k, (text, (_, _, colour)) in enumerate(zip(texts, self.colours)):
                line = k - (len(texts) - 1) / 2                  # lines around the middle
                draw.text((6, self.n_bins / 2 + line * SNR_LINE_HEIGHT), text,
                          font=self.value_font, fill=colour, anchor="lm")
            self._labels[texts] = np.asarray(sprite).copy()
        return self._labels[texts]

    def time_sprite(self, text: str) -> NDArray[np.uint8]:
        """The time stamp (time_stamp_text) as a small picture [time_size] for the empty
        corner above the first IQ window and SNR bar: right-aligned, in bold, in the text
        colour. Drawn anew for every picture (every time is a different text; ~0.1 ms)."""
        height, width = self.time_size
        sprite = Image.new("P", (width, height), BACKGROUND)
        ImageDraw.Draw(sprite).multiline_text((width - TIME_RIGHT_MARGIN, TIME_TOP), text,
                                              font=self.time_font, fill=TEXT, anchor="ra",
                                              align="right", spacing=TIME_LINE_SPACING)
        return np.asarray(sprite).copy()

    def iq_sprites(self, tracks: list[tuple]) -> NDArray[np.uint8]:
        """The IQ windows of all PRNs: where their prompt vectors lie, as small pictures
        [prns, n_bins, n_bins] of palette indices, pasted between stripe and SNR bar.

        tracks: per receiver (prompts, valid, half_width):
            prompts:    [prns, k] complex64, the 1 ms prompt vectors of the last second
            valid:      [prns, k] bool, which of them count (since the channel's latch)
            half_width: [prns] the edge of each window, from iq_half_width()

        Each square is divided into cells of IQ_CELL x IQ_CELL pixels; each cell is
        coloured by how many prompts fall into it (a 2-D histogram), from dark (none) to
        bright (the most). The square root of the count makes single points visible
        next to the dense clusters. Q points up, so row 0 is the top. Two receivers are
        counted each on its own scale and added (mix_levels), the larger count of the two
        the brightest. On the GPU path the result is copied there once (bitmap_gpu.py).
        """
        size = self.iq_size
        cells = size // IQ_CELL
        counts = np.stack([self.iq_counts(*track, cells) for track in tracks])
        count = counts.shape[1]                          # [receivers, prns, cells, cells]
        top = np.maximum(counts.max(axis=(0, 2, 3)), 1)[:, None, None]
        levels = mix_levels(np.round((self.n_levels - 1) * np.sqrt(counts / top))).astype(np.uint8)
        sprites = np.zeros((count, size, size), np.uint8)
        offset = (size - cells * IQ_CELL) // 2           # centre the cells in the square
        sprites[:, offset:offset + cells * IQ_CELL, offset:offset + cells * IQ_CELL] = \
            np.repeat(np.repeat(levels, IQ_CELL, 1), IQ_CELL, 2)
        # Dotted I and Q axes through the centre, only where no prompt is.
        centre = size // 2
        axis = np.zeros((size, size), bool)
        axis[centre, ::DOT_SPACING] = True
        axis[::DOT_SPACING, centre] = True
        sprites[axis & (sprites == 0)] = GRID
        return sprites

    @staticmethod
    def iq_counts(prompts, valid, half_width, cells):
        """How many of each PRN's prompts fall into each cell of its IQ window: [prns,
        cells, cells] (a 2-D histogram, all PRNs in one bincount), the edge at
        +-half_width."""
        count = prompts.shape[0]
        half = half_width[:, None]
        rows = np.arange(count)
        # Which cell every prompt falls into: column from I, row from Q (top = largest).
        scale = cells / (2 * half)
        col = np.floor((prompts.real + half) * scale)
        row = np.floor((half - prompts.imag) * scale)
        inside = valid & (col >= 0) & (col < cells) & (row >= 0) & (row < cells)
        cell = ((rows[:, None] * cells + row) * cells + col)[inside].astype(np.int64)
        return np.bincount(cell, minlength=count * cells * cells).reshape(count, cells, cells)

    def wave_sprites(self, tracks: list[tuple], ms: int | None,
                     preambles: list | None = None, origin_ms: int = 0) -> NDArray[np.uint8]:
        """The data-bit sweeps of all PRNs: the I part of their prompt vectors over one
        subframe (6 s), as small pictures [prns, wave_height, n_samples] of palette indices,
        pasted above the stripes. Two receivers have a sweep each, one above the other with
        a grey line between them, on one time axis with one cursor.

        tracks: per receiver (prompts, valid, half_width):
            prompts:    [prns, 6000] complex64, entry p = signal millisecond t, t mod 6000 = p
            valid:      [prns, 6000] bool, which of them count (since the channel's latch)
            half_width: [prns] the scale, from iq_half_width(): the same as the IQ window's
        ms:         the next millisecond of the signal (Tracker.history()); the newest
                    entry is ms - 1, where the red cursor goes. None: no cursor
        preambles:  per PRN the first receiver's verified subframe starts
                    (navigation.SubframeSync): their 160 ms get a faint dark-green backdrop
                    (wrapping around the right edge if need be), under the points, the zero
                    line and the cursor. Where a preamble's polarity is known, the first
                    receiver's data are drawn with a logic 1 upwards (inverted if the
                    channel sees a 1 as -I); without it, and for the second receiver, they
                    are drawn as they come
        origin_ms:  the signal millisecond drawn at the left edge (mod 6 s): 0 = plain
                    signal time mod 6 s; once the subframe start is known, that start

        Like an oscilloscope sweep: entry p goes to column p * n_samples / 6000 (about
        three milliseconds per pixel column), I upwards from the dotted zero line, as a
        point in the receiver's colour (one receiver: blue); a value beyond the scale stays
        at the edge. Since the entries are ordered by signal time modulo 6 s, the picture
        needs no reordering: the newest points are left of the cursor, the previous sweep is
        still visible right of it.
        """
        count, length = tracks[0][0].shape
        height, width = self.wave_height, self.n_samples
        centre = self.sweep_height // 2
        column = (np.arange(length) - origin_ms) % length * width // length
        # Starts as the grey line between two sweeps; each sweep then fills its own rows.
        sprites = np.full((count, height, width), SEPARATOR, np.uint8)
        for k, ((prompts, valid, half_width), (colour, _, _)) in enumerate(zip(tracks,
                                                                               self.colours)):
            top = k * (self.sweep_height + 1)
            sweep = sprites[:, top:top + self.sweep_height]          # a view: rows of `sprites`
            sweep[:] = BACKGROUND
            polarity = np.ones(count, np.float32)      # raw, until a preamble tells better
            for prn, found in enumerate(preambles or []):
                for preamble in found:
                    span = np.arange(preamble.start_ms, preamble.start_ms + PREAMBLE_MS)
                    sweep[prn][:, np.unique((span - origin_ms) % length * width // length)] = SYNC
                    if preamble.polarity and k == 0:
                        polarity[prn] = preamble.polarity   # logic 1 upwards
            sweep[:, centre, ::DOT_SPACING] = GRID                   # dotted zero line
            # Row of every entry (I upwards, clipped to the sweep) and its pixel in the flat
            # array of all sprites; then one assignment for the valid ones.
            scale = ((centre - 1) / half_width).astype(np.float32)[:, None] * polarity[:, None]
            row = np.clip(centre - np.round(prompts.real * scale),
                          0, self.sweep_height - 1).astype(np.int64)
            pixel = (np.arange(count)[:, None] * height + top + row) * width + column
            sprites.reshape(-1)[pixel[valid]] = colour
        if ms is not None:
            sprites[:, :, (ms - 1 - origin_ms) % length * width // length] = MARKER
        return sprites

    def draw_overlays(self, image, snr_db: list[dict[int, float]], peaks: list[dict[int, Peak]],
                      label, iq_sprites=None, wave_sprites=None, time_sprite=None) -> None:
        """Data-bit sweeps, IQ windows, SNR bars with their values, the red peak markers
        (the first receiver's) and the time stamp, drawn into `image` (in place).
        `snr_db` and `peaks` hold one entry per receiver, each with a bar of its own. Only
        slice assignments are used, so `image` can be a numpy array or a torch tensor on
        the GPU; `label(texts)` returns the matching sprite, `iq_sprites`
        [prns, n_bins, n_bins] and `wave_sprites` [prns, wave_height, n_samples] are in the
        order of the stripes, `time_sprite` [time_size] is the time stamp, all in the same
        kind of array (None: keep the empty windows and corner of the template)."""
        if time_sprite is not None:
            height, width = self.time_size
            image[0:height, self.iq_x:self.iq_x + width] = time_sprite
        if iq_sprites is not None:
            for k, y in enumerate(self.stripe_y):
                image[y:y + self.n_bins, self.iq_x:self.iq_x + self.iq_size] = iq_sprites[k]
        if wave_sprites is not None:
            for k, y in enumerate(self.wave_y):
                image[y:y + self.wave_height, self.data_x:self.data_x + self.n_samples] = \
                    wave_sprites[k]

        inner_height = self.n_bins - 2                  # inside the bar's 1-pixel outline
        for prn, y in zip(self.prns, self.stripe_y):
            bar_bottom = y + self.n_bins - 1
            for x, snr, found, (_, detected, _) in zip(self.bar_x, snr_db, peaks, self.colours):
                filled = round(np.clip(snr[prn] / SNR_MAX_DB, 0.0, 1.0) * inner_height)
                peak = found.get(prn)
                colour = detected if peak is not None and peak.detected else SNR_NOT_DETECTED
                image[bar_bottom - filled:bar_bottom, x + 1:x + SNR_BAR_WIDTH - 1] = colour
            # The value(s) next to the bars (the label column is empty in the template).
            # Padded to a fixed width (" 9.4 dB", "17.2 dB"): with the fixed-width font the
            # decimal point and "dB" stay in the same place for every value.
            label_x = self.snr_x + self.bars_width
            image[y:y + self.n_bins, label_x:label_x + SNR_LABEL_WIDTH] = label(
                tuple(f"{snr[prn]:4.1f} dB" for snr in snr_db))

        # Red peak markers for the detected PRNs. They are drawn only *outside* the stripe,
        # so they never cover a (possibly weak) dot.
        for prn, y in zip(self.prns, self.stripe_y):
            peak = peaks[0].get(prn)
            if peak is None or not peak.detected:
                continue
            # Doppler: a short horizontal line in the tick area left of the stripe, at the
            # peak's row (image row 0 is the highest Doppler bin).
            row = y + (self.n_bins - 1 - peak.bin_index)
            rows = slice(max(row - 1, y), min(row + 2, y + self.n_bins))
            image[rows, self.data_x - DOPPLER_MARKER_LENGTH:self.data_x] = MARKER
            # Code offset: a short vertical tick in the gap directly under the stripe.
            col = self.data_x + peak.sample_index
            cols = slice(max(col - MARKER_WIDTH // 2, self.data_x),
                         min(col + MARKER_WIDTH // 2 + 1, self.data_x + self.n_samples))
            stripe_bottom = y + self.n_bins
            image[stripe_bottom:stripe_bottom + MARKER_LENGTH, cols] = MARKER

    def write_bmp(self, image: NDArray[np.uint8], path) -> None:
        """Write the finished picture as an 8-bit palette BMP."""
        height, width = image.shape
        picture = Image.frombuffer("P", (width, height), np.ascontiguousarray(image),
                                   "raw", "P", 0, 1)
        picture.putpalette(self.palette)
        picture.save(path, format="BMP")

