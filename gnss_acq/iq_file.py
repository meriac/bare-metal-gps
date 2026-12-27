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
# Reads raw IQ recordings (cu8/cs8/cs16, one or two channels) as complex64 blocks, one
# superframe at a time.

"""Reading raw RTL-SDR IQ recordings as complex baseband samples.

What is IQ data?
----------------
The RTL-SDR mixes the antenna signal around 1575.42 MHz (GPS L1) down to 0 Hz with two
mixers that are 90 degrees apart: the "in-phase" (I) and "quadrature" (Q) branch.
Each sample is therefore a pair (I, Q), which we treat as one complex number

    x = I + j*Q

A complex sample can represent *negative* frequencies: a satellite whose Doppler shift
is -3 kHz shows up as a phasor rotating clockwise, one at +3 kHz rotating
counter-clockwise. With only real samples both would look identical.

File formats
------------
  cu8 : interleaved unsigned 8-bit integers I0 Q0 I1 Q1 ...   (rtl_sdr's default and this
        project's default, centred on 127.5)
  cs8 : interleaved signed 8-bit integers   (centred on 0)
  cs16: interleaved signed 16-bit integers, little-endian (centred on 0)

Two channels
------------
A receiver with two inputs sampled on one clock can record both into one file, each
instant's samples side by side: I0 Q0 (channel 1), I0 Q0 (channel 2), I1 Q1 (channel 1),
... (`[input] channels = 2`). Both are then searched, and each PRN's stripe shows the two
in two colours (bitmap.py): where the channels agree, their dots lie on top of each other.

The file is memory-mapped (np.memmap), so even a recording of several GB is not loaded
into RAM:
only the slice we are currently processing is read from disk.

When was it recorded?
---------------------
The samples carry no clock time, only their position. The file name does: recordings are
named `gnss_YYYY-MM-DD_HH-MM-SS-2048000Hz.cu8` by the documented `rtl_sdr` command, in
UTC (`date -u`). A name may also carry a sample counter after the time
(`gnss_..._HH-MM-SS_<counter>-2048000Hz.cu8`). `recording_start_utc()` reads that start
time for the time stamp in the pictures (`[output] time_stamp`).
"""

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

CU8_OFFSET = 127.5            # unsigned bytes are centred on 127.5: subtract it

# gnss_2026-11-20_14-34-30-2048000Hz.cu8 or gnss_2026-11-20_14-34-30_7398604800-...: the
# date and time right after "gnss_".
START_TIME_IN_NAME = re.compile(r"^gnss_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(?:[_.-]|$)")


def recording_start_utc(path) -> datetime | None:
    """The UTC date and time in a recording's file name (see the module docstring), or None
    when the name holds none (or an impossible one, such as month 13)."""
    match = START_TIME_IN_NAME.match(Path(path).name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def bytes_to_complex(interleaved: NDArray, offset: float) -> NDArray[np.complex64]:
    """Interleaved I0 Q0 I1 Q1 ... integers [2n] -> complex samples [n] (complex64).

    Convert the bytes to float32 (removing the cu8 offset), then reinterpret each
    neighbouring (I, Q) float pair as one complex64 number. `.view()` does this without
    copying: complex64 is literally two float32 values in memory. Used for recordings
    (IqFile) and for live samples (iq_live.py).
    """
    return (interleaved.astype(np.float32) - offset).view(np.complex64)


class IqFile:
    """A recording of complex IQ samples, read in superframe-sized blocks."""

    def __init__(self, path: str, sample_format: str, sample_rate_hz: float, channels: int = 1):
        if sample_format == "cs8":
            dtype, self.offset = np.dtype(np.int8), 0.0
        elif sample_format == "cu8":
            dtype, self.offset = np.dtype(np.uint8), CU8_OFFSET    # so that 0 = no signal
        elif sample_format == "cs16":
            dtype, self.offset = np.dtype("<i2"), 0.0
        else:
            raise ValueError(f"unknown sample format {sample_format!r} (use cu8, cs8 or cs16)")
        if channels not in (1, 2):
            raise ValueError(f"a recording has 1 or 2 channels, not {channels}")

        self.path = path
        self.sample_rate_hz = sample_rate_hz
        self.channels = channels
        # [instants, channels, 2]: I and Q of each channel, side by side at each instant.
        # Mapped as bytes first: a recording that was cut short may end inside an instant.
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        instant = 2 * channels * dtype.itemsize                              # bytes
        self.raw = raw[:raw.size // instant * instant].view(dtype).reshape(-1, channels, 2)
        self.n_samples = self.raw.shape[0]            # one sample per channel and instant

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz

    def read(self, first_sample: int, n_samples: int, channel: int = 0) -> NDArray[np.complex64]:
        """Return `n_samples` complex64 samples of `channel` (0 = the first) starting at
        `first_sample`."""
        interleaved = self.raw[first_sample:first_sample + n_samples, channel].reshape(-1)
        return bytes_to_complex(interleaved, self.offset)

    def superframe_range(self, start_s: float, duration_s: float,
                         samples_per_superframe: int, every_nth: int = 1) -> range:
        """Indices of the complete superframes between start_s and start_s + duration_s.

        duration_s = 0 means "until the end of the recording". every_nth = N keeps only
        every N-th superframe (1 = all of them, 2 = every second, 10 = every 10th).
        """
        first_sample = round(start_s * self.sample_rate_hz)
        last_sample = self.n_samples
        if duration_s > 0:
            last_sample = min(last_sample, first_sample + round(duration_s * self.sample_rate_hz))
        n_superframes = max(0, (last_sample - first_sample) // samples_per_superframe)
        first_index = first_sample // samples_per_superframe
        return range(first_index, first_index + n_superframes, every_nth)

    def superframes(self, indices: range, frames_per_superframe: int,
                    samples_per_frame: int):
        """Yield (index, time_s, block) for the superframes `indices` (see superframe_range).

        `block` has shape [channels, frames_per_superframe, samples_per_frame]: per channel
        one row per 1 ms code period (frame). Superframe `index` starts at sample
        index * samples_per_superframe, so indices are stable no matter where you start.

        The file is memory-mapped, so only these superframes are read. In a time-lapse
        (every N-th superframe) the ones in between are never touched: every 10th
        superframe reads a tenth of the file.
        """
        samples_per_superframe = frames_per_superframe * samples_per_frame
        for index in indices:
            first_sample = index * samples_per_superframe
            block = np.stack([self.read(first_sample, samples_per_superframe, channel)
                              for channel in range(self.channels)])
            yield (index,
                   first_sample / self.sample_rate_hz,
                   block.reshape(self.channels, frames_per_superframe, samples_per_frame))
