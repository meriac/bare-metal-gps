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
# Live IQ samples from an RTL-SDR through rtl_tcp, cut into superframe blocks.

"""Live reception: IQ samples from an RTL-SDR, as they arrive.

Instead of a recording (iq_file.py), gnss-acq can listen to an RTL-SDR stick directly
(`[input] source = rtl_tcp`). The samples are the same unsigned bytes I0 Q0 I1 Q1 ... as
in a cu8 recording, so everything after this module works unchanged.

Why rtl_tcp
-----------
rtl_tcp is a small program from the standard rtl-sdr tools (macOS: `brew install
librtlsdr`, Debian/Ubuntu: `apt install rtl-sdr`). It opens the stick and serves its
samples over a network socket, on this computer or on another one near the antenna. We
only need Python's own socket module to talk to it: no Python driver that has to find and
match a C library. The RTL-SDR Blog V4 needs rtl-sdr 2.0 or newer.

The protocol
------------
  rtl_tcp -> us   12 bytes once: "RTL0", tuner type, number of gain steps (big-endian),
                  then the raw sample bytes without any framing
  us -> rtl_tcp   commands of 5 bytes: 1 byte command, 4 bytes value (big-endian):
                  0x01 centre frequency [Hz]     0x02 sample rate [Hz]
                  0x03 gain mode (1 = manual)    0x04 gain [0.1 dB]
                  0x05 crystal correction [ppm]  0x0e bias tee (1 = on)

The bias tee puts 4.5 V on the antenna plug: an active GPS antenna needs it. Never switch
it on into an antenna that is a DC short.

Live means: the signal does not wait
------------------------------------
A recording can be read as slowly as we like. A stick keeps sending 4 MB per second. So a
reader thread does nothing but take the bytes from the socket, cut them into
superframe-sized blocks and keep the newest few (BUFFER_SUPERFRAMES). If the processing is
slower than real time, the oldest waiting superframe is thrown away and counted
(`dropped`): we always look at the freshest signal. Whole superframes are dropped, never
parts: a superframe is a whole number of 1 ms code periods, so the code phase of every
satellite continues where it was.

Gain and input level
--------------------
`rtl_gain_db = auto` lets the tuner chip set its gain itself. That gain cannot be read
back: rtl_tcp has no return channel and the driver only remembers values that were set.
What we can measure is the result: input_level() reports how strongly the samples fill
the 8-bit range (dBFS: 0 = full scale) and how many are clipped. The recording used in
this project sits at -31 dBFS.

Measured with an RTL-SDR Blog V4 and an active GPS antenna (indoors, bias tee on):

    rtl_gain_db    0      20.7    40.2    49.6    auto
    level [dBFS]  -48.1  -47.9   -45.3   -43.3   -33.1

-48 dBFS is the floor: the bytes only flip between 127 and 128. Even the highest manual
gain stays 10 dB below `auto` (in manual mode the driver fixes the tuner's last amplifier
stage at a lower gain), so `auto` is the default here: it is the only setting that fills
the 8-bit range about as well as the recording. Switching the bias tee on raised the
level by 4 to 6 dB at the higher gains: the antenna's amplifier is then powered.
"""

import collections
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone

import numpy as np
from numpy.typing import NDArray

from .iq_file import CU8_OFFSET, bytes_to_complex

# rtl_tcp commands (see the protocol above).
SET_FREQUENCY, SET_SAMPLE_RATE, SET_GAIN_MODE, SET_GAIN, SET_PPM = 0x01, 0x02, 0x03, 0x04, 0x05
SET_BIAS_TEE = 0x0e
TUNER_NAMES = {1: "E4000", 2: "FC0012", 3: "FC0013", 4: "FC2580", 5: "R820T", 6: "R828D"}

SETTLE_S = 0.5             # thrown away at the start: the tuner settles after retuning
BUFFER_SUPERFRAMES = 4     # received superframes that may wait for processing
START_TIMEOUT_S = 8.0      # how long a freshly started rtl_tcp may take to listen
NO_DATA_TIMEOUT_S = 3.0    # no samples for this long: the stick or the server is gone

INSTALL_HINT = ("install the rtl-sdr tools, version 2.0 or newer for the RTL-SDR Blog V4 "
                "(macOS: brew install librtlsdr, Debian/Ubuntu: apt install rtl-sdr)")


class LiveInputError(RuntimeError):
    """Live reception cannot start; the message says why in plain words."""


def input_level(raw: bytes) -> tuple[float, float]:
    """How well the samples fill the 8-bit range.

    raw:     cu8 bytes (I and Q alike)
    returns: (level in dBFS, clipped samples in percent). The level is the RMS value
             relative to full scale (0 dBFS); clipped samples are bytes at 0 or 255.
    """
    values = np.frombuffer(raw, dtype=np.uint8)
    centred = values.astype(np.float32) - CU8_OFFSET
    rms = float(np.sqrt(np.mean(np.square(centred)))) if values.size else 0.0
    level_dbfs = float(20 * np.log10(max(rms, 1e-3) / CU8_OFFSET))
    clipped = int(np.count_nonzero((values == 0) | (values == 255)))
    return level_dbfs, 100.0 * clipped / max(values.size, 1)


class RtlTcpStream:
    """Live IQ samples from rtl_tcp, delivered in superframe-sized blocks like IqFile."""

    def __init__(self, address: str, sample_rate_hz: float, center_freq_hz: float,
                 gain_db: float | None, bias_tee: bool, ppm: int, start_server: bool,
                 record_file: str | None, samples_per_superframe: int, every_nth: int = 1,
                 settle_s: float = SETTLE_S):
        self.address = address
        self.sample_rate_hz = sample_rate_hz
        self.samples_per_superframe = samples_per_superframe
        self.every_nth = every_nth
        self.settle_s = settle_s
        self.dropped = 0                       # superframes thrown away: processing too slow
        self.level_dbfs = None                 # input level of the last delivered block
        self.clipped_percent = 0.0
        self.ended = None                      # why the stream stopped, if it did
        # The computer's clock (UTC) when the first sample of superframe 0 arrived: the
        # start of the pictures' time stamps. None until then.
        self.start_utc = None

        self._server = None                    # the rtl_tcp process, if we started it
        self._server_log = None
        self._socket = None
        self._record = None
        self._thread = None
        self._stop = threading.Event()
        self._blocks = collections.deque()     # (superframe index, raw bytes), newest last
        self._changed = threading.Condition()

        host, _, port = address.rpartition(":")
        try:
            if start_server:
                self._start_server(host, int(port))
            # A server we just started needs a moment before it listens; one that should
            # already be running is either there or not.
            tuner = self._connect(host, int(port), START_TIMEOUT_S if start_server else 0.0)
            self._configure(center_freq_hz, gain_db, bias_tee, ppm)
            if record_file:
                self._record = open(record_file, "wb")
        except BaseException:
            self.close()
            raise

        gain = f"gain {gain_db:g} dB" if gain_db is not None else "gain auto (value not readable)"
        self.description = (
            f"rtl_tcp at {address} ({'started here' if start_server else 'already running'}), "
            f"{center_freq_hz / 1e6:g} MHz, {sample_rate_hz / 1e6:g} MS/s, {gain}, "
            f"bias tee {'on' if bias_tee else 'off'}, tuner {tuner}")
        self._thread = threading.Thread(target=self._receive, name="gnss-acq live input",
                                        daemon=True)
        self._thread.start()

    # --- start-up -----------------------------------------------------------------------
    def _start_server(self, host: str, port: int) -> None:
        program = shutil.which("rtl_tcp")
        if program is None:
            raise LiveInputError(f"rtl_tcp not found: {INSTALL_HINT}")
        # Its messages go to a temporary file, so we can quote them if it fails.
        self._server_log = tempfile.TemporaryFile(mode="w+")
        self._server = subprocess.Popen([program, "-a", host, "-p", str(port)],
                                        stdout=self._server_log, stderr=subprocess.STDOUT)

    def _server_messages(self) -> str:
        if self._server_log is None:
            return ""
        self._server_log.seek(0)
        return " | ".join(line.strip() for line in self._server_log.read().splitlines()
                          if line.strip())

    def _connect(self, host: str, port: int, wait_s: float) -> str:
        """Connect and read the 12-byte header. returns: the tuner's name."""
        deadline = time.monotonic() + wait_s
        while True:
            if self._server is not None and self._server.poll() is not None:
                raise LiveInputError(f"rtl_tcp stopped right away: {self._server_messages()} "
                                     f"(is the stick plugged in and not used by another program?)")
            try:
                self._socket = socket.create_connection((host, port), timeout=NO_DATA_TIMEOUT_S)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise LiveInputError(f"no rtl_tcp at {self.address} ({error}); start it or "
                                         f"set rtl_start = true") from None
                time.sleep(0.2)
        try:
            magic, tuner_type, _gain_steps = struct.unpack(">4sII", self._receive_exact(12))
        except (OSError, EOFError) as error:
            raise LiveInputError(f"no answer from {self.address} ({error})") from None
        if magic != b"RTL0":
            raise LiveInputError(f"{self.address} is not an rtl_tcp server (got {magic!r})")
        return TUNER_NAMES.get(tuner_type, f"unknown ({tuner_type})")

    def _command(self, command: int, value: int) -> None:
        self._socket.sendall(struct.pack(">BI", command, value & 0xFFFFFFFF))

    def _configure(self, center_freq_hz: float, gain_db: float | None, bias_tee: bool,
                   ppm: int) -> None:
        self._command(SET_SAMPLE_RATE, round(self.sample_rate_hz))
        self._command(SET_FREQUENCY, round(center_freq_hz))
        self._command(SET_PPM, ppm)
        if gain_db is None:
            self._command(SET_GAIN_MODE, 0)                # the tuner's automatic gain
        else:
            self._command(SET_GAIN_MODE, 1)
            self._command(SET_GAIN, round(gain_db * 10))   # in tenths of a dB
        self._command(SET_BIAS_TEE, int(bias_tee))

    # --- the reader thread ----------------------------------------------------------------
    def _receive_exact(self, n_bytes: int) -> bytes:
        data = bytearray(n_bytes)
        view, filled = memoryview(data), 0
        while filled < n_bytes:
            received = self._socket.recv_into(view[filled:])
            if received == 0:
                raise EOFError("rtl_tcp closed the connection")
            filled += received
        return bytes(data)

    def _receive(self) -> None:
        """Take the samples from the socket as fast as they come; keep the newest blocks."""
        block_bytes = 2 * self.samples_per_superframe          # I and Q byte per sample
        try:
            self._receive_exact(2 * round(self.settle_s * self.sample_rate_hz))
            self.start_utc = datetime.now(timezone.utc)
            index = 0
            while not self._stop.is_set():
                raw = self._receive_exact(block_bytes)
                if self._record is not None:
                    self._record.write(raw)            # every sample, also dropped ones
                if index % self.every_nth == 0:
                    with self._changed:
                        if len(self._blocks) == BUFFER_SUPERFRAMES:
                            self._blocks.popleft()     # too slow: the oldest one goes
                            self.dropped += 1
                        self._blocks.append((index, raw))
                        self._changed.notify()
                index += 1
        except (OSError, EOFError) as error:
            if not self._stop.is_set():
                self.ended = f"no more samples from rtl_tcp ({error})"
        finally:
            with self._changed:
                self._changed.notify_all()

    def _next_block(self):
        """Wait for the next block -> (index, raw bytes), or None when the stream is over."""
        with self._changed:
            while not self._blocks:
                if self.ended or self._stop.is_set():
                    return None
                self._changed.wait(0.1)
            return self._blocks.popleft()

    # --- for gnss-acq ---------------------------------------------------------------------
    def read_frames(self, n_frames: int, samples_per_frame: int) -> NDArray[np.complex64]:
        """The next `n_frames` frames [n_frames, n] (complex64), e.g. for prns = auto."""
        n_bytes = 2 * n_frames * samples_per_frame
        raw = b""
        while len(raw) < n_bytes:
            item = self._next_block()
            if item is None:
                raise LiveInputError(self.ended or "live input was closed")
            raw += item[1]
        samples = bytes_to_complex(np.frombuffer(raw[:n_bytes], dtype=np.uint8), CU8_OFFSET)
        return samples.reshape(n_frames, samples_per_frame)

    def superframes(self, frames_per_superframe: int, samples_per_frame: int,
                    duration_s: float = 0.0):
        """Yield (index, time_s, block) for each received superframe, like IqFile (block:
        [1, frames, n], as an RTL-SDR stick is one receiver).

        `index` counts the superframes since reception started (dropped and skipped ones
        included) and time_s = index * superframe length. duration_s > 0 ends the stream
        after that much signal; 0 runs until close() or until the samples stop.
        """
        superframe_s = self.samples_per_superframe / self.sample_rate_hz
        first_time_s = None
        while True:
            item = self._next_block()
            if item is None:
                return
            index, raw = item
            time_s = index * superframe_s
            first_time_s = time_s if first_time_s is None else first_time_s
            if duration_s > 0 and time_s - first_time_s >= duration_s:
                return
            self.level_dbfs, self.clipped_percent = input_level(raw)
            block = bytes_to_complex(np.frombuffer(raw, dtype=np.uint8), CU8_OFFSET)
            yield index, time_s, block.reshape(1, frames_per_superframe, samples_per_frame)

    def skip_to_now(self) -> None:
        """Forget the blocks that piled up (e.g. while gnss-acq was still starting) and
        count the drops from here: the processing starts with the freshest signal."""
        with self._changed:
            self._blocks.clear()
            self.dropped = 0

    def close(self) -> None:
        """Stop receiving; also stops rtl_tcp if we started it."""
        self._stop.set()
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)    # wakes the reader thread
            except OSError:
                pass
        # Wait for the reader before closing the socket: closing it under a thread that
        # is still waiting on it would leave that thread stuck until its timeout.
        if self._thread is not None:
            self._thread.join(timeout=NO_DATA_TIMEOUT_S + 1)
        if self._socket is not None:
            self._socket.close()
        if self._record is not None:
            self._record.close()
        if self._server is not None:
            self._server.terminate()
            try:
                self._server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._server.kill()
        if self._server_log is not None:
            self._server_log.close()
