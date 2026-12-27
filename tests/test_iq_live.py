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
# Tests: live input through rtl_tcp, against a stand-in server (no hardware needed).

"""Live reception without a stick: FakeRtlTcp speaks rtl_tcp's protocol and sends samples
we know, so the client (gnss_acq/iq_live.py) can be checked byte by byte."""

import dataclasses
import re
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_acq import iq_live  # noqa: E402
from gnss_acq.config import load_config  # noqa: E402
from gnss_acq.iq_file import IqFile  # noqa: E402
from gnss_acq.iq_live import (BUFFER_SUPERFRAMES, LiveInputError, RtlTcpStream,  # noqa: E402
                              input_level)

FS = 2.048e6
SUPERFRAME = 4096                 # samples per superframe in these tests (2 frames of 2048)
BLOCK_BYTES = 2 * SUPERFRAME
SHIPPED = Path(__file__).resolve().parent.parent / "gnss_acq.conf"


class FakeRtlTcp:
    """Stands in for rtl_tcp: sends the 12-byte header and then `payload` (once, or again
    and again with repeat=True, pausing pause_s in between), and remembers the commands
    the client sends."""

    def __init__(self, payload: bytes, repeat: bool = False, magic: bytes = b"RTL0",
                 pause_s: float = 0.0):
        self.payload, self.repeat, self.magic, self.pause_s = payload, repeat, magic, pause_s
        self.commands = []                           # (command, value)
        self.stop = threading.Event()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.address = "127.0.0.1:%d" % self.listener.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        connection, _ = self.listener.accept()
        threading.Thread(target=self.read_commands, args=(connection,), daemon=True).start()
        try:
            connection.sendall(self.magic + struct.pack(">II", 6, 29))     # 6 = R828D tuner
            while not self.stop.is_set():
                connection.sendall(self.payload)
                if not self.repeat:
                    self.stop.wait()                 # keep the connection open, send nothing
                self.stop.wait(self.pause_s)         # a real stick sends at a steady rate
        except OSError:
            pass                                     # the client hung up
        finally:
            try:
                connection.shutdown(socket.SHUT_RDWR)    # also wakes read_commands
            except OSError:
                pass
            connection.close()

    def read_commands(self, connection):
        try:
            while True:
                data = connection.recv(5, socket.MSG_WAITALL)
                if len(data) < 5:
                    return
                self.commands.append(struct.unpack(">BI", data))
        except OSError:
            return

    def close(self):
        self.stop.set()
        self.listener.close()


def sample_bytes(n_superframes: int) -> bytes:
    """Random sample bytes; superframe k starts at byte k * BLOCK_BYTES."""
    return np.random.default_rng(3).integers(0, 256, n_superframes * BLOCK_BYTES,
                                             dtype=np.uint8).tobytes()


def open_stream(server, **changes):
    settings = dict(address=server.address, sample_rate_hz=FS, center_freq_hz=1575.42e6,
                    gain_db=40.0, bias_tee=True, ppm=-2, start_server=False, record_file=None,
                    samples_per_superframe=SUPERFRAME, every_nth=1, settle_s=0.0)
    settings.update(changes)
    return RtlTcpStream(**settings)


def wait_until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def server():
    servers = []

    def start(payload, **options):
        servers.append(FakeRtlTcp(payload, **options))
        return servers[-1]

    yield start
    for fake in servers:
        fake.close()


def test_settings_are_sent_as_rtl_tcp_commands(server):
    fake = server(sample_bytes(1))
    stream = open_stream(fake)
    try:
        wait_until(lambda: len(fake.commands) == 6)
        assert fake.commands == [(0x02, 2048000),            # sample rate
                                 (0x01, 1575420000),         # centre frequency
                                 (0x05, 0xFFFFFFFE),         # ppm = -2 (two's complement)
                                 (0x03, 1),                  # manual gain ...
                                 (0x04, 400),                # ... of 40.0 dB, in tenths
                                 (0x0e, 1)]                  # bias tee on
        assert "tuner R828D" in stream.description and "bias tee on" in stream.description
    finally:
        stream.close()


def test_automatic_gain_sends_no_gain_value(server):
    fake = server(sample_bytes(1))
    stream = open_stream(fake, gain_db=None, bias_tee=False)
    try:
        wait_until(lambda: len(fake.commands) == 5)
        assert (0x03, 0) in fake.commands and (0x0e, 0) in fake.commands
        assert not [value for command, value in fake.commands if command == 0x04]
        assert "gain auto" in stream.description
    finally:
        stream.close()


def test_blocks_are_the_same_as_from_a_recording(server, tmp_path):
    """What arrives live equals what IqFile reads from the same bytes, superframe by
    superframe; the optional recording contains every byte."""
    payload = sample_bytes(3)
    (tmp_path / "same.cu8").write_bytes(payload)
    recording = IqFile(str(tmp_path / "same.cu8"), "cu8", FS)
    fake = server(payload)
    stream = open_stream(fake, record_file=str(tmp_path / "live.cu8"))
    try:
        received = stream.superframes(frames_per_superframe=2, samples_per_frame=2048)
        for expected_index in range(3):
            index, time_s, block = next(received)
            assert index == expected_index and time_s == index * SUPERFRAME / FS
            assert block.dtype == np.complex64 and block.shape == (1, 2, 2048)
            assert np.array_equal(block.ravel(), recording.read(index * SUPERFRAME, SUPERFRAME))
        assert stream.dropped == 0
    finally:
        stream.close()
    assert (tmp_path / "live.cu8").read_bytes() == payload


def test_too_slow_drops_the_oldest_whole_superframes(server):
    """10 superframes arrive before anyone reads: the newest BUFFER_SUPERFRAMES survive,
    still aligned to superframe boundaries, and the others are counted as dropped.
    skip_to_now() then forgets them and starts counting again."""
    payload = sample_bytes(10)
    fake = server(payload)
    stream = open_stream(fake)
    try:
        wait_until(lambda: stream.dropped == 10 - BUFFER_SUPERFRAMES)
        waiting = [stream._next_block() for _ in range(BUFFER_SUPERFRAMES)]
        assert [index for index, _ in waiting] == list(range(10 - BUFFER_SUPERFRAMES, 10))
        for index, raw in waiting:
            assert raw == payload[index * BLOCK_BYTES:(index + 1) * BLOCK_BYTES]
        stream.skip_to_now()
        assert stream.dropped == 0 and not stream._blocks
    finally:
        stream.close()


def test_every_nth_keeps_only_those_superframes(server):
    fake = server(sample_bytes(12))
    stream = open_stream(fake, every_nth=3)
    try:
        wait_until(lambda: len(stream._blocks) == 4)
        assert [stream._next_block()[0] for _ in range(4)] == [0, 3, 6, 9]
        assert stream.dropped == 0                     # skipped on purpose, not dropped
    finally:
        stream.close()


def test_duration_and_read_frames(server):
    """read_frames() takes the frames for the PRN search; superframes(duration_s) stops
    after that much signal."""
    fake = server(sample_bytes(4), repeat=True)
    stream = open_stream(fake)
    try:
        assert stream.read_frames(3, 2048).shape == (3, 2048)
        superframe_s = SUPERFRAME / FS
        times = [time_s for _, time_s, _ in stream.superframes(2, 2048, 5 * superframe_s)]
        assert 1 <= len(times) <= 5
        assert times[-1] - times[0] < 5 * superframe_s
    finally:
        stream.close()


def test_stream_ends_when_the_server_goes_away(server):
    fake = server(sample_bytes(2))
    stream = open_stream(fake)
    try:
        received = stream.superframes(2, 2048)
        next(received)
        fake.close()                                   # like pulling the stick
        assert len(list(received)) <= 1                # at most the block that was waiting
        assert "no more samples" in stream.ended
    finally:
        stream.close()


def test_clear_errors(server, monkeypatch):
    with pytest.raises(LiveInputError, match="not an rtl_tcp server"):
        open_stream(server(b"", magic=b"HTTP"))
    unused = socket.create_server(("127.0.0.1", 0))
    port = unused.getsockname()[1]
    unused.close()
    with pytest.raises(LiveInputError, match="no rtl_tcp at"):
        RtlTcpStream(f"127.0.0.1:{port}", FS, 1575.42e6, 40.0, False, 0, False, None, SUPERFRAME)
    monkeypatch.setattr(iq_live.shutil, "which", lambda program: None)
    with pytest.raises(LiveInputError, match="rtl_tcp not found: install"):
        RtlTcpStream(f"127.0.0.1:{port}", FS, 1575.42e6, 40.0, False, 0, True, None, SUPERFRAME)


def test_input_level():
    assert input_level(bytes([0, 255] * 100)) == (pytest.approx(0.0, abs=0.01), 100.0)
    level, clipped = input_level(bytes([124, 131] * 100))      # 3.5 steps around the middle
    assert level == pytest.approx(20 * np.log10(3.5 / 127.5), abs=0.01) and clipped == 0.0


def test_live_test_config_matches_the_shipped_config():
    """gnss_acq_live.conf (the ready-made live test) is gnss_acq.conf with the RTL-SDR
    stick as the source: the same search settings, the same picture but for its logarithmic
    colours, and of the stick's settings only the bias tee differs from the defaults (on,
    for an active antenna)."""
    live = dataclasses.asdict(load_config(str(SHIPPED.with_name("gnss_acq_live.conf"))))
    shipped = dataclasses.asdict(load_config(str(SHIPPED)))
    assert live["source"] == "rtl_tcp" and live["start_s"] == 0 and live["sample_format"] == "cu8"
    different = {key for key in shipped if live[key] != shipped[key]}
    assert different == {"source", "file", "rtl_bias_tee", "logarithmic"}
    assert live["logarithmic"] is True
    assert live["file"] is None and live["rtl_bias_tee"] is True
    assert live["rtl_record_file"] is None              # no recording unless asked for


def test_config_live_settings(tmp_path):
    """gnss_acq.conf (the recording) holds no rtl_ settings, not even commented-out ones:
    they live in gnss_acq_live.conf. Without them the built-in defaults apply. Settings
    that cannot work for source = rtl_tcp are refused."""
    shipped = SHIPPED.read_text()
    assert not re.search(r"^;?rtl_\w+\s*=", shipped, re.MULTILINE)        # no rtl_ setting
    config = load_config(str(SHIPPED))
    assert config.source == "file"
    assert (config.rtl_address, config.rtl_start, config.rtl_center_freq_hz) == \
        ("127.0.0.1:1234", True, 1575.42e6)
    assert (config.rtl_gain_db, config.rtl_bias_tee, config.rtl_ppm) == (None, False, 0)
    assert config.rtl_record_file is None

    path = tmp_path / "live.conf"
    live = SHIPPED.with_name("gnss_acq_live.conf").read_text()
    path.write_text(live.replace("rtl_gain_db = auto", "rtl_gain_db = 40.2")
                    .replace("rtl_ppm = 0", "rtl_ppm = 0\nrtl_record_file = live.cu8"))
    config = load_config(str(path))
    assert config.source == "rtl_tcp" and config.rtl_gain_db == 40.2
    assert config.rtl_record_file == "live.cu8"
    for bad, message in ((live.replace("start_s = 0 ", "start_s = 5 "), "start_s = 0"),
                         (live.replace("format = cu8", "format = cs8"), "format = cu8"),
                         (live.replace("rtl_address = 127.0.0.1:1234", "rtl_address = nowhere"),
                          "rtl_address"),
                         (shipped.replace("source = file", "source = usb"), "source must be")):
        path.write_text(bad)
        with pytest.raises(ValueError, match=message):
            load_config(str(path))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
