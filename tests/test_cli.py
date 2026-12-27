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
# Tests: the gnss-acq command from config file to detections.csv and pictures.

"""End-to-end run of ./gnss-acq on a small synthetic recording (CPU path, no window)."""

import csv
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_correlator import TRUE_DOPPLER_HZ, TRUE_PRN, synthetic_block  # noqa: E402
from test_iq_live import FakeRtlTcp  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "gnss-acq"

CONFIG = """
[input]
file = {recording}
format = cu8
sample_rate_hz = 2048000
every_nth_superframe = 5
[search]
doppler_min_hz = -2000
doppler_max_hz = 2000
doppler_step_hz = 100
frames_per_superframe = 10
detection_threshold = 2.5
prns = auto
[output]
dir = {output}
write_bitmaps = true
"""


def load_gnss_acq():
    """gnss-acq has no .py extension, so load it explicitly (without running main())."""
    loader = importlib.machinery.SourceFileLoader("gnss_acq_cli", str(SCRIPT))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def write_cu8(path, block):
    """Save complex samples as an rtl_sdr style recording: unsigned bytes I0 Q0 I1 Q1 ..."""
    pairs = block.reshape(-1).view(np.float32)                 # I, Q, I, Q, ...
    np.clip(np.round(pairs * 30 + 127.5), 0, 255).astype(np.uint8).tofile(path)


def test_gnss_acq_from_config_to_csv_and_pictures(tmp_path, monkeypatch, capsys):
    """100 ms of PRN 7 in noise: prns = auto finds only PRN 7; every 5th 10 ms superframe is
    computed (indices 0 and 5); each gives one CSV row and one BMP; the summary is printed."""
    write_cu8(tmp_path / "synthetic.cu8", synthetic_block(frames=100))
    (tmp_path / "test.conf").write_text(CONFIG.format(recording=tmp_path / "synthetic.cu8",
                                                      output=tmp_path / "out"))
    monkeypatch.setenv("GNSS_ACQ_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["gnss-acq", "-c", str(tmp_path / "test.conf")])
    load_gnss_acq().main()

    printed = capsys.readouterr().out
    assert f"PRNs      : {TRUE_PRN}\n" in printed                # the automatic search
    assert "only every 5-th" in printed and "Done in" in printed
    assert f" G{TRUE_PRN:02d}   100.0 %" in printed
    assert "Tracking  : off (every_nth_superframe = 5" in printed  # a time-lapse has gaps
    assert "median Doppler   tracked Doppler" in printed

    output = tmp_path / "out" / "synthetic"                      # named after the recording
    rows = list(csv.DictReader(open(output / "detections.csv")))
    assert [int(row["superframe"]) for row in rows] == [0, 5]
    for row in rows:
        assert int(row["prn"]) == TRUE_PRN and row["detected"] == "1"
        assert abs(float(row["doppler_hz"]) - TRUE_DOPPLER_HZ) <= 50
        assert abs(float(row["code_phase_chips"]) - 299.7) <= 0.5
        assert row["tracked_doppler_hz"] == ""                   # tracking is off
    pictures = sorted(path.name for path in output.glob("*.bmp"))
    assert pictures == ["superframe_000000.bmp", "superframe_000005.bmp"]
    assert Image.open(output / pictures[0]).mode == "P"          # 8-bit palette picture


def test_gnss_acq_reports_the_tracked_doppler(tmp_path, monkeypatch, capsys):
    """Every superframe (no time-lapse): the tracking channel locks, and detections.csv and
    the summary give the tracked Doppler next to the coarse 100 Hz bin."""
    write_cu8(tmp_path / "synthetic.cu8", synthetic_block(frames=300))
    config = CONFIG.replace("every_nth_superframe = 5", "every_nth_superframe = 1")
    (tmp_path / "test.conf").write_text(config.format(recording=tmp_path / "synthetic.cu8",
                                                      output=tmp_path / "out"))
    monkeypatch.setenv("GNSS_ACQ_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["gnss-acq", "-c", str(tmp_path / "test.conf")])
    load_gnss_acq().main()

    printed = capsys.readouterr().out
    assert "Tracking  : 1 channels" in printed and "correlations on the CPU" in printed
    rows = list(csv.DictReader(open(tmp_path / "out" / "synthetic" / "detections.csv")))
    assert len(rows) == 30                                       # 10 ms superframes
    assert abs(float(rows[-1]["doppler_hz"]) - TRUE_DOPPLER_HZ) <= 50     # the coarse bin
    assert abs(float(rows[-1]["tracked_doppler_hz"]) - TRUE_DOPPLER_HZ) < 2.0
    summary = [line for line in printed.splitlines() if line.startswith(f" G{TRUE_PRN:02d}")]
    assert abs(float(summary[-1].split()[-2]) - TRUE_DOPPLER_HZ) < 2.0


def test_missing_recording_says_how_to_get_one(tmp_path, monkeypatch):
    """A recording that is not there (a mistyped name of an own recording, usually) must
    not end in a traceback: gnss-acq names the file and says where to look."""
    (tmp_path / "test.conf").write_text(CONFIG.format(recording=tmp_path / "nothing.cu8",
                                                      output=tmp_path / "out"))
    monkeypatch.setattr(sys, "argv", ["gnss-acq", "-c", str(tmp_path / "test.conf")])
    with pytest.raises(SystemExit, match="Recording not found.*\n.*Check `file`.*Make your own recording"):
        load_gnss_acq().main()


CONFIG_LIVE = """
[input]
source = rtl_tcp
rtl_address = {address}
rtl_start = false
rtl_gain_db = 30
rtl_record_file = {record}
sample_rate_hz = 2048000
duration_s = 0.3
[search]
doppler_min_hz = -2000
doppler_max_hz = 2000
doppler_step_hz = 100
frames_per_superframe = 10
detection_threshold = 2.5
prns = auto
[output]
dir = {output}
write_bitmaps = false
"""


def test_gnss_acq_live_from_rtl_tcp(tmp_path, monkeypatch, capsys):
    """The same satellite, but received "live" from a stand-in rtl_tcp server that repeats
    100 ms of signal: found by the automatic search and in every processed superframe."""
    signal = synthetic_block(frames=100).reshape(-1).view(np.float32)       # I, Q, I, Q, ...
    payload = np.clip(np.round(signal * 30 + 127.5), 0, 255).astype(np.uint8).tobytes()
    fake = FakeRtlTcp(payload, repeat=True, pause_s=0.02)                   # ~5x real time
    (tmp_path / "live.conf").write_text(CONFIG_LIVE.format(
        address=fake.address, record=tmp_path / "live.cu8", output=tmp_path / "out"))
    monkeypatch.setenv("GNSS_ACQ_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["gnss-acq", "-c", str(tmp_path / "live.conf")])
    try:
        load_gnss_acq().main()
    finally:
        fake.close()

    printed = capsys.readouterr().out
    assert "Live      : rtl_tcp at" in printed and "gain 30 dB" in printed
    assert f"PRNs      : {TRUE_PRN}\n" in printed and "level " in printed
    assert (0x04, 300) in fake.commands                          # the gain reached the server
    (output,) = (tmp_path / "out").glob("live_*")                # output/live_<date>_<time>/
    rows = list(csv.DictReader(open(output / "detections.csv")))
    assert rows
    for row in rows:
        assert row["detected"] == "1"
        # 1234 Hz lies between the 1200 and 1300 Hz bins, whose responses differ by only
        # 1 %: over many superframes the noise sometimes picks the neighbour.
        assert abs(float(row["doppler_hz"]) - TRUE_DOPPLER_HZ) <= 100
        assert abs(float(row["code_phase_chips"]) - 299.7) <= 0.5
    recorded = (tmp_path / "live.cu8").read_bytes()              # whole superframes, same signal
    assert len(recorded) % (2 * 10 * 2048) == 0 and recorded[:1000] == payload[:1000]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
