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
# Tests: live-view picture hand-over, 32-bit pixels and fallback (no window opened).

"""Live view: the picture hand-over, the 32-bit BGRA pixels and the fallback.

No window is opened here (tests must run without a display); the window itself is
checked by hand (see tests/README.md).
"""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_acq import live_view  # noqa: E402
from gnss_acq.bitmap import Receiver, SuperframeImage  # noqa: E402
from gnss_acq.config import load_config  # noqa: E402
from gnss_acq.correlator import Correlator  # noqa: E402
from gnss_acq.doppler_mixer import DopplerMixer  # noqa: E402
from gnss_acq.gps_ca_code import CHIP_RATE_HZ  # noqa: E402
from gnss_acq.live_view import (MIN_WINDOW_SIZE, STATUS_HEIGHT, PictureSlot,  # noqa: E402
                                open_live_view, window_size)
from test_correlator import FS, N, synthetic_block  # noqa: E402

SHIPPED = Path(__file__).resolve().parent.parent / "gnss_acq.conf"


@pytest.fixture(scope="module")
def picture_inputs():
    mixer = DopplerMixer(-6000, 6000, 50, FS, N)
    correlator = Correlator(mixer, [7, 8], FS, N)
    superframes, peaks = correlator.acquire(synthetic_block(), threshold=2.5)
    image = SuperframeImage([7, 8], mixer.doppler_hz, N, FS / CHIP_RATE_HZ)
    return image, superframes, peaks


def test_render_is_what_save_writes(picture_inputs, tmp_path):
    image, superframes, peaks = picture_inputs
    image.save(superframes, tmp_path / "saved.bmp", peaks)
    rendered = image.render([Receiver(superframes, peaks)])
    assert rendered.dtype == np.uint8 and rendered.shape == image.shape
    assert np.array_equal(np.asarray(Image.open(tmp_path / "saved.bmp")), rendered)


def test_to_bgra_gives_the_screen_byte_order(picture_inputs):
    """uint32 per pixel whose bytes in memory are B, G, R, A (SDL ARGB8888 on a
    little-endian machine): the palette colour of every pixel, fully opaque."""
    image, superframes, peaks = picture_inputs
    rendered = image.render([Receiver(superframes, peaks)])
    bgra = image.to_bgra(rendered)
    assert bgra.dtype == np.uint32 and bgra.shape == image.shape and bgra.flags.c_contiguous
    as_bytes = bgra.view(np.uint8).reshape(*image.shape, 4)       # memory order
    palette = np.frombuffer(image.palette, dtype=np.uint8).reshape(256, 3)
    rgb = palette[rendered]                                       # [h, w, 3]
    assert np.array_equal(as_bytes[..., 0], rgb[..., 2])          # B
    assert np.array_equal(as_bytes[..., 1], rgb[..., 1])          # G
    assert np.array_equal(as_bytes[..., 2], rgb[..., 0])          # R
    assert np.all(as_bytes[..., 3] == 255)                        # A: opaque


def test_slot_newest_picture_wins_and_waits_for_the_window():
    slot = PictureSlot()
    assert slot.wants_picture()
    slot.put("first", 1)
    assert not slot.wants_picture()                               # window has not taken it
    slot.put("second", 2)                                         # replaces "first"
    assert slot.take(timeout_s=0) == ("second", 2)
    assert slot.wants_picture()                                   # at once: no fps limit
    assert slot.take(timeout_s=0) == (None, None)                 # nothing new


def test_slot_take_wakes_up_when_a_picture_arrives():
    slot = PictureSlot()
    threading.Timer(0.05, slot.put, args=("late", 7)).start()
    started = time.monotonic()
    assert slot.take(timeout_s=2.0) == ("late", 7)
    assert time.monotonic() - started < 1.0                       # did not wait 2 s


def test_window_size_follows_the_number_of_prns():
    """The window opens in the shape of the picture, whose height grows with the number
    of PRNs: low and wide for two PRNs, taller for eleven, and never larger than the
    room it is given. (No window is opened here.)"""
    room = (1450, 900)
    doppler_hz = np.arange(-7000, 7001, 100.0)                  # 141 bins, as shipped
    sizes = {}
    for n_prns in (2, 11, 32):
        height, width = SuperframeImage(list(range(1, n_prns + 1)), doppler_hz, N,
                                        FS / CHIP_RATE_HZ).shape
        window_width, window_height = sizes[n_prns] = window_size(width, height, room)
        assert window_width <= max(room[0], MIN_WINDOW_SIZE[0]) and window_height <= room[1]
        if n_prns < 32:
            # The picture fills the window below the status line: same shape, no black bars.
            assert abs((window_height - STATUS_HEIGHT) / window_width - height / width) < 0.002
    assert sizes[2][1] < sizes[11][1]                           # fewer PRNs: lower window
    assert sizes[2][0] > sizes[11][0]                           # ... and a wider one
    assert sizes[32] == (MIN_WINDOW_SIZE[0], room[1])           # tall picture: full height
    # A screen with room to spare: one window point per picture pixel, not more.
    height, width = SuperframeImage([7, 8], doppler_hz, N, FS / CHIP_RATE_HZ).shape
    assert window_size(width, height, (8000, 6000)) == (width, height + STATUS_HEIGHT)


def test_status_line_is_centred_in_fullscreen():
    """Fullscreen: the status line is centred (over the centred picture); in the window it
    starts at the left margin; a line as wide as the screen never starts left of the
    margin. (No window is opened here.)"""
    assert live_view.status_left(1920, 1000, 8, fullscreen=True) == 460
    assert live_view.status_left(1920, 1000, 8, fullscreen=False) == 8
    assert live_view.status_left(1920, 1910, 8, fullscreen=True) == 8


def test_falls_back_without_pygame(monkeypatch):
    monkeypatch.setattr(live_view, "pygame", None)
    monkeypatch.setattr(live_view, "PYGAME_IMPORT_ERROR", "ModuleNotFoundError: pygame",
                        raising=False)
    view, message = open_live_view(100, 50)
    assert view is None and "pygame-ce not available" in message


def test_falls_back_without_a_display_on_linux(monkeypatch):
    monkeypatch.setattr(live_view.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    if live_view.pygame is None:
        pytest.skip("pygame-ce not installed (covered by the test above)")
    view, message = open_live_view(100, 50)
    assert view is None and "no display" in message


def minimal_config(tmp_path, drop=(), add_to_output=""):
    """The shipped config without the listed keys (to test the built-in defaults)."""
    lines = [line for line in SHIPPED.read_text().splitlines() if not line.startswith(drop)]
    text = "\n".join(lines).replace("[output]", "[output]\n" + add_to_output)
    path = tmp_path / "minimal.conf"
    path.write_text(text)
    return path


def test_config_defaults(tmp_path):
    """Without the keys: no window, every superframe, 50 ms superframes. (The shipped
    gnss_acq.conf may switch the window on; that is the user's choice.)"""
    config = load_config(str(minimal_config(
        tmp_path, drop=("live_view", "frames_per_superframe", "every_nth_superframe"))))
    assert config.live_view is False and config.every_nth_superframe == 1
    assert config.frames_per_superframe == 50
    assert load_config(str(minimal_config(tmp_path, drop=("live_view",),
                                          add_to_output="live_view = true"))).live_view


def test_config_rejects_the_old_fps_setting(tmp_path):
    with pytest.raises(ValueError, match="live_view_fps"):
        load_config(str(minimal_config(tmp_path, add_to_output="live_view_fps = 30")))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
