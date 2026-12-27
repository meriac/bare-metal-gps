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
# Live view window (pygame-ce): shows the newest superframe picture while gnss-acq runs.

"""Live view: watch the superframe pictures in a window while gnss-acq runs.

Instead of (or as well as) writing one BMP per superframe, gnss-acq can show the newest
picture in a window (`[output] live_view = true`). Processing stays as fast as possible:
the window never makes it wait. It shows the newest picture and skips the rest.

Why pygame-ce, and why 32-bit integer pixels
--------------------------------------------
pygame-ce (`pip install -r requirements-view.txt`, optional) is SDL2: a window with a GPU
renderer (Metal on macOS, OpenGL/Vulkan on Linux) that waits for the screen refresh
(vsync). The picture is a streaming GPU texture in SDL's ARGB8888 format, which in memory
is one 32-bit word per pixel with the bytes B, G, R, A: the screen's own format. So the
worker hands over a numpy uint32 [height, width] array (SuperframeImage.to_bgra: the
8-bit palette picture looked up in a 256-word palette, on the GPU in the GPU path) and
SDL copies it into the texture unchanged. That is 4 bytes per pixel instead of the 16 of
float RGBA: measured on an Apple M3 Max, painting a picture costs 1.6 ms instead of
8.3 ms and the texture update 1.5 ms.

Two threads
-----------
A GUI on macOS must run in the main thread, so with a live view the processing loop runs
in a worker thread:

    main thread (window)                        worker thread (processing)
    handle keys / window events                 for each superframe:
    wait for a new picture (at most 50 ms)          correlate, find the peaks
    copy it into the texture                        if view.wants_picture():
    draw picture + status line, present                 paint the picture, view.show()

The two meet in a PictureSlot: room for one picture, the newest wins. The worker paints a
picture whenever the window has taken the previous one; there is no frame-rate limit.
With 50 ms superframes on the M3 Max's GPU that is every superframe (~43 pictures/s) at
about 80 % of the processing speed without a window: each shown picture costs ~5 ms.
Waiting for the screen refresh is not what costs: with vsync off the run takes just as
long (measured), so vsync stays on.

pygame-ce marks the window and renderer classes used here (pygame.Window,
pygame._sdl2.video) as experimental: they may change in a later version (tested with
2.5.8).

The status line above the picture shows the signal time and superframe, the display
rate in fps (new pictures shown per second, over the last second), the computed
superframes per second (only the ones actually computed) and, separately, the speed as a
multiple of real time (signal time covered, including the superframes that
every_nth_superframe jumps over: the time-lapse speed). It uses the pictures' fixed-width
font, so the numbers do not jump around, and the font shrinks when necessary so that the
whole line always fits the width of the window.

Window size
-----------
The picture has one stripe per PRN, so its height depends on how many PRNs are searched:
low and wide for two PRNs, taller than wide for all 32. The window opens in the shape of
the picture (plus the status line), as large as fits on the screen (window_size); it can
be resized afterwards, and the picture is then fitted into it.

Keys
----
F toggles fullscreen (desktop fullscreen: the screen's own resolution, no mode change).
In fullscreen the status line is centred over the picture, which is centred too (a wide
screen leaves room left and right); in the window it starts at the left edge.

Ending
------
When the run is finished the window closes by itself. ESC, Q, closing the window or
Ctrl-C in the terminal end it earlier, all the same graceful way: the window loop stops,
the worker finishes its current superframe and stops, the summary is printed and the
window closes.

Sharp on HiDPI screens
----------------------
The window is opened with `allow_high_dpi`, so on a Retina screen it renders with the
real pixels (twice the window size in points); without it SDL renders at half resolution
and the screen scales that up, which makes the picture's small text unreadable. Layout and
the status-line font are computed in real pixels.

Fallback
--------
Without pygame-ce, or without a display (Linux over SSH), open_live_view() returns None
and the reason, and gnss-acq runs as usual without a window.
"""

import os
import sys
import threading
import time

from .bitmap import font_path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")    # no "Hello from pygame"
try:
    import pygame
    import pygame._sdl2.video as sdl_video
except Exception as error:                 # not installed, or missing native libraries
    pygame = None
    PYGAME_IMPORT_ERROR = f"{type(error).__name__}: {error}"

STATUS_HEIGHT = 28         # status line above the picture [window points]
STATUS_MARGIN = 8          # space left and right of the status text [window points]
STATUS_FONT_SIZE = 18      # status text size [window points]; smaller if the line is too long
MIN_STATUS_FONT_PX = 8     # ... but never smaller than this [real pixels]
SCREEN_SHARE = (0.96, 0.92)    # the window first uses at most this much of the screen's
                               #   width and height (room for menu bar, title bar, dock)
MIN_WINDOW_SIZE = (640, 140)   # a narrower window could not show the status line readably
IDLE_WAIT_S = 0.05         # without new pictures the window still reacts 20x per second
QUIT_KEYS = ("escape", "q")
FULLSCREEN_KEY = "f"
KEY_HELP = "F: fullscreen  ESC/Q: quit"


class PictureSlot:
    """Hand-over from the worker thread to the window: one picture, the newest wins."""

    def __init__(self):
        self._lock = threading.Lock()
        self._arrived = threading.Event()
        self._picture = None
        self._info = None
        self._taken = True                     # the window has the last picture

    def wants_picture(self) -> bool:
        """Should the worker paint a picture now? Only when the window has taken the last
        one (no point painting pictures nobody will see)."""
        return self._taken

    def put(self, picture, info) -> None:
        """Worker: hand over a picture (replaces one the window has not taken yet)."""
        with self._lock:
            self._picture, self._info, self._taken = picture, info, False
            self._arrived.set()

    def take(self, timeout_s: float):
        """Window: wait up to timeout_s for a new picture -> (picture, info) or (None, None)."""
        self._arrived.wait(timeout_s)
        with self._lock:
            self._arrived.clear()
            picture, info = self._picture, self._info
            self._picture = self._info = None
            if picture is not None:
                self._taken = True
        return picture, info


def window_size(width: int, height: int, room: tuple[float, float]) -> tuple[int, int]:
    """The size the window opens with [window points], for a picture of width x height
    pixels when at most `room` (width, height) points are available.

    The picture's height follows the number of PRNs (one stripe each), and the window
    follows the picture: it has the picture's shape plus the status line, as large as
    fits into `room`, but never more than one window point per picture pixel (the
    picture is not blown up). So two PRNs give a wide, low window instead of a tall one
    that is mostly black.
    """
    scale = min(room[0] / width, (room[1] - STATUS_HEIGHT) / height, 1.0)
    return (max(round(width * scale), MIN_WINDOW_SIZE[0]),
            max(round(height * scale) + STATUS_HEIGHT, MIN_WINDOW_SIZE[1]))


def status_left(output_width: int, text_width: int, margin: int, fullscreen: bool) -> int:
    """Where the status line starts [screen pixels]: centred in fullscreen (over the
    centred picture), at the left margin in the window. Never left of the margin, so a
    line as wide as the screen still starts at it."""
    if not fullscreen:
        return margin
    return max(margin, (output_width - text_width) // 2)


class LiveView:
    """The window. run(work) runs `work` in a worker thread and the window in this one."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.slot = PictureSlot()
        self.closed = False                    # window closed or Ctrl-C: worker must stop
        self._quit_requested = False
        self.fullscreen = False
        self._picture = None                   # the uint32 array behind the texture

        pygame.init()
        # The window gets the picture's shape (its height depends on the number of PRNs).
        desktop = pygame.display.get_desktop_sizes()[0]
        size = window_size(width, height, (desktop[0] * SCREEN_SHARE[0],
                                           desktop[1] * SCREEN_SHARE[1]))
        # allow_high_dpi: on a Retina / HiDPI screen render with the screen's real pixels
        # (2x the window size in points). Without it SDL renders at half resolution and
        # the screen scales it up again: the picture's small text becomes unreadable.
        self.window = pygame.Window("gnss-acq live view", size, resizable=True,
                                    allow_high_dpi=True)
        # The system may give less than asked for (menu bar, dock). Then take the
        # picture's shape inside what we got, so there are no black bars beside it.
        if tuple(self.window.size) != size:
            self.window.size = window_size(width, height, self.window.size)
        self.renderer = sdl_video.Renderer(self.window, vsync=True)
        # Streaming texture in the window's 32-bit format (ARGB8888 = bytes B, G, R, A);
        # linear filtering so that shrinking the picture to the window keeps thin dots.
        self.texture = sdl_video.Texture(self.renderer, (width, height), streaming=True,
                                         scale_quality=1)
        self.window.minimum_size = MIN_WINDOW_SIZE
        self._fonts = {}                       # font size in pixels -> pygame font
        self._status_text = None
        self._status_shown = None              # (text, room, ratio) of the status texture
        self._status_texture = None
        self._set_status(f"waiting for the first picture ... | {KEY_HELP}")

    def quit(self, *_):
        """ESC / Q (or a call from any thread): leave the window loop. run() then stops
        the worker at the next superframe, waits for it (the summary is printed) and
        closes the window."""
        self._quit_requested = True

    def toggle_fullscreen(self) -> None:
        """F: switch between fullscreen and the window. "Desktop" fullscreen fills the
        screen at its own resolution (no video-mode change: instant, and as sharp as the
        window); the picture is re-fitted on the next redraw (_draw works in real pixels)."""
        if self.fullscreen:
            self.window.set_windowed()
        else:
            self.window.set_fullscreen(desktop=True)
        self.fullscreen = not self.fullscreen

    def _pixel_ratio(self) -> float:
        """Real screen pixels per window point (2.0 on a Retina display, else 1.0)."""
        return self.renderer.get_viewport().width / max(self.window.size[0], 1)

    def _font(self, size: int):
        """The pictures' fixed-width font (DejaVu Sans Mono from matplotlib) in `size`
        pixels: the numbers keep their places as they change."""
        if size not in self._fonts:
            self._fonts[size] = pygame.font.Font(font_path(), size)
        return self._fonts[size]

    def _set_status(self, text: str) -> None:
        """Render the status line (text -> small texture) when the text or the window
        width changed. The font is as large as STATUS_FONT_SIZE allows, at the screen's
        real pixel density, but shrinks so that the whole line always fits the window."""
        ratio = self._pixel_ratio()
        room = self.renderer.get_viewport().width - 2 * round(STATUS_MARGIN * ratio)
        if (text, room, ratio) == self._status_shown:
            return
        size = round(STATUS_FONT_SIZE * ratio)
        width = self._font(size).size(text)[0]
        if width > room:                       # fixed-width font: width grows with size
            size = max(MIN_STATUS_FONT_PX, size * room // width)
        surface = self._font(size).render(text, True, (255, 255, 255), (0, 0, 0))
        self._status_texture = sdl_video.Texture.from_surface(self.renderer, surface)
        self._status_text = text
        self._status_shown = (text, room, ratio)

    def _draw(self) -> None:
        """Status line at the top, picture scaled to the rest of the window (aspect kept),
        then present (waits for the screen refresh). All in real screen pixels."""
        self._set_status(self._status_text)        # new size if the window was resized
        ratio = self._pixel_ratio()
        status_height = round(STATUS_HEIGHT * ratio)
        output = self.renderer.get_viewport()
        self.renderer.draw_color = (0, 0, 0, 255)
        self.renderer.clear()
        # Vertically centred in its strip above the picture; left-aligned in the window,
        # centred in fullscreen (status_left).
        self._status_texture.draw(dstrect=(
            status_left(output.width, self._status_texture.width, round(STATUS_MARGIN * ratio),
                        self.fullscreen),
            (status_height - self._status_texture.height) // 2))
        scale = max(min(output.width / self.width,
                        (output.height - status_height) / self.height), 0.01)
        picture_width = round(self.width * scale)
        # Centred horizontally (fullscreen on a wide screen leaves room left and right).
        self.texture.draw(dstrect=pygame.Rect((output.width - picture_width) // 2,
                                              status_height, picture_width,
                                              round(self.height * scale)))
        self.renderer.present()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                self.quit()
            elif event.type == pygame.KEYDOWN:
                key = pygame.key.name(event.key)
                if key in QUIT_KEYS:
                    self.quit()
                elif key == FULLSCREEN_KEY:
                    self.toggle_fullscreen()

    # --- called from the worker thread ------------------------------------------------
    def wants_picture(self) -> bool:
        return not self.closed and self.slot.wants_picture()

    def show(self, bgra, superframe_index: int, time_s: float, processed: int,
             processed_s: float, note: str = "") -> None:
        """bgra: uint32 [height, width] (SuperframeImage.to_bgra); superframe_index and
        time_s say what the picture shows; processed counts the superframes actually
        computed so far (-> superframes/s in the status line), processed_s the seconds of
        signal covered so far, including the superframes every_nth_superframe jumps over
        (-> "x real time", the time-lapse speed); note is extra text for the status line
        (live reception: input level and dropped superframes)."""
        self.slot.put(bgra, (superframe_index, time_s, processed, processed_s, note,
                             time.monotonic()))

    # --- main thread ------------------------------------------------------------------
    def run(self, work) -> None:
        """Run `work()` (the processing loop) in a worker thread and show its pictures. The
        window closes by itself when the run is finished, or earlier on ESC / Q / closing
        it / Ctrl-C (then the worker stops at the next superframe)."""
        errors = []

        def worker():
            try:
                work()
            except BaseException as error:     # re-raised in the main thread below
                errors.append(error)

        thread = threading.Thread(target=worker, name="gnss-acq processing", daemon=True)
        thread.start()
        first = None                           # (processed, processed_s, wall time)
        shown, counting_since, pictures_per_s = 0, time.monotonic(), 0.0
        try:
            while not self._quit_requested:
                self._handle_events()
                picture, info = self.slot.take(IDLE_WAIT_S)
                if picture is not None:
                    self._picture = picture    # the surface below only borrows its memory
                    surface = pygame.image.frombuffer(picture, (self.width, self.height),
                                                      "BGRA")
                    self.texture.update(surface)
                    index, time_s, processed, processed_s, note, wall_s = info
                    first = first or (processed, processed_s, wall_s)
                    shown += 1
                    now = time.monotonic()
                    if now - counting_since >= 1.0:          # fps over the last second
                        pictures_per_s = shown / (now - counting_since)
                        shown, counting_since = 0, now
                    elapsed_s = max(wall_s - first[2], 1e-9)
                    superframes_per_s = (processed - first[0]) / elapsed_s
                    speed = (processed_s - first[1]) / elapsed_s
                    self._set_status(f"t = {time_s:7.2f} s  superframe {index:6d} | "
                                     f"display {pictures_per_s:5.1f} fps | "
                                     f"{superframes_per_s:6.1f} superframes/s | "
                                     f"{speed:6.2f}x real time | "
                                     + (f"{note} | " if note else "") + KEY_HELP)
                elif not thread.is_alive():
                    break                      # run finished (last picture shown): close
                self._draw()
        except KeyboardInterrupt:
            print("\nLive view : Ctrl-C, stopping", flush=True)
        finally:
            self.closed = True                 # the worker stops at the next superframe
            thread.join()
            pygame.quit()
        if errors:
            raise errors[0]


def open_live_view(width: int, height: int):
    """Open the window if possible -> (LiveView or None, message for the "Live view" line)."""
    if pygame is None:
        return None, (f"off (pygame-ce not available: {PYGAME_IMPORT_ERROR}; "
                      f"pip install -r requirements-view.txt)")
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY")
                                                 or os.environ.get("WAYLAND_DISPLAY")):
        return None, "off (no display: neither DISPLAY nor WAYLAND_DISPLAY is set)"
    try:
        view = LiveView(width, height)
    except Exception as error:
        try:
            pygame.quit()
        except Exception:
            pass
        return None, f"off (window could not be opened: {type(error).__name__}: {error})"
    sdl_version = ".".join(str(part) for part in pygame.get_sdl_version())
    return view, (f"window, newest picture, as fast as possible "
                  f"(pygame-ce {pygame.version.ver}, SDL {sdl_version})")
