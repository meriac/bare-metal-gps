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
# Loads gnss_acq.conf (INI syntax) into one flat Config dataclass.

"""Loading gnss_acq.conf (INI syntax, the same style gnss-sdr uses).

All settings live in one flat dataclass so the rest of the code can simply write
`config.doppler_step_hz`. All settings come from this file; the command line only
chooses which file to read.
"""

import configparser
from dataclasses import dataclass

ALL_GPS_PRNS = list(range(1, 33))


@dataclass
class Config:
    # [input]
    source: str                  # "file" (a recording) or "rtl_tcp" (live from an RTL-SDR)
    file: str | None             # the recording (source = file)
    rtl_address: str             # source = rtl_tcp: "host:port" where rtl_tcp listens
    rtl_start: bool              # start rtl_tcp ourselves (False: connect to a running one)
    rtl_center_freq_hz: float
    rtl_gain_db: float | None    # tuner gain; None = "auto" (the tuner's own gain control)
    rtl_bias_tee: bool           # 4.5 V on the antenna plug for an active antenna
    rtl_ppm: int                 # crystal error correction
    rtl_record_file: str | None  # also save the live samples as a cu8 recording
    sample_format: str
    channels: int                # 1, or 2: two channels side by side in the recording
    sample_rate_hz: float
    intermediate_freq_hz: float
    start_s: float
    duration_s: float
    every_nth_superframe: int    # time-lapse: only every N-th superframe (1 = all)
    # [search]
    doppler_min_hz: float
    doppler_max_hz: float
    doppler_step_hz: float
    frames_per_superframe: int
    detection_threshold: float
    prns: list[int] | None       # None = "auto": search all 32 PRNs at the start of the run
    prns_auto_search_s: float         # used with prns = auto
    prns_auto_min_snr_db: float
    # [output]
    output_dir: str
    colormap: str
    logarithmic: bool
    normalize_per_prn: bool      # colour scale per stripe (True) or shared by all PRNs (False)
    max_hold_s: float            # colour scale follows the maximum of this many seconds
    write_bitmaps: bool
    time_stamp: bool             # the UTC date and time in each picture's top-right corner
    live_view: bool              # show the newest picture in a window (live_view.py)


def parse_prn_list(text: str) -> list[int]:
    """'7, 8, 14' -> [7, 8, 14];  '1-4, 9' -> [1, 2, 3, 4, 9];  'all' -> [1..32].

    The order is kept as listed (it is the top-to-bottom order of the stripes in the
    pictures); a PRN listed twice is only used once.
    """
    if text.strip().lower() == "all":
        return list(ALL_GPS_PRNS)
    prns = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-")
            prns.extend(range(int(first), int(last) + 1))
        else:
            prns.append(int(part))
    for prn in prns:
        if prn not in ALL_GPS_PRNS:
            raise ValueError(f"GPS PRN {prn} is outside 1..32")
    return list(dict.fromkeys(prns))          # drop duplicates, keep the listed order


def parse_prns_setting(text: str) -> list[int] | None:
    """'auto' -> None (gnss-acq then finds the visible PRNs itself), else parse_prn_list."""
    if text.strip().lower() == "auto":
        return None
    return parse_prn_list(text)


def load_config(path: str) -> Config:
    """Read the config file. Settings that are missing, were removed or cannot work give a
    ValueError that names the file and the key, instead of a failure deep in the code."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
    if not parser.read(path):
        raise FileNotFoundError(f"config file not found: {path}")

    def check(ok: bool, message: str):
        if not ok:
            raise ValueError(f"{path}: {message}")

    def required(section, key: str) -> str:
        """A setting without a sensible default."""
        check(section.get(key) is not None, f"'{key}' is missing in [{section.name}]")
        return section.get(key)

    # Older configs had a [gps] section; its prns setting now lives in [search].
    check(not parser.has_section("gps"), "move 'prns' from [gps] to [search] and remove [gps]")
    for name in ("input", "search", "output"):
        check(parser.has_section(name), f"section [{name}] is missing")
    section_input = parser["input"]
    section_search = parser["search"]
    section_output = parser["output"]
    # Settings that existed once: say so instead of silently ignoring them.
    check(section_output.get("live_view_fps") is None,
          "remove 'live_view_fps' from [output] (no longer used: the live view has no "
          "frame-rate limit)")
    for removed in ("loop", "skip_superframes"):
        check(section_input.get(removed) is None,
              f"remove '{removed}' from [input] (no longer used; for a time-lapse use "
              f"every_nth_superframe)")

    source = section_input.get("source", "file").strip().lower()
    check(source in ("file", "rtl_tcp"), f"[input] source must be file or rtl_tcp, not {source!r}")
    gain = section_input.get("rtl_gain_db", "auto").strip().lower()
    config = Config(
        source=source,
        file=required(section_input, "file") if source == "file" else section_input.get("file"),
        rtl_address=section_input.get("rtl_address", "127.0.0.1:1234"),
        rtl_start=section_input.getboolean("rtl_start", True),
        rtl_center_freq_hz=section_input.getfloat("rtl_center_freq_hz", 1575.42e6),
        rtl_gain_db=None if gain == "auto" else float(gain),
        rtl_bias_tee=section_input.getboolean("rtl_bias_tee", False),
        rtl_ppm=section_input.getint("rtl_ppm", 0),
        rtl_record_file=section_input.get("rtl_record_file") or None,
        sample_format=section_input.get("format", "cu8"),
        channels=section_input.getint("channels", 1),
        sample_rate_hz=float(required(section_input, "sample_rate_hz")),
        intermediate_freq_hz=section_input.getfloat("intermediate_freq_hz", 0.0),
        start_s=section_input.getfloat("start_s", 0.0),
        duration_s=section_input.getfloat("duration_s", 0.0),
        every_nth_superframe=section_input.getint("every_nth_superframe", 1),
        doppler_min_hz=float(required(section_search, "doppler_min_hz")),
        doppler_max_hz=float(required(section_search, "doppler_max_hz")),
        doppler_step_hz=float(required(section_search, "doppler_step_hz")),
        frames_per_superframe=section_search.getint("frames_per_superframe", 50),
        detection_threshold=float(required(section_search, "detection_threshold")),
        prns_auto_search_s=section_search.getfloat("prns_auto_search_s", 0.1),
        prns_auto_min_snr_db=section_search.getfloat("prns_auto_min_snr_db", 6.0),
        prns=parse_prns_setting(section_search.get("prns", "auto")),
        output_dir=section_output.get("dir", "output"),
        colormap=section_output.get("colormap", "viridis"),
        logarithmic=section_output.getboolean("logarithmic", False),
        normalize_per_prn=section_output.getboolean("normalize_per_prn", False),
        max_hold_s=section_output.getfloat("max_hold_s", 1.0),
        write_bitmaps=section_output.getboolean("write_bitmaps", True),
        time_stamp=section_output.getboolean("time_stamp", False),
        live_view=section_output.getboolean("live_view", False),
    )

    # One frame is exactly one 1 ms code period, so 1 ms must be a whole number of samples.
    check(config.sample_rate_hz > 0 and (config.sample_rate_hz / 1000).is_integer(),
          "[input] sample_rate_hz must give a whole number of samples per 1 ms code period")
    check(config.sample_format in ("cu8", "cs8", "cs16"),
          f"[input] format must be cu8, cs8 or cs16, not {config.sample_format!r}")
    check(config.channels in (1, 2), f"[input] channels must be 1 or 2, not {config.channels}")
    check(config.every_nth_superframe >= 1,
          f"[input] every_nth_superframe must be 1 or more (1 = every superframe), "
          f"not {config.every_nth_superframe}")
    check(config.frames_per_superframe >= 1, "[search] frames_per_superframe must be 1 or more")
    check(config.doppler_step_hz > 0 and config.doppler_max_hz >= config.doppler_min_hz,
          "[search] needs doppler_step_hz > 0 and doppler_max_hz >= doppler_min_hz")
    check(config.max_hold_s >= 0,
          f"[output] max_hold_s must be 0 (no hold) or more, not {config.max_hold_s:g}")
    if config.source == "rtl_tcp":
        # Live samples arrive as unsigned bytes and cannot be rewound.
        check(config.sample_format == "cu8", "[input] source = rtl_tcp needs format = cu8")
        check(config.channels == 1, "[input] source = rtl_tcp has one channel (channels = 1)")
        check(config.start_s == 0, "[input] source = rtl_tcp needs start_s = 0 (live starts now)")
        host, _, port = config.rtl_address.rpartition(":")
        check(bool(host) and port.isdigit(),
              f"[input] rtl_address must look like 127.0.0.1:1234, not {config.rtl_address!r}")
    return config
