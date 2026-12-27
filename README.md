# gnss-acq: see GPS satellites appear in raw radio data

`gnss-acq` is a small Python tool that shows **how a GPS receiver finds satellites**
(*acquisition*) and then **follows them** (*tracking*). It reads a raw IQ recording from an
RTL-SDR, or listens to the stick live, and searches every Doppler shift and code phase for
every GPS satellite code by brute force. Then it locks onto each satellite it found, down
to the phase of its carrier, until the satellite's data bits show. Each result becomes a
picture, so you can watch the satellites appear in the noise:

![One superframe: one stripe per satellite, a dot where its signal is](docs/images/example_superframe_per_prn.png)

It is written for teaching: GPS L1 C/A only, few abstractions, numpy/scipy building
blocks, and comments that explain the physics.

> [!TIP]
> For live reception and your own recordings, get an
> [RTL-SDR Blog V4](https://www.rtl-sdr.com/v4/): it has a 1 ppm TCXO and a built-in bias tee.
> Other RTL-SDR sticks should work too, but you may need an external bias-tee adapter, and
> their less precise clock means a considerably wider search range for the satellites
> ([details](#the-rtl-sdr-stick)).

## The talk's demos

[`slides/`](slides/README.md) has the demos of the 40C3 talk
[Bare-metal GPS: Hello, satellite!](https://fahrplan.events.ccc.de/congress/2026/fahrplan/event/40c3-3162-bare-metal-gps-hello-satellite-learning-signal-processing-in-python-all-the-way-down-to-the-fpga/),
ready to run yourself:

- **Find the satellites in 95 lines of Python** (slides 13 to 15), and follow one of them as a
  film (slide 17). These need only Python and the sample recording.
- **From PyTorch to the FPGA:** one step compiled for the GPU and written as a Migen circuit
  (slide 30), then ZeSDR's downmixer from a NumPy model (slide 32) through Migen's simulator,
  Verilator and GTKWave to a real board.
- **Every GNSS on L1 with a ZeSDR board:** GPS, Galileo, BeiDou and GLONASS in one recording,
  decoded by gnss-sdr to a position (slides 33 to 35), and a scan of all GNSS bands from L5 to L1
  (slides 36 and 37).

[slides/README.md](slides/README.md) lists every demo with its command, and a Makefile installs
what the larger ones need.

## Get it

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/meriac/bare-metal-gps.git
cd bare-metal-gps
```

`--recurse-submodules` also fetches [ZeSDR](https://github.com/ZeSDR/ZeSDR) into `ZeSDR/`, at
the commit this repository names, and the projects that ZeSDR itself brings along. They need
about 900 MB. `--shallow-submodules` leaves out their history, which would be far more.

**Only the [slides' larger examples](slides/README.md) need ZeSDR.** gnss-acq runs without it, so
a plain `git clone` is enough for everything on this page. If you want the examples later,
`make venv` in `slides/` fetches the parts of ZeSDR that it needs, which are small. To fetch all
of them by hand:

```bash
git submodule update --init --recursive --depth 1
```

After a `git pull`, run `git submodule update --init --recursive --depth 1` again if you have the
submodules: `git pull` alone leaves `ZeSDR/` at its old commit.

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib, Pillow, pytest
pip install -r requirements-view.txt     # optional: the live view window (pygame-ce)
pip install -r requirements-gpu.txt      # optional: GPU acceleration (PyTorch)
./gnss-acq                               # play a recording (reads gnss_acq.conf)
./gnss-acq -c gnss_acq_live.conf         # or: live from an RTL-SDR stick
```

The first command plays a recording in a window: one stripe per satellite, with a dot
where its signal is found. **F** toggles fullscreen, **ESC** or **Q** quits. The
satellites found are printed, and every detection is logged in
`output/<recording name>/detections.csv`.

As shipped it plays the **sample recording** that comes with gnss-acq, so it works without
an RTL-SDR stick: 250 ms of GPS L1 with six satellites. That is only five pictures, over
in a moment. For more to watch, make your own recording (next section) or receive live.

## Make your own recording

You need an RTL-SDR stick ([which one](#the-rtl-sdr-stick)), a GPS antenna that **sees the
sky** (outdoors, or at a window), and the rtl-sdr tools (see [Requirements](#requirements)).

```bash
# active antenna only: power it through the cable (bias tee)
rtl_biast -b 1

# warm up for 5 minutes; these samples are thrown away
rtl_sdr -f 1575420000 -s 2048000 -n 614400000 /dev/null

# then, right away, record 10 seconds; date and time go into the file name
rtl_sdr -f 1575420000 -s 2048000 -n 20480000 "recording/data/gnss_$(date -u +%Y-%m-%d_%H-%M-%S)-2048000Hz.cu8"

# bias tee off again
rtl_biast -b 0
```

> [!CAUTION]
> Never switch the bias tee on into an antenna that is a DC short circuit, as many passive
> antennas are.

Leave out both `rtl_biast` lines for a passive antenna. Then put the new file's name (e.g.
`recording/data/gnss_2026-11-11_11-24-41-2048000Hz.cu8`) into `file` in `gnss_acq.conf`
and run `./gnss-acq`.

[docs/recording.md](docs/recording.md) explains every part of the commands, why the stick
warms up first, how to check the recording, longer recordings, and the sample file.

## How acquisition and tracking work, in five steps

1. **PRN codes.** Every GPS satellite sends on the same frequency (1575.42 MHz), but
   multiplies its signal by its own 1023-chip pseudo-random code, repeating every 1 ms
   ([`gps_ca_code.py`](gnss_acq/gps_ca_code.py)).
2. **Doppler.** Satellite motion shifts the carrier by up to about ±5 kHz. We do not know
   the shift, so we try 141 candidates from −7 kHz to +7 kHz in 100 Hz steps
   ([`doppler_mixer.py`](gnss_acq/doppler_mixer.py)).
3. **Code phase.** We also do not know where the code starts within the millisecond. An
   FFT correlation tests all 2048 sample offsets at once
   ([`correlator.py`](gnss_acq/correlator.py)). One millisecond gives one **frame**: a
   `[141 Doppler bins × 2048 code phases]` power matrix.
4. **Averaging.** A single frame is noisy. Summing 50 frames gives a **superframe**
   (50 ms): the satellite's peak adds up, the noise averages out. Every superframe becomes
   one picture ([`bitmap.py`](gnss_acq/bitmap.py)).
5. **Tracking.** For every satellite found, a tracking channel latches onto its Doppler and
   code phase and follows it every millisecond: it removes the carrier with its own
   oscillator and the code by negating the samples where the code is −1, so the whole
   millisecond adds up to one complex **prompt vector**. Early/late copies of the code
   keep the code phase, a frequency and then a phase lock loop keep the carrier
   ([`tracking.py`](gnss_acq/tracking.py)). Once locked, the prompt vectors show the
   satellite's data bits, and the loop's frequency is the **tracked Doppler**, to a
   fraction of a Hz.

## Reading the picture

- **One stripe per satellite (PRN)**, with its number on the left.
- **Rows** are Doppler: +7 kHz at the top, −7 kHz at the bottom, 100 Hz per pixel row.
- **Columns** are the code offset: 1023 chips (1 ms) across the width, then the code
  repeats.
- **Colour** is the correlation power. A satellite shows up as one bright dot.
- **Square next to the stripe (IQ window):** the tracking channel's prompt vectors of the
  last second, I to the right, Q up. Two clusters on the I axis = locked, one cluster
  per data bit value; a ring = not locked yet; only axes = not tracked.
- **Narrow window above the stripe (data bits):** the I part of the same prompt vectors
  over 6 s (one navigation subframe, 300 bits), as blue points swept from left to right
  like an oscilloscope; the red line is now. Locked, it shows the satellite's 50 bit/s
  data bits as a square wave, on the IQ window's scale. A faint dark-green band marks
  the start of a subframe (the preamble `10001011`, checked with the word parity); once
  it is found, the bits are drawn with every logic 1 upwards. When half of the
  satellites agree on the subframe start, the sweeps are turned once so that a subframe
  starts at 0 s.
- **Bar on the right:** the SNR of the stripe (strongest point / average), 0–20 dB.
  Green = detected, grey = not detected. Noise alone reaches about 3 dB.
- **Red marks** on the left axis and under the stripe point at the dot of every detected
  satellite.
- **Top right:** the UTC date and time of the superframe (`time_stamp`): the recording's
  start from its file name plus the time into the recording; live, the computer's clock.

[docs/pictures.md](docs/pictures.md) walks through a picture in detail (what a chip is,
the scales, the markers, the IQ window) and shows what the colour settings
(`logarithmic`, `normalize_per_prn`, `max_hold_s`) do.

## The two config files

**All settings live in a config file.** The command line only chooses the file:

```bash
./gnss-acq                           # uses gnss_acq.conf: the recording
./gnss-acq -c gnss_acq_live.conf     # live from an RTL-SDR stick
./gnss-acq -c my.conf                # your own copy of one of them
```

| | [`gnss_acq.conf`](gnss_acq.conf) | [`gnss_acq_live.conf`](gnss_acq_live.conf) |
|---|---|---|
| Samples come from | the recording (`source = file`) | an RTL-SDR stick, live (`source = rtl_tcp`) |
| Use it to | learn how acquisition works on a signal that is the same every time; try settings; make pictures and videos | see the satellites that are in the sky right now; test a stick and an antenna |
| You need | a recording: the sample that comes with gnss-acq, or [your own](#make-your-own-recording) | a stick, a GPS antenna with a view of the sky, and `rtl_tcp` |
| It can | start anywhere (`start_s`), process a part (`duration_s`), jump through the file as a time-lapse (`every_nth_superframe`) | only follow the signal as it arrives (`start_s` must be 0) |
| It runs | once through the recording, then the window closes | until ESC or Q in the window, or Ctrl-C |
| Results in | `output/<recording name>/` | `output/live_<date>_<time>/` |

The two files differ in `[input]`, and the live one paints with logarithmic colours
(`logarithmic = true`); `[search]` and the rest of `[output]` are the same in both.
Neither contains commented-out settings: each lists the settings of its own source, and a
setting that is left out has the default from the [config reference](#config-reference),
except for the few that must always be there.
In `gnss_acq_live.conf` the bias tee is **switched on** (see
[Live reception](#live-reception-rtl-sdr)).

## Examples

Copy [`gnss_acq.conf`](gnss_acq.conf) to a new file, change the lines below in it, and run
`./gnss-acq -c <file>`. Each example shows only the lines that differ. The `[search]` and
`[output]` examples work the same way in a copy of `gnss_acq_live.conf`.

```ini
; Your own recording (see "Make your own recording")
[input]
file = recording/data/gnss_2026-11-11_11-24-41-2048000Hz.cu8

; Only its first 2 seconds, with the pictures written as files (40 pictures)
[input]
duration_s = 2
[output]
write_bitmaps = true

; One second from the middle of a 10 s recording
[input]
start_s = 5
duration_s = 1

; Only two satellites (take numbers that prns = auto printed for your recording)
[search]
prns = 4, 16

; Stricter automatic selection over a longer search (only the strong satellites)
[search]
prns = auto
prns_auto_search_s = 0.2
prns_auto_min_snr_db = 12

; Search all 32 PRNs: compare present satellites with absent ones
[input]
duration_s = 1
[search]
prns = all

; Narrower, finer Doppler search (-3..+3 kHz in 50 Hz steps = 121 bins)
[search]
doppler_min_hz = -3000
doppler_max_hz = 3000
doppler_step_hz = 50

; Short 10 ms superframes: five times more pictures, but the weak satellites are only
; detected in part of them
[search]
frames_per_superframe = 10

; Only the CSV log, no window
[output]
live_view = false

; Time-lapse of a long recording: only every 10th superframe is read and shown
; (tracking is off then: it needs the signal without gaps)
[input]
every_nth_superframe = 10

; Logarithmic colours: the noise texture and weak dots become visible
[output]
logarithmic = true

; One colour scale for all satellites: the brightness of a dot compares them
[output]
normalize_per_prn = false

; Look at the sample recording in peace: its five pictures as files instead of a window
; that is gone in a moment (they land in output/gnss_2026-11-11_11-24-46-2048000Hz/)
[output]
write_bitmaps = true
live_view = false

; A recording in another format (signed 8-bit IQ), with the results in /data/run1/capture/
[input]
file = capture.cs8
format = cs8
[output]
dir = /data/run1

; Two receivers on one clock in one recording (16-bit IQ): one stripe per PRN, channel 1
; in green, channel 2 in magenta, white where both see the satellite at the same place
[input]
file = bench-rx12.cs16
format = cs16
channels = 2
```

> **Careful with `write_bitmaps = true`:** it writes 20 pictures per second of signal, about
> half a megabyte per satellite each: 3 MB with the sample's six. That is over half a gigabyte
> for a 10 s recording, and far more for a long one or with `prns = all`. gnss-acq does not
> check the free disk space.

### What a run prints

The shipped config, playing the sample recording:

```
$ ./gnss-acq
Recording : recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8 (0.25 s, cu8, 2.048 MS/s)
Search    : 141 Doppler bins (-7000..+7000 Hz, step 100 Hz) x 2048 code phases
Superframe: 50 frames = 50 ms, 5 superframes
Compute   : cuda: NVIDIA GeForce RTX 4090, PyTorch 2.15.0+cu132
Auto PRNs : searching all 32 PRNs in t = 0.0-0.1 s (100 frames summed, keep SNR >= 6 dB) ...
            G04  SNR  10.0 dB   Doppler  -2900 Hz   code phase  535.48 chips
            G07  SNR   8.7 dB   Doppler  -2000 Hz   code phase  918.10 chips
            ...
            G27  SNR   8.4 dB   Doppler  -2100 Hz   code phase  479.53 chips
            strongest rejected: G13 at 2.4 dB
PRNs      : 4, 7, 9, 16, 21, 27
Tracking  : 6 channels (early/prompt/late code, FLL then Costas PLL), correlations on cuda, loops on the CPU
Output    : output/gnss_2026-11-11_11-24-46-2048000Hz/
Time stamp: UTC, from the file name: t = 0 is 2026-11-11 11:24:46
Live view : window, newest picture, as fast as possible (pygame-ce 2.5.8, SDL 2.32.10)
t=   0.00 s  detected: G04(-2900) G07(-2000) G09(-1100) G16(-5700) G21(+800) G27(-2200)
Done in 0.4 s (5 superframes). Log: output/gnss_2026-11-11_11-24-46-2048000Hz/detections.csv
 PRN  detected    median Doppler   tracked Doppler
 G04   100.0 %      -2900 Hz      -2924.2 Hz
 G07   100.0 %      -2000 Hz      -2007.8 Hz
 G09   100.0 %      -1100 Hz      -1141.1 Hz
 G16   100.0 %      -5700 Hz      -5698.8 Hz
 G21   100.0 %       +800 Hz       +747.6 Hz
 G27   100.0 %      -2100 Hz      -2135.2 Hz
```

With `prns = auto` gnss-acq first searches all 32 PRNs and keeps the ones it finds; one
progress line follows per second of signal, with each detected satellite's Doppler: the
tracked one in whole Hz once its channel is locked (e.g. `G12(-153)`), the coarse 100 Hz
bin before that. "median Doppler" is the coarse 100 Hz bin of the acquisition, "tracked
Doppler" the tracking channel's measurement (median over the superframes in which it was
locked).

### Output files

```
output/
  gnss_2026-11-11_11-24-41-2048000Hz/     one directory per recording, named after
                                          its file (live: live_<date>_<time>/)
    detections.csv          superframe, time_s, prn, doppler_hz, tracked_doppler_hz,
                            code_phase_chips, metric, detected (tracked_doppler_hz is
                            empty while the PRN's tracking channel is not locked)
    superframe_001200.bmp   with write_bitmaps = true: one picture per superframe
    superframe_001201.bmp   (index = start time / 50 ms)
```

Turn the pictures into a video with ffmpeg. One superframe is 50 ms, so 20 pictures per
second play in real time:

```bash
REC=gnss_2026-11-11_11-24-41-2048000Hz
ffmpeg -framerate 20 -pattern_type glob -i "output/$REC/superframe_*.bmp" \
  -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -crf 18 -pix_fmt yuv420p "output/$REC.mp4"
```

For a 10× time-lapse of a long recording, write the pictures with
`every_nth_superframe = 10` and use the same command.

## Live view

With `live_view = true` (as shipped) gnss-acq opens a window that shows the newest
picture, with a status line above it:

    t =  150.00 s  superframe   3000 | display  43.5 fps |   42.9 superframes/s |  21.47x real time | F: fullscreen  ESC/Q: quit

- **F** toggles fullscreen (the status line is then centred). **ESC** or **Q** (or
  closing the window, or Ctrl-C) ends the run; the summary is still printed. The window
  closes by itself when the run is finished.
- The window opens in the shape of the picture: low and wide for a few satellites, taller
  for many. It can be resized.
- Needs pygame-ce (see [Requirements](#requirements)). Without it, or without a display,
  gnss-acq runs without a window and says why.
- To get the pictures as files instead, set `write_bitmaps = true`.

## Live reception (RTL-SDR)

With the rtl-sdr tools installed (see [Requirements](#requirements)), plug in the stick
with a GPS antenna that sees the sky, and run:

```bash
./gnss-acq -c gnss_acq_live.conf
```

To change something, copy `gnss_acq_live.conf` and edit the copy, for example:

```ini
[input]
rtl_bias_tee = false           ; passive antenna, or one powered some other way
rtl_record_file = live.cu8     ; also save the samples (14.7 GB per hour)
[search]
prns = 3, 7                    ; indoors, where no satellite is found: watch the noise
```

> [!CAUTION]
> `gnss_acq_live.conf` switches on the stick's 4.5 V bias tee, which an active GPS antenna
> needs. Never switch it on into an antenna that is a DC short circuit, as many passive
> antennas are.

Tested with an RTL-SDR Blog V4 on macOS and Linux (Ubuntu); for other sticks see
[The RTL-SDR stick](#the-rtl-sdr-stick).
[docs/live-reception.md](docs/live-reception.md) has the details: `level`, `clipped` and
`dropped` in the progress lines, gain, keeping up with the stick, the stick on another
computer, Linux notes (the DVB-T driver) and what is not checked yet.

## Config reference

`file` is only in `gnss_acq.conf`, and the `rtl_` keys are only in `gnss_acq_live.conf`.
All other keys are in both files. The values shown are those of the files, except three in
the live file: `source = rtl_tcp`, `rtl_bias_tee = true` and `logarithmic = true`. A few
keys have no default and must always be there: `sample_rate_hz`, the three `doppler_` keys,
`detection_threshold`, and `file` when `source = file`. Four values differ from what the
program assumes when the key is missing: `write_bitmaps` (missing = `true`), `live_view`,
`normalize_per_prn` and `time_stamp` (missing = `false`).

| Section | Key | Value | Meaning |
|---|---|---|---|
| `[input]` | `source` | `file` / `rtl_tcp` | `file` = a recording, `rtl_tcp` = live from an RTL-SDR stick |
| | `file` | `recording/data/gnss_2026-11-11_…cu8` | the IQ recording (`source = file`); as shipped, the sample |
| | `format` | `cu8` | `cu8` = unsigned 8-bit IQ (rtl_sdr), `cs8` = signed 8-bit IQ, `cs16` = signed 16-bit IQ (little-endian) |
| | `channels` | `1` | `2`: two receivers on one clock in one recording (each instant channel 1's I and Q, then channel 2's): each stripe and IQ window shows channel 1 in green, channel 2 in magenta, white where they agree; only in `gnss_acq.conf` ([pictures.md](docs/pictures.md#two-channels-in-one-stripe-channels)) |
| | `sample_rate_hz` | `2048000` | sample rate; 1 ms must be a whole number of samples |
| | `intermediate_freq_hz` | `0` | IF of the recording (0 for a zero-IF RTL-SDR) |
| | `start_s`, `duration_s` | `0`, `0` | part of the recording to process (0 = to the end); live: `start_s` must be 0, `duration_s` = how long to listen (0 = until stopped) |
| | `every_nth_superframe` | `1` | time-lapse: only every N-th superframe (1 = all) |
| | `rtl_address` | `127.0.0.1:1234` | live: where `rtl_tcp` listens (may be another computer) |
| | `rtl_start` | `true` | live: start `rtl_tcp` itself; `false` = connect to a running one |
| | `rtl_center_freq_hz` | `1575420000` | live: tuner frequency (GPS L1) |
| | `rtl_gain_db` | `auto` | live: `auto` or a tuner gain in dB (0 … 49.6) |
| | `rtl_bias_tee` | `false` | live: `true` = 4.5 V on the antenna plug for an active antenna |
| | `rtl_ppm` | `0` | live: crystal error correction in ppm |
| | `rtl_record_file` | not set | live: also save the samples as a `cu8` recording |
| `[search]` | `doppler_min_hz`, `doppler_max_hz` | `-7000`, `7000` | Doppler search range |
| | `doppler_step_hz` | `100` | Doppler bin spacing |
| | `frames_per_superframe` | `50` | 1 ms frames summed per superframe (50 = 50 ms) |
| | `detection_threshold` | `2.5` | peak / second-peak ratio needed for "detected" |
| | `prns` | `auto` | `auto` (find the visible PRNs first), or e.g. `7, 8, 14`, `1-32`, `all` |
| | `prns_auto_search_s` | `0.1` | length of the automatic search at the start of the run |
| | `prns_auto_min_snr_db` | `6` | SNR needed in that search to keep a PRN |
| `[output]` | `dir` | `output` | output directory |
| | `colormap` | `viridis` | any matplotlib colormap |
| | `logarithmic` | `false` | `true` = colour by log10(power) |
| | `normalize_per_prn` | `true` | `true` = every stripe has its own colour scale; `false` = one scale for all |
| | `max_hold_s` | `1` | the colour scale follows the strongest point of the last N seconds, so the colours do not flicker; `0` = off |
| | `time_stamp` | `true` | the UTC date and time of each picture, top right: from the file name `gnss_YYYY-MM-DD_HH-MM-SS…` (UTC) plus the time into the recording; live, the computer's clock; no time in the name = no stamp |
| | `write_bitmaps` | `false` | `true` = one BMP per superframe |
| | `live_view` | `true` | `true` = show the newest picture in a window |

## Requirements

Python ≥ 3.11 with numpy, scipy, matplotlib, Pillow and pytest:

```bash
pip install -r requirements.txt
# or, on Debian / Ubuntu:
apt install python3-numpy python3-scipy python3-matplotlib python3-pil python3-pytest
```

Optional:

| For | Install | Without it |
|---|---|---|
| the live view window | `pip install -r requirements-view.txt` (pygame-ce) | no window; the run continues |
| a GPU | `pip install -r requirements-gpu.txt` (PyTorch; on Linux pick the build for your NVIDIA driver on pytorch.org) | numpy/scipy on the CPU, same results |
| live reception and your own recordings | the rtl-sdr tools: `brew install librtlsdr` (macOS), `sudo apt install rtl-sdr` (Debian / Ubuntu); 2.0 or newer for the RTL-SDR Blog V4 ([details](docs/live-reception.md#installing-the-rtl-sdr-tools)) | recordings only |

gnss-acq uses an NVIDIA GPU (CUDA) if PyTorch finds one, else an Apple GPU (MPS), else the
CPU; the `Compute` line of the output says which. `GNSS_ACQ_DEVICE=cpu` (or `cuda`, `mps`)
forces one. Tested on an Apple M3 Max (MPS), on an NVIDIA RTX 4090 under Linux (CUDA) and
on an NVIDIA Jetson Orin Nano Super (CUDA, JetPack 7.2: the aarch64 build for CUDA 13.2
from pytorch.org); all give the same results as the CPU.

On Debian / Ubuntu, `pip` installs only into a virtual environment. One that also sees the
packages installed with `apt`:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-gpu.txt -r requirements-view.txt
source .venv/bin/activate        # then ./gnss-acq runs with PyTorch and pygame-ce
```

### The RTL-SDR stick

For live reception and your own recordings we recommend the
[RTL-SDR Blog V4](https://www.rtl-sdr.com/v4/). Its clock is a 1 ppm TCXO, and it has the
bias tee for an active antenna built in.

Other sticks that the rtl-sdr tools support should work too, but they may need an external
bias-tee adapter for an active antenna, and their clock is less precise. 1 ppm is 1.6 kHz at
L1. The default search of ±7 kHz covers the satellites' Doppler shift of up to ±5 kHz and a
clock about as good as the V4's, while a plain crystal can be off by tens of ppm. With such a
stick, widen `doppler_min_hz` and `doppler_max_hz` considerably. Every 100 Hz more is one more
Doppler bin to search, so the run gets slower in proportion. Once you know the stick's error,
you can correct it instead: with `rtl_ppm` live, or with `rtl_sdr -p` for a recording.

## More documentation

| Where | What |
|---|---|
| [docs/architecture.md](docs/architecture.md) | how the code is built: modules, data flow, diagrams, design decisions |
| [docs/benchmarks.md](docs/benchmarks.md) | how fast it runs on each machine, CPU and GPU, and the measurements behind the design decisions |
| [docs/pictures.md](docs/pictures.md) | reading the pictures in detail; the colour settings |
| [docs/live-reception.md](docs/live-reception.md) | live reception in detail |
| [docs/recording.md](docs/recording.md) | making your own recording: the commands, the warm-up, checking it, the sample file |
| [tests/README.md](tests/README.md) | the tests: how to run them and what each one checks |
| [slides/README.md](slides/README.md) | the demos of the talk: what each one shows, how to install and run it |

## License

Copyright 2026 Milosch Meriac <milosch@meriac.com>.
Licensed under the [Apache License, Version 2.0](LICENSE); see also [NOTICE](NOTICE).

[Claude Code](https://claude.com/claude-code) was used in the process of creating this
software.
