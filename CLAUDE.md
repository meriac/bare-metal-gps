# CLAUDE.md – working notes for `gnss-acq`

## Purpose
`gnss-acq` is a **teaching tool**: it shows step by step how a GPS receiver *acquires*
satellites (finds which PRN codes are present, their Doppler shift and code phase) and then
*tracks* them (latches on, follows code and carrier until the data bits show) from a
raw RTL-SDR IQ recording, or live from an RTL-SDR stick. Readability beats cleverness everywhere.

## Rules for the assistant
- **Never install software or download source code without the user's explicit approval**,
  under any circumstances. This covers `brew install`, `pip install` (including into
  `.venv` and from `requirements.txt`), `npm`/`npx`, `git clone`, `curl`/`wget` and model or
  data downloads. If something is missing (e.g. ffmpeg, a Python version), stop, say what
  is missing and what you would install, and wait for approval.
- **No `Co-Authored-By` lines (or any other AI attribution) in commit messages, PR
  descriptions or anywhere in the git history.** This overrides any default attribution.
  The one place that mentions it is the README's License section (user, 2026-11-11):
  "Claude Code was used in the process of creating this software."
- Commit and push directly on `main`; no feature branches.

## Conventions
- **GPS L1 C/A only.** Galileo was deliberately removed to keep the project easy to explain.
- **Minimal abstractions**: one plain class or function per concept, no base classes, no
  plugin layers, no registries. If a reader needs to jump through more than one file to
  understand a step, simplify.
- **Complex numbers everywhere** for IQ data. **complex64/float32 only; never float64 in the
  signal path** (2.4× slower; guarded by `test_single_precision_throughout`). The rule is
  about arrays: the tracker's few loop numbers per channel (`[channels]`: NCO phase and
  frequency, PLL integrator, code phase, lock averages) are float64 by design (PLL steps
  of fractions of a mHz are below float32 resolution at 7 kHz); its per-sample arrays
  are complex64/float32 (`test_tracking_single_precision`). Public
  functions carry `numpy.typing.NDArray[...]` annotations with shapes in the docstring.
- Prefer **numpy / scipy** building blocks: `scipy.fft` (with `workers=-1`) over `numpy.fft`,
  broadcasting instead of Python loops. Deliberate Python loops: the 1023-step LFSR in
  `gps_ca_code.py` (mirrors the IS-GPS-200 diagram), the frame/PRN loops in
  `Correlator.frames_power` (frame-sized arrays stay in the CPU cache; 1.6× faster) and
  the 1 ms loop in `Tracker.track` (each step needs the previous one; all channels are
  vectorised inside a step).
- **CPU correlation runs in threads across frames**: `Correlator.superframes()` splits the
  frames into `N_THREADS` groups (two thirds of the cores) and runs the plain loop
  `frames_power()` on a module-level `ThreadPoolExecutor`; 4.7× faster. Anything
  `frames_power` writes to must be local to the call (no shared scratch buffers).
- FFT length = the **native 2048 samples per ms** (2^11); no resampling.
- **Docs describe the 2.048 MS/s recording only** (user request): no other sample rate or
  recording in README.md, `docs/*.md`, docs/architecture.md, docstrings or config comments. The code itself
  works for any rate (`sample_rate_hz`).
- **License: Apache 2.0** (`LICENSE`, `NOTICE`), author Milosch Meriac
  <milosch@meriac.com>. License header rules (user decisions, 2026-11-10; enforced by
  `tests/test_license_headers.py`):
  - **Which files:** every source file: `*.py`, `gnss-acq`. New files too. **Not**
    `*.conf` (user, 2026-11-10: "A conf file shouldn't hold license headers"; removed
    from all three, a test checks they stay without), `requirements*.txt` ("over the
    top"), Markdown, `.gitignore` or pictures.
  - **Where:** at the very top; after the shebang in executables (`gnss-acq`, tests), before
    the module docstring / the file's own comments, then one empty line.
  - **What, in this order:** the copyright line, the **SPDX line** (keep it, always), an
    empty comment line, the **official Apache 2.0 header** (the license's appendix
    boilerplate, word for word, not a short form), **two** empty comment lines, then
    **1-2 lines** saying what the file is about.
  ```
  #!/usr/bin/env python3                    (only in executables)
  # Copyright 2026 Milosch Meriac <milosch@meriac.com>
  # SPDX-License-Identifier: Apache-2.0
  #
  # Licensed under the Apache License, Version 2.0 (the "License");
  # ... (the official boilerplate, unchanged) ...
  # limitations under the License.
  #
  #
  # <what this file is about, line 1>
  # <line 2, only if needed>

  """Module docstring ..."""
  ```
- Every module starts with a docstring explaining the GNSS concept it implements and cites
  IS-GPS-200 where relevant. Comments explain *why*, not just *what*.
- Executables (`gnss-acq`, test files) start with `#!/usr/bin/env python3` and are `chmod +x`.
- Config files use the `*.conf` extension (INI syntax, read with `configparser`).
  In `gnss_acq.conf` and `gnss_acq_live.conf` **all end-of-line comments (and their
  continuation lines) start in column 35** (index 34) and no line is longer than 100
  (user request; `test_config_comments_stand_in_one_column`).
  **Config files carry no license header** (user rule, see License): they start
  directly with their own `;` comment that says what the file is for.
  **All settings live in the config file**; the CLI has only `-c/--config`.
  Do not add CLI overrides for settings. Exception (user request): the compute device is
  **not** a setting: `detect_gpu()` picks CUDA, then MPS, else numpy/scipy on the CPU;
  only the env variable `GNSS_ACQ_DEVICE=cpu|cuda|mps` overrides it.
- **GPU path = `correlator_gpu.py` + `bitmap_gpu.py`** (PyTorch, optional): drop-in twins
  of `Correlator` (same `superframes()` / `acquire()`, same results) and of
  `SuperframeImage` (`GpuSuperframeImage`: template + grid mask in GPU memory, stripes
  painted there). On the GPU, `acquire()` returns the superframes as a device tensor
  `[prns, bins, n]` for `GpuSuperframeImage`. Shared code keeps the twins in step:
  `code_spectrum()` and `make_peak()` in `correlator.py` (one place for metric,
  "detected", SNR) and all painting: `SuperframeImage.paint_stripes(image, superframes,
  time_s, grid_mask, xp)` and `draw_overlays` run on numpy arrays and on torch tensors
  (`xp` = numpy or torch; only calls both libraries have under the same name: `clip`,
  `reshape`, `xp.log10/amax/amin/round/flip/where`, slice assignment).
  `GpuSuperframeImage` has **no painting code of its own** (user, 2026-11-11: merged
  instead of deleting the GPU class, which would cost ~4.5 ms per window picture); it
  only holds template, grid mask, palette and sprites in GPU memory. `GpuCorrelator`
  folds the inverse FFT's 1/n into `code_fft` and runs `ifft(norm="forward")` (exact:
  n = 2048 is a power of two; bit-identical CSVs; Jetson 1.3x faster, 4090 unchanged)
  and compiles with `compile_threads = 1` (no worker pool: Jetson −4 s, 4090 −1 s per
  run; 2026-11-18). What is
  not shared (the correlation loop, `find_peak` vs `find_peaks`) must be
  changed in both; tests compare them. Every GPU failure must fall back to the CPU path;
  gnss-acq must run without PyTorch installed. Never use PyTorch on the CPU (slower than
  numpy/scipy). File naming (user request): a GPU twin is called `<cpu module>_gpu.py`
  so the pair sorts together (`correlator_gpu.py`, `bitmap_gpu.py`,
  `tests/test_correlator_gpu.py`); the classes keep the `Gpu...` prefix.
- **Tracking = `tracking.py`** (user request 2026-11-15) + optional **`tracking_gpu.py`**
  (2026-11-15, after the review "is it worth a GPU version": yes, but only for the
  correlations). `Tracker(prns, ..., gpu=None)`: one channel slot per PRN.
  `track(index, block, peaks)` after `acquire()`: latches detected PRNs without a channel
  (Doppler = bin centre, code phase from `peak.sample_index`, NCO phase = that of an
  oscillator running since sample 0, exact integer math). Then **a superframe at a
  time**: `correlate_block()` computes E/P/L of all 50 frames against each channel's
  *reference* (carrier and code as at the superframe's start, float64 -> wrapped ->
  float32): carrier from cos/sin (`unit_phasor`; numpy's complex exp is 4x slower),
  replica from `chip_table()` (the code 4x in a row, positions 1023..3069, no modulo),
  E/L = replica shifted ±1 sample (±0.4995 chip), einsum. CPU: one channel per call
  (cache; all at once was 28 vs 13 ms); GPU: `GpuBlockCorrelator` runs the same function
  with xp = torch for all channels at once. Then `_run_loops()` walks the 50 prompts on
  the CPU (float64; MPS has none) and applies the loop's changes to the results:
  `p = P · exp(−j(δ + π(f − f_ref)T))`, `δ += 2π(f − f_ref)T`. FLL (atan(cross/dot),
  first 50 ms), then Costas PLL (2nd order, 15 Hz; 10 Hz lost two of six satellites).
  DLL (2 Hz, carrier-aided code rate f/1540) once per superframe: mean discriminator,
  gain 1 − (1 − 0.008)^50. Checked against the ms-by-ms version on 12 s,
  13 satellites: same tracked Doppler (median diff 0.000 Hz), lock, jitter. A naive GPU
  port (one round trip per ms) measured 330 µs per step: never do that. Lock indicator
  (I²−Q²)/(I²+Q²) IIR 1/20: locked > 0.6 after ≥ 20 ms PLL, lost < 0.3 for 200 ms, give up
  500 ms after latch. **Gaps (live drops) are coasted through** (user, 2026-11-15, after
  "the bpsk clouds are jumping like hell": restarting on every drop emptied the IQ
  windows; a 1 s low-pass on the loop error was proposed by the user and declined: the
  cloud width is the 1 ms prompt's own noise, a 1 s filter in the loop would make the
  PLL ~1 Hz and lose lock): `_coast()` advances carrier and code phase by the missing
  samples, keeps loops/lock/history, skips the next FLL step; up to `MAX_COAST_S` = 1 s,
  longer or backwards -> restart (the only global restart; all others are per channel,
  user asked; `test_channels_restart_individually`). Live check: 48 drops in 20 s, all
  coasted, each of 13 channels latched once. Re-latch on a long gap, lost lock, or 2 superframes with the
  acquisition code phase > 1 chip away. Integration over receiver ms (bit edges give
  points between the clusters, ~1 in 40). Returns `{prn: tracked Doppler or None}`:
  PLL integrator frequency averaged over the locked ms of the last 1 s (user: "lowpassed
  over a second"); **separate CSV column `tracked_doppler_hz`** next to `doppler_hz`
  and a "tracked Doppler" column in the summary (user: both visible). **Progress lines**
  (one per second) show the tracked Doppler in whole Hz where there is one, else the
  coarse bin (user, 2026-11-15); only acquisition-detected PRNs are listed. `history()` = `(prompts [prns, 6000], valid [prns, 6000], ms)`:
  **6 s = one GPS subframe, ring indexed by signal time** (`self.ms = index × frames` at
  the start of `track()`; entry p = millisecond t with t mod 6000 = p); the IQ window and
  the tracked Doppler use the last 1000 entries (`LAST_SECOND_MS`, `_last_second()`). GPU failure -> one "Tracking  : GPU failed ...; continuing on the
  CPU" line, then numpy (`test_tracking_falls_back_to_cpu`).
  Constants live in `tracking.py`, **no config keys** (user choice). Off with
  `every_nth_superframe > 1` ("Tracking  : off").
  The **acquisition mixer was deliberately left per-frame** (user choice: powers do not
  care); only the tracker's NCO is continuous.
- **IQ window** (user request: "left of the RSSI", i.e. the SNR bar): `SuperframeImage.iq_x`
  between stripe and SNR bar, a square `n_bins` × `n_bins` (141 px) with `IQ_GAP = 16`
  before the SNR bar. `iq_sprites([(prompts, valid, half_width)])`: all PRNs in one pass (one
  `np.bincount`; 0.6 ms for 13 PRNs, was 3.2 ms with a `histogram2d` each; pixel-equal,
  `test_iq_sprites_match_histogram2d`): 2-D histogram of the last second's prompts
  (user choice: density of 1 s), 3 × 3 px cells, edge = 1.6 × median |P| (median via a
  sort, like np.median, no warnings for empty rows), level = 248·sqrt(count/max), dotted
  axes where empty. Stays on the CPU (a GPU version saved only 0.5 ms more);
  `Receiver.history` -> `history_sprites()` passes the `[prns, 141, 141]` array to
  `draw_overlays(..., iq_sprites, wave_sprites)`; `GpuSuperframeImage` uploads each set
  in one piece. The template holds empty windows (axes only). The scale (1.6 × median
  |P| of the last second) is `iq_half_width()`, shared with the sweep.
- **Data-bit sweep** (user request 2026-11-15: "raw BPSK waveform" above each stripe, 10 %
  of its height, then "make the height 20 %", a time line of one subframe, seconds axis, the IQ cloud's y-scale;
  "sweep like an oscilloscope", "vertical red line cursor ... wanders cyclically", "data
  blue", "points instead of lines"; sign changes and the preamble ignored for now):
  `SuperframeImage.wave_y` above each `stripe_y`, `wave_height = round(0.2 × n_bins)` =
  28 px (`WAVE_SHARE`) plus `WAVE_AXIS_HEIGHT = 16` (ticks every 1 s, labels "0 s".."6 s" beside the
  ticks, drawn in the template; grey frame; "I" on the left). `wave_sprites([(prompts,
  valid, half_width)], ms)`: I of every valid entry as a `WAVE` point at column
  p × n_samples / 6000, clipped to the window, one flat-index assignment (0.4 ms for 13
  PRNs); cursor = column of (ms − 1) mod 6000 in `MARKER`. Palette now **247 colormap
  levels + 9 drawing colours** (`WAVE` = (70, 140, 255), `SYNC` = (0, 60, 25) added;
  `DATA_LEVELS` 247). Picture
  44 px taller per PRN.
- **Subframe start = `navigation.py`** (user request 2026-11-15: "find the
  synchronization sequence ... highlight it with a faint dark-green backdrop across its
  length"): `find_preambles(prompts, valid, ms)` on `Tracker.history()`, all PRNs at
  once: `bit_sync` (sign changes per signal ms mod 20), `data_bits` (20 ms sums from a
  running total; bit 1 = negative sum), candidates = `10001011` upright or inverted,
  kept only if the 62 bits (D29*, D30*, TLM, HOW) are complete and TLM + HOW pass
  `parity_ok` (IS-GPS-200 Table 20-XIV, `PARITY_TAPS` and the same as `PARITY_MATRIX`).
  Returns per PRN `Preamble(start_ms, subframe_id, tow)`. gnss-acq calls it only when a
  picture is drawn and passes the result to `render(..., history, preambles)`; the sweep
  paints the 160 ms columns in `SYNC` under points, zero line and cursor (wraps at the
  right edge). No CSV/progress output (not asked). 1.4 ms for 13 PRNs. **Held between
  pictures** (user: "only remove the green backdrop if it's not available for a full
  period ... once you know the new position, move it"): `SubframeSync.update(*history)`
  keeps each PRN's last verified start, replaces it by a newer verified one, drops it
  after `SUBFRAME_MS` (6 s of signal time) without any; gnss-acq keeps one per run.
  Measured: band in 651-652 of 651-652 pictures after the first verification.
  **Polarity** (user: "use the synchronization to detect the polarity of the data and
  invert the data waveform if needed"): `Preamble.polarity` (+1: logic 1 = +I, −1: = −I,
  0: unknown); `SubframeSync.update` recomputes it for every picture with
  `preamble_polarity()` at the held start in the current history (needs all 160 ms valid
  and the 8 bit sums to read 10001011 in one sign), so after a re-latch it is 0 until the
  next preamble, never a wrong flip. `wave_sprites` multiplies I by it per PRN: logic 1
  up; 0 = drawn as it comes. Only the sweep is turned, not the IQ window. 34 s recording:
  known 100 % after the first preamble, constant; 8 PRNs +1, 5 PRNs −1.
  **Sweep aligned once** (user: "first time you detect the synchronization sequence on at
  least half of the satellites at a similar position ... reset to zero x-pos of the
  earliest start - only do that once"): `START_SPREAD_MS = 20` (verified: travel time
  zenith 67.3 ms, horizon 86.0 ms -> 18.7 ms; 15.1 ms above 10°; measured 15-17 ms),
  `common_subframe_start()` (biggest group within 20 ms, mod 6 s, its earliest start),
  `SubframeSync.origin_ms/origin_count/origin_spread_ms` set at the first update where the
  group has >= ceil(PRNs/2) members, never again; `render(..., origin_ms)` ->
  `wave_sprites` column = (p − origin) mod 6000 (points, cursor, bands). gnss-acq prints
  "Subframes : sweeps aligned ..." once. Only when pictures are drawn (no pictures, no
  search). 34 s recording: t = 0.790 s, 13 of 13, 17 ms; bands 0-5 px from the left edge
  afterwards. Live: t = 6.509 s, 10 of 10, 15 ms.
- **Live view = `live_view.py`** (pygame-ce, optional, `requirements-view.txt`;
  `[output] live_view`): the GUI runs in the main thread, `process()` in a worker thread;
  `PictureSlot` hands over the newest picture. No frame-rate limit (user request): the
  worker paints whenever the window took the last picture. Pictures are uint32 BGRA
  (`to_bgra`, the screen's own format; never float RGBA again: 70 MB per picture,
  measured 5x slower). Window: `allow_high_dpi` (Retina sharpness, user complaint),
  opens in the picture's shape so its height follows the number of PRNs (user request;
  `window_size()`: at most `SCREEN_SHARE` of the desktop and 1 point per picture pixel;
  if the system grants less, e.g. 838 of 903 points on the 1512 x 982 screen, the shape
  is recomputed inside the granted size; `pygame.display` has no usable-bounds call),
  fixed-width font everywhere (DejaVu Sans Mono from matplotlib, `font_path`), status line
  font shrinks so the line always fits the window width (user complaint: it was cut off),
  closes by itself when the run ends, ESC/Q/close/Ctrl-C end early, F toggles desktop
  fullscreen (the status line is centred there, left-aligned in the window: user,
  2026-12-12; `status_left()`). Missing pygame or display -> "Live view : off (...)" and the run continues.
  Tests cover the hand-over, pixels and fallback without a window. To look at the window
  without screen-recording permission: draw, then `view.renderer.to_surface()` and
  `pygame.image.save()` (works; used to check the status line).
- **Live reception = `iq_live.py`** (`[input] source = rtl_tcp`, optional; needs the
  program `rtl_tcp` from the rtl-sdr tools, 2.0+ for the RTL-SDR Blog V4): `RtlTcpStream`
  starts `rtl_tcp` (or connects to a running one) and speaks its protocol with Python's
  standard library only (no pyrtlsdr or other binding: portability is the point). It
  delivers `(index, time_s, block)` like `IqFile.superframes()`; no base class. A reader
  thread always empties the socket and keeps the newest `BUFFER_SUPERFRAMES` (4); when
  processing is too slow the oldest **whole** superframe is dropped and counted (code
  phase stays continuous). `close()`: socket `shutdown`, join the reader, then close
  (closing first left the reader stuck for 3 s), then stop `rtl_tcp`; gnss-acq calls it
  in `finally` (never leave an `rtl_tcp` process behind). Settings (user rules): every
  stick setting starts with **`rtl_`** (not `rtl_tcp_`; only the *value* of `source` is
  `rtl_tcp`). **Each config file only holds the settings of its own source** (user,
  2026-11-10; this replaced the earlier "commented out" rule): no `rtl_` settings in
  `gnss_acq.conf`, no file settings in `gnss_acq_live.conf`, and **no commented-out
  settings in either** (not even `;rtl_record_file`; README explains it). Tests check
  this.
  `rtl_gain_db = auto` is the default (measured, see below); the gain in use cannot be
  read back (no return channel in rtl_tcp, the driver only remembers set values), so
  gnss-acq shows the measured input level (`input_level`: dBFS, clipped %) and the
  dropped count in the progress lines and the window's status line. `rtl_bias_tee`
  defaults to false (4.5 V, 180 mA; never into a DC short). Tests use a stand-in
  server (`FakeRtlTcp` in `tests/test_iq_live.py`), no hardware.
  **`gnss_acq_live.conf`** (user request) is the ready-made live test: `gnss_acq.conf`
  with `source = rtl_tcp`, the `rtl_` settings written out (except `rtl_record_file`)
  and **`rtl_bias_tee = true`**
  (the user's active antenna), `prns = auto`, `logarithmic = true` (user, 2026-12-21).
  A test requires that everything else
  equals `gnss_acq.conf`: change a [search]/[output] setting in both files. README
  "The two config files" explains both files and their use cases, and the
  config reference says which key is in which file (user request): keep both current. Like the
  shipped config it runs until stopped: check it from a script only through a copy
  with `duration_s` set (indoors also `prns = 3, 7`, `live_view = false`).
- **Colour scale = `[output] normalize_per_prn`** (user request): `false` = one scale
  for all PRNs (the code's default when the key is missing), `true` = one scale per
  stripe (**selected in the shipped config**). Lives in `SuperframeImage.paint_stripes`
  (one function for CPU and GPU; the GPU = CPU test runs both modes).
  The README shows the per-PRN picture (`example_superframe_per_prn.png`, the shipped
  look); `docs/pictures.md` shows all three (shared scale, log, per PRN).
- **Max-hold of the colour scale = `[output] max_hold_s`** (user request; default 1 in
  the code and the shipped config, 0 = off): the scale ends at the largest maximum of
  the last second of **signal time** (not wall clock: pictures stay reproducible), per
  scale (one shared, or one per stripe); on the log scale the minimum is held too.
  One place: `SuperframeImage.hold_range()` (plain numbers), called by `paint_stripes`; `render(superframes, peaks, time_s)` carries the time, and a call
  without `time_s` (tests, `save()`, the live warm-up) holds nothing. A
  `GpuSuperframeImage` uses the history of the `SuperframeImage` it wraps: never render
  with both objects in one run. The example pictures in `docs/images/` are the sample's
  last superframe (`superframe_000004.bmp`, t = 0.20 s, after 200 ms of tracking) from a
  run over the whole sample with `max_hold_s = 0` (colours of that superframe only);
  docs/pictures.md quotes its numbers (re-measure them when the pictures change).
- **Time stamp = `[output] time_stamp`** (user, 2026-12-12: "plot the time and date into
  each png" top right, approved from a sample, then "make this a feature of gnss-acq
  conf"; `true` in both shipped configs, `false` when the key is missing): the UTC date
  and time of the superframe's first sample, two right-aligned lines (`2026-11-20`,
  `14:34:30.25 UTC`, DejaVu Sans Mono Bold 18 px, text colour) in the empty corner above
  the first IQ window and SNR bar (`SuperframeImage.time_size`, 52 x 245 px).
  `time_stamp_text()` + `time_sprite()` (a Pillow sprite per picture, pasted by
  `draw_overlays` on numpy or torch; `test_gpu_time_stamp_matches_cpu`). The time is
  "based on the time of recording" (user): files: `recording_start_utc()` (iq_file.py)
  reads `gnss_YYYY-MM-DD_HH-MM-SS` at the start of the file name **as UTC** (user choice;
  also names with a `_<sample counter>` after the time), plus `time_s`; no time in the name -> no
  stamp (user: "take the time stamp from the file name", no fallback). Live:
  `RtlTcpStream.start_utc` = the computer's clock when the first counted sample arrived.
  One start-up line `Time stamp: ...`. The example pictures in docs/images predate it.
- **Two channels in one stripe** (user request 2026-12-13, to check
  a ZeSDR bench recording: RX1 the sky, RX2 a synthetic sky sent back by cable):
  `[input] format = cs16` (little-endian int16 IQ) and `channels = 2` (each instant channel
  1's I, Q, then channel 2's; only in `gnss_acq.conf`, rtl_tcp refuses it). `IqFile`
  reshapes the memmap to `[instants, channels, 2]`, `read(..., channel)`, and
  `superframes()` yields `[channels, frames, n]` (live: `[1, frames, n]`). gnss-acq
  acquires and tracks every receiver (a `Tracker` each), the log and the summary are
  channel 1's. **Everything painted takes a list with one entry per receiver** (user,
  2026-12-21: simple and elegant; no `second=` arguments): `render([Receiver(superframes,
  peaks, history), ...])`, `paint_stripes`, `iq_sprites`, `wave_sprites`, `draw_overlays`;
  one receiver is a list of one. `SuperframeImage(n_receivers=...)` alone sets the
  number of levels, the palette and the colours (`RECEIVER_COLOURS`); `mix_levels` makes
  the index. `colour_scale`: one scale for both channels (user,
  2026-12-13: "whatever the highest correlation peak is in any of the channel - it will
  become the max of the other channel"; the max (log: and min, zero power left out, else a
  silent receiver hides the other's satellites) over both, one max-hold), quantized to
  `DUAL_LEVELS = 15`, index = 15 x channel-1 level +
  channel-2 level; `make_palette(..., n_receivers=2)` makes those 225 entries (magenta,
  green, magenta): channel 1 green, channel 2 magenta (user: first blue, then swapped,
  then "Blue+Red so its brighter (and scale both equally)"), both white (user: "both
  colours are added"). The IQ windows (user: "the constellation diagrams of the other
  channel ... in the alternate color") add channel 2's prompts to channel 1's, each on its
  own half width (`iq_counts`, levels from the larger count); two SNR bars side by side
  (user: "a second set of RSSI bars ... at the corresponding colors"; `bar_x`,
  `SNR_BAR_GAP = 4`, colours `GREEN`, `MAGENTA` = the grid's brightest, grey when
  not detected; the two values in two lines in the same colours); one data-bit sweep per
  channel, stacked (user: overlaid "doesn't really work ... two independent channels,
  non-overlapping"; `sweep_height` each, `wave_height` = 2 x it + 1, a grey line between,
  one cursor through both), channel 2's in magenta too (user: "use the same colors for
  the bit decoding and SNR printing and the SNR bar"). User: "always lock to CH1 only -
  and CH2 is only plotted for reference (no independent preamble lock)": preambles, sweep
  origin and polarity are channel 1's; channel 2 keeps its own Tracker (FLL, Costas PLL,
  DLL) only for its prompts.
  Same function on CPU and GPU (`test_gpu_two_channel_picture_matches_cpu`, byte-identical).
  Checked on a 4.096 MS/s ZeSDR recording (`bench-*-rx12.cs16`): one white dot per PRN.
- **No explanation text in the picture** (user, 2026-11-11: "Remove the explainer at
  the bottom of the image"): under the last stripe there is only the chip scale
  (`BOTTOM_HEIGHT = 48`). The picture therefore no longer says which colour scale is in
  use; README "Reading the picture" (short) and `docs/pictures.md` (in detail) explain
  chips, SNR bar, colours and markers.
  Do not add text blocks back into the picture (the time stamp is the one requested
  exception).
- **README.md is short, clear and example oriented** (user, 2026-11-11): a `[!TIP]`
  box under the introduction recommending the RTL-SDR Blog V4 (1 ppm TCXO, bias tee; other
  sticks may need a bias-tee adapter and a wider Doppler range; user, 2026-12-25, details in
  Requirements "The RTL-SDR stick"), "The talk's demos" (`slides/`, user, 2026-12-25: make
  them prominent; keep it in step with slides/README.md), get it, quick start,
  make your own recording, the five steps, reading the picture, the two config files,
  examples, live view, live reception, config reference, requirements, a table of the
  other documents, license.
  **No performance reasoning or measurements in the README**: speed, what helped and
  what was rejected live in `docs/benchmarks.md`. Details live in
  `docs/pictures.md` (the picture and the colour settings), `docs/live-reception.md`,
  `docs/recording.md` (making your own recording, the warm-up, the sample file) and
  `docs/architecture.md` (moved there from the top level, user request).
  **Benchmarks = `docs/benchmarks.md`** (user, 2026-12-25: moved out of architecture.md,
  "make a design note to put benchmarks there"): every measurement meant for the docs goes
  there, never into architecture.md, README.md or the other docs pages. Its order: the
  machines, whole runs CPU vs GPU per machine (one summary table, then a section per
  machine), the CPU path, the GPU path, tracking, the time-domain features, pictures and
  live view, live reception, "What helped and what did not" (rows grouped by area).
  New measurements: name the machine (add it to the machines table), the date, PRNs and
  what was timed. architecture.md keeps the design decisions with at most their key
  figure and links to benchmarks.md for the numbers. **Test documentation is the table in `tests/README.md`** (one row per
  test; `test_tests_readme_lists_every_test` fails when a test is missing or gone):
  add a row with every new test. The License section says only: copyright, license,
  and that Claude Code was used; **no license-header rules there**.
- **Keep README.md usage examples in sync** with every CLI/config change, keep the
  `docs/` pages in step with it, and keep
  docs/architecture.md diagrams in sync with the code structure.
- **Dependencies live in `requirements.txt`** (minimum versions of the features used, tested
  versions in its comment). A new third-party import needs an entry there and in README.md
  "Requirements". The optional GPU dependency (torch) lives in `requirements-gpu.txt`,
  the optional live view window (pygame-ce) in `requirements-view.txt`.

## Terminology
- **code period**: one C/A code repetition = 1 ms = 1023 chips = 2048 samples.
- **frame**: `|correlation|²` matrix `[n_doppler_bins, 2048]` for one code period.
- **superframe**: sum of `frames_per_superframe` (default 50 = 50 ms, was 10 until
  2026-11-10) frames; the unit of every picture (BMP file and live view window).
- **channel**: one PRN's tracking state in `Tracker`; **latch**: start a channel from an
  acquisition peak; **prompt (vector)**: the on-time 1 ms correlation sum after carrier
  and code wipe-off (one complex number per ms); **tracked Doppler**: the PLL's frequency
  averaged over the locked ms of the last second (vs the coarse 100 Hz acquisition bin).

## Commands
```bash
pip install -r requirements.txt         # numpy, scipy, matplotlib, pillow, pytest
pip install -r requirements-gpu.txt     # optional: torch -> GPU (CUDA / MPS)
pip install -r requirements-view.txt    # optional: pygame-ce -> live view window
brew install librtlsdr                  # optional: rtl_tcp -> live reception (macOS;
                                        #   librtlsdr 2.0.3 with libusb 1.0.30)
.venv/bin/python ./gnss-acq -c ...      # Linux: torch + pygame-ce live in .venv
                                        #   (venv --system-site-packages); the system
                                        #   python3 has neither
                                        # Jetson Orin Nano Super: a copy of the repository
                                        #   (without .venv/ and output/), its own .venv:
                                        #   torch 2.15.0+cu132, numpy 2.5.5, scipy 1.18.1
./gnss-acq -c quick.conf                # run with another config (copy of gnss_acq.conf,
                                        #   e.g. start_s = 60, duration_s = 2)
GNSS_ACQ_DEVICE=cpu ./gnss-acq -c quick.conf   # force the numpy/scipy CPU path
./gnss-acq -c gnss_acq_live.conf        # live test: RTL-SDR stick, window, until ESC/Q
python3 -m pytest tests/                # unit tests
```

## Data notes
- **Sample recording (committed, the only recording in git):**
  `recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8`, 250 ms = 5 superframes = 1,024,000
  bytes (user: "make it 1 MB"), cu8, 2.048 MS/s. Cut from 5.00-5.25 s of a 10 s `rtl_sdr`
  recording (RTL-SDR Blog V4, active antenna, bias tee on, 11 min warm-up). Six
  satellites: G04 (-2900 Hz, chip 535), G07 (-2000, 918), G09 (-1100, 615), G16 (-5700,
  297), G21 (+800, 944), G27 (-2100, 480); 8.4-10.7 dB in the 100 ms search, all detected
  in all 5 superframes; strongest absent PRN 2.4 dB. **`gnss_acq.conf` plays it** (so a
  fresh clone runs without a stick), `tests/test_sample_recording.py` checks the code
  against it, and the example pictures in `docs/images/` are its last superframe (t = 0.20 s).
- **Own recordings** (user rules, 2026-11-11): made with plain `rtl_sdr`, not with a
  gnss-acq config (a `gnss_acq_record.conf` was rejected: "use rtl-sdr instead"). The
  documented procedure, each command on ONE line without `\` breaks (user request), with
  its comment on the line above: `rtl_biast -b 1`; warm up 5 minutes
  (`rtl_sdr -f 1575420000 -s 2048000 -n 614400000 /dev/null`); right away record 10 s into
  `"recording/data/gnss_$(date -u +%Y-%m-%d_%H-%M-%S)-2048000Hz.cu8"` (name with date,
  time in UTC since 2026-12-12 for the time stamp, and sample rate, like the user's files); `rtl_biast -b 0`. Then put the name into
  `file`. `recording/data/` is git-ignored (`*.cu8`, `*.cs8`) with one exception line for
  the sample, which lives there too (user, 2026-11-11: "The recording should be in
  recording/data - and committed, overriding the .gitignore, only the one file").
  Never commit other recordings.
- **The developer's old local recording**
  `recording/data/gnss_2026-11-09_10-20-32-2048000Hz.cu8` (940.9 s, 3.9 GB, 11 satellites,
  t = 0 = 2026-11-09 06:20:50 GPST) is still on disk, and the older measurements in
  these notes and in `docs/architecture.md` come from it. **README, `docs/*.md`, the
  config files and code comments must not refer to it** (user, 2026-11-11: "Remove the
  references to the existing gitignore recording"); say "a 15-minute recording with 11
  satellites" where a measurement needs its source. The gnss-sdr survey config for it
  (`recording/gps_survey_2026-11-09.conf`) was deleted at the user's request on
  2026-11-11.
- **Warm-up of the stick, measured 2026-11-11** (200 ms kept every 20 s of the warm-up
  stream; fine Doppler from the phase steps of the 1 ms correlation results; straight
  line of the second half removed): common shift of all six satellites 455 Hz at the
  start, 197 Hz after 1 min, 128 (2 min), 78 (3 min), 41 (4 min), 16 (5 min), within
  8 Hz from 6 min on; satellites agree within 1-9 Hz. Hence the recommended 5 minutes
  (the user first said 10, then 5). `rtl_sdr -n 1228800000` (10 min) was ignored by
  rtl-sdr 2.0.3 and ran until stopped (cause not checked; counts up to 5 min work).
- **Bias tee with rtl_sdr:** `rtl_biast -b 1` stays in force for the following `rtl_sdr`
  runs; without it the user's active antenna gave no satellite at all (-38.7 instead of
  -34.2 dBFS).
- `output/` (BMPs, CSV, videos) and `recording/survey/` are git-ignored. gnss-acq writes into
  `output/<recording file name without extension>/` (one subdirectory per recording: BMPs +
  detections.csv; a live run: `output/live_<date>_<time>/`); videos go directly into `output/` as `<recording name>.mp4`.
- Config: `[search] prns = auto` (no `[gps]` section; load_config rejects one): all 32 PRNs
  searched over the first `prns_auto_search_s` (0.1 s), SNR ≥ `prns_auto_min_snr_db` (6 dB)
  kept, PRN order. Old recording from t = 0: 11 PRNs (the 10 surveyed + G26).
- Pictures: one combined 8-bit BMP per superframe, 20 per second of signal: 2509 × 1246
  px with the sample's 6 PRNs, 2509 × 2251 px with 11 PRNs, 2509 × 2653 with 13 (44 px
  per PRN more since the data-bit sweeps; 2352 px wide before the IQ windows,
  2026-11-15; 1875 px high and 4.4 MB with 11 PRNs until the explanation lines were
  removed on 2026-11-11). The old 15-minute
  recording: 18,818 BMPs, ~78 GB. There is no disk-space check (removed at the user's
  request).
- Shipped config (user's choice, 2026-11-10): `source = file`, `normalize_per_prn = true`,
  `max_hold_s = 1`, `live_view = true`, `write_bitmaps = false`, `every_nth_superframe = 1`,
  `time_stamp = true` (2026-12-12);
  since 2026-11-11 `file` = the 250 ms sample -> a bare `./gnss-acq` shows its five
  pictures in the window and closes it again within a moment (README says so). Looping was added and removed
  again (user: "remove the looping altogether"); `loop` / `skip_superframes` /
  `live_view_fps` in a config are rejected with a message. Never run the shipped
  config as a check from a script: use a copy with `duration_s` set (and
  `live_view = false` unless the window is the point). Picture height is odd: ffmpeg
  needs the `pad` filter.

## Status / TODO
- [x] modules: config, iq_file, gps_ca_code, doppler_mixer, correlator, bitmap (+ optional
      correlator_gpu, bitmap_gpu, live_view, iq_live); `gnss-acq` CLI (`-c` only), no disk-space
      guard / `--force`
- [x] gnss-sdr survey of the old recording (config deleted 2026-11-11, 16 channels): G01 G03 G04 G06
      G07 G08 G09 G16 G27 G30; strong (100 % detected): G03 G04 G07 G09 G16. gnss-acq also
      finds G26 (setting; −5400 Hz, code-phase drift 3.3 chips/s close to the 3.5 its
      Doppler predicts), missed by gnss-sdr.
- [x] verified at t = 60 s: all PRNs gnss-sdr reports are within one 100 Hz bin of its D1C
      (largest difference 52 Hz)
- [x] threshold check, 10 ms superframes (t = 300 s, all 21 absent PRNs, 10,500
      superframes): absent metric ≤ 2.16 → threshold 2.5 safe; present up to 23
- [x] 50 ms superframes (default since 2026-11-10): rechecked at t = 300 s (all 32 PRNs,
      200 superframes): G26 is still there (−5600 Hz, 75 %, code phase on a straight line,
      3.4 chips/s, scatter 0.14 chips) — in 10 ms superframes only 10 % there; the 20
      truly absent PRNs reach metric ≤ 1.58 → threshold 2.5 still safe. Detection 98-100 %
      for all visible PRNs at t = 300 s (G27 16 % at t = 0). Noise SNR 2.7-7.6 dB (median
      3.3) vs 4.5-8.4 (5.4) at 10 ms.
- [x] `prns = auto` (default): `search_all_prns` in correlator.py sums 100 frames over all
      32 PRNs; noise ≤ 3.4 dB, weakest kept 6.2 dB (G27), G26 5.7–7.4 dB (kept at t = 0
      and 300 s, not at 60 s; re-measured 2026-11-10 on the cu8 file). Result printed
      before the first superframe. `prns` + `prns_auto_*` live in `[search]`.
- [x] combined picture per superframe: stripes in listed order, big bold PRN labels, Doppler
      scale + dotted grid, chip scale, normalization across all PRNs or per
      PRN (`normalize_per_prn`, shipped: per PRN; global mode byte-identical to before,
      per-PRN costs no time), 1 s max-hold
      of the scale (`max_hold_s`: picture-to-picture brightness jump of a stripe 10.3 ->
      0.6 % shared, 8.4 -> 0.8 % per PRN, 200 pictures; `max_hold_s = 0` byte-identical
      to before), SNR
      bar (noise-only ≈ 3.3 dB at 50 ms / 5.4 dB at 10 ms, weak 6–10 dB, strong
      13–18 dB), optional log10 scale (span ≈ 27 dB at 10 ms, ≈ 21 dB at 50 ms), red peak
      markers for detected PRNs outside the stripes (never hiding a peak; tested).
      Palette: 247 colormap levels + 9 drawing colours (7 until the data-bit sweep's
      blue and the preamble's green, 2026-11-15). All text in DejaVu Sans Mono;
      SNR value padded `{:4.1f} dB`.
- [x] README.md (restructured 2026-11-11: short, example oriented), `docs/pictures.md`,
      `docs/live-reception.md`, `docs/recording.md`, `tests/README.md` (table of all
      tests), example PNGs in `docs/images/` (50 ms superframe 18, t = 0.90 s, the 11
      auto PRNs, all detected; shared scale, log, per-PRN scale), docs/architecture.md
      (8 mermaid diagrams; also the table of what helped and what did not)
- [x] GPU path (`correlator_gpu.py`, PyTorch 2.15, M3 Max MPS): `detect_gpu()` + fallback,
      `acquire()` on both correlators, peak search on the GPU; `bitmap_gpu.py` paints the
      picture there. 10 s CPU and GPU logs identical (2,200 rows, 50 ms). Pictures:
      byte-identical for identical superframes (linear); end to end ~4 pixels per picture
      differ by one colour level (float32 rounding of the superframes); log scale a few
      more.
- [x] CUDA path verified (2026-11-13, Ubuntu 26.04, RTX 4090, driver 595.99 / CUDA 13.2,
      torch 2.15.0+cu132 in `.venv`): all 95 tests pass (GPU = CPU on CUDA); 30 s
      recorded from the stick: CUDA 4.4 s (6.8x) vs CPU 316 s (0.095x), detections.csv
      byte-identical. README, docs/architecture.md, docs/live-reception.md and
      tests/README.md say so.
- [x] live reception (2026-11-10, `iq_live.py`, RTL-SDR Blog V4 = "RTLSDRBlog, Blog V4",
      R828D tuner, Homebrew librtlsdr 2.0.3, **indoors**): bias tee switching through
      rtl_tcp command 0x0e works; GPU + live view + recording 20 s: 400/400 superframes,
      0 dropped; CPU 10 s: 169 computed, 31 dropped, stays current; recording (86.4 MB,
      21.1 s) replays as a file; Ctrl-C/ESC end cleanly, no `rtl_tcp` left running.
      With `prns = auto` and no sky: exits with "No satellite reached the SNR
      threshold" (use a PRN list for indoor checks).
- [x] live reception with real satellites (2026-11-11, antenna with a view of the sky,
      bias tee on, -34 dBFS): `prns = auto` found G04 G07 G09 G16 G21 G27 (7.1-12.5 dB),
      all detected in 60 of 60 superframes, 0 dropped
- [x] live reception on Linux (2026-11-13, Ubuntu 26.04, rtl-sdr built from source in
      /usr/local, librtlsdr 0.6.0-131 from git, sky view, bias tee on): the DVB-T driver
      `dvb_usb_rtl28xxu` claimed the stick (`usb_claim_interface error -6`); the user
      unloaded it and blacklisted it (`/etc/modprobe.d/blacklist-rtlsdr.conf`). CUDA 20 s:
      `prns = auto` found G05 G06 G11 G12 G13 G19 G21 G22 G24 G25 G29, 400/400, 0
      dropped; CPU 20 s: 40 computed, 369 dropped. Level with `auto` -8 dBFS, 0.7 %
      clipped (Mac: -34 dBFS), detection unaffected; a fixed gain not tried yet.
      `rtl_tcp` serves one client: a second gnss-acq run while one is live gets
      "no answer ... (timed out)".
- [ ] live reception **not verified**: the live view window on Linux, a stick on another
      computer (`rtl_start = false`)
- [x] live view window (`live_view.py`, pygame-ce 2.5.8): uint32 BGRA streaming texture,
      no fps cap, `allow_high_dpi`, auto-close at the end, ESC/Q/close/Ctrl-C end
      gracefully, F fullscreen; status line `display fps | superframes/s (computed only)
      | x real time (signal covered incl. jumped-over superframes)`, font fits the window
- [x] `[input] every_nth_superframe` (default 1, shipped 1): `IqFile.superframe_range`
      steps through the indices, `IqFile.superframes(indices, ...)` reads only those
      (tested); BMP names jump by N. Ctrl-C without a window ends with the summary.
- [x] review 2026-11-10 (architecture, speed, diagrams, docs): CPU threads across frames;
      `code_spectrum`/`make_peak` shared by CPU and GPU; `SuperframeImage.__init__` split
      (`make_palette`, `_grid_positions`, `_draw_template`; `_explanation` existed until
      2026-11-11); index range
      computed once and passed to `process()`; "Estimate" line after 1 s of work (first
      superframe excluded: GPU compile); `load_config` reports missing sections/keys and a
      sample rate without whole samples per ms; `tests/test_cli.py` runs the whole command
      on a synthetic recording. Refactor checked: 100 GPU BMPs byte-identical, CSVs
      identical.
- [x] tests: 134 (2026-11-15; GPU ones skip without a GPU; with the real sample
      recording, tracking on synthetic data with bits and on the sample): IS-GPS-200 chips, Gold correlation,
      synthetic acquisition, single precision, BMP layout, markers, auto search, config
      (defaults, removed keys, missing/impossible settings), GPU = CPU, live-view
      hand-over/pixels/fallback, every_nth reading, CLI end to end (file and live), live
      input against a stand-in rtl_tcp server, both colour scales, max-hold (CPU, GPU = CPU,
      config), license headers, the real sample recording (six satellites), the table
      in tests/README.md
- [x] mermaid diagrams validated by rendering with mermaid-cli 12.2.0
      (`npx -y @mermaid-js/mermaid-cli -i docs/architecture.md -o <dir>/arch.md -e png -s 2`,
      download approved by the user on 2026-11-10; then look at the PNGs). Rules learned:
      no `;` in sequence-diagram text (statement separator), no braces in flowchart
      labels, keep class members short (long ones wrap and overlap), `direction LR` and
      at most ~8 boxes per class diagram, `<br/>` in long participant names.
- [x] tracking + IQ window (2026-11-15, see Conventions): sample: all six lock 70-86 ms
      after the latch in superframe 0; tracked Doppler G04 -2924.1, G07 -2006.3, G09
      -1140.7, G16 -5698.7, G21 +748.4, G27 -2134.9 Hz at t = 0.2 s (block version; the
      ms version gave -2924.2, -2006.0, -1140.8, -5698.5, +748.3, -2134.8) (acquisition bins up to
      51 Hz off). 34 s from the stick (13 PRNs, CUDA acquisition): all 13 locked in
      99.6-99.9 % of 691 superframes; G21/G29 stayed locked although acquisition detected
      them in only 34-39 % (tracking is more sensitive). Clean BPSK clusters in the IQ
      windows. Live with the window (CUDA, 14 PRNs, 20 s): works on Linux (first check of
      the window there), but 70 of 401 superframes dropped.
- [x] tracking speed (2026-11-15, review + plan approved by the user): block
      correlation + optional GPU correlations. 13 channels, i9-10900K / RTX 4090:
      tracker 33.3 -> 15.9 ms (CPU) / 3.9 ms (CUDA) per superframe; IQ windows 3.2 ->
      0.6 ms; GPU picture with IQ windows 9.1 -> 5.9 ms; whole CUDA run without pictures
      1.2x -> 3.9x real time (2.7x with BMPs); live CUDA + window 20 s: 0 of 400 dropped
      (was 70 of 401), each channel latched once. CPU threads over channels measured in a
      prototype (7.7 ms) and not used. MPS (M3 Max) not run yet: the GPU part uses only
      float32/complex64, so it should work; check on the Mac.
- [x] data-bit sweep (2026-11-15): 34 s recording, 13 PRNs: clean ±A bits, cursor at
      t mod 6 s, the previous sweep right of it; GPU picture 7.5 ms at 14 px, 7.7 ms at
      28 px (was 5.9); whole CUDA
      run with BMPs 13.9 s (was 12.9, bigger pictures), without 9.0 s; live CUDA + window
      20 s: 0 of 400 dropped, 10 of 11 channels latched once (weak G22 three times).
- [x] subframe preamble (2026-11-15): 34 s recording, 13 PRNs: exactly one verified
      start per 6 s and satellite, subframe IDs 2 3 4 5 1, TOW 8517-8521 the same for all,
      starts 6.790-6.807 s (travel-time differences up to 17 ms); the 8-bit pattern alone
      matched 1-5 times per 6 s. Live (CUDA + window, 20 s, 11 PRNs): 3 starts per
      satellite (subframes 1-3, TOW 9431-9433), none false, 0 dropped. Whole CUDA run
      with BMPs 14.8 s (13.8 before).
- [ ] loss of lock on noise is slow: the 20 ms lock indicator rises above LOCK_OFF (0.3)
      every ~160 ms on pure noise, which restarts the 200 ms count (measured: 550 ms
      until the stop, `test_lost_satellite_unlocks` now allows 1 s). A longer average for
      the loss decision would make it steadier; not changed yet.
- [ ] orphaned `rtl_tcp` processes seen twice on Linux (parent = systemd --user, no
      client): probably a gnss-acq run killed without its `finally` (window closed by
      the system, SIGHUP/SIGKILL?). Then a new run's own `rtl_tcp` cannot open the stick,
      gnss-acq connects to the orphan anyway and still prints "(started here)". Not
      investigated yet.
- [ ] pipelining reader/GPU/BMP writer (thread), live ffmpeg (videotoolbox / nvenc)
      encoding: planned, not started (low value now: pictures are 5x rarer at 50 ms)

## Measured performance, Apple M3 Max (12P+4E cores, 40-core GPU, 128 GB)
All with 50 ms superframes, 11 PRNs, 141 bins unless noted. 30 s of recording take:
- CPU (threads): 39.8 s no pictures (0.75x real time; 10 s runs: 11.9-13.3 s), 46.1 s
  with BMPs, 48.2 s with the live view. Before the threads: 54.1 s per 10 s (0.19x).
- GPU (`mps`): 11.5 s no pictures (2.6x), 12.9 s with BMPs, 13.9 s with the live view
  (2.2x); live view + every_nth_superframe = 10: 300 s in 14.0 s (21x); no pictures,
  every 10th: the whole 940 s in 36.2 s (26x). GPU vs CPU: 3.5x.
- CPU correlation, one 50 ms superframe: 1 thread 265 ms; threads over PRNs 77 ms; threads
  across frames 6/8/10/12/16: 88/70/57/62/68 ms; with `real**2 + imag**2` temporaries
  67 ms at 10 threads (in place: 57 ms).
- GPU details (per 10 frames): the ifft of [11,10,141,2048] runs at ~358 GB/s (memory
  bound); torch.compile of the whole 10-frame loop 3.7 ms vs 5.0 ms per-frame compile vs
  6.4 ms uncompiled. `torch.linalg.vector_norm` over several dims: 68-82 ms on MPS
  (avoid). Inductor warns "does not support code generation for complex operators" on a
  cold compile; harmless (silenced in correlator_gpu.py). PyTorch on the CPU: 60-72 ms
  (slower than numpy/scipy) -> never used. All 32 PRNs: ~9.8 ms per 10 frames.
- Live view: render + to_bgra 1.6 ms, texture update 1.5 ms, ~5 ms per shown picture in
  total (~43 pictures/s, ~80 % of the no-window speed). vsync on vs off: no difference
  (14.1 s both for 30 s). Palette lookup variants (int64 / int32 index / take /
  index_select): 0.57 / 0.79 / 0.63 / 0.49 ms -> left as it is. Float RGBA textures
  (tried before): 8.3 ms per picture.

## Measured performance, Linux: RTX 4090 + i9-10900K (10C/20T), 2026-11-13
50 ms superframes, 11 PRNs, 141 bins, 30 s recorded from the stick, no pictures:
CUDA 4.4 s (6.8x real time; the first-run estimate said 145 superframes/s), CPU 316 s
(0.095x, ~0.53 s per superframe; matches the "older 20-core machine" numbers below).
GPU vs CPU: 72x. Sample recording (250 ms): CPU 1.5 s, CUDA 0.3 s (plus ~6 s start-up).
Time-domain features (2026-11-15, 13 PRNs, CUDA, per superframe with a picture):
acquisition 9.4 ms, tracking 4.4, render 2.2, to_bgra + copy 4.4 (+0.9 from the taller
picture), IQ windows 0.6, sweeps 0.7, sprite upload 0.2, SubframeSync.update 1.5 ->
about 24 ms in total, the time-domain part about 3.2 ms (6 % of the budget). **Not
ported to the GPU** (user asked to check): sweep in torch saved 0.26 ms, preamble search
is too small for kernel launches to pay; preamble search once per second instead of per
picture (-1.3 ms) not done either (2x headroom).

## Measured live reception, RTL-SDR Blog V4 (indoors, active antenna, 2026-11-10)
- Input level vs `rtl_gain_db`, bias tee on: 0 dB -48.1, 20.7 dB -47.9, 40.2 dB -45.3,
  49.6 dB -43.3, auto -33.1 dBFS (-48 dBFS is the floor: bytes flip 127/128). Manual
  maximum is ~10 dB below auto -> default `auto` (the plan had said 40). Auto with bias
  tee off: -39.0 dBFS; on: -33.1 to -34.8. The project recording: -31.1 dBFS.
- Real time on the M3 Max GPU with window and recording (0 drops); the CPU path drops
  ~15 % of the superframes (11 PRNs). One start-up drop on the GPU was fixed by the
  warm-up superframe + `skip_to_now()`.

## Measured performance, Jetson Orin Nano Super, 2026-11-18
JetPack 7.2.1 (L4T R39.2.1, CUDA 13.2), 6 Cortex-A78AE 1.728 GHz, Orin GPU 1.02 GHz
(2 TPCs = 4 SMs = 512 cores: the 4 GB module p3767-0004, ~1.04 TFLOPS FP32), 3.4 GB shared memory; 30 s from the stick (2026-11-18, 11 PRNs,
a local recording, not in git).
- Final (MAXN_SUPER + jetson_clocks, torch 2.15.0+cu132, numpy 2.5.5): CUDA 98.8 s
  (0.30x) + ~12 s start-up/exit; CPU 374.9 s (0.08x). CSV identical to the baseline.
- Baseline (25 W, torch 2.14.1+cu130, numpy 1.26.4): CUDA 131.8-139.4 s (0.22x) + 15.5 s
  start-up/exit; CPU 408 s (0.07x). GPU vs CPU: 3-4x only.
- Per superframe: GPU acquisition 203 -> 150 ms with the 1/n fold (eager ifft of
  [11,141,2048] x 50: 108 ms with the 1/n pass, 55 without; cuFFT is the limit), tracking
  25 ms (14 with jetson_clocks, 12 with numpy 2). CPU acquisition 632 ms (numpy 1.26) /
  585 (numpy 2.5); 5-6 threads 503 ms vs 579 at the code's 4 (no SMT; not changed).
- Start-up (CUDA): import torch 2.3 s, torch.compile's dynamo/inductor import 2.1-3.9 s,
  first compile ~3.4 s even with warm caches, 32-PRN search 0.85 s, exit ~2 s
  (interpreter shutdown; `os._exit` would save it, not done) + ~4 s compile-worker pool
  (removed). Eager hand-fused (`addcmul_`) 224 vs 151 ms compiled: compiling pays after
  ~5 s of signal. CUDA JIT cache (376 kB) irrelevant; `dynamic=True` slower to compile.
- Power: MAXN_SUPER = same max clocks as 25 W here; board draws ~10 W at 53 °C under full
  load -> no difference. jetson_clocks: −11 ms tracking. Neither torch 2.14.1+cu130 nor
  2.15.0+cu132 has sm_87 kernels (warning at start, all tests pass); Jetson AI Lab's sbsa
  index has only torch ≤ 2.11 for Python 3.12. JetPack's cuFFT = the pip one (same file).
- `doppler_step_hz = 250` (57 bins): 44.7 s (0.71x), same detections and tracked Doppler
  (config option only, not shipped).
- Upper bound (2026-11-18, a throwaway C/CUDA benchmark, not in git): only mix + FFT + code multiply + IFFT + |.|^2 sum, 11 PRNs, 141
  bins, per 50 ms superframe, all results within 3.2e-7 of Python, peaks identical.
  Fused CUDA kernel (block = bin x superframe, own 2048-pt Stockham FFT 8/8/8/4 in shared
  memory with XOR swizzle, spectrum and 11x8 sums in registers, 6 inverse FFTs at once)
  30.1 ms (1.66x real time, 317 GFLOP/s = 30 % of peak, GPU 99 %, 11 W); cuFFT pipeline
  148 ms; Python GPU (`_superframes_on_device`) 148 ms (0.34x); FFTW (MEASURE; PATIENT
  did not finish planning in 10 min) + OpenMP 6 cores 189 ms (0.26x, 1 core 1126 ms);
  Python CPU 502 ms (6 threads) / 594 ms (4). Superframes per launch 1-32: no
  difference (141 blocks already saturate 4 SMs). Steps that helped: fusion (148 -> 45
  ms), spectrum in registers + twiddle powers (41), K FFTs per barrier (36), XOR
  swizzle against 2-way bank conflicts (31), float2 shared accesses (30). Not helping:
  more blocks/SM, splitting PRNs over blocks. Next lever: radix 16/16/8 (one shared
  pass less), est. 15-20 %.

## Measured performance, Linux laptop: RTX 5070 Ti Laptop GPU + Core Ultra 9 275HX, 2026-12-25
24 cores, 30 GB; PyTorch 2.16.0+cu132 from ZeSDR-talks' `.venv` (this repo's `.venv` has no
torch at the moment). 30 s (60-90 s) of a 15-minute recording, 9 PRNs, no pictures: CUDA
7.0 s (4.3x) + ~6 s start-up, CPU 83.2 s (0.36x); GPU vs CPU 12x; same summary.
Whole-kHz bin shifts on the GPU (10 fine FFTs, 141 rows gathered; benchmark script not
kept): per superframe 1 PRN 1.82 -> 2.23 ms, 9 PRNs 9.02 -> 8.92, 32 PRNs 39.51 -> 39.51;
a strided view instead of the gather 1.5-2.8x slower. Not worth it; docs/benchmarks.md.

## Measured performance, older 20-core machine (10 ms superframes, 141 bins, 11 PRNs)
- ~95 ms per superframe without pictures, ~110 ms with (100 s of recording ≈ 18 min).
- One PRN, 10 frames: frame-by-frame 12.7 ms vs whole block 20.6 ms; complex128 30.9 ms.
- SuperframeImage.save (11 PRNs, with markers): ~12 ms; palette BMP write 0.5 ms vs ~13.5 ms
  for 24-bit RGB.
- Tried and rejected (see docs/benchmarks.md): upsampling the FFT,
  precomputed Doppler-shifted spectra via whole-kHz bin shifts (exact but slower: gather
  cost), process pool over superframes, coherent superframes (faster but bit-edge
  cancellation, narrow Doppler peak, recalibration; user aborted).
