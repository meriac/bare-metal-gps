# Architecture

`gnss-acq` is one executable script plus thirteen small modules, ordered along the signal path.
There are no base classes and no plugin layers: each concept is one class or function.
The only alternative implementations are the GPU twins `GpuCorrelator` (of `Correlator`)
and `GpuSuperframeImage` (of `SuperframeImage`); `gnss-acq` picks both together when a GPU
is found. The samples come from one of two sources: a recording (`IqFile`) or an RTL-SDR
stick live (`RtlTcpStream`).

| File | Concept | Main contents |
|---|---|---|
| [`gnss-acq`](../gnss-acq) | command line and main loop | `main()`, `run()`, `auto_detect_prns()`, `process()`, `print_summary()` |
| [`gnss_acq/config.py`](../gnss_acq/config.py) | settings | `Config`, `load_config()`, `parse_prn_list()` |
| [`gnss_acq/iq_file.py`](../gnss_acq/iq_file.py) | complex IQ samples from a recording | `IqFile`, `bytes_to_complex()` |
| [`gnss_acq/iq_live.py`](../gnss_acq/iq_live.py) | the same samples live from an RTL-SDR stick (through `rtl_tcp`, optional) | `RtlTcpStream`, `input_level()` |
| [`gnss_acq/gps_ca_code.py`](../gnss_acq/gps_ca_code.py) | PRN codes | `gps_ca_chips()`, `sample_code()` |
| [`gnss_acq/doppler_mixer.py`](../gnss_acq/doppler_mixer.py) | Doppler search | `DopplerMixer` |
| [`gnss_acq/correlator.py`](../gnss_acq/correlator.py) | code-phase search (numpy/scipy, CPU) | `Correlator`, `Peak`, `code_spectrum()`, `make_peak()`, `search_all_prns()` |
| [`gnss_acq/correlator_gpu.py`](../gnss_acq/correlator_gpu.py) | the same search on a GPU (PyTorch, optional) | `detect_gpu()`, `GpuCorrelator`, `find_peaks()` |
| [`gnss_acq/tracking.py`](../gnss_acq/tracking.py) | tracking channels: early/prompt/late code, FLL then Costas PLL, tracked Doppler, prompt vectors | `Tracker`, `correlate_block()`, `chip_table()` |
| [`gnss_acq/tracking_gpu.py`](../gnss_acq/tracking_gpu.py) | the tracking correlations on a GPU (PyTorch, optional) | `GpuBlockCorrelator` |
| [`gnss_acq/navigation.py`](../gnss_acq/navigation.py) | navigation data bits: bit sync, 20 ms bits, subframe preamble with word parity | `find_preambles()`, `Preamble`, `data_bits()`, `bit_sync()`, `parity_ok()` |
| [`gnss_acq/bitmap.py`](../gnss_acq/bitmap.py) | combined picture | `SuperframeImage`, `Receiver`, `make_palette()`, `font_path()` |
| [`gnss_acq/bitmap_gpu.py`](../gnss_acq/bitmap_gpu.py) | the same picture painted on a GPU (optional) | `GpuSuperframeImage` |
| [`gnss_acq/live_view.py`](../gnss_acq/live_view.py) | window with the newest picture (pygame-ce, optional) | `open_live_view()`, `LiveView`, `PictureSlot`, `window_size()` |

## Data flow

Two words first. A **frame** is one code period, 1 ms: 2048 samples going in, and the
power matrix `[141, 2048]` that the correlation makes of them. A **superframe** is the
sum of the powers of 50 frames in a row, so it covers 50 ms.

Array shapes are shown for the shipped config: 50 frames per superframe, 141 Doppler bins
(±7 kHz in 100 Hz steps) and 2048 samples per 1 ms code period (2.048 MS/s; everything
scales with `sample_rate_hz`). Precomputed once per run: the mixer waveforms and
`conj(FFT(replica))` for every PRN. Everything is single precision (complex64 / float32).

```mermaid
flowchart TD
    file[("IQ recording<br/>.cu8 / .cs8 / .cs16<br/>I0 Q0 I1 Q1 ...")]
    live[("or live: RTL-SDR stick<br/>through rtl_tcp,<br/>the same cu8 bytes")]
    source["complex IQ samples<br/>IqFile or RtlTcpStream"]
    auto["prns = auto (once, before the loop)<br/>search_all_prns: 32 PRNs,<br/>100 frames (100 ms) summed<br/>keep SNR of 6 dB or more"]
    block["superframe block<br/>complex64 [50, 2048]<br/>50 frames of 1 ms = 50 ms<br/>(one per receiver)"]
    code["PRN code generator<br/>G1/G2 shift registers, 1023 chips<br/>sampled to 2048"]
    codefft["code_spectrum<br/>conj(FFT(replica)), once per PRN"]

    subgraph frameloop ["for each of the 50 frames (each is 1 ms)"]
        mix["Doppler mixer<br/>frame [2048] × exp(-j2π f t)<br/>gives [141, 2048]"]
        fft["FFT along time<br/>shared by all PRNs"]
        subgraph prnloop ["for each PRN"]
            multiply["multiply by the code spectrum<br/>[141, 2048]"]
            ifft["IFFT: correlation<br/>for all code phases"]
            power["frame power = abs(corr)²"]
        end
    end

    superframe["superframe = sum of the 50 frame powers<br/>float32 [141, 2048] per PRN"]
    peak["peak search, make_peak<br/>Doppler, code phase,<br/>peak / 2nd peak, SNR"]
    tracker["tracking channels<br/>correlate_block: 50 frames at once,<br/>carrier and code wipe-off, early/prompt/late<br/>then FLL / Costas PLL every 1 ms, DLL"]
    picture["render: one 8-bit palette picture<br/>all PRNs as stripes, data-bit sweeps,<br/>IQ windows, SNR bars, red peak markers"]
    csv[["detections.csv"]]
    bmp[["superframe_xxxxxx.bmp<br/>if write_bitmaps"]]
    window[["live view window<br/>if live_view"]]

    file --> source
    live --> source
    source -->|"first 100 ms"| auto -->|"PRN list"| codefft
    source -->|"superframes()<br/>every N-th superframe"| block --> mix --> fft --> multiply
    code --> codefft --> multiply
    multiply --> ifft --> power --> superframe
    superframe --> peak --> csv
    superframe --> picture
    peak -->|"markers, SNR"| picture
    block -->|"the same samples"| tracker
    peak -->|"latch: Doppler,<br/>code phase"| tracker
    tracker -->|"tracked Doppler"| csv
    tracker -->|"prompt vectors<br/>of the last 6 s"| picture
    tracker -->|"the last 6 s"| navigation["navigation.find_preambles<br/>bit sync, 20 ms bits,<br/>preamble + TLM/HOW parity"]
    navigation -->|"subframe starts:<br/>green backdrops"| picture
    picture --> bmp
    picture -->|"to_bgra, when the window is ready"| window
```

## CPU or GPU

The steps from the Doppler mixer to the picture exist twice with the same results: with
numpy/scipy on the CPU and with PyTorch on a GPU. `detect_gpu()` chooses once at start-up;
the environment variable `GNSS_ACQ_DEVICE=cpu|cuda|mps` overrides it.

```mermaid
flowchart LR
    detect{"detect_gpu() at start-up:<br/>PyTorch with CUDA or MPS?"}
    cpu["CPU: Correlator + SuperframeImage<br/>numpy / scipy, groups of frames in threads"]
    gpu["GPU: GpuCorrelator + GpuSuperframeImage<br/>+ GpuBlockCorrelator for tracking<br/>PyTorch, all PRNs of a frame in one batch"]
    detect -->|"no GPU, or PyTorch missing"| cpu
    detect -->|"yes"| gpu
```

What both share, so that they cannot drift apart: `code_spectrum()` (the code's FFT),
`make_peak()` (metric, "detected", SNR), and all the painting of `SuperframeImage`: the
template, `paint_stripes()` (colouring the stripes) and `draw_overlays()` (SNR bars,
values, red markers, time stamp), and the tracking correlations `correlate_block()` (numpy on the CPU,
torch in `GpuBlockCorrelator`). The tracking loops run on the CPU in both cases. Only the
acquisition's correlation loop and its peak search exist twice; tests compare the two
paths.

## Classes and functions

Where the samples come from. Both sources deliver the same
`(index, time_s, block)` per superframe, so the rest of the program does not care which
one is used; there is no common base class.

```mermaid
classDiagram
    direction LR
    class IqFile {
        raw: np.memmap
        n_samples, duration_s
        read(first_sample, n_samples) complex64
        superframe_range(start_s, duration_s, ...) range
        superframes(indices, ...) iterator
    }
    class RtlTcpStream {
        description
        dropped, ended
        level_dbfs, clipped_percent
        read_frames(n_frames, n) complex64
        superframes(..., duration_s) iterator
        skip_to_now()
        close()
    }
    class SampleFunctions["iq_file.py and iq_live.py functions"] {
        bytes_to_complex(interleaved, offset) complex64
        input_level(raw) dBFS, clipped percent
    }
    class RtlTcp["rtl_tcp, a separate program"] {
        opens the RTL-SDR stick
        sends a 12-byte header, then cu8 bytes
        takes 5-byte commands
    }

    IqFile ..> SampleFunctions : bytes_to_complex
    RtlTcpStream ..> SampleFunctions : bytes_to_complex, input_level
    RtlTcpStream --> RtlTcp : starts it, socket
```

The signal path, from the samples to the peaks:

```mermaid
classDiagram
    direction LR
    class Samples["IqFile or RtlTcpStream"] {
        superframes(...) iterator
    }
    class DopplerMixer {
        doppler_hz: ndarray [bins]
        waveforms: complex64 [bins, n]
        mix(frame) complex64 [bins, n]
    }
    class Correlator {
        mixer: DopplerMixer
        code_fft: dict, prn to complex64 [n]
        frames_power(frames) float32 [prns, bins, n]
        superframes(block) dict, prn to float32 [bins, n]
        find_peak(superframe, threshold) Peak
        acquire(block, threshold, keep_superframes)
    }
    class GpuCorrelator {
        device: cuda or mps
        code_fft: tensor complex64 [prns, n]
        waveforms: tensor complex64 [bins, n]
        superframes(block) dict, prn to float32 [bins, n]
        acquire(block, threshold, keep_superframes)
    }
    class Peak {
        doppler_hz
        code_phase_chips
        metric
        detected
        bin_index, sample_index
        snr_db
    }
    class CorrelatorFunctions["correlator.py functions"] {
        code_spectrum(prn, ...) complex64 [n]
        make_peak(mixer, ..., peak, second, mean) Peak
        snr_db_of(superframe) float
        search_all_prns(block, correlator) list
    }
    class GpuFunctions["correlator_gpu.py functions"] {
        detect_gpu() device or None, explanation
        frame_power(frame, waveforms, code_fft)
        summed_power(frames, waveforms, code_fft)
        find_peaks(superframes, samples_per_chip)
    }
    class CodeFunctions["gps_ca_code.py functions"] {
        G2_TAPS
        gps_ca_chips(prn) int8 [1023]
        sample_code(chips, ...) complex64 [n]
    }

    Samples ..> Correlator : blocks of frames
    Samples ..> GpuCorrelator : blocks of frames
    Correlator --> DopplerMixer : mix
    GpuCorrelator --> DopplerMixer : uploads the waveforms
    Correlator ..> CorrelatorFunctions : code_spectrum, make_peak
    GpuCorrelator ..> CorrelatorFunctions : code_spectrum, make_peak
    GpuCorrelator ..> GpuFunctions : summed_power, find_peaks
    CorrelatorFunctions ..> CodeFunctions : replica
    CorrelatorFunctions ..> Peak : creates
```

`acquire()` returns the superframes (or None when no picture is needed) and one `Peak` per
PRN. On the CPU the superframes are numpy arrays for `SuperframeImage`; on the GPU they
stay there as one tensor for `GpuSuperframeImage`.

Tracking, after acquisition (correlations on the CPU or the GPU, loops on the CPU):

```mermaid
classDiagram
    direction LR
    class Tracker {
        prns: list of int
        chips: complex64 [channels, 4092]
        loop state: float64 [channels]
        prompts: complex64 [channels, 6000]
        valid: bool [channels, 6000]
        gpu: GpuBlockCorrelator or None
        track(index, block, peaks) tracked Doppler per PRN
        history() prompts, valid, ms
    }
    class GpuBlockCorrelator {
        chips, t, t_ext on the GPU
        correlate(block, channels, ...) E, P, L
    }
    class TrackingFunctions["tracking.py functions"] {
        chip_table(prns) complex64 [prns, 4092]
        correlate_block(block, ..., xp) E, P, L
        unit_phasor(angle, xp) complex64
    }
    class Peak {
        doppler_hz
        sample_index
        detected
    }
    class SuperframeImage {
        history_sprites(histories) IQ windows, sweeps
    }

    Tracker ..> Peak : latches on detected ones
    Tracker ..> TrackingFunctions : correlate_block with numpy
    Tracker --> GpuBlockCorrelator : optional
    GpuBlockCorrelator ..> TrackingFunctions : correlate_block with torch
    SuperframeImage ..> Tracker : draws history
```

`track()` latches a channel for every detected PRN that has none. Then
`correlate_block()` computes the early, prompt and late sums of all 50 frames against
each channel's reference oscillator (on the CPU one channel at a time, on the GPU all at
once), and the loops walk through the 50 prompt vectors of all channels together.

Pictures and the live view:

```mermaid
classDiagram
    direction LR
    class SuperframeImage {
        prns: list of int
        template: uint8 [height, width]
        grid_mask: bool [bins, n]
        palette: 247 colormap levels + 9 drawing colours
        render(receivers, time_s, preambles, origin_ms, clock) uint8 [height, width]
        paint_stripes(image, superframes, time_s)
        colour_scale(superframes, time_s, xp) values, low, high
        hold_range(time_s, low, high) low, high
        draw_overlays(image, snr_db, peaks, label, iq, waves, time)
        snr_label(texts) uint8 sprite
        time_sprite(text) uint8 sprite
        iq_sprites(tracks) uint8 sprites
        wave_sprites(tracks, ms, preambles, origin_ms) uint8 sprites
        write_bmp(image, path)
        to_bgra(image) uint32 [height, width]
        save(superframes, path, peaks)
    }
    class Receiver {
        superframes
        peaks
        history
    }
    class GpuSuperframeImage {
        image: SuperframeImage
        template, grid_mask, palette_bgra on the GPU
        render(receivers, time_s, preambles, origin_ms, clock) canvas on the GPU
        snr_label(texts) sprite on the GPU
        write_bmp(canvas, path)
        to_bgra(canvas) uint32 [height, width]
        save(superframes, path, peaks)
    }
    class LiveView {
        slot: PictureSlot
        closed: bool
        run(work)
        wants_picture() bool
        show(bgra, superframe_index, time_s, ...)
        quit()
        toggle_fullscreen()
    }
    class PictureSlot {
        one picture, the newest wins
        wants_picture() bool
        put(picture, info)
        take(timeout_s) picture and info
    }
    class BitmapFunctions["bitmap.py functions"] {
        make_palette(colormap, n_receivers) palette, palette_bgra
        mix_levels(levels) palette indices
        font_path(bold) str
        bmp_size_bytes(n_rows, n_cols) int
    }
    class LiveViewFunctions["live_view.py functions"] {
        open_live_view(width, height) LiveView or None, message
        window_size(width, height, room) points
    }

    GpuSuperframeImage --> SuperframeImage : template, paint_stripes, draw_overlays, write_bmp
    SuperframeImage ..> Receiver : paints a list of one or two
    SuperframeImage ..> BitmapFunctions : make_palette, mix_levels, font_path
    LiveViewFunctions ..> LiveView : creates
    LiveView --> PictureSlot : hand-over
    LiveView ..> BitmapFunctions : font_path
    SuperframeImage ..> LiveView : to_bgra pictures
    GpuSuperframeImage ..> LiveView : to_bgra pictures
```

`Config` ([`config.py`](../gnss_acq/config.py)) is a flat dataclass with one field per
setting of `gnss_acq.conf`; `load_config()` fills and checks it.

## One superframe, step by step

```mermaid
sequenceDiagram
    participant Main as gnss-acq process()
    participant IQ as IqFile or<br/>RtlTcpStream
    participant C as Correlator or<br/>GpuCorrelator
    participant T as Tracker
    participant B as SuperframeImage or<br/>GpuSuperframeImage
    participant L as detections.csv
    participant V as LiveView<br/>(optional)

    Main->>IQ: next superframe
    IQ-->>Main: index, time_s, block [1, 50, 2048]
    Main->>V: wants_picture()
    V-->>Main: yes, if the window has taken the last picture
    Main->>C: acquire(block, threshold, keep_superframes)
    loop for each of the 50 frames (each is 1 ms)
        Note over C: baseband = frame × Doppler waveforms [141, 2048]
        Note over C: spectrum = FFT(baseband), shared by all PRNs
        loop for every PRN (GPU: all PRNs in one batch)
            Note over C: superframe of this PRN += abs(IFFT(spectrum × code spectrum))²
        end
    end
    Note over C: peak search and make_peak for every PRN
    C-->>Main: superframes (or None), one Peak per PRN
    Main->>T: track(index, block, peaks)
    Note over T: latch new detections, correlate all 50 frames, then the loops ms by ms
    T-->>Main: tracked Doppler per PRN (None while not locked)
    Main->>L: one CSV row per PRN
    opt a picture is needed (write_bitmaps, or the window is ready)
        Main->>T: history()
        T-->>Main: prompts, valid, ms (the last 6 s)
        Note over Main: SubframeSync.update(history): the verified subframe starts
        Main->>B: render([Receiver(superframes, peaks, history)], time_s, preambles, origin_ms, clock)
        B-->>Main: picture (8-bit palette, IQ windows, red peak markers)
        Main->>B: write_bmp(picture, path) if write_bitmaps
        Main->>V: show(to_bgra(picture), ...) if the window is ready
    end
```

## Live view: two threads

A GUI on macOS must run in the main thread, so with `live_view = true` the loop above
(`process()`) runs in a worker thread and the window in the main thread. They meet in a
`PictureSlot` with room for one picture.

```mermaid
sequenceDiagram
    participant W as worker thread<br/>process()
    participant S as PictureSlot
    participant M as main thread<br/>LiveView.run()
    participant D as window<br/>(SDL renderer)

    par processing, as fast as possible
        loop for each superframe
            W->>S: wants_picture()
            alt the window has taken the last picture
                Note over W: acquire, render, to_bgra
                W->>S: put(picture, info)
            else the last picture is still waiting
                Note over W: acquire only, no picture
            end
        end
    and window
        loop until the run is finished, or ESC / Q / close
            M->>D: handle keys and window events
            M->>S: take(wait at most 50 ms)
            S-->>M: the newest picture, or nothing
            M->>D: update the texture and the status line, draw, present (vsync)
        end
    end
    Note over W,M: at the end, closed = True makes the worker stop at the next superframe
```

## Live reception: the signal does not wait

With `source = rtl_tcp` the samples come from an RTL-SDR stick. A recording can be read as
slowly as we like; a stick keeps sending 4.1 MB per second. So `RtlTcpStream` has a reader
thread that does nothing but take the bytes from the socket, cut them into superframes and
keep the newest four. Everything behind `superframes()` is the loop of a recording.

```mermaid
flowchart LR
    stick["RTL-SDR stick<br/>(USB)"]
    server["rtl_tcp<br/>started by gnss-acq,<br/>or already running"]
    setup["at start: 5-byte commands<br/>frequency, sample rate,<br/>gain, bias tee"]
    reader["reader thread<br/>first 0.5 s thrown away,<br/>then superframes of<br/>102400 IQ pairs"]
    record[["rtl_record_file<br/>every sample, if set"]]
    buffer["buffer<br/>the newest 4 superframes<br/>full: the oldest is dropped<br/>and counted"]
    loop["process()<br/>the same loop as<br/>for a recording"]

    stick --> server -->|"socket: 12-byte header,<br/>then cu8 bytes"| reader
    setup --> server
    reader --> record
    reader -->|"every N-th superframe"| buffer -->|"superframes()"| loop
```

## Design decisions

### Signal processing
- **Precompute per run.** `DopplerMixer` builds the 141 downmix waveforms once and
  `code_spectrum()` computes `conj(FFT(replica))` once per PRN. Per frame only the
  signal's FFT is new, and it is shared by all PRNs. Only multiply, IFFT and `|·|²` run
  per PRN.
- **Single precision.** complex64/float32 everywhere is 2.4× faster than complex128.
  `test_single_precision_throughout` makes sure no stage silently promotes to float64.
- **Frame by frame.** One frame's `[141, 2048]` array (2.3 MB) stays in the CPU cache; a
  whole block of frames does not (measured 1.6× slower).
- **Threads across frames (CPU).** The frames of a superframe do not depend on each other
  and powers simply add up. `Correlator.superframes()` splits the frames into groups and
  runs the plain loop (`frames_power()`) on each group in its own thread; numpy and scipy
  release Python's global lock while they compute. 4.7× faster than one thread.
- **Native FFT length (2048 samples per ms = 2^11).** No resampling: the FFT runs on the
  samples of exactly one code period; upsampling to 4096 would double the work.
- **Every Doppler bin gets its own mixer and FFT.** A 1 ms spectrum has bins 1 kHz apart,
  so 10 mixers (0 to 900 Hz) and shifts by whole bins would give all 141 rows; slide 17's
  script does that for one PRN. Here one forward FFT serves the inverse FFTs of every PRN,
  so the shift saves little and reading the shifted rows costs about as much: no gain on
  the CPU, none on the GPU ([measured](benchmarks.md#whole-khz-bin-shifts-on-the-gpu)).
- **Non-coherent integration.** Frames are summed as powers, which is insensitive to
  carrier phase, data-bit flips and the per-frame restart of the mixer phase.
- **One place decides "detected".** The CPU and the GPU peak search only deliver raw
  numbers (position, peak, second peak, mean); `make_peak()` turns them into a `Peak`.

### Tracking
- **Acquisition finds, tracking follows.** The acquisition mixer restarts its phase
  every 1 ms; that is harmless for powers. A tracking channel instead runs its own
  carrier oscillator continuously (started with the phase an oscillator would have
  after running since sample 0, then carried from millisecond to millisecond and
  superframe to superframe), so the prompt vectors keep a constant phase.
- **Textbook loops, textbook constants.** Early/late half a chip (one sample) apart,
  normalised early-minus-late DLL (2 Hz); FLL for the first 50 ms (pulls in the up to
  ±50 Hz of a 100 Hz bin), then a 2nd-order Costas PLL (15 Hz: 10 Hz lost weak
  satellites). Carrier aiding of the code: code Doppler = carrier Doppler / 1540. The
  constants are documented at the top of `tracking.py`, not config settings.
- **Lock indicator.** `(I² − Q²) / (I² + Q²)` averaged over ~20 ms: locked above 0.6,
  lost after 200 ms below 0.3, given up when not locked 500 ms after the latch. Pure
  noise gives about 0, so the indicator also tells whether a signal is there.
- **Integration over the receiver's milliseconds,** not over the satellite's code
  periods: simpler (no carry-over of samples between superframes, the same windows for
  all channels). A data-bit edge inside a millisecond puts a point between the two
  clusters, about 1 frame in 40; the loops do not mind (all their discriminators are
  normalised).
- **Float64 loop state, float32 arrays.** The few loop numbers per channel are float64:
  the PLL changes the frequency by fractions of a mHz per millisecond, below a float32's
  resolution at 7 kHz. Every per-sample array stays complex64 / float32
  (`test_tracking_single_precision`).
- **Coasting through gaps.** A jump in the superframe index (a live drop) loses samples,
  but exactly known ones: every channel moves its carrier phase and code phase on by the
  missing samples at its current frequencies and keeps loops, lock and IQ history
  (`Tracker._coast()`); the first FLL step after a gap is skipped. Restarting instead
  made the IQ windows jump (empty, pull-in ring, clusters) at every drop. Replayed with
  86 of 400 superframes dropped: no restart, all 13 satellites locked 99-99.7 %, cloud
  centres move 3-8° between superframes (1-2.4° without drops). Live (CUDA, window,
  13 satellites, 20 s): 48 superframes dropped, all coasted through, every channel
  latched exactly once. Restarts are per channel (lost lock, never locked, code
  disagreement); only gaps over
  `MAX_COAST_S` (1 s) or backwards start the channels again; with
  `every_nth_superframe > 1` tracking is off.
- **A superframe at a time, corrections on the results.** Correlating millisecond by
  millisecond (50 steps of ~60 small numpy calls each) cost 33 ms per superframe with 13
  channels, mostly call overhead. Now `correlate_block()` does all 50 frames of a
  channel in one go against a reference oscillator (the state at the superframe's
  start), and the loops apply their changes to the prompt vectors: rotating all samples
  of a millisecond by one angle is the same as rotating their sum. The DLL corrects once
  per superframe (mean of the 50 discriminator values, gain `1 − (1 − 0.008)^50`).
  Checked against the millisecond version on 12 s with 13 satellites: the same tracked
  Doppler (median difference 0.000 Hz), lock and phase jitter.
- **Optional GPU for the correlations only.** `correlate_block()` is written with calls
  numpy and torch share (like `paint_stripes()`); `GpuBlockCorrelator`
  ([`tracking_gpu.py`](../gnss_acq/tracking_gpu.py)) runs it for all channels and
  frames at once. The loops stay on the CPU: they need float64 (Apple's MPS has none),
  and one GPU round trip per millisecond would cost more (measured 330 µs per step)
  than the whole CPU loop. Any GPU error falls back to numpy, with one message.
- **IQ windows in one pass, on the CPU.** `iq_sprites()` counts the prompts of all PRNs
  with one `np.bincount` (0.6 ms for 13 PRNs instead of 3 ms with one `histogram2d`
  each); the GPU picture gets them in one upload. On the GPU they would save only
  0.5 ms more, so they stay on the CPU.
- **Data-bit sweep: 6 s filed by signal time.** The tracker keeps one GPS subframe
  (6000 prompts) per channel in a ring indexed by the signal's millisecond modulo 6000,
  so ring position = sweep column: no reordering, and the cursor is simply the newest
  millisecond. The IQ window and the tracked Doppler take the last 1000 entries.
  `wave_sprites()` draws all PRNs with one flat-index assignment (0.4 ms for 13 PRNs;
  with a 3-index assignment it was 1.2 ms); `iq_half_width()` gives IQ window and sweep
  one scale. With 13 PRNs a GPU picture takes 7.7 ms (5.9 ms before the sweeps; part of
  it because the picture is 44 px per PRN taller: the 28 px sweep and its axis).
- **Subframe start: preamble plus parity.** `navigation.find_preambles()` works on the
  same 6 s history for all PRNs at once: bit sync from the sign changes per signal
  millisecond mod 20 (one bincount), 20 ms bit sums from a running total, the 8-bit
  pattern upright or inverted (`sliding_window_view`), then the TLM and HOW parity of
  the candidates as one 0/1 matrix product (IS-GPS-200 Table 20-XIV). The pattern alone
  matched 1-5 times per 6 s on real data; with parity exactly once, the real preamble.
  1.4 ms for 13 PRNs, only computed when a picture is drawn. It runs on the CPU in
  every run (small numbers, no gain from a GPU). `SubframeSync` holds each PRN's last
  verified start between pictures (moved by a newer one, dropped after 6 s without one):
  a preamble is verifiable only from 1.2 s after it until the sweep overwrites it, so
  without the hold the band was missing about 1.2 s in every 6 s; with it, on the 34 s
  recording, it was in every picture after the first verification. The preamble also
  gives the polarity (`preamble_polarity`: do its 8 bit sums read 10001011 with +I or
  with −I as a 1?), measured at the held place in the current history for every picture,
  so a re-latch (old values gone) gives "unknown" instead of a wrong flip. The sweep
  multiplies I by it: logic 1 up. 34 s recording: known in 100 % of the superframes
  after the first preamble, never changing; 8 satellites +1, 5 satellites −1.
- **Sweep aligned to the subframe start, once.** `common_subframe_start()` groups the
  held starts within `START_SPREAD_MS` = 20 ms (the travel-time spread zenith to horizon
  is 18.7 ms), compared mod 6 s; when the biggest group holds at least half of the PRNs,
  `SubframeSync.origin_ms` is set to its earliest start, never changed again, and the
  sweep draws entry p at column (p − origin) mod 6000. 34 s recording: aligned at
  t = 0.790 s (13 of 13 within 17 ms); afterwards every band started 0-5 px from the left
  edge. Live (CUDA, window): 10 of 10 within 15 ms at t = 6.509 s.

### Superframes in time
- **Stable superframe indices.** Superframe `i` always starts at sample `i × 102400`
  (50 × 2048), so file names refer to the same moment no matter which `start_s` you use.
- **Time-lapse (`every_nth_superframe = N`).** `IqFile.superframe_range()` steps through
  the indices in steps of N and `IqFile.superframes()` reads only those; the file is
  memory-mapped, so the superframes in between are never read. Indices and times stay
  absolute (BMP names jump by N).

### Pictures
- **8-bit palette picture.** One byte per pixel plus a 256-colour palette: identical
  picture, 3× smaller and ~27× faster to write than 24-bit RGB. 247 entries are colormap
  levels for the data, 9 are drawing colours (background, grid, text, separator, two bar
  colours, red marker and sweep cursor, blue data-bit points, faint dark-green preamble
  backdrop).
- **Template drawn once.** One picture per superframe stacks all PRNs as stripes (listed
  order). Labels, Doppler/chip scales and separators are drawn once into
  a template; per superframe only the stripes, data-bit sweeps, IQ windows, SNR bars,
  SNR values and markers change.
  Even the SNR values are small text sprites that are drawn once per value.
- **Two colour scales (`normalize_per_prn`).** `false` (the code's default): one scale
  for all stripes. The strongest spike of all PRNs in the superframe is the brightest
  colour, so noise floors and dot brightness are comparable. `true` (the shipped config):
  every stripe has its own scale, so a weak satellite's dot is as bright as a strong
  one's; in exchange brightness no longer compares the satellites, and the noise of weak
  or absent PRNs looks lighter. Only `paint_stripes()` knows the difference: it takes
  the darkest and the brightest value of each stripe, or of all stripes together for
  the shared scale. With `logarithmic = true` the stripes show
  log10(power), from the weakest to the strongest log value (of all stripes, or of each).
- **Max-hold against flicker (`max_hold_s = 1`).** The strongest point differs a little
  in every superframe; a scale that follows it makes the whole picture flicker. So the
  scale ends at the strongest point of the last second of signal: `hold_range()` keeps
  the end points of the scales painted in that second and returns the largest maximum
  (and, for the logarithmic scale, the smallest minimum). It works on plain numbers,
  one per scale, so the CPU and the GPU picture share it. Signal time, not the clock:
  the pictures of a run do not depend on the speed of the computer. A picture without
  a time (tests, the first picture) has its own scale.
- **No text block in the picture.** The picture carries scales and labels only; what a
  chip is and how to read the colours is explained in the README and in
  [docs/pictures.md](pictures.md). (Five explanation
  lines under the chip scale were removed again: 108 pixel rows less per picture.)
- **Markers never hide data.** Each detected peak gets red markers on its Doppler axis and
  in the 16 px gap under its stripe, never inside the stripe.
- **Fixed-width font** (DejaVu Sans Mono, shipped with matplotlib) for all text, so
  changing numbers stay in place.

### GPU
- **GPU when available, never required.** `detect_gpu()` tries PyTorch with CUDA, then
  MPS, and proves the device with a tiny FFT; anything else (PyTorch missing or broken, no
  GPU) falls back to numpy/scipy with the reason printed in the `Compute` line. The device
  is deliberately not a config setting. PyTorch on the CPU is never used: it measured
  slower than numpy/scipy.
- **Everything stays on the device.** All PRNs of a frame are one batch
  (`[prns, bins, 2048]`), the frames are summed on the GPU and the peak search runs there
  too, so only a `[prns, 5]` peak table comes back. `torch.compile` fuses a loop over 10
  frames (`FRAMES_PER_CALL`; a 50 ms superframe is 5 such calls, the 100-frame PRN search
  10); if compiling fails, the plain version runs.
- **Picture painted on the GPU.** The template is copied to the GPU once. Per superframe
  the stripes are coloured and the bars and markers drawn there, by the same two functions
  as on the CPU: `paint_stripes()` and `draw_overlays()` only use what numpy and PyTorch
  offer under the same name (`paint_stripes()` is told which library it works with), so
  there is no second copy of the painting. Only the finished
  picture comes back (with 11 PRNs 5.7 MB of palette indices for a BMP, 22.6 MB of 32-bit
  pixels for the live view) instead of 12.7 MB of float32 superframes.
- **How equal are the two paths?** Same detections, Doppler and code phase in a 10 s
  comparison (2,200 log rows identical). The same superframes give byte-identical linear
  pictures. End to end, the superframes differ by float32 rounding (about 1e-6), which
  moves about 4 pixels per picture by one colour level; with `logarithmic = true` the
  GPU's log10 adds a few more.

### Live view
- **Never in the way.** The worker paints a picture only when the window has taken the
  last one; there is no queue and no frame-rate limit. Each shown picture costs about
  5 ms, so the run with the window is about 20 % slower than without.
- **Pixels in the screen's own format.** The 8-bit picture becomes 32-bit pixels with the
  bytes B, G, R, A (SDL ARGB8888, Metal BGRA8Unorm) by a 256-word palette lookup (on the
  GPU in the GPU path) and is copied unchanged into a streaming texture.
- **Details that matter on screen.** The window renders with the screen's real pixels
  (`allow_high_dpi`), it opens in the shape of the picture, whose height follows the
  number of PRNs (`window_size()`: low and wide for two PRNs, no black bars), the
  status line shrinks its font so that it always fits the window
  width, F toggles fullscreen (status line centred there), ESC/Q quit, and the window closes by itself when the run is
  finished. Without pygame-ce or a display the run continues without a window.

### Live reception
- **rtl_tcp instead of a Python driver.** `rtl_tcp` is part of the standard rtl-sdr tools
  on macOS and Linux; gnss-acq talks to it with Python's own `socket` module. No Python
  binding has to find and match a C library, the stick may sit on another computer, and
  the bias tee can be switched from the config file (`rtl_sdr`, the recording tool, has no
  option for it).
- **The reader thread never waits.** It always empties the socket, so `rtl_tcp` never has
  to throw samples away on its side, and the optional recording gets every sample.
- **Drop whole superframes, the oldest first.** When processing is slower than real time,
  the picture should show the present, not a growing past. A superframe is a whole number
  of 1 ms code periods, so after a drop every satellite's code phase continues where it
  was. Drops are counted and shown.
- **Start with the freshest signal.** One superframe is run through the whole chain
  before the loop starts (on the GPU this compiles the kernels); what arrived meanwhile is
  discarded (`skip_to_now()`).
- **Show the input level, because the gain cannot be read.** With `rtl_gain_db = auto`
  the tuner's gain is unknown: `rtl_tcp` has no return channel. `input_level()` measures
  the result instead: the RMS level of the bytes in dBFS and the share of clipped
  samples.
- **`auto` is the default gain.** On the RTL-SDR Blog V4 even the highest manual gain
  stayed 10 dB below `auto` (table below).
- **Settings:** everything that belongs to the stick starts with `rtl_`. Each config file
  only holds the settings of its own source: `gnss_acq.conf` the recording,
  `gnss_acq_live.conf` the stick (a test keeps their search and picture settings equal,
  but for the live one's `logarithmic = true`).

### Running
- **All settings in one config file**, checked when it is loaded: a missing or removed key
  or an impossible value gives an error that names the file and the key.
- **No disk-space check.** With `write_bitmaps = true` every superframe becomes a BMP:
  20 per second of signal, about half a megabyte per PRN each (5.7 MB with 11 PRNs), so a
  15-minute recording is about 100 GB; the run length is set only by `start_s` /
  `duration_s` / `every_nth_superframe` / `prns` / `write_bitmaps` in the config file.

## Performance

How fast gnss-acq runs on each machine, on the CPU and on the GPU, what each step costs and
the measurements behind the design decisions above are in [benchmarks.md](benchmarks.md).
