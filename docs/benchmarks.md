# Benchmarks

How fast gnss-acq runs on each machine, what each step costs, and the measurements behind
the [design decisions](architecture.md#design-decisions). New measurements go here too.

"× real time" is seconds of recording per second of computing: above 1, gnss-acq keeps up
with a live stick. Unless a table says otherwise, the search covers 141 Doppler bins
(±7 kHz in 100 Hz steps) in 50 ms superframes, and the times leave out the start-up
(imports, compiling, the `prns = auto` search).

## The machines

| Machine | CPU | GPU | Software |
|---|---|---|---|
| Apple M3 Max | 12 fast + 4 slow cores | 40-core GPU (MPS) | PyTorch 2.15 |
| Linux desktop | Intel i9-10900K, 10 cores, 20 threads | NVIDIA RTX 4090 (CUDA 13.2) | Ubuntu 26.04, PyTorch 2.15.0+cu132 |
| Linux laptop | Intel Core Ultra 9 275HX, 24 cores | NVIDIA RTX 5070 Ti Laptop GPU (CUDA 13.2) | PyTorch 2.16.0+cu132, numpy 2.5.5, scipy 1.18.1 |
| NVIDIA Jetson Orin Nano Super, 4 GB module | 6 Cortex-A78AE cores | 512-core Orin GPU, 3.4 GB of memory shared by both | JetPack 7.2.1, PyTorch 2.15.0 (CUDA 13.2), numpy 2.5.5, scipy 1.18.1, power mode MAXN_SUPER with `jetson_clocks` |
| an older 20-core machine | 20 cores | – | 10 ms superframes |

## Whole runs: CPU and GPU on each machine

30 s of recording, no pictures, on the CPU path (numpy/scipy) and on the GPU path
(PyTorch). On the M3 Max, the Linux desktop and the Jetson both paths wrote the same
`detections.csv`; on the laptop they gave the same summary.

| Machine | PRNs | CPU | GPU | GPU vs CPU |
|---|---|---|---|---|
| Apple M3 Max | 11 | 39.8 s, 0.75× | 11.5 s (MPS), 2.6× | 3.5× |
| Linux desktop, i9-10900K + RTX 4090 | 11 | 316 s, 0.095× | 4.4 s (CUDA), 6.8× | 72× |
| Linux laptop, Core Ultra 9 275HX + RTX 5070 Ti Laptop | 9 | 83.2 s, 0.36× | 7.0 s (CUDA), 4.3× | 12× |
| Jetson Orin Nano Super | 11 | 375 s, 0.08× | 99 s (CUDA), 0.30× | 3.8× |

### Apple M3 Max

A 15-minute recording (940 s) with 11 PRNs.

| Run | 30 s of recording take | × real time |
|---|---|---|
| CPU, one thread (before the thread pool) | ~162 s | 0.19 |
| CPU, no pictures | 39.8 s | 0.75 |
| CPU, writing BMPs | 46.1 s | 0.65 |
| CPU, live view | 48.2 s | 0.62 |
| GPU, no pictures | 11.5 s | 2.6 |
| GPU, writing BMPs | 12.9 s | 2.3 |
| GPU, live view | 13.9 s | 2.2 |
| GPU, live view, `every_nth_superframe = 10` | 1.4 s (300 s in 14.0 s) | 21 |
| GPU, no pictures, `every_nth_superframe = 10` | 1.2 s (the whole 940 s in 36.2 s) | 26 |

### Linux desktop: RTX 4090 and i9-10900K

30 s recorded from the stick with 11 PRNs, no pictures.

| Run | 30 s of recording take | × real time |
|---|---|---|
| CPU, no pictures | 316 s | 0.095 |
| GPU (CUDA), no pictures | 4.4 s | 6.8 |

### Linux laptop: RTX 5070 Ti Laptop GPU and Core Ultra 9 275HX

30 s recorded from the stick with 11 PRNs, no pictures, 2026-12-20, on mains power in the
balanced power profile. Every 200 ms the load (`/proc/stat`), the CPU package's energy counter
(RAPL) and the GPU's load and power (`nvidia-smi`) were read, and averaged over the computing,
without the start-up. The GPU time is the mean of four runs; the very first took 7.7 s. The GPU
path is 14 times as fast (96 s / 6.9 s = 13.9) and takes 4.6 times less energy, CPU and GPU
together. Of the 6,600 lines of `detections.csv`, 3 differ, each in the last digit of the
tracked Doppler (0.1 Hz, float32 rounding). Idle, the CPU package draws 9 to 14 W and the GPU
4 to 11 W.

| Run | 30 s of recording take | × real time | CPU load, power | GPU load, power | Energy, CPU and GPU |
|---|---|---|---|---|---|
| CPU, no pictures | 96 s | 0.31 | 40 %, 30 W | idle, 4 W | 0.91 Wh |
| GPU (CUDA), no pictures | 6.9 s | 4.3 | 5 %, 24 W | 70 %, 78 W | 0.20 Wh |

30 s (60 to 90 s) of a 15-minute recording with 9 PRNs, no pictures, 2026-12-25. Start-up
and exit add about 6 s to the GPU run. Both runs give the same summary: all 9 PRNs detected
in every superframe, the same median and tracked Doppler.

| Run | 30 s of recording take | × real time |
|---|---|---|
| CPU, no pictures | 83.2 s | 0.36 |
| GPU (CUDA), no pictures | 7.0 s | 4.3 |

### Jetson Orin Nano Super

A 30 s recording with 11 PRNs. Every run writes the same `detections.csv`. Start-up and
exit add about 12 s to each run (15.5 s before the changes in
[What helped and what did not](#what-helped-and-what-did-not)).

| Run | 30 s of recording take | × real time |
|---|---|---|
| CPU, no pictures | 375 s | 0.08 |
| GPU (CUDA), no pictures | 99 s | 0.30 |
| GPU (CUDA), writing BMPs | 113 s | 0.27 |
| GPU (CUDA), no pictures, `doppler_step_hz = 250` (57 instead of 141 bins) | 45 s | 0.71 |

Per superframe on the Jetson's GPU: acquisition 150 ms (the inverse FFTs alone 55 ms),
tracking 12 ms. The board draws about 10 W under full load, so the 25 W and MAXN_SUPER
power modes run at the same clocks.

## The CPU path: acquisition

One 50 ms superframe on the M3 Max, 11 PRNs:

| Variant | Time | Adopted |
|---|---|---|
| one thread | 265 ms | no |
| one thread, `|·|²` squared in place (no temporary arrays) | 259 ms | – |
| threads over PRNs, 11 threads | 77 ms | no |
| threads across frames: 6 / 8 / 10 / 12 / 16 threads | 88 / 70 / 57 / 62 / 68 ms | 10 threads (two thirds of the cores) |
| the same with `real**2 + imag**2` temporaries, 10 threads | 67 ms | no (in place: 57 ms) |

Measured earlier on an older 20-core machine, with 10-frame superframes:

| Variant | Time | Adopted |
|---|---|---|
| one PRN, 10 frames: frame-by-frame loop vs one `[10, 141, 2048]` block | 12.7 vs 20.6 ms | frame by frame |
| one PRN, 10 frames: complex64 vs complex128 | 12.7 vs 30.9 ms | complex64 |
| picture write: 8-bit palette vs 24-bit RGB (incl. conversion) | 0.5 vs ~13.5 ms | palette |
| Doppler-shifted spectra from a few fine FFTs + whole-kHz bin shifts (exact) | slower: the row copies cost more than the FFTs saved | no |
| superframes in parallel processes | slower | no |

## The GPU path: acquisition

10 frames on the M3 Max, PyTorch 2.15 with MPS, 11 PRNs:

| Variant | Time | Adopted |
|---|---|---|
| PyTorch on the CPU, plain / compiled | 64–72 / 60–62 ms | no |
| PyTorch GPU, uncompiled | 6.4 ms | fallback if compiling fails |
| PyTorch GPU, `torch.compile` per frame | 5.0 ms | no |
| PyTorch GPU, `torch.compile` of the 10-frame loop | 3.7 ms | yes |
| + peak search on the GPU and read-back of the peak table | +0.6 ms | yes |
| `torch.linalg.vector_norm` over several dims for `|·|²` | 68–82 ms (very slow on MPS) | no |
| the inverse FFTs alone | 1.4 ms, ~358 GB/s: at the memory bandwidth | – |

### Whole-kHz bin shifts on the GPU

A 1 ms spectrum has bins 1 kHz apart, so mixing by a whole number of kHz only shifts the
spectrum by whole bins. The 141 Doppler bins then need only 10 mixers and 10 forward FFTs
(0 to 900 Hz); the other rows are the same spectra, shifted. Slide 17's script in
[slides/](../slides/) does this for one PRN on the CPU. In gnss-acq the forward FFT is
shared by all PRNs, so per millisecond it is 141 forward FFTs against 141 inverse FFTs per
PRN, and the shift can only save part of the smaller share.

Measured on the Linux laptop (RTX 5070 Ti Laptop GPU, PyTorch 2.16.0, compiled like
`summed_power`), per 50 ms superframe including the peak search, median of 600
superframes, two stretches of 30 s of a 15-minute recording (from 60 s and from 300 s):

| PRNs | Today: 141 mixers, 141 FFTs | 10 FFTs, rows gathered by one index | 10 FFTs, rows as a strided view (150 bins) |
|---|---|---|---|
| 1 | 1.82 / 1.87 ms | 2.23 / 2.25 ms | 2.69 / 2.76 ms |
| 9 | 9.02 / 9.03 ms | 8.92 / 8.91 ms | 18.98 / 19.05 ms |
| 32 | 39.51 / 39.51 ms | 39.51 / 39.52 ms | 111.92 / 111.94 ms |

Both variants find the same peaks in every superframe as today's code; peak, second peak
and mean agree within 4e-7. On the GPU the forward FFTs are cheap, and reading the 141
shifted rows costs about as much as computing them: 1 % faster with 9 PRNs, slower with
one. Not used.

## Tracking

Measured on the Linux desktop (i9-10900K, RTX 4090), 13 satellites, 50 ms superframes, 34 s
recorded from the stick. "Before" is the first version, which correlated millisecond by
millisecond on the CPU.

| What | Before | Now |
|---|---|---|
| tracking, correlations on the CPU (one thread) | 33.3 ms | 15.9 ms |
| tracking, correlations on CUDA | – | 3.9 ms |
| the 13 IQ windows of a picture | 3.2 ms | 0.6 ms |
| GPU picture with IQ windows (render + `to_bgra`) | 9.1 ms | 5.9 ms (5.1 ms without) |
| acquisition, CUDA (for comparison) | 8.3 ms | 8.3 ms |
| acquisition, CPU (for comparison) | 694 ms | 694 ms (tracking adds ~2 %) |
| whole run, CUDA, no pictures | 28.5 s, 1.2× real time | 8.8 s, 3.9× |
| whole run, CUDA, a BMP per superframe | – | 12.9 s, 2.7× |
| live, CUDA, window, 20 s | 70 of 401 superframes dropped (14 satellites) | 0 of 400 dropped (11 satellites), each channel latched once |

Tracking on the CPU with threads over the channels (one thread per channel) was measured
in a prototype: 7.7 ms. It is not used: on a CPU run acquisition takes 694 ms anyway, and with a GPU
the GPU is faster.

## The time-domain features

The data-bit sweeps, the subframe preamble search with parity, the held start, the
polarity and the one-time alignment (all added later), measured per 50 ms superframe on
the Linux desktop, 13 satellites, CUDA:

| Part | Time | Added by them |
|---|---|---|
| acquisition (CUDA) | 9.4 ms | – |
| tracking (CUDA correlations, CPU loops; 6 s history) | 4.4 ms | – |
| picture: render on the GPU | 2.2 ms | – (the same with and without the sweeps) |
| picture: `to_bgra` + copy back for the window | 4.4 ms | +0.9 ms (2653 instead of 2146 rows) |
| picture: copy back for a BMP | 1.1 ms | +0.2 ms (taller) |
| IQ windows (CPU) | 0.6 ms | – |
| sweeps with bands, polarity and origin (CPU) | 0.7 ms | +0.7 ms |
| upload of both sprite sets (1 MB) | 0.2 ms | +0.1 ms |
| `SubframeSync.update`: preamble search + polarity | 1.5 ms | +1.5 ms |

Together about 3.2 ms per picture with the window (2.5 ms with BMPs), about 6 % of the
50 ms real-time budget; a whole superframe with the window takes about 24 ms. Without
pictures none of it runs (the preamble search is done only for a picture).

**Not on the GPU.** A torch version of the sweep (prompts uploaded instead of sprites)
took 0.66 ms against 0.92 ms on the CPU including the upload: 0.26 ms saved, for a second
drawing path. The IQ windows on the GPU had saved 0.5 ms (rejected before). The preamble
search works on 13 × 300 bits and a handful of candidates: each of its ~20 small steps
would cost a GPU kernel launch about as long as the numpy step, and the parity check of
the candidates stays in Python anyway. The largest added item, the taller picture, is
already on the GPU; it costs the copy of 26.6 MB of window pixels back to the CPU.

Not done either: searching for preambles once per second of signal instead of for every
picture would save about 1.3 ms per picture, at up to 1 s later detection; with about 2x
headroom it is not needed.

## Pictures and live view

M3 Max, GPU path, 120 Hz Retina display; measured with the 2352 × 1875 picture that still
had explanation lines under the scale, today it is 2509 × 2251 with 11 PRNs:

| Variant | Measured | Adopted |
|---|---|---|
| picture on the CPU (quantize 1.4, paste + grid 1.0, SNR 0.6, text 0.6, BMP write 1.1 ms) | 4.8 ms | CPU path |
| picture painted on the GPU, only the 8-bit picture copied back | 100 s with 10,000 pictures: 103.5 → 62.3 s | yes |
| live view with a float RGBA texture (70 MB per picture), at most 30 pictures/s | 8.3 ms per picture | replaced |
| live view with 32-bit BGRA pixels (17.6 MB) in a streaming SDL texture, no limit | render + palette lookup 1.6 ms, texture update 1.5 ms; ~5 ms per shown picture in total | yes |
| palette lookup on the GPU: int64 / int32 index / `torch.take` / `index_select` | 0.57 / 0.79 / 0.63 / 0.49 ms | int64 (no real gain elsewhere) |
| vsync on vs off | 30 s of recording in 14.1 s both ways | on |
| half-resolution texture (2×2 average on the GPU) | slower: the average is slow on MPS | no |
| window without `allow_high_dpi` | half resolution on Retina, small text unreadable | no |
| one `paint_stripes()` for numpy and torch instead of one each (11 PRNs, per picture) | CPU 2.8 -> 3.3 ms (the superframes are stacked into one array first), GPU 1.6-1.9 -> 1.4-1.5 ms; 800 pictures byte-identical | yes |
| GPU picture class dropped, CPU class paints the GPU's superframes (window picture) | 6.4 instead of 2.1 ms: palette lookup 3.3, colouring 2.6, copy back 0.4 ms; with threads 3.8 ms | no (user: keep the GPU painting) |
| colour scale per PRN instead of one for all (GPU, 200 BMPs of 10 s) | 4.5 vs 4.4 s: no real difference | option |
| max-hold of the colour scale, 1 s vs none: jump of a stripe's mean brightness between pictures (200 pictures) | shared scale: mean 0.6 vs 10.3 %, largest 14 vs 28 %; per PRN: mean 0.8 vs 8.4 %, largest 22 vs 44 %; same run time (4.3 s) | yes, 1 s |

## Live reception

RTL-SDR Blog V4, R828D tuner, rtl-sdr 2.0.3, active antenna indoors, M3 Max unless a row
says otherwise:

| What | Measured | Adopted |
|---|---|---|
| input level at `rtl_gain_db` = 0 / 20.7 / 40.2 / 49.6 / `auto` (bias tee on) | −48.1 / −47.9 / −45.3 / −43.3 / −33.1 dBFS (−48 is the floor: one bit) | `auto` |
| `auto`, bias tee off / on | −39.0 / −33.1 to −34.8 dBFS | off by default (safe for passive antennas) |
| a recording made with `rtl_sdr` (the one the other measurements here come from) | −31.1 dBFS | – |
| GPU, live view and recording file, 20 s | 400 of 400 superframes, none dropped | – |
| live with a view of the sky (2026-11-11, bias tee on, −34 dBFS) | six satellites found by `prns = auto` (7.1–12.5 dB), all detected in 60 of 60 superframes, none dropped; bias tee off: no satellite | – |
| warm-up of the stick: shift of all satellites' Doppler against the settled value | 455 Hz at the start, 197 Hz after 1 min, 78 Hz after 3 min, 16 Hz after 5 min, within 8 Hz later | docs recommend 5 minutes before a recording |
| CPU path (`GNSS_ACQ_DEVICE=cpu`), 10 s | 169 of 200 superframes computed, 31 dropped, picture stays current | drop the oldest |
| 21 s recorded with `rtl_record_file` (86.4 MB) | plays back as a file: 422 superframes | – |
| Linux (Ubuntu 26.04), RTX 4090 with CUDA, sky view, bias tee on, 20 s (2026-11-13) | `prns = auto` found 11 satellites; 400 of 400 superframes, none dropped; 10 at 100 %, one at 89 % | – |
| the same, CPU path (i9-10900K) | 40 of 409 superframes computed, 369 dropped | – |
| input level with `auto` on that setup | −8 dBFS, 0.7 % clipped (the macOS setup: −34 dBFS); detection unaffected | not changed (yet) |

## What helped and what did not

The GPU is 3.5× faster than the CPU path on the M3 Max, 72× on the Linux desktop (an RTX
4090 with a 10-core CPU next to it). Pictures cost 10–20 % on top: on the GPU they are
painted there, and only copying the finished picture back and writing the BMP file (or
filling the window) is left to the CPU.

| Area | Idea | Effect | Used? |
|---|---|---|---|
| Signal | Precompute the mixer waveforms and `conj(FFT(code))` once; one signal FFT per frame, shared by all PRNs | the baseline design | yes |
| Signal | Single precision (`complex64` / `float32`) instead of `complex128` | 2.4× faster | yes (a test guards it) |
| Signal | FFT length = the native 2048 samples per ms (2^11, ideal for the FFT) instead of upsampling to 4096 | 4096 doubles the work | native |
| CPU | Correlate frame by frame instead of a whole block of frames (one frame, 2.3 MB, stays in the CPU cache) | 1.6× faster | yes |
| CPU | Correlate groups of frames in parallel threads (numpy and scipy release Python's global lock) | 4.7× faster: one 50 ms superframe in 57 ms instead of 265 ms, with 10 threads | yes |
| CPU | Square `\|corr\|²` in place instead of creating temporary arrays | 15 % faster with threads (67 → 57 ms) | yes |
| CPU | Precompute Doppler-shifted spectra: a whole-kHz shift is an exact shift of FFT bins, so only the fine offsets need an FFT | exact, but copying the shifted rows costs more than it saves | no |
| CPU | Several superframes in parallel processes | slower | no |
| CPU | PyTorch on the CPU instead of numpy/scipy | 12–35 % slower | no |
| CPU | numpy 2.5 / scipy 1.18 instead of 1.26 / 1.11 (Jetson) | acquisition 7 % faster | newer is better |
| CPU | All 6 cores instead of two thirds (Jetson: no hyper-threads, all cores alike) | acquisition 13 % faster there (579 → 503 ms); on the M3 Max and the i9 two thirds were fastest | no (not changed yet) |
| GPU | The same whole-kHz bin shifts on the GPU: 10 fine FFTs instead of 141, the 141 rows gathered from them ([measured](#whole-khz-bin-shifts-on-the-gpu)) | 1 PRN 20 % slower, 9 PRNs 1 % faster, 32 PRNs the same | no |
| GPU | PyTorch on the GPU: all PRNs and Doppler bins of a frame in one batch, peak search on the GPU, only a small peak table back to the CPU | 3.5× faster than the threaded CPU path, same detections | yes, when a GPU is found |
| GPU | `torch.compile` of a 10-frame loop (fuses multiply, `\|·\|²` and the sum around the FFTs) | 6.4 → 3.7 ms per 10 frames; compiling each frame separately only gets 5.0 ms | yes (uncompiled if it fails) |
| GPU | Fold the inverse FFT's 1/n into the code spectrum (`code_fft / n`, `ifft(norm="forward")`): `torch.fft.ifft` otherwise scales its whole result in an extra pass; n = 2048 is a power of two, so the results stay bit-identical | Jetson Orin Nano: 1.3× faster (30 s in 131.8 → 100.1 s); RTX 4090: no measurable change | yes |
| GPU | Compile in the process (`compile_threads = 1`) instead of a pool of compile worker processes | start-up and exit ~4 s shorter on the Jetson, ~1 s on the RTX 4090; same speed | yes |
| GPU | No `torch.compile` on slow machines, the fusing written by hand (`addcmul_`) instead | 6–7 s less start-up on the Jetson, but 224 instead of 151 ms per superframe: only pays for runs shorter than ~5 s | no |
| GPU | PyTorch 2.15 instead of 2.14, JetPack's own cuFFT instead of the pip one (Jetson) | same speed (the cuFFT library is the same file) | – |
| GPU | Jetson power mode MAXN_SUPER instead of 25 W; `jetson_clocks` | MAXN_SUPER: no change (same clocks, the board draws ~10 W); `jetson_clocks`: tracking 25 → 14 ms per superframe | system setting |
| Pictures | 8-bit palette BMP (1 byte/pixel + 256-colour palette) instead of 24-bit RGB | ~27× faster to write (0.5 vs ~13.5 ms), 3× smaller | yes |
| Pictures | Paint on the GPU: template (labels, scales) drawn once on the CPU and kept in GPU memory; stripes, SNR bars, SNR values (pre-drawn text sprites) and red markers painted there | 40 % less time for a run that writes every picture | yes |
| Live view | 32-bit B, G, R, A pixels (4 bytes per pixel, the screen's own format) in a streaming SDL texture instead of a float RGBA texture (16 bytes per pixel) | a shown picture costs ~5 ms instead of more than 8 ms; every superframe can be shown | yes |
| Live view | Half-resolution texture (2×2 average on the GPU) | slower: the average is expensive on MPS | no |
| Live view | Switch vsync off | no difference (30 s of recording in 14.1 s both ways) | no |
| Time-lapse | `every_nth_superframe = 10`: the superframes in between are never read | the whole 940 s recording in 36 s | option |

The reasoning is also in the comments at the top of
[`correlator.py`](../gnss_acq/correlator.py), [`correlator_gpu.py`](../gnss_acq/correlator_gpu.py),
[`bitmap.py`](../gnss_acq/bitmap.py), [`bitmap_gpu.py`](../gnss_acq/bitmap_gpu.py),
[`live_view.py`](../gnss_acq/live_view.py) and [`iq_live.py`](../gnss_acq/iq_live.py).
