# Making your own recording

gnss-acq plays recordings of the GPS L1 signal: raw IQ samples from an RTL-SDR stick,
2.048 million per second, one unsigned byte each for I and Q (`cu8`, the format of the
`rtl_sdr` tool). This page shows how to make one. The
[README](../README.md#make-your-own-recording) has the short version.

## What you need

- An RTL-SDR stick. We recommend the [**RTL-SDR Blog V4**](https://www.rtl-sdr.com/v4/),
  which everything here was done with: its clock is a 1 ppm TCXO, and it has a bias tee built
  in, which `rtl_biast` switches. Other sticks that the rtl-sdr tools support should work too,
  with two differences:
  - Without a built-in bias tee, an active antenna needs an external bias-tee adapter with its
    own supply. Then leave out both `rtl_biast` lines below.
  - Their clock is less precise. Every ppm of error moves all satellites by 1.6 kHz at L1, and
    a plain crystal can be off by tens of ppm, far outside gnss-acq's default search of
    ±7 kHz. Widen `doppler_min_hz` and `doppler_max_hz` in the config that plays the
    recording, or correct the clock while recording with `rtl_sdr -p PPM`
    ([how to find the error](live-reception.md#which-stick)).
- A GPS antenna that **sees the sky**: outdoors, or at a window. Indoors there is usually
  no satellite at all.
- The rtl-sdr tools, version 2.0 or newer for the Blog V4:

  ```bash
  brew install librtlsdr          # macOS
  sudo apt install rtl-sdr        # Debian / Ubuntu
  ```

## The recording, step by step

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
> `rtl_biast -b 1` puts 4.5 V on the antenna plug. Never switch it on into an antenna that is
> a DC short circuit, as many passive antennas are.

| Part | Meaning |
|---|---|
| `rtl_biast -b 1` | switches on the stick's 4.5 V supply on the antenna plug. An active antenna (the usual kind, with an amplifier inside) needs it; it stays on until `rtl_biast -b 0`. Leave both lines out for a passive antenna (see the caution above). |
| `-f 1575420000` | the GPS L1 frequency in Hz |
| `-s 2048000` | 2.048 million samples per second: 2048 samples per millisecond, which is what gnss-acq expects |
| `-n 614400000` | the number of samples: 5 minutes × 60 × 2,048,000 |
| `/dev/null` | the warm-up samples are thrown away |
| `-n 20480000` | 10 seconds × 2,048,000 samples = 41 MB |
| `$(date -u +%Y-%m-%d_%H-%M-%S)` | the shell puts the current date and time in UTC (`-u`) here, so the file is called e.g. `gnss_2026-11-11_11-24-41-2048000Hz.cu8`: every recording gets its own name, and the name says when it was made and at which sample rate. gnss-acq reads this time back for the time stamp in the pictures (`time_stamp`), so keep the name as it is |

`recording/data/` is ignored by git, so your recordings stay out of the repository. The
one exception is the small sample recording described at the end of this page.

## Playing it

Put the name of the new file into `gnss_acq.conf` (or into a copy of it):

```ini
[input]
file = recording/data/gnss_2026-11-11_11-24-41-2048000Hz.cu8
```

and run `./gnss-acq`. It first prints the satellites it found in the first 100 ms:

```
Recording : recording/data/gnss_2026-11-11_11-24-41-2048000Hz.cu8 (10 s, cu8, 2.048 MS/s)
Search    : 141 Doppler bins (-7000..+7000 Hz, step 100 Hz) x 2048 code phases
Superframe: 50 frames = 50 ms, 200 superframes
Compute   : mps: Apple GPU (Metal), PyTorch 2.15.0
Auto PRNs : searching all 32 PRNs in t = 0.0-0.1 s (100 frames summed, keep SNR >= 6 dB) ...
            G04  SNR   9.0 dB   Doppler  -2900 Hz   code phase  526.98 chips
            G07  SNR   9.1 dB   Doppler  -2000 Hz   code phase  912.61 chips
            G09  SNR   9.5 dB   Doppler  -1100 Hz   code phase  612.40 chips
            G16  SNR  10.6 dB   Doppler  -5700 Hz   code phase  279.73 chips
            G21  SNR  10.6 dB   Doppler   +700 Hz   code phase  947.57 chips
            G27  SNR   7.9 dB   Doppler  -2100 Hz   code phase  473.54 chips
            strongest rejected: G17 at 2.2 dB
PRNs      : 4, 7, 9, 16, 21, 27
```

- **Satellites with 6 dB or more** are real; a PRN without a satellite stays near 2–3 dB.
  Six to eleven satellites are normal with a good view of the sky.
- **"No satellite reached the SNR threshold"** means the antenna did not see the sky, or
  it is an active antenna without power (`rtl_biast -b 1`). In a test here the same
  antenna gave six satellites with the bias tee on and none with it off.

## Why warm up first

The stick's oscillator changes its frequency while the stick warms up, and the Doppler of
every satellite moves with it. Measured during the warm-up of this stick, as the shift
that all six satellites had in common, compared with where it settled:

| Time since the start | 0 s | 1 min | 2 min | 3 min | 4 min | 5 min | 6 min and later |
|---|---|---|---|---|---|---|---|
| Shift left | 455 Hz | 197 Hz | 128 Hz | 78 Hz | 41 Hz | 16 Hz | within 8 Hz |

One Doppler row of the picture is 100 Hz, so during the first minutes every dot wanders
down its stripe by several rows. After 5 minutes the shift left is a fraction of a row.
That is why the recording is made **right after** the warm-up: once the stick stops
receiving, it cools down again.

How this was measured: 200 ms were kept every 20 s of the warm-up, and the Doppler of each
satellite was measured to a few Hz in each piece. A satellite's own Doppler changes almost
evenly over ten minutes, so a straight line fitted to the second half of the time was
taken out; what remained was the same for all six satellites to within 1–9 Hz. The stick
had already run for a few seconds before, so a completely cold stick drifts somewhat more.

## Good to know

- **The first third of a second** of a recording is a little weaker (−35.7 instead of
  −34.2 dBFS here) while the tuner's automatic gain settles. For a 10 s recording that
  does not matter.
- **Longer recordings:** 4.1 MB per second, 246 MB per minute, 14.7 GB per hour. To go
  through a long one quickly, use `every_nth_superframe` (a time-lapse).
- **Sample counts above 8 minutes:** the `rtl_sdr` used here (rtl-sdr 2.0.3) ignored
  `-n 1228800000` (10 minutes) and kept running until it was stopped. For a long run
  leave `-n` out and stop it with Ctrl-C.
- **Recording while watching:** gnss-acq can also save what it receives live, see
  `rtl_record_file` in [live-reception.md](live-reception.md).
- **Other formats:** signed 8-bit IQ works with `format = cs8`, signed 16-bit IQ with
  `format = cs16`, and a recording of two receivers on one clock with `channels = 2`
  ([pictures.md](pictures.md#two-channels-in-one-stripe-channels)). The sample rate must give
  a whole number of samples per millisecond; all examples here use 2.048 MS/s.

## The sample recording that comes with gnss-acq

`recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8` is a real recording, small enough
to be part of the repository: 250 ms, 1,024,000 bytes, five superframes of 50 ms. It was cut
out of a 10 s recording made exactly as described above (from 5.00 s to 5.25 s), with an
RTL-SDR Blog V4 and an active antenna, after 11 minutes of warm-up. Its name carries the
time of its first sample.

| Satellite | Doppler | Code phase | SNR over the first 100 ms |
|---|---|---|---|
| G04 | −2900 Hz | 535 chips | 10.0 dB |
| G07 | −2000 Hz | 918 chips | 8.7 dB |
| G09 | −1100 Hz | 615 chips | 8.8 dB |
| G16 | −5700 Hz | 297 chips | 10.7 dB |
| G21 | +800 Hz | 944 chips | 9.2 dB |
| G27 | −2100 Hz | 480 chips | 8.4 dB |

All six are detected in each of the five superframes; the strongest PRN without a
satellite reaches 2.4 dB. The Doppler values include the stick's own frequency offset.

The shipped `gnss_acq.conf` plays this file, so gnss-acq runs on a fresh copy of the
project without a stick, and [`tests/test_sample_recording.py`](../tests/test_sample_recording.py)
checks the code against it. The pictures in [pictures.md](pictures.md) are its last
superframe.
