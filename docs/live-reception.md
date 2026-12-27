# Live reception from an RTL-SDR stick

The [README](../README.md#live-reception-rtl-sdr) has the short version: install the
rtl-sdr tools, plug in the stick and run `./gnss-acq -c gnss_acq_live.conf`. This page has
the details. Developed and tested with an **RTL-SDR Blog V4** on macOS, and checked on
Linux (Ubuntu 26.04, NVIDIA GPU); the gain table
was measured indoors, the run shown below with the antenna at a place with a view of
the sky.

## How it works

With `source = rtl_tcp` in `[input]`, gnss-acq listens to an RTL-SDR stick instead of
reading the recording. Everything after the samples is the same: search, pictures, window,
`detections.csv`.

gnss-acq does not talk to the stick itself. It starts `rtl_tcp`, a small program from the
standard rtl-sdr tools that serves the stick's samples over a network socket, and reads
that socket with Python's own `socket` module ([`iq_live.py`](../gnss_acq/iq_live.py)). So
the same code runs on macOS and Linux, no Python driver has to match a C library, and
the stick may sit on another computer. The samples arrive as the same unsigned bytes as in
the `cu8` recording, 2.048 million IQ pairs per second.

## Which stick

We recommend the [RTL-SDR Blog V4](https://www.rtl-sdr.com/v4/). Its clock is a 1 ppm TCXO,
and it has the [bias tee](#bias-tee) for an active antenna built in, switched by
`rtl_bias_tee`. gnss-acq was developed with it.

Other sticks that the rtl-sdr tools support should work too, with two differences:

- **The bias tee.** Without one built in, an active antenna needs an external bias-tee
  adapter between the stick and the antenna, with its own supply. `rtl_bias_tee` then stays
  `false`.
- **The clock.** Every ppm of clock error moves all satellites by 1.6 kHz at L1. The default
  search of ±7 kHz covers the satellites' own Doppler shift of up to ±5 kHz and a clock about
  as good as the V4's. A stick with a plain crystal can be off by tens of ppm, so its
  satellites may lie far outside that range. Widen the search in a copy of
  `gnss_acq_live.conf`:

  ```ini
  [search]
  doppler_min_hz = -30000        ; ±30 kHz: 601 Doppler bins instead of 141
  doppler_max_hz = 30000
  ```

  Every 100 Hz more is one more Doppler bin, so ±30 kHz is about 4.3 times the work: on a
  GPU it may still keep up, on the CPU it won't. Each bin is also one row of a stripe, so
  the pictures get taller. Once you see satellites, the shift they all share is the stick's
  own error. Divide it by 1575.42 Hz for ppm, set `rtl_ppm` to that, rounded to a whole
  number, and narrow the search again. If the shared shift doubles instead of vanishing,
  flip the sign. The same goes for your own recordings, with `rtl_sdr -p`.

## Installing the rtl-sdr tools

```bash
brew install librtlsdr          # macOS (Homebrew; 2.0.3 was used here)
sudo apt install rtl-sdr        # Debian / Ubuntu
```

The RTL-SDR Blog V4 needs rtl-sdr **2.0.0 or newer** (its V4L variant: 2.0.3). Debian 13
ships 2.0.2; Debian 12 ships 0.6, which is too old: build the tools from source there, as
the [RTL-SDR Blog V4 guide](https://www.rtl-sdr.com/V4/) describes. Without `rtl_tcp`,
gnss-acq stops with a message that says what to install.

## Running it

```bash
./gnss-acq -c gnss_acq_live.conf
```

[`gnss_acq_live.conf`](../gnss_acq_live.conf) is `gnss_acq.conf` with the stick as the
source, logarithmic colours and the **bias tee switched on** (see below: only for an
active antenna). It runs
until ESC or Q in the window, or Ctrl-C (`duration_s = 0`).

To change something (the gain, the bias tee, a list of PRNs, saving the samples), copy
the file, edit the copy and run `./gnss-acq -c <copy>`. All settings that belong to the
stick start with `rtl_`; a missing one has the default listed in the
[config reference](../README.md#config-reference).

A real run (three seconds, without the window):

```
Live      : rtl_tcp at 127.0.0.1:1234 (started here), 1575.42 MHz, 2.048 MS/s, gain auto (value not readable), bias tee on, tuner R828D
Search    : 141 Doppler bins (-7000..+7000 Hz, step 100 Hz) x 2048 code phases
Superframe: 50 frames = 50 ms, 60 superframes
Compute   : mps: Apple GPU (Metal), PyTorch 2.15.0
Auto PRNs : searching all 32 PRNs in the first 0.1 s received (100 frames summed, keep SNR >= 6 dB) ...
            G04  SNR  10.2 dB   Doppler  -1800 Hz   code phase  284.72 chips
            G07  SNR   9.6 dB   Doppler  -1200 Hz   code phase  117.39 chips
            G09  SNR   7.1 dB   Doppler     +0 Hz   code phase  420.09 chips
            G16  SNR  12.5 dB   Doppler  -4700 Hz   code phase  354.65 chips
            G21  SNR  10.0 dB   Doppler  +1800 Hz   code phase  877.64 chips
            G27  SNR   8.0 dB   Doppler   -900 Hz   code phase  763.25 chips
            strongest rejected: G06 at 2.5 dB
PRNs      : 4, 7, 9, 16, 21, 27
Output    : output/live_2026-11-11_11-09-03/
Time stamp: UTC, from the computer's clock when the first sample arrived
t=   1.35 s  level -35.4 dBFS  clipped 0.0 %  dropped 0  detected: G04(-1800) G07(-1200) G09(+0) G16(-4700) G21(+1800) G27(-900)
t=   2.35 s  level -34.2 dBFS  clipped 0.0 %  dropped 0  detected: G04(-1800) G07(-1200) G09(-100) G16(-4700) G21(+1800) G27(-800)
t=   3.35 s  level -34.2 dBFS  clipped 0.0 %  dropped 0  detected: G04(-1800) G07(-1200) G09(-100) G16(-4700) G21(+1800) G27(-800)

Done in 3.0 s (60 superframes). Log: output/live_2026-11-11_11-09-03/detections.csv
```

All six satellites were detected in all 60 superframes. The stick had just been switched
on: while it warms up, the Doppler of all satellites moves together by a few hundred Hz
(see [recording.md](recording.md#why-warm-up-first)).

The three live values are also in the window's status line:

| Value | Meaning |
|---|---|
| `level` | how strongly the samples fill the 8-bit range, as their RMS value relative to full scale (0 dBFS). With an active antenna and the bias tee on it was −34 to −35 dBFS here. |
| `clipped` | the share of samples at the lowest or highest byte value. More than a fraction of a percent means the gain is too high. |
| `dropped` | superframes thrown away because gnss-acq was slower than the signal (see "Keeping up"). |

## Bias tee

An active GPS antenna (one with a built-in amplifier, the usual kind) needs power through
the antenna cable. `rtl_bias_tee = true` switches on the stick's 4.5 V supply (at most
180 mA on the Blog V4). Leave it `false` when the antenna is powered some other way. The
program's default is off; `gnss_acq_live.conf` switches it on. A stick without a bias tee
needs an external adapter for an active antenna ([Which stick](#which-stick)).

> [!CAUTION]
> Never switch the bias tee on into an antenna that is a DC short circuit, as many passive
> antennas are.

## Gain

`rtl_gain_db = auto` (the default) lets the tuner chip control its gain itself. The gain
it uses **cannot be read back**: `rtl_tcp` only sends samples, and the driver only
remembers a gain that was set by hand. That is why gnss-acq shows the *level* instead: it
is the result of whatever gain is active. Measured with the Blog V4 and an active antenna,
indoors, bias tee on:

| `rtl_gain_db` | 0 | 20.7 | 40.2 | 49.6 | `auto` |
|---|---|---|---|---|---|
| level [dBFS] | −48.1 | −47.9 | −45.3 | −43.3 | −33.1 |

−48 dBFS is the floor: the bytes only flip between 127 and 128. Even the highest manual
gain stays 10 dB below `auto`, so `auto` is the default: it fills the 8-bit range best.
With the bias tee off, `auto` gave −39 dBFS; switching it on raised the level by 4 to
6 dB, because the antenna's amplifier is then powered. With a view of the sky, the bias
tee also made the difference between six satellites and none.

## Keeping up

A recording waits; a stick keeps sending 4.1 MB per second. A reader thread takes the
samples from the socket at all times and keeps the newest four superframes. When gnss-acq
is slower than real time, the oldest waiting superframe is dropped and counted, so the
picture always shows the freshest signal. Only whole superframes are dropped: 50 whole
code periods, so every satellite's code phase continues where it was.

Measured on an Apple M3 Max with 11 PRNs: on the GPU with the window and
`rtl_record_file`, 400 of 400 superframes in 20 s, none dropped; on the CPU path
(`GNSS_ACQ_DEVICE=cpu`) 169 of 200 computed in 10 s, 31 dropped. On Linux with an NVIDIA
RTX 4090 (CUDA), 11 PRNs: 400 of 400 superframes in 20 s, none dropped; the CPU path of
that computer (10-core Intel i9-10900K) computed only 40 of 409. A slower computer can set
`every_nth_superframe` (2 = every second superframe) or search fewer PRNs.

Tracking follows every sample, so a dropped superframe is a 50 ms gap. The tracking
channels coast through it: they move their carrier and code phase on by the missing
samples and carry on, locked, with their IQ windows (replayed with one superframe in five
dropped: no channel had to start again, all stayed locked). Only a gap of more than a
second starts them again. With a GPU the tracking correlations run there too: on the RTX
4090 computer (CUDA, window, 11 satellites) 400 of 400 superframes in 20 s, none
dropped. On the CPU path tracking adds about 16 ms per superframe with 13 satellites,
little next to acquisition. `every_nth_superframe` above 1 switches tracking off
altogether.

## Good to know

- **Time and files.** t = 0 is the first sample after the first half second (dropped while
  the tuner settles), `start_s` must be 0, and each run writes into its own directory
  `output/live_<date>_<time>/`.
- **`prns = auto`** searches the first 100 ms received. Without any satellite (indoors,
  antenna unplugged) gnss-acq stops with "No satellite reached the SNR threshold"; list
  the PRNs by hand (`prns = 3, 7` in `[search]`) to watch the noise anyway.
- **Recording the live signal.** Adding `rtl_record_file = live.cu8` to `[input]` also
  saves every received sample (the dropped superframes too) in the same `cu8` format:
  4.1 MB per second, 14.7 GB per hour. Play it back later like any recording
  (`source = file`, `file = live.cu8`). Checked with a 21 s recording: it plays back as a
  file (422 superframes).
- **The stick on another computer** (for example a Raspberry Pi next to the antenna): run
  `rtl_tcp -a 0.0.0.0` there and set `rtl_start = false` and
  `rtl_address = <that computer>:1234` here. The connection must carry 33 Mbit/s.
  `rtl_tcp` has no password: use it only in a network you trust.
- **Linux.** The kernel's DVB-T driver (`dvb_usb_rtl28xxu`) may claim the stick first
  (seen on Ubuntu 26.04: `rtl_test` reports `usb_claim_interface error -6`). Free the
  stick until the next reboot with `sudo rmmod dvb_usb_rtl28xxu`, and for good with a
  blacklist file:
  `echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtlsdr.conf`.
  To open the stick without root, install the udev rule from the rtl-sdr sources. Both
  steps are in the [RTL-SDR Blog V4 guide](https://www.rtl-sdr.com/V4/).

## Not checked yet

A stick on another computer, and the live view window on Linux. Everything else on this
page was run with the stick plugged into the same computer, on macOS and on Linux.
