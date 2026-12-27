# Slide demos

The demos of the talk, to run yourself. Run everything in this folder, `slides/`.

| Slides | Demo | Run it with | You need |
|---|---|---|---|
| 13 to 15 | [Find the GPS satellites](#slides-13-to-15-find-the-satellites) in a recording, in 95 lines of Python | `python slide15-run.py` | Python |
| 17 | [One satellite as a film](#slide-17-one-satellite-as-a-film), a picture for each superframe | `python slide17-run.py` | Python |
| 30 | [One step in PyTorch](#slide-30-from-pytorch-to-migen), compiled for the GPU | `../.venv/bin/python slide30-gpu.py` | [PyTorch](#slide-30-from-pytorch-to-migen) |
| 30 | [The same step as a circuit](#slide-30-from-pytorch-to-migen) in Migen, for an FPGA | `../.venv/bin/python slide30-fpga.py` | `make venv` |
| 32 | [The downmixer in Migen's simulator](#slide-32-the-downmixer), checked against a model in NumPy | `make migen` | `make venv` |
| 32 | [The same circuit in Verilator](#slide-32-the-downmixer), about 4000 times as fast | `make verilator` | `make venv` |
| 32 | [Both simulations as curves](#what-gtkwave-shows) in GTKWave | `make gtkwave` | `make venv` |
| 32 | [The downmixer on a ZeSDR board](#the-downmixer-on-a-board), checked against the model and searched by `slide15-run.py` | `../.venv/bin/python downmixer-board.py --board ADDRESS` | a ZeSDR board and an antenna, `make venv`, [ZeSDR-examples](#the-downmixer-on-a-board) |
| 33 to 35 | [Every GNSS on L1](#slides-33-to-35-every-gnss-on-l1): record GPS, Galileo, BeiDou and GLONASS at once, and compute a position | `make record`, `make waterfall`, `make gnss-decode` | a ZeSDR board and an antenna, `make gnss-sdr` |
| 36, 37 | [Scan all GNSS bands](#all-gnss-bands-l5-to-l1), L5 to L1 | `make allband` | a ZeSDR board and an antenna |

No demo sends anything by radio.

## All make targets

| Target | What it does | How long |
|---|---|---|
| `make help` | lists the targets | |
| `make depend` | installs every Ubuntu package that is missing, with `sudo apt` | |
| [`make venv`](#installing) | fills the Python environment `../.venv`, and builds `zesdr-play` into it | about 2 minutes |
| [`make migen`](#slide-32-the-downmixer) | runs the downmixer in Migen's simulator and compares it with the model; writes `build/migen.vcd` | 15 s |
| [`make verilator`](#slide-32-the-downmixer) | does the same with the circuit's Verilog in Verilator; writes `build/verilator.vcd` | 7 s |
| [`make gtkwave`](#what-gtkwave-shows) | shows the signals of both runs, a window each; runs a simulation first if its file is missing | |
| `make gtkwave-migen`, `make gtkwave-verilator` | show only one of them | |
| [`make record`](#slides-33-to-35-every-gnss-on-l1) | records every GNSS on L1 from the board: 11 GB in `takes/` | 1 minute |
| [`make waterfall`](#slides-33-to-35-every-gnss-on-l1) | draws the recording, `takes/gnss-l1.png` | about 1 minute |
| [`make gnss-sdr`](#gnss-sdr-and-gnu-radio) | downloads gnss-sdr and the parts of GNU Radio it needs, and builds them into `../.venv`; needed once, before the first decode | a few minutes |
| [`make gnss-decode`](#slides-33-to-35-every-gnss-on-l1) | decodes the recording with gnss-sdr into satellites and a position | 2 minutes on a computer with 24 cores |
| [`make allband`](#all-gnss-bands-l5-to-l1) | scans all GNSS bands and draws them, `takes/allband.png` | half a minute |
| `make clean` | removes `build/` and the clone of ZeSDR-gateware; `takes/` and `../.venv` stay | |

Settings go behind the target, as in `make record BOARD=10.250.0.42`:

| Setting | For | If not given |
|---|---|---|
| `BOARD=ADDRESS` | `record`, `allband`: the board's address | `10.250.0.23` |
| `RECORDING=takes/NAME` | `record`, `waterfall`, `gnss-decode`, `allband`: the recording's name | `takes/gnss-l1`, for `allband` `takes/allband` |
| `SETTINGS=FILE.toml` | `record`: another [settings file](#the-settings-files) for `zesdr-play` | `gnss-l1.toml` |
| `GATEWARE=PATH` | `migen`, `verilator`: another checkout of ZeSDR-gateware | the one that `make venv` fetches |
| `VENV=PATH` | all: another Python environment | `../.venv` |
| `JOBS=N` | `venv`, `gnss-sdr`: how many files to compile at once | one for each processor core |

## Installing

**For slides 13 to 17, Python 3.12 or newer is enough,** on any system:

```bash
cd slides
python3 -m venv .venv
source .venv/bin/activate         # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Activate again in every new terminal. `deactivate` leaves the environment.

**Everything else is installed by make, on Ubuntu:**

```bash
cd slides
make depend
make venv
```

`make venv` fills the repository's own environment, `../.venv`, and makes it if it's missing. The
scripts of slides 15 and 17 run with it too, as `../.venv/bin/python slide15-run.py`. It gets two
other projects:

- **[ZeSDR-gateware](https://github.com/ZeSDR/ZeSDR-gateware)** has the downmixer of slide 32.
  It's fetched into `ZeSDR-gateware/` here, at the one commit these demos were written for.
- **[ZeSDR](https://github.com/ZeSDR/ZeSDR)** has the tools for the board: `zesdr-play`, which
  records, and `waterfall.py`, which draws. It's a submodule of this repository. If
  you cloned without `--recurse-submodules`, `make venv` fetches the parts it needs
  ([more on cloning](../README.md#get-it)).

## Slides 13 to 15: find the satellites

```bash
python slide15-run.py
```

Searches the sample recording in `../recording/data/` (250 ms, 2.048 MS/s) for all 32 PRNs in each
superframe (50 ms) and prints the satellites it finds: Doppler shift, code start in samples (0 to
2047) and how far the peak stands out. The sample recording has six, in each of its five
superframes:

```
superframe   0: PRN  4, -3000 Hz, code start 1072, peak 10.3 × the mean
superframe   0: PRN  7, -2000 Hz, code start 1838, peak  7.3 × the mean
superframe   0: PRN  9, -1200 Hz, code start 1232, peak  7.6 × the mean
superframe   0: PRN 16, -5800 Hz, code start  594, peak 10.6 × the mean
superframe   0: PRN 21,  +800 Hz, code start 1890, peak  8.2 × the mean
superframe   0: PRN 27, -2200 Hz, code start  960, peak  7.0 × the mean
...
```

## Slide 17: one satellite as a film

```bash
python slide17-run.py
```

Searches for PRN 16 only, prints the time per superframe and writes one picture for each of the
first five superframes: `frames/000000.bmp` to `frames/000004.bmp`. Across is the code start,
up is the Doppler shift (-7 to +7 kHz); the bright spot is the satellite.

The slide shows the same code with other settings: `PRN = 12` and `FIRST, LAST = 100, 300`, from
5 s to 15 s of a recording in which a spoofer switches on. That recording isn't in git, so here
the script follows PRN 16 through the sample recording.

For another satellite or more superframes, change `PRN`, `FIRST` and `LAST` in the script.
The comment at its top has an `ffmpeg` command that turns the pictures into a video.

## Your own recording for slides 15 and 17

Both scripts take a file name. It must be a `.cu8` file from `rtl_sdr`, tuned to 1575.42 MHz
at 2.048 MS/s ([how to record one](../docs/recording.md)):

```bash
python slide15-run.py my_recording.cu8
python slide17-run.py my_recording.cu8
```

## Slide 30: from PyTorch to Migen

Slide 30 shows one step of the search twice: |·|² of a correlation, added to a running sum. First
in PyTorch, compiled for the GPU, then in Migen, as a circuit for an FPGA.

```bash
../.venv/bin/python slide30-gpu.py             # PyTorch, on the GPU
../.venv/bin/python slide30-fpga.py            # Migen's simulator
../.venv/bin/python slide30-fpga.py sum.v      # and the circuit as Verilog
```

`slide30-gpu.py` adds up 50 random correlations, of 11 satellites at 141 frequencies and 2048 code
starts each, and checks the sums against NumPy's. Without a GPU it runs on the CPU. The first
call compiles, so a run takes about 15 s:

```
cuda: 3,176,448 sums of 50, within 7.8e-07 of NumPy's
```

It needs PyTorch, which `make venv` doesn't install. This installs it into the same environment;
on Linux, take the build for your NVIDIA driver from pytorch.org
([more on the GPU](../README.md#requirements)):

```bash
../.venv/bin/pip install -r ../requirements-gpu.txt
```

The circuit of `slide30-fpga.py` computes |·|² of one value a clock and adds it up. The simulator
runs it on 50 values and checks the sum against Python's.

## Slide 32: the downmixer

The example is a downmixer of [ZeSDR-gateware](https://github.com/ZeSDR/ZeSDR-gateware). It moves
a band of the received signal to 0 Hz and keeps every 4th, 8th, 16th or 32nd sample. A model in
NumPy says what should come out, and two simulators run the real circuit and are compared with it,
sample for sample. No FPGA is needed.

```bash
make migen       # the circuit as Python describes it
make verilator   # the circuit's Verilog, which an FPGA is built from
make gtkwave     # the signals of both runs
```

| File | Slide | What it is |
|---|---|---|
| `slide32-model.py` | 32 | the downmixer as a model in NumPy, about 20 lines |
| `slide32-circuit.py` | 32 | three pieces of the real circuit, to read; it doesn't run |
| `downmixer-test.py` | | the circuit in Migen's simulator, against the model: `make migen` |
| `downmixer-verilator.py`, `downmixer-bench.cpp` | | the circuit's Verilog in Verilator, against the model: `make verilator` |
| `gtkwave-migen.gtkw`, `gtkwave-verilator.gtkw` | | GTKWave's view of each run: which signals, their names and colours |

Every sample must equal the model's, to the last bit. `make migen` then puts a bug in on purpose,
running sums of 30 bits where 37 are needed. The test finds it at ÷16 and ÷32:

```
÷4   1024 samples out, every one equal to the model's
÷8    512 samples out, every one equal to the model's
÷16   256 samples out, every one equal to the model's
÷32   128 samples out, every one equal to the model's
with running sums of 30 bits in place of 37:
÷4   1024 samples out, every one equal to the model's
÷8    512 samples out, every one equal to the model's
÷16   256 samples out, 176 differ from the model's
÷32   128 samples out, 123 differ from the model's
```

### What GTKWave shows

Both simulators end with the same run, so the two windows show the same
curves. I is red and Q is blue. From the top:

- **in**: two radio stations at once. Ours is an AM station, whose strength follows a slow wave.
- **mixed**: behind the mixer. Our station is at 0 Hz, the other is a fast ripple on it.
- **out**: behind the filter. The ripple is gone and the slow wave is left.
- **out, with bug**: the same output from the circuit with the bug. It jumps.

## The downmixer on a board

The same downmixer, now in the FPGA of a ZeSDR board. The board listens 2.048 MHz below L1, at
16.384 MS/s. Downmixer 0 moves GPS to 0 Hz and keeps every 8th sample, which leaves 2.048 MS/s.
For 0.3 s the script records the radio chip's samples and the downmixer's at once, runs slide 32's
model on the chip's, and compares every sample. Then it saves the downmixer's samples the way
`rtl_sdr` would, for the search of `slide15-run.py`.

It needs a ZeSDR board with an active GPS antenna on RX1, `make venv`, and
[ZeSDR-examples](https://github.com/ZeSDR/ZeSDR-examples) for the board's packet settings, cloned
beside this repository (`EXAMPLES=PATH` names another checkout). The board only receives.

```bash
git clone https://github.com/ZeSDR/ZeSDR-examples ../../ZeSDR-examples   # once
../.venv/bin/python downmixer-board.py --board 10.250.0.23
../.venv/bin/python slide15-run.py ../recording/data/fpga-2048000Hz.cu8
```

In our run, none of 618,343 samples from the FPGA differed from the model's, and the search of
`slide15-run.py` found PRN 28, 29, 31 and 32 in every superframe.

## Slides 33 to 35: every GNSS on L1

One recording holds GPS, Galileo, BeiDou and GLONASS. It needs a ZeSDR board, and an active GNSS
antenna on RX1 with a clear view of the sky. The board only receives.

```bash
make gnss-sdr                   # once: build the decoder
make record BOARD=10.250.0.23   # record one minute, 11 GB, into takes/gnss-l1
make waterfall                  # draw takes/gnss-l1.png
make gnss-decode                # satellites, then a position
```

- **The recording is three files,** `takes/gnss-l1-0.sc16` (BeiDou B1I), `-1` (GPS, Galileo) and
  `-2` (GLONASS), and `takes/gnss-l1.json`, which describes them.
- **For a solid position, record at least three minutes.** The satellites send their orbits
  slowly. In our tests the first positions came after 28 to 43 seconds of signal, with a clear
  view of the sky, and more time makes up for whatever is missed. `make record` records one
  minute, as on slide 34. For three, set `seconds = 180` in [`gnss-l1.toml`](gnss-l1.toml). That
  fills 33 GB, and the decode takes 5 to 7 minutes.
- **A recording is never written over.** For another one, give it a name with `RECORDING=`, or
  delete the old one.
- **The decode knows where you are.** It writes the antenna's position into
  `takes/gnss-l1.gnss-sdr/`. git ignores `takes/`, but think of it before you pass a file on.
- **A second decode of the same recording is refused** until you move that folder away.
- **If packets get lost,** the computer's receive buffer is too small. `zesdr-play` then prints the
  command that raises it, `sudo sysctl -w net.core.rmem_max=268435456`.

`make record` and `make waterfall` are short for these commands:

```bash
source ../.venv/bin/activate
zesdr-play -d 10.250.0.23 -c gnss-l1.toml -p takes/gnss-l1
waterfall.py -p takes/gnss-l1
```

### The settings files

`zesdr-play` takes its settings from a file, given with `-c`:

| File | What it records |
|---|---|
| [`gnss-l1.toml`](gnss-l1.toml), here | every GNSS on L1, one minute, for the waterfall and for gnss-sdr; a comment on each setting |
| [`downmixer-gnss-l1.toml`](https://github.com/ZeSDR/ZeSDR/blob/main/host/share/downmixer-gnss-l1.toml), from ZeSDR | the file that `gnss-l1.toml` is made from: one minute, for the waterfall only |
| [`spectrumengine-gnss.toml`](https://github.com/ZeSDR/ZeSDR/blob/main/host/share/spectrumengine-gnss.toml), from ZeSDR | the scan of all GNSS bands |

ZeSDR's files are in [`host/share/` of the ZeSDR repository](https://github.com/ZeSDR/ZeSDR/tree/main/host/share).
`zesdr-play` finds them by their name alone, as in `-c spectrumengine-gnss.toml`.

gnss-sdr has a settings file too, [`gnss-sdr.conf`](gnss-sdr.conf). It takes ZeSDR's settings and
changes how satellites are searched for, because gnss-sdr 0.0.22 otherwise takes noise for
satellites. The file says why.

### gnss-sdr and GNU Radio

[gnss-sdr](https://gnss-sdr.org) is made of GNU Radio's building blocks, but needs only six of its
many parts. `make gnss-sdr` builds just those from GNU Radio's source, into `../.venv/gnuradio`, so
Ubuntu's `gnuradio-dev` with its desktop isn't needed. Then it builds gnss-sdr into `../.venv/bin`.

## All GNSS bands, L5 to L1

```bash
make allband BOARD=10.250.0.23  # scan for three seconds, draw takes/allband.png
```

Slide 36 is made from such a scan, and slide 37 shows one being recorded. It goes from L5 at 1164
MHz to L1 at 1610 MHz, which is more than the radio can take in at once. The board tunes to six
pieces in turn, a thousand times a second, and computes their spectra in its FPGA. There are no
samples to decode. The picture is 37,000 pixels wide, about 100 MB.
