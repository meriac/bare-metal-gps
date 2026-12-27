# Reading the pictures in detail

The [README](../README.md#reading-the-picture) has the short version. This page walks
through one picture, explains the IQ window next to each stripe, the data-bit sweep
above it and how the start of a subframe is found, and the three settings that change
the colours.

All pictures here show the last 50 ms superframe (t = 0.20 s) of the sample recording that
comes with gnss-acq (`recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8`), with its six
satellites; by then the tracking channels have followed them for 200 ms (so the 6 s
data-bit sweeps above the stripes hold only their first quarter second, and no subframe
start yet). You can make
them yourself: copy `gnss_acq.conf`, set `write_bitmaps = true`, `live_view = false` and
`max_hold_s = 0` (so the colours are those of this one superframe, see below), run it, and
look at `superframe_000004.bmp`.

## One picture, step by step

Drawn with one colour scale for all PRNs (`normalize_per_prn = false`):

![The last superframe of the sample, all PRNs stacked](images/example_superframe.png)

- **One stripe per PRN**, top to bottom in the order of `prns` in the config (with
  `prns = auto`: in PRN-number order), with the PRN number in big bold digits on the left
  and a grey separator between stripes.
- **Rows** inside a stripe are Doppler bins: top = +7 kHz, bottom = −7 kHz, 100 Hz per
  pixel row. The scale and the dotted horizontal grid lines mark every 3 kHz (−6 … +6 kHz).
- **Columns** are the code offset: 2048 samples = 1023 chips across the width. The scale at
  the bottom and the dotted vertical grid lines mark every 100 chips. A chip is one ±1
  symbol of the satellite's PRN code: it lasts 0.98 µs, which is about 293 m of signal
  travel. One pixel is half a chip (146 m); the full width is 1 ms, after which the
  code repeats.
- **Colour** (viridis) is the correlation power. In this picture all stripes share one
  scale: the strongest correlation spike of *all* PRNs in the superframe is the brightest
  colour. So the noise floor looks equally dark in every stripe, and the brightness of a
  dot compares the satellites with each other (roughly their C/N0).
- **SNR bar** on the very right of each stripe: the strongest point divided by the average
  power of that stripe, in dB, on a 0–20 dB scale with a tick every 5 dB and the value
  next to it. Green = detected, grey = not detected. Noise alone already reaches a few dB
  (the largest of ~290,000 noise values is a few times their average): about 3 dB with
  50 ms superframes, about 5 dB with 10 ms. Satellites reach 6 dB (weak) to 18 dB
  (strong); the six in this picture have 8–11 dB.
- **Red peak markers** for every detected PRN: a short red line on its Doppler axis at the
  peak's row, and a short red tick in the gap under its stripe at the peak's code offset.
  They are drawn only outside the stripe, so they never cover a dot. PRNs that are not
  detected get no markers (their strongest point is usually just noise).
- **Date and time** in the top-right corner, above the first IQ window and SNR bar (see
  "Date and time" below). The example pictures on this page were made before it existed
  and do not show it.

Each satellite shows one dot, e.g. PRN 16 at −5700 Hz and chip 298 (follow its red
markers). Its short vertical streak is the ~1 kHz wide Doppler main lobe of a 1 ms
correlation. In this superframe PRN 16 has the strongest spike (it sets the scale); PRN 04,
07, 09 and 21 reach 60–66 % of it, PRN 27 45 %. The noise floor lies at about 8 % on
average. All six are detected, with a metric of 3.7–8.2 against the threshold of 2.5. PRN 21's dot is at chip 944, near the right edge: the code phase wraps around after
1023 chips, so a dot that leaves on the right comes back on the left. The detection
metric in `detections.csv` is computed per PRN and does not depend on how the picture is
scaled.

## Logarithmic colour scale (`logarithmic`)

With `logarithmic = true` in `[output]`, the picture shows `log10` of the power instead of
the power itself. The colours then run from the weakest to the strongest log value of the
superframe (a span of about 14 dB in this one). On the linear scale the noise is a dark,
even floor. The log scale stretches the dark end: the texture of the noise becomes
visible, and the satellites still stand out as the brightest dots. The stronger the
satellites are compared with the noise, the more this helps to see the weak ones.

![Same superframe with logarithmic colour scale](images/example_superframe_log.png)

## Colour scale per PRN (`normalize_per_prn`)

`normalize_per_prn` in `[output]` decides what the brightest colour means:

| | `false` (also when the key is missing) | `true` (as shipped in both config files) |
|---|---|---|
| brightest colour | the strongest point of *all* PRNs in the superframe | the strongest point of *each* stripe |
| brightness of a dot | compares the satellites (roughly their C/N0) | the same for every satellite |
| noise floor | equally dark in every stripe | lighter the weaker the PRN is |

The same superframe with `normalize_per_prn = true`:

![Same superframe with one colour scale per PRN](images/example_superframe_per_prn.png)

Every dot now has the brightest colour, so the weakest satellite, PRN 27, is as easy to
find as PRN 16. The price: brightness no longer tells how strong a satellite is, and the
noise of the weak stripes is stretched. The noise floor of a stripe lies at 1/SNR of its
scale: 8 % for PRN 16 (11.1 dB), but 17 % for PRN 27 (7.7 dB), which is why its stripe
looks lighter. A stripe without a satellite (noise only, about 3 dB) would be the lightest
of all, about 50 %, and its "brightest point" is just the largest noise value. The SNR bar, the red markers
and `detections.csv` do not depend on the colour scale. Together with
`logarithmic = true`, each stripe runs from its own weakest to its own strongest log
value.

## The IQ window: tracking each satellite

Between each stripe and its SNR bar sits a square, as high as the stripe: the **IQ
window**. The stripe shows *acquisition*, the brute-force search over all Doppler bins
and code phases. The square shows what comes next in a receiver, *tracking*
([`tracking.py`](../gnss_acq/tracking.py)): as soon as a PRN is detected, a tracking
channel latches onto its Doppler and code phase and from then on follows the satellite
every millisecond:

- it multiplies the signal by its own continuous carrier oscillator (carrier wipe-off)
  and by the ±1 PRN code at the tracked code phase (code wipe-off: every chip the
  satellite sent as −1 is negated back), and sums the 2048 samples of the millisecond:
  one complex number, the **prompt vector**;
- an early and a late copy of the code (half a chip before and after) tell whether the
  code phase must move (delay lock loop);
- the carrier is first pulled in by a frequency lock loop (the acquired Doppler can be
  up to 50 Hz off), then locked in phase by a Costas loop, which does not mind the data
  bits.

The square plots the prompt vectors of the **last second** (1000 points): I (in-phase)
to the right, Q (quadrature) upwards, the dotted lines are the axes. Each 3 × 3 pixel
cell is coloured by how many points fall into it, dark = none, bright = many. The edge
of the square is at 1.6 times the median length of the vectors, so the picture does not
depend on how strong the satellite is.

What you see:

| In the square | Meaning |
|---|---|
| two clusters on the I axis, left and right | locked: the carrier phase is held, every prompt is +A or −A. These are the satellite's **data bits** (50 bit/s, BPSK): each bit lasts 20 ms = 20 points in one of the two clusters. |
| a few points between the two clusters | a data bit changed inside a 1 ms sum: half of it counted +A, half −A. The sums run over the receiver's milliseconds, not the satellite's code periods, so this happens at about every second 20 ms bit boundary. |
| a ring, or a cloud around the centre | not (yet) locked: the phase still turns. Right after a latch the first 50 ms are like this, while the frequency loop pulls in. |
| only the axes | no tracking channel for this PRN (never detected, or it lost the satellite). |

Which cluster is "+1" cannot be told from the signal alone (the Costas loop locks to
either); a receiver finds out from the bit pattern of the navigation message's preamble.

The tracking channel also measures the Doppler much more finely than the 100 Hz bins of
the stripe: the frequency of its phase lock loop, averaged over the locked milliseconds of
the last second, is the **tracked Doppler**. It is in `detections.csv`
(`tracked_doppler_hz`, next to the coarse `doppler_hz`) and in the summary at the end of a
run. For the sample: PRN 04 −2924 Hz, 07 −2006, 09 −1141, 16 −5699, 21 +748, 27 −2135 Hz,
where acquisition says −2900, −2000, −1100 (or −1200), −5700, +800 and −2100.

Tracking needs the signal without gaps: with `every_nth_superframe` above 1 it is off and
the squares only show their axes. Live, a dropped superframe (the computer was too slow)
is coasted through: the channel moves its phases on by the missing 50 ms and stays
locked; only a gap of more than a second starts it again.

## The data bits: a 6 s sweep

Above each stripe runs a narrow window, as wide as the stripe and a fifth of its height. It
shows the same prompt vectors as the IQ window, but over time: their I part (the axis on
which a locked satellite's two clusters lie) for the last **6 seconds**, one GPS
navigation subframe of 300 data bits. Like an oscilloscope, the sweep fills the window
from left to right, one blue point per millisecond (about three per pixel column), and
starts again at the left every 6 s of signal time. The red line is the newest
millisecond; right of it the previous sweep is still visible until it is overwritten.
The scale under the window is the time within the sweep, 0 to 6 s. At first that is
simply the signal time modulo 6 s; once the subframe start is known (see below), the
sweep is turned once so that 0 s is the start of a subframe.

The vertical scale is the IQ window's: the window's edge is at 1.6 times the median
length of the last second's prompts. So a locked satellite's bits sit at the same height
as its two clusters, and the picture does not depend on the satellite's strength.

What you see:

| In the window | Meaning |
|---|---|
| blue points jumping between two levels | locked: the data bits, +A and −A, 20 ms each (about 7 pixels); a run of equal bits gives a longer stretch at one level |
| single points between the two levels | a bit changed inside a 1 ms sum (the same points as between the IQ window's clusters) |
| points spread over the whole height | not (yet) locked, or a weak satellite |
| the levels swap places | the channel latched again: the Costas loop may lock with either sign (once a preamble has been seen again, the sweep is turned the right way round) |
| only the dotted zero line (and the cursor) | no tracking channel for this PRN |
| a faint dark-green band, 160 ms wide | the start of a subframe: the preamble (next section) |

Which level is a logic 1 cannot be told from the bits alone (the Costas loop may lock
either way round), but the preamble tells it (next section): from then on the sweep is
drawn with every logic 1 upwards. Tracking keeps exactly these 6 s, filed by the signal's own millisecond, so the sweep's
position is the signal time modulo 6 s.

## Where a subframe starts: the preamble

The navigation message comes in subframes of 300 bits (6 s), each of ten 30-bit words.
Every subframe begins with the same 8 bits, the **preamble** `10001011` (160 ms). Where
gnss-acq finds it ([`navigation.py`](../gnss_acq/navigation.py)), the sweep gets a faint
dark-green backdrop over those 160 ms. Once a satellite is locked, one band appears per
sweep, at the same place every 6 s.

How it is found:

1. **Bit edges.** The sign of the prompts can only change where a 20 ms bit ends. Counted
   over the 6 s, almost all sign changes fall on one of the 20 possible milliseconds:
   that is where the bits start.
2. **Bits.** The 20 I values of each bit are added up; the sign of the sum is the bit.
   That is far more reliable than a single millisecond.
3. **Pattern.** Everywhere the bits read `10001011`, or `01110100` (the Costas loop may
   have locked with the other sign), is a candidate.
4. **Parity.** The pattern alone is not enough: any 8 bits match by chance 2 times in
   256, so in 300 bits it turns up a few times (on a real recording: 1 to 5 times per
   6 s, of which only one was the real preamble). So a candidate counts only if its
   two words, the TLM and the HOW, pass their parity check: the last 6 bits of every word
   are a Hamming code over its 24 data bits and the last 2 bits of the word before
   (IS-GPS-200 Table 20-XIV). Twelve parity bits leave a chance hit one in 4096.

A preamble can only be checked once its two words have arrived, 1.2 s after it, and the
sweep overwrites it 6 s later. So the band is held: it stays where it is while no
preamble can be checked, moves as soon as a newer one is verified (by a pixel or so, as
the satellite moves), and disappears only when none at all was verified for a full
period of 6 s, e.g. after the channel lost the satellite.

**Aligning the sweep.** All satellites start a subframe at the same moment; only the
signal's travel time differs: 67.3 ms from a satellite at the zenith (20,189 km), 86.0 ms
from one at the horizon (25,785 km). So the preambles of all satellites arrive within
18.7 ms of each other (15.1 ms above 10° elevation), plus satellite clock offsets of well
under a millisecond: gnss-acq allows 20 ms. The first time at least half of the
satellites have a subframe start within these 20 ms, the sweeps are turned once so that
the earliest of them is at the left edge, and gnss-acq says so:

    Subframes : sweeps aligned to the subframe start at t = 0.790 s (13 of 13 satellites, their starts 17 ms apart; at most 20 ms)

From then on every satellite's band starts at the left edge, shifted to the right by its
extra travel time (on the 34 s recording 0 to 17 ms, 0 to 6 pixels), and the cursor
shows how far into the current subframe the signal is. It happens only once per run;
later subframe starts are not used to move it again.

**The polarity.** The preamble also settles the sign question: where `10001011` has a 1,
the satellite sent a logic 1. If the channel received those bits as `01110100`, it sees
every logic 1 as −I, and its sweep is drawn upside down from then on, so that a 1 is
always up and every satellite's preamble reads high, low, low, low, high, low, high,
high. The polarity is measured anew for every picture at the held preamble's place (after
6 s that place holds the next preamble). If the channel latched again meanwhile, those
milliseconds are gone or no longer show the pattern; the bits are then drawn as they come
until the next preamble has passed. On the 34 s recording 8 of the 13 satellites were
received with a 1 as +I and 5 with a 1 as −I; once found, the polarity stayed the same
all the time.

The HOW also tells the subframe number (1 to 5) and the time of week (TOW, in 6 s steps).
On a 34 s recording with 13 satellites, every satellite gave one subframe start per 6 s,
with subframe numbers counting 2, 3, 4, 5, 1 and the same TOW for all satellites.

The bands of different satellites are not exactly above each other: there, the
preambles arrived between 6.790 and 6.807 s. All satellites start a subframe at the same
moment, but their signals travel 20,000 to 26,000 km to the antenna; the differences of
up to 17 ms (5,000 km) are the travel time differences, the beginning of a position fix.

## Two channels in one stripe (`channels`)

A recording of two receivers sampled on one clock (`[input] channels = 2`, each instant
channel 1's I and Q, then channel 2's) is searched and tracked on both channels, and
each PRN's stripe and IQ window show both at once:

- **Channel 1 in green, channel 2 in magenta** (red and blue in equal parts: brighter
  than blue alone), on one colour scale for the two (per PRN or shared, linear or
  logarithmic, with the max-hold, as configured): the strongest point of either channel
  is the brightest level of both, so a channel that has only noise stays dark next to
  one with a satellite, and the two dots' brightness compares the channels. 15
  brightness levels each. A channel that delivers only zeros (switched off, or its
  samples lost) is left out of the scale and stays dark.
- **Added:** where both channels have a dot, it is white. Two channels that see a
  satellite at the same Doppler and code offset give one white dot; two that disagree
  give a green dot and a magenta one, as far apart as they disagree. A satellite only one
  channel has stays green or magenta.
- **The IQ windows** show both channels' prompts of the last second, each channel on its
  own scale, the same colours added: one white pair of clusters where the two track alike.
- **Two SNR bars:** side by side, channel 1's green and channel 2's magenta (grey where
  that channel does not detect the PRN), their values beside them in the same colours.
- **The data-bit sweeps:** one per channel, stacked above each stripe, channel 1's bits
  in green above channel 2's in magenta, a grey line between them, on channel 1's time
  axis with one cursor. Only channel 1 is searched for subframe preambles: their
  backdrops, the sweep's alignment and the polarity are channel 1's; channel 2 is
  plotted for reference, as it comes.
- **Channel 1 drives the rest:** the PRN list, the red markers and `detections.csv` are
  channel 1's.
- **The palette:** its data part is then the 15 x 15 sums of the two (index 15 x green
  level + magenta level) instead of the colormap's 247 levels; `colormap` is not used.

## Date and time (`time_stamp`)

With `time_stamp = true` (the shipped configs) every picture carries the UTC date and time
of its superframe's first sample in the top-right corner, e.g.

```
      2026-11-20
 14:34:30.25 UTC
```

- **From a recording:** the start time in the file name plus the superframe's time into
  the recording. The name must start with `gnss_YYYY-MM-DD_HH-MM-SS` (in UTC), as the
  recording command in [recording.md](recording.md) writes it (`date -u`). Names with a
  sample counter after the time (`gnss_..._HH-MM-SS_<sample counter>-2048000Hz.cu8`) work
  too. The name gives whole seconds, so that is how exact the time is.
- **Live:** the computer's clock (UTC) when the first sample arrived, plus the time into
  the stream; dropped superframes are counted, so the time stays right.
- **No date and time in the file name:** no stamp; the start-up line `Time stamp:` says
  so. A recording named in local time (before the command used `date -u`) gets that
  local time labelled "UTC": rename the file to its UTC start to fix it.
- **Hundredths of a second**, because a superframe lasts 50 ms.

## Steady colours: max-hold (`max_hold_s`)

The strongest point is a little different in every superframe. If every picture ended its
colour scale at its own strongest point, the whole picture would get lighter and darker
from one superframe to the next: it would flicker. With `max_hold_s = 1` (the default) the
scale ends at the strongest point of the **last second of signal** instead: the current
superframe and the 19 before it. A stronger peak raises the scale at once; the scale
comes down only when that peak is one second old. With one scale for all PRNs one value
is held, with a scale per PRN one value per stripe. With `logarithmic = true` the dark end
of the scale (the weakest value) is held in the same way.

Measured on 10 s of a recording with 11 satellites (200 pictures): from one picture to the
next, the average brightness of a stripe jumps by 10 % without the hold and by 0.6 % with
it (with a scale per PRN: 8 % and 0.8 %).

- The second is **signal time**, not the clock on the wall, so the pictures of a run are
  the same on a fast and a slow computer. Live, it is one real second. With
  `every_nth_superframe = 10` only two pictures fall into one second: a time-lapse is
  hardly smoothed.
- A dot has the brightest colour only when it is the strongest of its last second;
  otherwise it stays a little below.
- When the held maximum becomes one second old, the scale steps down once (largest jump
  measured: 14 %, against 28 % without the hold).
- Only the colours change: detection, SNR bars, red markers and `detections.csv` are the
  same. The first picture of a run has nothing to hold yet. `max_hold_s = 0` switches the
  hold off.
