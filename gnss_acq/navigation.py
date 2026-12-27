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
# Navigation data bits: bit synchronisation, 20 ms data bits, and the subframe preamble,
# verified with the word parity of IS-GPS-200.

"""Navigation data: from 1 ms prompt vectors to data bits and the start of a subframe.

Once a tracking channel is locked (tracking.py), the I part of its 1 ms prompt vectors
is +A or -A: the satellite's navigation data, 50 bits per second. This module finds out
where those bits start and where a subframe starts (IS-GPS-200, section 20.3).

Bit synchronisation
-------------------
A data bit lasts 20 ms (20 code periods). Where one bit ends and the next begins is not
known: the receiver's milliseconds are not aligned to them. But the sign of the prompt
can only change at a bit edge. So count, for each of the 20 possible positions (signal
millisecond mod 20), how often the sign changes there: noise spreads its changes over
all 20, the data bits put theirs on one. That one is the bit edge (bit_sync).

Data bits
---------
Summing the I values of the 20 milliseconds of a bit ("integrate and dump") gives one
number per bit; its sign is the bit. The sum is 20 times stronger than a single
millisecond against noise that only grows sqrt(20) times, so a bit is far more reliable
than a single prompt (data_bits).

Subframes and the preamble
--------------------------
The navigation message comes in subframes of 300 bits = 6 s, each made of ten 30-bit
words (IS-GPS-200 20.3.2). Every subframe starts with the TLM word, whose first 8 bits
are the preamble 10001011 (20.3.3.1); the second word, the HOW, holds the time of week
(TOW, in 6 s steps) and the subframe ID 1..5 (20.3.3.2).

Two difficulties:
  * The sign: the Costas loop locks with either sign, so 10001011 may arrive as
    01110100. Both are searched.
  * Chance: any 8 bits match the preamble with a probability of 2 in 256 (with both
    signs), so in 300 bits the pattern turns up a few times by chance (measured: 1-5
    times per 6 s on a real recording, of which only one was the preamble).

So a candidate counts only if the TLM and the HOW pass their parity check: the last six
bits of every word are a Hamming code over its 24 data bits and the last two bits of the
previous word, D29* and D30* (IS-GPS-200 Table 20-XIV). If D30* is 1 the 24 data bits
were sent inverted, which is undone first. Two words of parity (12 bits) leave a chance
match one in 4096.

Holding the subframe start (SubframeSync)
-----------------------------------------
A preamble can only be verified once its two words have arrived (1.2 s after it), and the
6 s history overwrites it 6 s later. So for about 1.2 s of every subframe no preamble is
verifiable. SubframeSync therefore keeps the last verified start of every PRN: it stays
where it is until a newer one is verified (then it moves there), and it is dropped only
when no preamble at all was verified for a full period (6 s of signal time).

The polarity of the data
------------------------
The preamble is also the answer to the sign question: where 10001011 has a 1, the
satellite sent a logic 1. So the sign of the I values there tells whether this channel
sees a logic 1 as +I or as -I (preamble_polarity). The picture uses it to draw every
logic 1 upwards. It is measured anew for every picture, at the held preamble's place in
the current history: after 6 s that place holds the next preamble. If the channel was
latched again meanwhile (and may have locked the other way round), the old values are
gone or no longer read 10001011 there; the polarity is then unknown (0) until the next
preamble has passed.

Aligning the sweep
------------------
All satellites start a subframe at the same moment; only the travel time differs: 67.3
ms from a satellite at the zenith (20,189 km), 86.0 ms from one at the horizon (25,785
km). So the preambles of all satellites arrive within 18.7 ms of each other (15.1 ms
above 10 degrees elevation), plus satellite clock offsets well under 1 ms:
START_SPREAD_MS = 20. The first time at least half of the satellites agree on a start
within that spread (common_subframe_start), the picture's data-bit sweep is turned once
so that the earliest of them is at its left edge (SubframeSync.origin_ms): from then on
every subframe starts at 0 s.

Each satellite's preamble arrives at a slightly different time: all satellites start a
subframe at the same moment, but their signals travel 20,000 to 26,000 km. The
differences between the arrival times (up to ~20 ms) are the beginning of a position
fix: pseudoranges.
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

BIT_MS = 20                                     # one data bit: 20 code periods
WORD_BITS = 30
SUBFRAME_MS = 300 * BIT_MS                      # 6 s: a subframe start recurs this often
# How far apart the satellites' subframe starts can arrive: the travel time from the
# zenith (20,189 km = 67.3 ms) to the horizon (25,785 km = 86.0 ms) differs by 18.7 ms,
# plus satellite clock offsets well under a millisecond.
START_SPREAD_MS = 20
PREAMBLE = np.array([1, 0, 0, 0, 1, 0, 1, 1])  # IS-GPS-200 20.3.3.1, 160 ms
PREAMBLE_MS = PREAMBLE.size * BIT_MS

# IS-GPS-200 Table 20-XIV: parity bit D25..D30 = D29* or D30* (the previous word's last
# bits) XOR these source data bits d1..d24 (numbered from 1, as in the standard).
PARITY_TAPS = [
    (29, [1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23]),          # D25
    (30, [2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24]),          # D26
    (29, [1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22]),           # D27
    (30, [2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23]),           # D28
    (30, [1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24]),       # D29
    (29, [3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24]),              # D30
]
# The same as a 0/1 matrix [24 data bits, 6 parity bits], to check many words at once.
PARITY_MATRIX = np.zeros((24, 6), np.int64)
for _column, (_star, _taps) in enumerate(PARITY_TAPS):
    PARITY_MATRIX[np.array(_taps) - 1, _column] = 1
PARITY_FROM_D29 = np.array([star == 29 for star, _ in PARITY_TAPS])   # else from D30*


@dataclass
class Preamble:
    """A verified subframe start."""
    start_ms: int          # signal millisecond where the preamble's first bit begins
    subframe_id: int       # 1..5, from the HOW
    tow: int               # time of week of the next subframe, in 6 s steps (HOW bits 1-17)
    polarity: int = 0      # +1: a logic 1 arrives as +I, -1: as -I, 0: not known


def bit_sync(i_values: NDArray, valid: NDArray[np.bool_], first_ms: int) -> NDArray[np.int64]:
    """Where the 20 ms data bits begin, for every PRN: the signal millisecond mod 20 at
    which the sign of its prompts changes most often.

    i_values: [prns, k] I of the prompts, in time order;  valid: [prns, k] which count
    first_ms: the signal millisecond of column 0
    returns:  [prns] the bit edge, as signal millisecond mod 20
    """
    count, length = i_values.shape
    sign = np.sign(i_values)
    change = (sign[:, 1:] != sign[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    # One bincount for all PRNs: PRN k counts into the bins 20 k .. 20 k + 19.
    position = (first_ms + np.arange(1, length)) % BIT_MS + BIT_MS * np.arange(count)[:, None]
    counts = np.bincount(position[change], minlength=count * BIT_MS).reshape(count, BIT_MS)
    return np.argmax(counts, axis=1)


def data_bits(i_values: NDArray, valid: NDArray[np.bool_], first_ms: int):
    """The data bits of every PRN: the sign of the sum of the 20 I values of each bit.

    i_values, valid: [prns, k] in time order;  first_ms: the signal ms of column 0
    returns: (bits [prns, b] 0/1 (1 = negative sum; the overall sign is unknown anyway),
              start [prns, b] the signal millisecond where each bit begins,
              complete [prns, b] True if all 20 milliseconds of the bit were tracked)
    The 20 ms sums come from a running total: total[end] - total[start] for each bit.
    """
    count, length = i_values.shape
    offset = (bit_sync(i_values, valid, first_ms) - first_ms) % BIT_MS        # [prns]
    n_bits = (length - (BIT_MS - 1)) // BIT_MS          # the same number for every offset
    edges = offset[:, None] + BIT_MS * np.arange(n_bits + 1)                 # [prns, b + 1]
    rows = np.arange(count)[:, None]
    zero = np.zeros((count, 1))
    total = np.concatenate([zero, np.cumsum(np.where(valid, i_values, 0.0), axis=1)], axis=1)
    tracked = np.concatenate([zero, np.cumsum(valid, axis=1)], axis=1)
    sums = np.diff(total[rows, edges], axis=1)
    complete = np.diff(tracked[rows, edges], axis=1) == BIT_MS
    start = first_ms + edges[:, :-1]
    return (sums < 0).astype(np.int8), start, complete


def parity_ok(words: NDArray, d29_star: NDArray, d30_star: NDArray) -> NDArray[np.bool_]:
    """The parity check of 30-bit words D1..D30 as received (0/1), given the last two
    bits D29*, D30* of the word before each (IS-GPS-200 20.3.5.2, Table 20-XIV).

    words: [n, 30];  d29_star, d30_star: [n];  returns: [n] True where the parity is right
    """
    data = words[:, :24] ^ d30_star[:, None]    # D30* = 1: the data bits came inverted
    star = np.where(PARITY_FROM_D29, d29_star[:, None], d30_star[:, None])
    parity = (data @ PARITY_MATRIX + star) % 2
    return (parity == words[:, 24:]).all(axis=1)


def find_preambles(prompts: NDArray[np.complex64], valid: NDArray[np.bool_],
                   ms: int) -> list[list[Preamble]]:
    """Every verified subframe start in the tracking channels' history.

    prompts, valid: [prns, 6000] Tracker.history(): entry p = signal millisecond t with
                    t mod 6000 = p;  ms: the next signal millisecond
    returns: for every PRN the subframe starts whose TLM and HOW pass the parity check,
             with either sign of the bits (usually one per 6 s, none before a full
             subframe has been tracked)
    """
    count, length = prompts.shape
    found = [[] for _ in range(count)]
    order = (ms - length + np.arange(length)) % length      # oldest first
    if not valid.any():
        return found
    bits, start, complete = data_bits(prompts[:, order].real, valid[:, order], ms - length)
    # Candidates: the 8-bit pattern, upright or inverted, anywhere in the bits.
    windows = sliding_window_view(bits, PREAMBLE.size, axis=1)
    upright = (windows == PREAMBLE).all(axis=2)
    inverted = (windows == 1 - PREAMBLE).all(axis=2)
    prn, i = np.nonzero(upright | inverted)
    # A candidate needs the two bits before it (D29*, D30*) and its two words.
    keep = (i >= 2) & (i + 2 * WORD_BITS <= bits.shape[1])
    prn, i = prn[keep], i[keep]
    span = i[:, None] - 2 + np.arange(2 + 2 * WORD_BITS)                   # [candidates, 62]
    keep = complete[prn[:, None], span].all(axis=1)
    prn, i, span = prn[keep], i[keep], span[keep]
    received = bits[prn[:, None], span] ^ inverted[prn, i][:, None].astype(np.int8)  # upright
    tlm, how = received[:, 2:2 + WORD_BITS], received[:, 2 + WORD_BITS:]
    good = (parity_ok(tlm, received[:, 0], received[:, 1])
            & parity_ok(how, tlm[:, 28], tlm[:, 29]))
    for k in np.flatnonzero(good):
        data = how[k, :24] ^ tlm[k, 29]
        tow = int("".join(str(bit) for bit in data[:17]), 2)
        subframe_id = int(data[19]) * 4 + int(data[20]) * 2 + int(data[21])
        # The received bits are 1 for a negative sum; read upright, a logic 1 is -I.
        polarity = 1 if inverted[prn[k], i[k]] else -1
        found[prn[k]].append(Preamble(int(start[prn[k], i[k]]), subframe_id, tow, polarity))
    return found


def preamble_polarity(prompts: NDArray[np.complex64], valid: NDArray[np.bool_],
                      start_ms: int) -> int:
    """The polarity of one channel's data, read at a preamble's place in its history.

    prompts, valid: [6000] the PRN's ring (Tracker.history());  start_ms: the preamble
    returns: +1 if there a logic 1 is +I, -1 if it is -I, and 0 if those 8 bits are not
             all tracked or do not read 10001011 in one of the two signs
    """
    length = prompts.size
    position = (start_ms + np.arange(PREAMBLE.size * BIT_MS)) % length
    if not valid[position].all():
        return 0
    sums = prompts[position].real.reshape(PREAMBLE.size, BIT_MS).sum(axis=1)
    wanted = 2 * PREAMBLE - 1                                  # logic 1 -> +1, 0 -> -1
    if (np.sign(sums) == wanted).all():
        return 1
    if (np.sign(sums) == -wanted).all():
        return -1
    return 0


def common_subframe_start(preambles: list[list[Preamble]],
                          tolerance_ms: int = START_SPREAD_MS) -> tuple[int | None, int]:
    """The subframe start most satellites agree on.

    preambles: per PRN the held subframe start (SubframeSync.update), or an empty list
    returns:   (the earliest start of the biggest group of starts that lie within
                tolerance_ms of each other, the group's size); (None, 0) without any
    Starts are compared modulo 6 s: a PRN that still holds the previous subframe's start
    (6 s earlier) belongs to the same group.
    """
    starts = [found[0].start_ms for found in preambles if found]
    best, size = None, 0
    for first in starts:
        members = sum((start - first) % SUBFRAME_MS <= tolerance_ms for start in starts)
        if members > size or (members == size and best is not None and first < best):
            best, size = first, members
    return best, size


class SubframeSync:
    """The last verified subframe start of every PRN, held from one picture to the next:
    kept in place while none is verifiable, moved when a new one is verified, dropped
    after a full period (SUBFRAME_MS) without any verification."""

    def __init__(self, count: int):
        self.held: list[Preamble | None] = [None] * count    # per PRN
        self.seen_ms = [0] * count                            # when it was last verified
        # The sweep's left edge, set once: the subframe start that at least half of the
        # satellites agree on (common_subframe_start), None until then.
        self.origin_ms: int | None = None
        self.origin_count = 0                                 # how many agreed ...
        self.origin_spread_ms = 0                             # ... and how far apart

    def update(self, prompts: NDArray[np.complex64], valid: NDArray[np.bool_],
               ms: int) -> list[list[Preamble]]:
        """find_preambles() on Tracker.history() (same arguments), then hold.
        returns: per PRN a list with the subframe start to show (empty: none), its
                 polarity measured in the current history (preamble_polarity)"""
        for prn, found in enumerate(find_preambles(prompts, valid, ms)):
            if ms < self.seen_ms[prn]:                        # time ran backwards: new run
                self.held[prn] = None
            if found:                                         # the newest verified start
                self.held[prn] = max(found, key=lambda preamble: preamble.start_ms)
                self.seen_ms[prn] = ms
            elif self.held[prn] is not None and ms - self.seen_ms[prn] > SUBFRAME_MS:
                self.held[prn] = None                         # a full period without one
        shown = [[replace(preamble, polarity=preamble_polarity(prompts[prn], valid[prn],
                                                                preamble.start_ms))]
                 if preamble is not None else [] for prn, preamble in enumerate(self.held)]
        if self.origin_ms is None:                            # only once per run
            start, count = common_subframe_start(shown)
            if count >= max(1, -(-len(self.held) // 2)):      # at least half of them
                offsets = [(found[0].start_ms - start) % SUBFRAME_MS for found in shown
                           if found and (found[0].start_ms - start) % SUBFRAME_MS
                           <= START_SPREAD_MS]
                self.origin_ms, self.origin_count = start, count
                self.origin_spread_ms = max(offsets)
        return shown
