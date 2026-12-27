#!/usr/bin/env python3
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
# Tests: navigation data bits: word parity, bit synchronisation, and finding the subframe
# preamble in a tracking history, in either polarity, only with valid parity.

"""Navigation data built here bit by bit (IS-GPS-200 words with their parity)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnss_acq.navigation import (BIT_MS, PARITY_TAPS, PREAMBLE, Preamble,  # noqa: E402
                                 SubframeSync, bit_sync, common_subframe_start,
                                 find_preambles, parity_ok, preamble_polarity)

HISTORY = 6000
AMPLITUDE = 100.0


def encode_word(data: np.ndarray, d29_star: int, d30_star: int) -> np.ndarray:
    """30 bits as transmitted: the 24 data bits (inverted if D30* = 1) and the six parity
    bits of IS-GPS-200 Table 20-XIV (written here independently of navigation.py's
    matrix, from the tap lists)."""
    parity = [(d29_star if star == 29 else d30_star) ^ (int(np.sum(data[np.array(taps) - 1])) & 1)
              for star, taps in PARITY_TAPS]
    return np.concatenate([data ^ d30_star, parity]).astype(np.int8)


def subframe_start(rng, tow: int, subframe_id: int) -> np.ndarray:
    """62 bits: D29*, D30* of the word before (D30* = 0, as at a real subframe start),
    then the TLM word (preamble + 16 bits) and the HOW (TOW, flags, subframe ID)."""
    previous = np.array([rng.integers(0, 2), 0], np.int8)
    tlm = encode_word(np.concatenate([PREAMBLE, rng.integers(0, 2, 16)]).astype(np.int8),
                      previous[0], previous[1])
    how_data = np.zeros(24, np.int8)
    how_data[:17] = [int(bit) for bit in f"{tow:017b}"]
    how_data[19:22] = [int(bit) for bit in f"{subframe_id:03b}"]
    how = encode_word(how_data, tlm[28], tlm[29])
    return np.concatenate([previous, tlm, how])


def history_from_bits(bits: np.ndarray, first_bit_ms: int, ms: int, rng, noise=20.0):
    """A tracking history (like Tracker.history() for one PRN) holding `bits` (0/1, 20 ms
    each, 1 = negative I) from signal millisecond first_bit_ms on; ms = the next ms."""
    prompts = np.zeros((1, HISTORY), np.complex64)
    valid = np.zeros((1, HISTORY), bool)
    values = np.repeat(AMPLITUDE * (1 - 2 * bits.astype(float)), BIT_MS)
    values = values + noise * (rng.standard_normal(values.size) + 1j * rng.standard_normal(values.size))
    times = first_bit_ms + np.arange(values.size)
    keep = (times >= ms - HISTORY) & (times < ms)
    prompts[0, times[keep] % HISTORY] = values[keep]
    valid[0, times[keep] % HISTORY] = True
    return prompts, valid, ms


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def test_parity_accepts_encoded_words_and_rejects_flips(rng):
    """A word encoded with Table 20-XIV passes, for all four D29*/D30* combinations; any
    single wrong bit makes it fail."""
    for d29_star, d30_star in ((0, 0), (0, 1), (1, 0), (1, 1)):
        word = encode_word(rng.integers(0, 2, 24).astype(np.int8), d29_star, d30_star)
        stars = (np.array([d29_star]), np.array([d30_star]))
        assert parity_ok(word[None], *stars)[0]
        flipped = np.repeat(word[None], 30, axis=0) ^ np.eye(30, dtype=np.int8)
        assert not parity_ok(flipped, np.full(30, d29_star), np.full(30, d30_star)).any()


def test_bit_sync_finds_the_edges(rng):
    """Bits whose edges fall on signal milliseconds = 7 mod 20, in noise: bit_sync finds 7,
    whatever the first millisecond of the window is."""
    bits = rng.integers(0, 2, 290)
    first_bit_ms = 12347                                         # 12347 mod 20 = 7
    values = np.repeat(1 - 2 * bits.astype(float), BIT_MS) + 0.4 * rng.standard_normal(290 * 20)
    for skip in (0, 5, 13):                                      # windows starting elsewhere
        window = values[skip:]
        assert bit_sync(window[None], np.ones((1, window.size), bool), first_bit_ms + skip)[0] == 7


@pytest.mark.parametrize("sign", [1, -1])
def test_finds_the_preamble_in_either_polarity(rng, sign):
    """A subframe start in the middle of 6 s of random bits is found at its millisecond,
    with its TOW and subframe ID, also when all bits arrive inverted (the Costas loop
    may lock either way)."""
    before, after = rng.integers(0, 2, 100), rng.integers(0, 2, 136)
    bits = np.concatenate([before, subframe_start(rng, tow=8517, subframe_id=2), after])
    first_bit_ms, ms = 40003, 46003                              # exactly the 300 bits
    prompts, valid, ms = history_from_bits(bits, first_bit_ms, ms, rng)
    found = find_preambles(sign * prompts, valid, ms)[0]
    preamble_ms = first_bit_ms + (100 + 2) * BIT_MS              # after D29*, D30*
    assert [(p.start_ms, p.subframe_id, p.tow) for p in found] == [(preamble_ms, 2, 8517)]


def test_rejects_the_pattern_without_valid_parity(rng):
    """The preamble pattern alone is not enough: with one HOW parity bit wrong (or the
    pattern among random bits) nothing is reported."""
    start = subframe_start(rng, tow=100, subframe_id=4)
    start[-1] ^= 1                                               # the HOW's D30
    bits = np.concatenate([rng.integers(0, 2, 100), start, rng.integers(0, 2, 136)])
    prompts, valid, ms = history_from_bits(bits, 40003, 46003, rng)
    assert find_preambles(prompts, valid, ms) == [[]]
    # Plain random bits, with the pattern planted without its words: no report either.
    bits = rng.integers(0, 2, 300)
    bits[50:58] = PREAMBLE
    prompts, valid, ms = history_from_bits(bits, 40003, 46003, rng)
    assert find_preambles(prompts, valid, ms) == [[]]


def test_polarity_from_the_preamble(rng):
    """The preamble tells which sign a logic 1 has in this channel: -1 when it arrives as
    -I, +1 when the whole signal is inverted, 0 when its milliseconds are missing (a new
    latch) or do not read 10001011 there."""
    bits = np.concatenate([rng.integers(0, 2, 100), subframe_start(rng, 7, 1),
                           rng.integers(0, 2, 136)])
    prompts, valid, ms = history_from_bits(bits, 40003, 46003, rng)   # logic 1 = -I
    start = find_preambles(prompts, valid, ms)[0][0]
    assert start.polarity == -1
    assert preamble_polarity(prompts[0], valid[0], start.start_ms) == -1
    assert find_preambles(-prompts, valid, ms)[0][0].polarity == 1
    assert preamble_polarity(-prompts[0], valid[0], start.start_ms) == 1
    assert preamble_polarity(prompts[0], valid[0], start.start_ms + 3 * BIT_MS) == 0
    gone = valid.copy()
    gone[0, (start.start_ms + 10) % HISTORY] = False
    assert preamble_polarity(prompts[0], gone[0], start.start_ms) == 0


def starts_of(*start_ms):
    """Held subframe starts as SubframeSync.update returns them (None: no start)."""
    return [[Preamble(start, 1, 1)] if start is not None else [] for start in start_ms]


def test_common_subframe_start_needs_half_within_the_spread():
    """Starts within the 20 ms spread of travel times form a group, compared modulo 6 s
    (a start still held from the previous subframe counts); the earliest of the biggest
    group is the common start. Starts 25 ms apart do not belong together."""
    four = starts_of(6790, 6807, None, 6794, 6800, None)
    assert common_subframe_start(four) == (6790, 4)
    held_earlier = starts_of(790, 6807, 6794, None)              # 790 + 6000 = 6790
    assert common_subframe_start(held_earlier) == (790, 3)
    apart = starts_of(6790, 6815, 6840, 6865)                    # 25 ms steps
    assert common_subframe_start(apart)[1] == 1
    assert common_subframe_start(starts_of(None, None)) == (None, 0)


def test_sweep_origin_is_set_only_once(rng):
    """The sweep's origin is set the first time at least half of the satellites agree on
    a start, to the earliest of them, and never changed afterwards."""
    def history_with_starts(starts_ms, ms):
        prompts = np.zeros((len(starts_ms), HISTORY), np.complex64)
        valid = np.zeros((len(starts_ms), HISTORY), bool)
        for k, start in enumerate(starts_ms):
            if start is None:
                continue
            bits = np.concatenate([rng.integers(0, 2, 100), subframe_start(rng, 7, 1),
                                   rng.integers(0, 2, 136)])
            one = history_from_bits(bits, start - 102 * BIT_MS, ms, rng)
            prompts[k], valid[k] = one[0][0], one[1][0]
        return prompts, valid, ms

    sync = SubframeSync(4)
    sync.update(*history_with_starts([42043, None, None, None], 46003))
    assert sync.origin_ms is None                                # 1 of 4: not yet
    sync.update(*history_with_starts([42043, 42050, None, None], 46003))
    assert (sync.origin_ms, sync.origin_count, sync.origin_spread_ms) == (42043, 2, 7)
    sync.update(*history_with_starts([48100, 48110, 48105, 48107], 52100))
    assert sync.origin_ms == 42043                               # only once


def test_needs_complete_bits(rng):
    """A millisecond missing inside the two words (a dropped superframe, coasted) makes
    the candidate unreliable: it is not reported. Without any history: nothing."""
    bits = np.concatenate([rng.integers(0, 2, 100), subframe_start(rng, 7, 1),
                           rng.integers(0, 2, 136)])
    prompts, valid, ms = history_from_bits(bits, 40003, 46003, rng)
    assert len(find_preambles(prompts, valid, ms)[0]) == 1
    valid[0, (40003 + 120 * BIT_MS + 5) % HISTORY] = False      # inside the TLM word
    assert find_preambles(prompts, valid, ms) == [[]]
    assert find_preambles(np.zeros((2, HISTORY), np.complex64),
                          np.zeros((2, HISTORY), bool), 6000) == [[], []]


def test_subframe_sync_holds_moves_and_drops(rng):
    """The backdrop does not blink: while no preamble is verifiable (its words not yet
    received, or overwritten), the last one is held in place; a newly verified one moves
    it; only after a full period (6 s) without any verification is it dropped."""
    def history_with_start(first_bit_ms, ms):
        bits = np.concatenate([rng.integers(0, 2, 100), subframe_start(rng, 7, 1),
                               rng.integers(0, 2, 136)])
        return history_from_bits(bits, first_bit_ms, ms, rng)

    def starts(result):
        return [[preamble.start_ms for preamble in found] for found in result]

    nothing = (np.zeros((1, HISTORY), np.complex64), np.zeros((1, HISTORY), bool))
    sync = SubframeSync(1)
    assert sync.update(*nothing, 1000) == [[]]                   # nothing found yet
    shown = sync.update(*history_with_start(40003, 46003))
    assert starts(shown) == [[40003 + 102 * BIT_MS]]
    assert shown[0][0].polarity == -1                            # a logic 1 came as -I here
    # 1 s and 6 s later nothing is verifiable: still shown, at the same place (its
    # polarity unknown, since those milliseconds are not in this history).
    held = sync.update(*nothing, 47003)
    assert starts(held) == starts(shown) and held[0][0].polarity == 0
    assert starts(sync.update(*nothing, 46003 + 6000)) == starts(shown)
    # A new start (here 7 ms later than 6 s on, as when the satellite moves): it moves.
    moved = sync.update(*history_with_start(46010, 52010))
    assert starts(moved) == [[46010 + 102 * BIT_MS]]
    # A full period (6 s) without a verified start: gone.
    assert starts(sync.update(*nothing, 52010 + 6000)) == starts(moved)
    assert sync.update(*nothing, 52010 + 6001) == [[]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
