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
# GPS L1 C/A PRN codes: IS-GPS-200 G1/G2 shift registers, sampled to 2048 samples per ms.

"""GPS L1 C/A PRN code generation (IS-GPS-200, section 3.3.2 and Table 3-Ia).

What is a PRN code?
-------------------
Every GPS satellite transmits on the *same* carrier frequency (L1 = 1575.42 MHz).
They can share the frequency because each one multiplies its signal by its own
pseudo-random noise (PRN) code: a fixed sequence of 1023 "chips" (+1/-1) that repeats
every millisecond (chip rate 1.023 MHz). The codes are chosen so that

  * a code correlated with itself gives a sharp peak only when aligned, and
  * a code correlated with any *other* satellite's code gives almost nothing.

A receiver therefore "tunes in" to satellite N simply by correlating the received
signal with a local copy of PRN code N. That is exactly what this project does.

How the C/A codes are built (Gold codes)
----------------------------------------
Two 10-stage linear feedback shift registers (LFSRs), G1 and G2, both start with all
ones and are clocked 1023 times:

    G1 feedback polynomial:  1 + x^3 + x^10
    G2 feedback polynomial:  1 + x^2 + x^3 + x^6 + x^8 + x^9 + x^10

The output chip is   G1[stage 10]  XOR  (G2[tap a] XOR G2[tap b]).
The pair of G2 taps (the "phase selector") differs per satellite; it effectively picks
a different delay of the G2 sequence, so each PRN gets a different Gold code.
"""

import numpy as np
from numpy.typing import NDArray

# Number of chips in one C/A code period, and how fast the chips are sent.
CODE_LENGTH = 1023
CHIP_RATE_HZ = 1.023e6

# G2 phase-selector taps per PRN, from IS-GPS-200 Table 3-Ia ("Code Phase Assignments").
# Stages are numbered 1..10 like in the standard.
G2_TAPS = {
    1: (2, 6),   2: (3, 7),   3: (4, 8),   4: (5, 9),   5: (1, 9),   6: (2, 10),
    7: (1, 8),   8: (2, 9),   9: (3, 10), 10: (2, 3),  11: (3, 4),  12: (5, 6),
    13: (6, 7), 14: (7, 8),  15: (8, 9),  16: (9, 10), 17: (1, 4),  18: (2, 5),
    19: (3, 6), 20: (4, 7),  21: (5, 8),  22: (6, 9),  23: (1, 3),  24: (4, 6),
    25: (5, 7), 26: (6, 8),  27: (7, 9),  28: (8, 10), 29: (1, 6),  30: (2, 7),
    31: (3, 8), 32: (4, 9),
}


def gps_ca_chips(prn: int) -> NDArray[np.int8]:
    """Return the 1023 chips of the C/A code for satellite `prn` as +1/-1 (int8).

    The loop below is written out step by step on purpose: it is a direct software
    copy of the shift-register diagram in IS-GPS-200 (Figure 3-9), which makes it
    easy to compare with the standard.
    """
    tap_a, tap_b = G2_TAPS[prn]

    # Python lists indexed 0..9 hold register stages 1..10. Both start as all ones.
    g1 = [1] * 10
    g2 = [1] * 10

    logic_chips = np.empty(CODE_LENGTH, dtype=np.int8)
    for i in range(CODE_LENGTH):
        # Output: last stage of G1, XOR the two selected stages of G2.
        g2_selected = g2[tap_a - 1] ^ g2[tap_b - 1]
        logic_chips[i] = g1[9] ^ g2_selected

        # Compute feedback bits from the polynomials, then shift everything one stage
        # to the right and put the feedback bit into stage 1.
        g1_feedback = g1[2] ^ g1[9]                                      # x^3, x^10
        g2_feedback = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]      # x^2,3,6,8,9,10
        g1 = [g1_feedback] + g1[:9]
        g2 = [g2_feedback] + g2[:9]

    # Logic level 0 is transmitted as +1, logic 1 as -1 (binary phase shift keying).
    return (1 - 2 * logic_chips).astype(np.int8)


def sample_code(chips: NDArray[np.int8], sample_rate_hz: float,
                n_samples: int) -> NDArray[np.complex64]:
    """Turn the 1023 chips into `n_samples` complex samples at the receiver sample rate.

    The recording has 2.048 million samples per second, i.e. about two samples per
    chip. For each sample time t we simply look up which chip is "on air" at that
    moment:  chip_index = floor(t * chip_rate)  (modulo 1023 so the code repeats).

    The replica is complex (imaginary part zero) because everything in the signal
    chain is complex IQ data; mixing complex and real arrays would only confuse.
    """
    t = np.arange(n_samples) / sample_rate_hz
    chip_index = np.floor(t * CHIP_RATE_HZ).astype(np.int64) % CODE_LENGTH
    return chips[chip_index].astype(np.complex64)
