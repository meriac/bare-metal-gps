"""Slide 32: where the downmixer's circuit gets its sine table, and its mixer.

Three short pieces of ZeSDR-gateware, each under the name of its file in
bitqan/downmix/ (https://github.com/ZeSDR/ZeSDR-gateware, commit 344e17a).
The statements are the gateware's own. Their comments are written for the
slide, and long lines are broken to fit it.

This file only shows them and doesn't run on its own. downmixer-test.py runs
the real circuit.

What they show: Python does its part before the circuit exists. math.cos and
math.sin run 1024 times while the circuit is built, on the computer, and the
results become the first contents of a memory in the FPGA. The circuit itself
never computes a cosine: at each clock it looks one up and multiplies.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""

# ---- slide 32: the circuit -----------------------------------------------

# model.py: Python works out cos and sin of the 1024 phases
def table():
    return [(math.floor(COEF_ONE * math.cos(
                 2 * math.pi * p / PHASES) + 0.5),
             math.floor(COEF_ONE * math.sin(
                 2 * math.pi * p / PHASES) + 0.5))
            for p in range(PHASES)]

# table.py: a memory in the FPGA starts out holding them
memory = DualPortRom(DMX_TABLE_WORD_BITS, model.PHASES,
                     init=table_words())

# downmixer.py: the mixer's four products, at each clock
self.sync += If(valid4,
    i_cos.eq(i4 * cos),
    q_sin.eq(q4 * sin),
    q_cos.eq(q4 * cos),
    i_sin.eq(i4 * sin),
)
self.comb += [                  # their sums, half added to round
    sum_i.eq(i_cos + q_sin + half),
    sum_q.eq(q_cos - i_sin + half),
]
