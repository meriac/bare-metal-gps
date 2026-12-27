"""Slide 32: ZeSDR's downmixer as a model in NumPy.

    from runpy import run_path
    downmix = run_path("slide32-model.py")["downmix"]
    out = downmix(i, q, k, n)

A downmixer moves a band of the received signal to 0 Hz and keeps every 4th,
8th, 16th or 32nd sample. This model does it with whole numbers only, in the
same steps and with the same rounding as the circuit in the FPGA, so that the
two can be compared sample for sample: by downmixer-test.py in Migen's
simulator, by downmixer-verilator.py in Verilator, and on a board by
downmixer-board.py.

The steps:

1. The mixer multiplies each sample by cos - j sin of a phase that grows by k
   steps a sample. A turn has 1024 steps, so k = 128 moves the band that is an
   eighth of the sample rate above the centre down to 0 Hz. cos and sin come
   from a table of 1024 whole numbers of 18 bits, in which 131071 stands for
   1.0. The product is divided by 2^13, which leaves 4 bits behind the point.
2. The filter is a CIC: four running sums one after another, then only every
   2^n-th value is kept, then four times the difference to the value before.
   Together they add up the last 2^n samples, four times over, which lets the
   low frequencies pass. It needs additions and subtractions only.
3. That sum is 2^(4 n) times too large. Dividing by a power of two is a shift
   of the bits. The model shifts one bit more, so that a full-scale input
   comes out at half of the 16 bits and can never overflow them.

The running sums grow without end and wrap around, here at 64 bits and in the
circuit at 37. That does no harm: the differences undo the same wrap, and the
result is right as long as the result itself fits.

Needs NumPy, and ZeSDR's table of cos and sin: from ZeSDR's Python client if
it is installed, else from the checkout of
https://github.com/ZeSDR/ZeSDR-gateware that `make venv` clones into
ZeSDR-gateware/ here, or from where the environment variable GATEWARE points.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("GATEWARE", os.path.join(HERE, "ZeSDR-gateware")))
sys.dont_write_bytecode = True      # leave the gateware's checkout as it is

# ---- slide 32: the model -------------------------------------------------

from bitqan.downmix.model import table  # the circuit's own table

COS, SIN = np.array(table()).T          # 1024 each, 131071 is 1.0

def shift(x, bits):                     # divide by 2^bits, rounded
    return (x + (1 << bits - 1)) >> bits

def downmix(i, q, k, n):       # 12-bit samples in, every 2^n-th out
    phase = k * np.arange(len(i)) % 1024        # k steps a sample
    cos, sin = COS[phase], SIN[phase]
    out = []                   # (i + jq) × (cos - j sin): I, then Q
    for mixed in (i * cos + q * sin, q * cos - i * sin):
        x = shift(mixed, 13)                    # 17 bits are left
        x = np.concatenate([[0, 0, 0], x[:-3]])   # 3 clocks late
        for _ in range(4):
            x = np.cumsum(x)                    # four running sums
        x = x[::2**n]                           # keep every 2^n-th
        for _ in range(4):
            x = np.diff(x, prepend=0)           # four differences
        out.append(shift(x, 4 * n + 1))         # 16 bits out
    return np.stack(out, axis=1)                # a row a sample
