"""The downmixer's circuit in Migen's simulator, checked against the model of
slide 32.

    make migen      or: PYTHONPATH=ZeSDR-gateware ../.venv/bin/python downmixer-test.py [--vcd FILE.vcd]

Migen's simulator runs the real circuit of ZeSDR-gateware, clock by clock, on
4096 random samples. NumPy runs the model of slide32-model.py on the same
samples. Every sample that comes out of the circuit must equal the model's.
This is tried at each of the four decimations, ÷4, ÷8, ÷16 and ÷32.

Then a bug is put in on purpose: the filter's running sums get 30 bits where
they need 37. The test must find it. It does so at ÷16 and ÷32, where the
sums grow beyond 30 bits, and not at ÷4 and ÷8.

Needs a checkout of https://github.com/ZeSDR/ZeSDR-gateware and a Python
with Migen, LiteX and NumPy. `make venv` clones the first into
ZeSDR-gateware/ here and installs the others into the repository's ../.venv.
`make migen` runs this test with them and writes build/migen.vcd.

With --vcd FILE.vcd, an AM signal also goes through two circuits at ÷32, the
downmixer as designed and the one with the bug, and Migen writes every signal
of both at every clock to FILE.vcd. `make gtkwave` opens it in GTKWave with
the signals of gtkwave-migen.gtkw. downmixer-verilator.py --vcd writes the
same run from Verilator.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import os
import sys
from runpy import run_path
from unittest import mock

import numpy as np

# The model first: it also tells Python where the gateware's checkout is.
HERE = os.path.dirname(os.path.abspath(__file__))
downmix = run_path(os.path.join(HERE, "slide32-model.py"))["downmix"]

from migen import Module, Signal, run_simulation, passive
from litex.soc.interconnect import stream
from bitqan.downmix import model as widths      # the circuit's bit widths
from bitqan.downmix.downmixer import Downmixer
from bitqan.downmix.table import Table

# ---- the circuit in Migen's simulator ------------------------------------

class Bench(Module):
    """One downmixer of ZeSDR-gateware, joined to its sine table."""

    def __init__(self):
        self.submodules.table = Table()
        self.submodules.dm = Downmixer()
        self.comb += [
            self.dm.phase.connect(self.table.a.sink),    # the phase goes in
            self.table.a.source.connect(self.dm.wave),   # cos and sin come out
        ]


def feed(dm, i, q, k, n):
    """Gives the downmixer its settings, then one sample at every clock."""
    yield dm.code.eq(n)                     # keep every 2^n-th sample
    yield dm.k.eq(k % 1024)                 # the band to move to 0 Hz
    for t in range(len(i)):
        yield dm.sink.valid.eq(1)
        yield dm.sink.t.eq(t % 32)          # the sample's number, modulo 32
        yield dm.sink.block.eq(t % 1024 == 0)   # the phase starts again at 0
        yield dm.sink.rest.eq(t == 0)       # the first sample: start from rest
        yield dm.sink.i0.eq(int(i[t]))
        yield dm.sink.q0.eq(int(q[t]))
        yield                               # one clock
    yield dm.sink.valid.eq(0)
    for _ in range(20):                     # the last sample takes 12 clocks
        yield


@passive
def collect(dm, got):
    """Notes every sample that comes out of the downmixer."""
    while True:
        if (yield dm.source.valid):
            got.append(((yield dm.source.i), (yield dm.source.q)))
        yield


def simulate(i, q, k, n, vcd=None):
    """Runs the circuit on the samples, clock by clock. Returns its samples
    like downmix(): a row each, I and Q as signed 16-bit numbers."""
    bench, got = Bench(), []
    run_simulation(bench, [feed(bench.dm, i, q, k, n), collect(bench.dm, got)], vcd_name=vcd)
    return np.array(got).astype(np.int16)

# ---- the test ------------------------------------------------------------

def test(k, n, count=4096):
    rng = np.random.default_rng(35)     # random 12-bit samples
    i, q = rng.integers(-2048, 2048, (2, count))
    circuit = simulate(i, q, k, n)      # Migen, clock by clock
    expected = downmix(i, q, k, n)      # NumPy, all at once
    differ = (circuit != expected).any(axis=1)
    return len(circuit), differ.sum()   # out, and wrong ones

# ---- the test's report ----------------------------------------------------

def passes(k, n):
    """Runs the test for the band k at ÷2^n and prints its line. Returns
    whether every sample was equal to the model's."""
    out, wrong = test(k, n)
    print(f"÷{2**n:<2}  {out:4} samples out,",
          f"{wrong} differ from the model's" if wrong else "every one equal to the model's")
    return wrong == 0

# ---- an AM signal through the circuit, for GTKWave -----------------------

def am_signal(count=4096, k=64, slow=1024, turn=1 / 12, other=264):
    """What a receiver might hear: an AM station and, beside it, a second
    carrier that isn't wanted.

    The station's carrier turns k steps of the table a sample (a 16th of
    the sample rate for k = 64) and is 1/12 of a turn ahead of the
    downmixer's own wave, so that I and Q both get a share. Its strength
    follows a slow wave, one period in `slow` samples: that wave is what the
    station sends. The second carrier turns `other` steps a sample and is
    steady. Together they stay within the 12 bits of a sample."""
    t = np.arange(count)
    strength = 1300 * (2 + np.cos(2 * np.pi * t / slow)) / 3
    station = strength * np.exp(2j * np.pi * (k * t / 1024 + turn))
    unwanted = 700 * np.exp(2j * np.pi * other * t / 1024)
    wave = station + unwanted
    return np.rint(wave.real).astype(int), np.rint(wave.imag).astype(int)

class Pair(Module):
    """Two circuits side by side, for one picture: the downmixer as it is
    designed, and the one with the bug, running sums of 30 bits.

    The pair has the pins of one downmixer. Both circuits get the samples
    and the settings that go into these pins, and the samples that come out
    of them are those of the circuit as designed. So feed() and collect()
    take a pair like a single downmixer, and so does the bench of
    downmixer-bench.cpp."""

    def __init__(self):
        self.submodules.good = Bench()
        with mock.patch.object(widths, "ACC_BITS", 30):
            self.submodules.bug = Bench()
        good, bug = self.good.dm, self.bug.dm

        self.sink = stream.Endpoint(good.sink.description)      # samples in
        self.source = stream.Endpoint(good.source.description)  # samples out
        self.code = Signal.like(good.code)
        self.channel = Signal()
        self.k = Signal.like(good.k)
        for dm in good, bug:
            self.comb += [
                self.sink.connect(dm.sink, omit={"ready"}),
                dm.code.eq(self.code),
                dm.k.eq(self.k),
            ]
        self.comb += good.source.connect(self.source, omit={"ready"})


def am_test(run):
    """Sends the AM signal through a pair of circuits at ÷32 and prints
    whether the circuit as designed gave the model's samples.

    run(i, q, k, n) runs the pair and returns its samples: Migen's simulator
    here, Verilator in downmixer-verilator.py. Returns whether every sample was
    equal."""
    i, q = am_signal()
    circuit = run(i, q, 64, 5)
    expected = downmix(i, q, 64, 5)
    equal = len(circuit) == len(expected) and bool((circuit == expected).all())
    print(f"an AM signal through both circuits at ÷32: {len(circuit)} samples out,",
          "every one equal to the model's" if equal else "NOT every one equal to the model's")
    return equal


if __name__ == "__main__":
    settings = ((-512, 2), (100, 3), (1, 4), (333, 5))      # a band k for each ÷2^n
    passed = all([passes(k, n) for k, n in settings])

    # The bug put in on purpose: running sums of 30 bits, where ÷32 needs 37.
    # The sums need 17 + 4 n bits, so ÷4 and ÷8 must still pass (25 and 29
    # bits), and ÷16 and ÷32 must fail (33 and 37 bits).
    print("with running sums of 30 bits in place of 37:")
    with mock.patch.object(widths, "ACC_BITS", 30):
        caught = [passes(k, n) for k, n in settings]

    if "--vcd" in sys.argv:
        name = sys.argv[sys.argv.index("--vcd") + 1]

        def run(i, q, k, n):
            pair, got = Pair(), []
            run_simulation(pair, [feed(pair, i, q, k, n), collect(pair, got)], vcd_name=name)
            return np.array(got).astype(np.int16)

        passed = am_test(run) and passed
        print(f"every signal at every clock: {name}")

    sys.exit(0 if passed and caught == [True, True, False, False] else 1)
