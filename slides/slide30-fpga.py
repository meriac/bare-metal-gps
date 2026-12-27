"""Slide 30: |·|² and the running sum in Migen, made a circuit for an FPGA.

    ../.venv/bin/python slide30-fpga.py [FILE.v]      (in slides/)

The same step as in slide30-gpu.py, for one correlation a clock. Needs Migen (https://git.m-labs.hk/M-Labs/migen), which `make venv`
installs. Migen's simulator runs the circuit on 50
samples, the largest and random ones, and the sum is checked against Python's.
With FILE.v, the circuit is written there as Verilog.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import random
import sys

# ---- slide 30: Migen, for the FPGA ---------------------------------------

from migen import *

class AddPower(Module):         # one value a clock
    def __init__(self):
        self.i = Signal((16, True))  # 16 bits, signed
        self.q = Signal((16, True))
        self.total = Signal(37)      # room for 50 ms
        self.sync += self.total.eq(self.total
            + self.i * self.i + self.q * self.q)

# ---- the check -----------------------------------------------------------

def check(circuit, samples):
    for i, q in samples:
        yield circuit.i.eq(i)
        yield circuit.q.eq(q)
        yield                                   # a clock
    yield circuit.i.eq(0)
    yield circuit.q.eq(0)
    yield                                       # the last one goes in
    total = yield circuit.total
    expected = sum(i * i + q * q for i, q in samples)
    assert total == expected, (total, expected)
    print(f"{len(samples)} samples, a clock each: {total:,}, the same as Python's sum")


if __name__ == "__main__":
    random.seed(33)
    noise = [(random.randint(-32768, 32767), random.randint(-32768, 32767)) for _ in range(50)]
    for samples in ([(-32768, -32768)] * 50, noise):
        circuit = AddPower()
        run_simulation(circuit, check(circuit, samples))
    if len(sys.argv) > 1:
        from migen.fhdl.verilog import convert
        circuit = AddPower()
        convert(circuit, {circuit.i, circuit.q, circuit.total}, name="add_power").write(sys.argv[1])
