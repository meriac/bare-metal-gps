"""The downmixer's Verilog, run by Verilator and checked against the model
of slide 32.

    make verilator  or: PYTHONPATH=ZeSDR-gateware ../.venv/bin/python downmixer-verilator.py [--vcd FILE.vcd]

Migen's simulator (downmixer-test.py) runs the circuit as Python describes it.
Vivado never sees that description. It gets the Verilog that Migen writes
from it. This test runs that Verilog, before Vivado builds it:

1. Migen writes one downmixer and its sine table as Verilog, 440 lines.
2. Verilator compiles the Verilog, together with the bench of
   downmixer-bench.cpp, into a program.
3. The program gets 4,915,200 random samples, as many as the radio chip
   gives in 0.3 s at 16.384 MS/s. NumPy runs the model of slide32-model.py
   on the same samples. Every sample that comes out of the program must
   equal the model's. This is tried at ÷4, ÷8, ÷16 and ÷32.

Verilator works clock by clock and knows no delays: every signal is there
at once. So this test says whether the Verilog computes the right numbers.
Whether the circuit is fast enough for its clock is for Vivado to say.

One piece differs from the build. There the sine table is in Xilinx's memory
macro, xpm_memory_dprom, and Verilator 5.032 can't compile Xilinx's model of
it. Here the table is a plain Verilog memory with the same contents, the way
Migen writes any memory. The macro is first tried on the board, by downmixer-board.py.

With --vcd FILE.vcd, the AM signal of downmixer-test.py also goes through the
Verilog of its pair of circuits at ÷32, the downmixer as designed and the
one with the bug, and Verilator writes every signal of both at every clock
to FILE.vcd. It's the run that downmixer-test.py --vcd writes from Migen's
simulator, and `make gtkwave` opens both.

Needs Verilator 5 and a C++ compiler, which `make depend` installs on
Ubuntu, and what downmixer-test.py needs, which `make venv` gets.
`make verilator` runs this test and writes build/verilator.vcd.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from runpy import run_path

import numpy as np

# The model, and the circuits that downmixer-test.py simulates: one downmixer
# joined to its sine table (Bench), and the pair of them for GTKWave (Pair).
HERE = os.path.dirname(os.path.abspath(__file__))
downmix = run_path(os.path.join(HERE, "slide32-model.py"))["downmix"]
tests = run_path(os.path.join(HERE, "downmixer-test.py"))
Bench, Pair, am_test = tests["Bench"], tests["Pair"], tests["am_test"]

from migen.fhdl.verilog import convert

RATE = 16.384e6                 # the radio chip's samples a second, on the board
COUNT = int(0.3 * RATE)         # 0.3 s of them, 4,915,200

# ---- from Migen to a program ----------------------------------------------

def write_verilog(folder, circuit, dm):
    """Lets Migen write the circuit as Verilog into the folder: downmixer.v,
    and the sine table's contents in a file beside it. `dm` is the part of
    the circuit whose pins become the Verilog's: a Bench's downmixer, or a
    Pair itself. Returns the number of lines of Verilog."""
    pins = {dm.code, dm.channel, dm.k,                      # the settings
            dm.sink.valid, dm.sink.t, dm.sink.block, dm.sink.rest,
            dm.sink.i0, dm.sink.q0, dm.sink.i1, dm.sink.q1,  # samples in
            dm.source.valid, dm.source.i, dm.source.q, dm.source.frame}
    verilog = convert(circuit, pins, name="downmixer")
    files = {"downmixer.v": verilog.main_source, **verilog.data_files}
    for name, text in files.items():
        with open(os.path.join(folder, name), "w") as file:
            file.write(text)
    return verilog.main_source.count("\n")


def compile_verilog(folder, trace=False):
    """Lets Verilator turn downmixer.v into C++ and compile it with the bench
    into the program `sim`. With `trace` the program can write its signals
    to a file, which makes it slower. Returns the program's path."""
    if not shutil.which("verilator"):
        sys.exit("Verilator isn't installed: sudo apt install verilator")
    command = ["verilator", "--cc", "--exe", "--build", "-j", "0", "-O3",
               *(["--trace", "--timescale", "1ns/1ns"] if trace else []),
               "-Wno-fatal",            # Migen's Verilog draws warnings
               "--top-module", "downmixer", "downmixer.v",
               os.path.join(HERE, "downmixer-bench.cpp"), "-o", "sim"]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stdout + done.stderr)
    return os.path.join(folder, "obj_dir", "sim")

# ---- the test ---------------------------------------------------------------

def run(program, i, q, k, n, vcd=None):
    """Sends the samples through the program, a clock each. Returns its
    samples like downmix(), a row each, I and Q as signed 16-bit numbers,
    and the seconds it took. `vcd` names the file for the signals."""
    samples = np.stack([i, q], axis=1).astype(np.int16).tobytes()
    start = time.time()
    done = subprocess.run([program, str(k), str(n), *([vcd] if vcd else [])], input=samples,
                          capture_output=True, check=True,
                          cwd=os.path.dirname(os.path.dirname(program)))
    seconds = time.time() - start
    return np.frombuffer(done.stdout, np.int16).reshape(-1, 2), seconds


def passes(program, k, n):
    """Runs the test for the band k at ÷2^n and prints its line. Returns
    whether every sample was equal to the model's, and the seconds the
    program took."""
    rng = np.random.default_rng(36)             # random 12-bit samples
    i, q = rng.integers(-2048, 2048, (2, COUNT))
    verilog, seconds = run(program, i, q, k, n)     # Verilator, clock by clock
    expected = downmix(i, q, k, n)                  # NumPy, all at once
    equal = len(verilog) == len(expected) and (verilog == expected).all()
    wrong = "" if equal else "NOT "
    print(f"÷{2**n:<2}  {len(verilog):7} samples out, {wrong}every one equal to"
          f" the model's, in {seconds:.2f} s")
    return equal, seconds


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        bench = Bench()
        lines = write_verilog(folder, bench, bench.dm)
        start = time.time()
        program = compile_verilog(folder)
        print(f"Migen wrote {lines} lines of Verilog,",
              f"and Verilator compiled them in {time.time() - start:.1f} s")
        settings = ((-512, 2), (100, 3), (1, 4), (333, 5))  # a band k for each ÷2^n
        results = [passes(program, k, n) for k, n in settings]
    slowest = max(seconds for _, seconds in results)
    print(f"{COUNT:,} clocks each, {COUNT / slowest / 1e6:.0f} million clocks a second")
    passed = all(equal for equal, _ in results)

    if "--vcd" in sys.argv:
        name = os.path.abspath(sys.argv[sys.argv.index("--vcd") + 1])
        with tempfile.TemporaryDirectory() as folder:
            pair = Pair()
            write_verilog(folder, pair, pair)
            program = compile_verilog(folder, trace=True)
            passed = am_test(lambda i, q, k, n: run(program, i, q, k, n, name)[0]) and passed
        print(f"every signal at every clock: {os.path.relpath(name)}")

    sys.exit(0 if passed else 1)
