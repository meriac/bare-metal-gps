// The bench that Verilator compiles together with the downmixer's
// Verilog. downmixer-verilator.py builds and runs it:
//
//     sim K N [FILE.vcd] < samples > downmixed
//
// It reads 12-bit samples from its input, I then Q, 16 bits each, and gives
// the circuit one of them at every clock, as feed() of downmixer-test.py does
// in Migen's simulator. Every sample that comes out of the circuit goes to
// the output, I then Q, 16 bits each. K is the band to move to 0 Hz, and the
// circuit keeps every 2^N-th sample.
//
// With FILE.vcd, and compiled by `verilator --trace`, it also writes every
// signal of the circuit at every clock to that file, for GTKWave. A clock
// lasts 10 ns there, as in the file that Migen's simulator writes.
//
// Vdownmixer is the class that Verilator makes of the Verilog. Its members
// are the circuit's pins, named as in downmixer.v.
//
// Copyright (c) 2026 Milosch Meriac, Apache License 2.0
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "Vdownmixer.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

static Vdownmixer circuit;
static uint64_t clocks;                 // how many clocks have passed

// The signals at this moment go to FILE.vcd, if one was asked for.
#if VM_TRACE
static VerilatedVcdC *waves;
static void note(uint64_t ns) { if (waves) waves->dump(ns); }
#else
static void note(uint64_t) {}
#endif

// One clock: the circuit's registers take their new values as the clock
// rises. A sample that comes out with it is written.
static void one_clock() {
    circuit.sys_clk = 0;
    circuit.eval();
    note(10 * clocks);
    circuit.sys_clk = 1;
    circuit.eval();
    note(10 * clocks + 5);
    clocks++;
    if (circuit.source_valid) {
        int16_t out[2] = {(int16_t)circuit.source_payload_i,
                          (int16_t)circuit.source_payload_q};
        fwrite(out, sizeof out, 1, stdout);
    }
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s K N [FILE.vcd] < samples > downmixed\n", argv[0]);
        return 2;
    }
#if VM_TRACE
    if (argc == 4) {
        Verilated::traceEverOn(true);
        waves = new VerilatedVcdC;
        circuit.trace(waves, 99);              // every signal, however deep
        waves->open(argv[3]);
    }
#endif
    circuit.k = atoi(argv[1]) & 1023;          // the band to move to 0 Hz
    circuit.code = atoi(argv[2]);              // keep every 2^N-th sample

    int16_t in[2];
    for (long t = 0; fread(in, sizeof in, 1, stdin) == 1; t++) {
        circuit.sink_valid = 1;
        circuit.sink_payload_t = t % 32;               // the sample's number, modulo 32
        circuit.sink_payload_block = t % 1024 == 0;    // the phase starts again at 0
        circuit.sink_payload_rest = t == 0;            // the first sample: start from rest
        circuit.sink_payload_i0 = in[0] & 0xfff;       // 12 bits of each
        circuit.sink_payload_q0 = in[1] & 0xfff;
        one_clock();
    }
    circuit.sink_valid = 0;
    for (int n = 0; n < 20; n++)               // the last sample takes 12 clocks
        one_clock();
#if VM_TRACE
    if (waves)
        waves->close();
#endif
    return 0;
}
