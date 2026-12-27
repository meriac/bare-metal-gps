"""The downmixer on a ZeSDR board, checked against the model of slide 32,
and its samples saved for the search of slide15-run.py.

    ../.venv/bin/python downmixer-board.py --board ADDRESS [FILE.cu8]      (in slides/)

It RECEIVES ONLY: the transmitter stays off. A GPS antenna is on RX1.

What it does:

1. It tunes the board 2.048 MHz below GPS L1, at 16.384 MS/s, and switches
   one downmixer on: GPS moved to 0 Hz, every 8th sample kept, which leaves
   2.048 MS/s.
2. For one second it records two streams at once: the samples as the radio
   chip gives them, and the downmixer's. Every packet says which sample of
   the board's counter it starts with, so the two can be laid side by side.
3. It runs the model of slide32-model.py on the chip's samples and compares
   the result with what the FPGA sent, sample for sample.
4. It saves the FPGA's samples the way rtl_sdr would, 8 bits each, for
   slide15-run.py to find the satellites in.

Needs ZeSDR's Python client (https://github.com/ZeSDR/ZeSDR, host/), which
`make venv` installs into ../.venv, and ZeSDR-examples
(https://github.com/ZeSDR/ZeSDR-examples) for the board's packet settings,
cloned beside this repository:

    git clone https://github.com/ZeSDR/ZeSDR-examples ../../ZeSDR-examples

EXAMPLES names the examples' checkout if it is somewhere else.

Copyright (c) 2026 Milosch Meriac, Apache License 2.0
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import os
import sys
import threading
import time
from runpy import run_path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("EXAMPLES", os.path.join(HERE, "..", "..", "ZeSDR-examples")))

from zesdr_client import Board, downmix as downmixers, iq as raw_stream
from zesdr_client.radio import Radio
from common.radio import RADIO_NAMES, packet_limits

downmix = run_path(os.path.join(HERE, "slide32-model.py"))["downmix"]   # the model

L1 = 1575.42e6          # Hz: the frequency every GPS satellite sends on
RATE = 16.384e6         # samples a second from the radio chip
OFFSET = 2.048e6        # Hz: the board listens this far below L1
K = 128                 # OFFSET in the downmixer's steps of RATE / 1024 = 16 kHz
N = 3                   # the downmixer keeps every 2^3 = 8th sample: 2.048 MS/s
GAIN = 40               # dB: the receiver's gain, as in ZeSDR-examples, examples/gps
MTU = 1500              # bytes in a network packet
SECONDS = 0.3           # how long to record: 6 superframes of 50 ms
SETTLE = 4              # the filter's first outputs depend on samples from before the recording
FILE_NAME = "../recording/data/fpga-2048000Hz.cu8"

# ---- recording both streams -------------------------------------------------

def listen(sock, packets, stop):
    """Keeps every packet that arrives on `sock` until `stop` is set."""
    sock.settimeout(0.5)
    while not stop.is_set():
        try:
            packets.append(sock.recv(65535))
        except TimeoutError:
            pass


def record(address):
    """Sets the board up and returns the packets of both streams, as they
    came: the chip's samples, and the downmixer's."""
    with Board.connect(address, names=RADIO_NAMES) as board, Radio(board) as radio:
        radio.init("1r1t", rx=1, tx=1)          # one receiver and one transmitter
        radio.rx.rate = radio.tx.rate = round(RATE)
        radio.rx.bandwidth = round(0.6 * RATE)
        radio.rx.lo = round(L1 - OFFSET)        # GPS is now OFFSET above the centre
        radio.rx.gain = GAIN
        radio.tx.gain = -89.75                  # its lowest, and transmit is never switched on
        with packet_limits(radio, MTU), raw_stream.IQ(radio, checks=False) as raw, \
                downmixers.Downmix(radio, checks=False) as low:
            low.set(0, "rx1", OFFSET, 2**N)     # downmixer 0: RX1, GPS to 0 Hz, every 8th sample
            packets, stop = ([], []), threading.Event()
            threads = [threading.Thread(target=listen, args=(stream.socket, kept, stop))
                       for stream, kept in zip((raw, low), packets)]
            raw.stream_rx(1)                    # the chip's samples of RX1 too
            for thread in threads:
                thread.start()
            time.sleep(SECONDS)
            stop.set()
            for thread in threads:
                thread.join()
    return packets

# ---- from packets to whole numbers ------------------------------------------

def chip_samples(packets):
    """The chip's samples as 12-bit whole numbers, with the counter of the
    first one. Stops at the first lost packet."""
    heads = [raw_stream.header(p) for p in packets]
    sound = [(h["counter"], h["channels"], h["sets"], p[raw_stream.IQ_HEADER_SIZE:])
             for h, p in zip(heads, packets) if h and raw_stream.sound(h, len(p))]
    parts, expected = [], sound[0][0]
    for counter, _, samples in raw_stream.unpack_packets(sound):
        if counter != expected:
            break
        parts.append(samples)
        expected = counter + len(samples)
    x = np.concatenate(parts) * raw_stream.IQ_FULL_SCALE    # back from ±1.0 to ±2047
    return sound[0][0], np.rint(x.real).astype(int), np.rint(x.imag).astype(int)


def fpga_samples(packets):
    """The downmixer's samples as 16-bit whole numbers, with the counter of
    the first one. Stops at the first lost packet."""
    frames = [f for f in map(downmixers.parse, packets) if f]
    parts, expected = [], frames[0].counter
    for frame in frames:
        if frame.counter != expected:
            break
        parts.append(frame.streams[0])
        expected = frame.counter + len(frame.streams[0]) * 2**N
    y = np.concatenate(parts) * downmixers.DMX_FULL_SCALE   # back from ±1.0 to ±32767
    return frames[0].counter, np.stack([np.rint(y.real), np.rint(y.imag)], axis=1).astype(int)

# ---- the comparison ---------------------------------------------------------

def compare(chip, fpga):
    """Runs the model on the chip's samples and counts the FPGA's samples
    that differ from it. Returns (samples compared, samples that differ)."""
    first, i, q = chip
    fpga_first, fpga_out = fpga

    # The downmixer's phase is 0 at every 1024th sample of the board's
    # counter, so the model starts at such a sample.
    start = -(-max(first, fpga_first) // 1024) * 1024
    model_out = downmix(i[start - first:], q[start - first:], K, N)

    # The FPGA's samples from the same instant on, one for every 2^N of the chip's.
    fpga_out = fpga_out[(start - fpga_first) // 2**N:]
    count = min(len(model_out), len(fpga_out))
    differ = (model_out[SETTLE:count] != fpga_out[SETTLE:count]).any(axis=1)
    return count - SETTLE, int(differ.sum())

# ---- the file for slide15-run.py ---------------------------------------------

def save(fpga_out, file_name):
    """Writes the samples as rtl_sdr does: bytes I, Q, I, Q, ... from 0 to
    255 around 127.5. The noise is scaled to 30 steps, as 8 bits hold less
    than the downmixer's 16."""
    scaled = fpga_out * (30 / fpga_out.std()) + 127.5
    np.clip(np.rint(scaled), 0, 255).astype(np.uint8).tofile(file_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The downmixer on a board against the model.")
    parser.add_argument("--board", required=True, help="the board's address")
    parser.add_argument("file", nargs="?", default=FILE_NAME, help="the .cu8 file to write")
    args = parser.parse_args()

    print(f"The board listens at {(L1 - OFFSET) / 1e6:.3f} MHz, {RATE / 1e6:g} MS/s.")
    print(f"Downmixer 0 moves +{OFFSET / 1e6:g} MHz to 0 Hz and keeps every {2**N}th sample.")
    chip_packets, fpga_packets = record(args.board)
    chip, fpga = chip_samples(chip_packets), fpga_samples(fpga_packets)
    print(f"Recorded for {SECONDS:g} s:")
    print(f"{len(chip[1]):11,} samples from the radio chip")
    print(f"{len(fpga[1]):11,} samples from the downmixer")

    compared, differ = compare(chip, fpga)
    print("The model of slide 32, run on the chip's samples:")
    print(f"{compared:11,} of the downmixer's samples compared, {differ} differ")

    save(fpga[1], args.file)
    print(f"Saved for the search of slide15-run.py: {args.file}")
    sys.exit(1 if differ else 0)
