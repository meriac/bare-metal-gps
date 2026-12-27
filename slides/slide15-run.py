"""Slides 13, 14 and 15 in one file: find the GPS satellites in a recording.

    python slide15-run.py [RECORDING.cu8]      (in slides/)

The recording is what rtl_sdr writes, tuned to L1, 1575.42 MHz, at
SAMPLE_RATE: by default the sample recording in recording/data/, at
2.048 MS/s. Needs NumPy and SciPy.
"""
import sys
from math import prod

import numpy as np
import scipy

if len(sys.argv) > 1:
    FILE_NAME = sys.argv[1]
else:
    FILE_NAME = "../recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8"

# ---- slide 13: the codes -----------------------------------------------

CHIPS = 1023                        # one code: 1023 chips, 1 ms

def shift_register(taps, out_stages):
    reg = [-1] * 10                                      # all -1 (bit 1)
    chips = np.empty(CHIPS, dtype=int)
    for n in range(CHIPS):
        chips[n] = prod(reg[s - 1] for s in out_stages)  # the chip
        bit = prod(reg[t - 1] for t in taps)             # product of taps
        reg = [bit] + reg[:-1]                           # shift by one
    return chips

G1 = shift_register([3, 10], [10])  # 1 + x^3 + x^10
G2_TAPS = [2, 3, 6, 8, 9, 10]       # 1+x^2+x^3+x^6+x^8+x^9+x^10

# The two stages of G2 that make each satellite's code (IS-GPS-200)
PAIRS = [(2,  6), (3, 7), (4, 8), (5,  9), (1, 9), (2, 10), (1, 8), (2,  9),
         (3, 10), (2, 3), (3, 4), (5,  6), (6, 7), (7,  8), (8, 9), (9, 10),
         (1,  4), (2, 5), (3, 6), (4,  7), (5, 8), (6,  9), (1, 3), (4,  6),
         (5,  7), (6, 8), (7, 9), (8, 10), (1, 6), (2,  7), (3, 8), (4,  9)]

def prn(sv):
    G2 = shift_register(G2_TAPS, PAIRS[sv - 1])
    return G1 * G2                                 # +1 or -1, a chip each

# ---- slide 14: the recording, downmixed ----------------------------------

SAMPLE_RATE = 2_048_000                       # the recording's: 2.048 MS/s
MS = SAMPLE_RATE // 1000                      # samples per ms: 2048
SUPERFRAME_MS = 50                            # ms in a superframe
FREQUENCIES = np.arange(-7000, 7001, 200)     # Hz: the 71 to search

# rtl_sdr's .cu8: bytes I, Q, I, Q, ... from 0 to 255, around 127.5
def read_superframes(file_name):
    raw = np.memmap(file_name, dtype=np.uint8, mode="r")
    count = len(raw) // (SUPERFRAME_MS * MS * 2)     # whole superframes
    raw = raw[:count * SUPERFRAME_MS * MS * 2]       # without the rest
    return raw.reshape(count, SUPERFRAME_MS, MS, 2)  # ms, sample, I/Q

def raw2iq(samples):
    iq = samples - 127.5                      # read now, around 0
    return iq[..., 0] + 1j * iq[..., 1]       # I + jQ, any shape

def create_mixers():                          # one row a frequency
    t = np.arange(MS) / SAMPLE_RATE           # 1 ms of instants
    return np.exp(-2j * np.pi * np.outer(FREQUENCIES, t))  # cos - j sin

superframes = read_superframes(FILE_NAME)     # (count, 50, MS, 2)
MIXERS = create_mixers()                      # (71, MS), made once

# ---- slide 15: the correlation space -------------------------------------

# Made once: each code at the recording's rate, by FFT, conjugated
CHIP_AT = np.arange(MS) * CHIPS // MS               # the chip at each sample
CODES = np.array([prn(sv)[CHIP_AT] for sv in range(1, 33)])  # (32, MS)
TEMPLATES = np.conj(scipy.fft.fft(CODES))           # (32, MS)

def correlate(spectrum):                            # one ms: (71, MS)
    products = TEMPLATES[:, np.newaxis] * spectrum  # (32, 71, MS)
    return np.abs(scipy.fft.ifft(products)) ** 2    # correlated, power

def search(superframe):                             # 50 ms, added
    shifted = raw2iq(superframe)[:, np.newaxis] * MIXERS
    return sum(correlate(spectrum) for spectrum in scipy.fft.fft(shifted))

# Each superframe: for each satellite, frequency × code start
for n, superframe in enumerate(superframes):
    space = search(superframe)                      # (32, 71, MS)
    for sv, matrix in enumerate(space, start=1):
        f, start = np.unravel_index(matrix.argmax(), matrix.shape)
        if matrix[f, start] > 3 * matrix.mean():    # it is there
            print(f"superframe {n:3}: PRN {sv:2},"
                  f" {FREQUENCIES[f]:+5} Hz,"
                  f" code start {start:4},"
                  f" peak {matrix[f, start] / matrix.mean():4.1f} × the mean")
