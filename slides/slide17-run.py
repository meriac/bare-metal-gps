"""Slide 17: one satellite of a recording, a picture for each superframe.
Copyright 2026 Milosch Meriac <milosch@meriac.com>

    python slide17-run.py [RECORDING.cu8]      (in slides/)

Slides 13 and 14 as in slide15-run.py; slide 15's search, for one PRN
only, with 5 mixers and their spectra shifted by whole kHz in place of
71 mixers. It writes each superframe's correlation space as a picture
into frames/, as 8-bit BMPs with a colour map, and measures how long it
takes. By default the sample recording in recording/data/, at
2.048 MS/s. Needs NumPy, SciPy, Pillow and Matplotlib. Then

    ffmpeg -framerate 20 -pattern_type glob -i "frames/*.bmp" \
      -vf scale=2048:568:flags=neighbor \
      -c:v libx264 -crf 18 -pix_fmt yuv420p prn16.mp4
"""
import os
import sys
import time
from math import prod

import numpy as np
import scipy
from matplotlib import colormaps
from PIL import Image

if len(sys.argv) > 1:
    FILE_NAME = sys.argv[1]
else:
    FILE_NAME = "../recording/data/gnss_2026-11-11_11-24-46-2048000Hz.cu8"

# Matplotlib's viridis, for the pictures: 256 colours of R, G, B, a byte each
VIRIDIS = colormaps["viridis"](np.arange(256), bytes=True)[:, :3].tobytes()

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

# ---- slide 17: one satellite, a picture a superframe ------------------

PRN = 16                                      # the cleanest satellite here
FIRST, LAST = 0, 5                            # superframes: 0-5
CHIP_AT = np.arange(MS) * CHIPS // MS         # the chip at each sample
TEMPLATE = np.conj(scipy.fft.fft(prn(PRN)[CHIP_AT]))  # (MS,), made once
KHZ, REST = np.divmod(FREQUENCIES, 1000)          # whole kHz, and the rest
FINE = MIXERS[KHZ == 0]                           # (5, MS): 0 to 800 Hz
ROW = REST[:, np.newaxis] // 200                  # (71, 1): which of the 5
BINS = (np.arange(MS) + KHZ[:, np.newaxis]) % MS  # (71, MS): shifted by KHZ

def search(superframe):                               # 50 ms added: (71, MS)
    shifted = raw2iq(superframe)[:, np.newaxis] * FINE  # (50, 5, MS)
    spectra = scipy.fft.fft(shifted)[:, ROW, BINS]      # (50, 71, MS)
    return sum(np.abs(scipy.fft.ifft(TEMPLATE * s)) ** 2 for s in spectra)

def write_picture(file_name, matrix):                # 8 bits, viridis
    db = 10 * np.log10(matrix / matrix.mean())       # power, in dB
    pixels = np.uint8(np.clip(db / 20, 0, 1) * 255)  # 0 to 20 dB: the colour
    picture = Image.fromarray(pixels[::-1])          # +7 kHz on top
    picture.putpalette(VIRIDIS)                      # grey into colours
    picture.save(file_name)                          # BMP, by its name

os.makedirs("frames", exist_ok=True)
began = time.perf_counter()
for n in range(FIRST, LAST):
    write_picture(f"frames/{n:06}.bmp", search(superframes[n]))
ms = (time.perf_counter() - began) * 1000 / (LAST - FIRST)  # a superframe
print(f"PRN {PRN}: {ms:.0f} ms for each superframe of {SUPERFRAME_MS} ms,"
      f" {SUPERFRAME_MS / ms:.2f} × real time")
