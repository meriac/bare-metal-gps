#!/usr/bin/env python3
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
# Tests: the tracking correlations on the GPU give the same sums and the same tracking
# as numpy; a failing GPU falls back to the CPU.

"""Tracking with its correlations on the GPU must track exactly like the CPU version.

The comparison tests run only when detect_gpu() finds a usable GPU (PyTorch with CUDA or
MPS); otherwise they are skipped. The fallback test runs everywhere.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_acq.correlator_gpu import detect_gpu  # noqa: E402
from gnss_acq.tracking import Tracker, chip_table, correlate_block  # noqa: E402
from gnss_acq.tracking_gpu import GpuBlockCorrelator  # noqa: E402
from test_tracking import DOPPLER_HZ, FRAMES, FS, N, PRN, make_signal, run  # noqa: E402

DEVICE, _ = detect_gpu()
needs_gpu = pytest.mark.skipif(DEVICE is None, reason="no GPU found by detect_gpu()")


@pytest.fixture(scope="module")
def signal():
    return make_signal()


@needs_gpu
def test_gpu_block_correlation_matches_cpu(signal):
    """The same correlate_block, run by torch on the GPU, gives the same early, prompt and
    late sums as numpy (to float32 rounding), also for a subset of the channels."""
    frames = signal[0][:FRAMES]
    rng = np.random.default_rng(8)
    prns = [3, PRN, 12]
    channels = np.array([0, 1, 2])
    start_phase = rng.uniform(0, 2 * np.pi, (3, FRAMES)).astype(np.float32)
    phase_step = (2 * np.pi * np.array([-2000.0, 1237.0, 450.0]) / FS).astype(np.float32)
    code_start = rng.uniform(1023, 2046, (3, FRAMES)).astype(np.float32)
    code_step = np.full(3, 1.023e6 / FS, np.float32)
    t, t_ext = np.arange(N, dtype=np.float32), np.arange(-1, N + 1, dtype=np.float32)
    cpu = correlate_block(frames, start_phase, phase_step, code_start, code_step,
                          chip_table(prns), t, t_ext)
    gpu = GpuBlockCorrelator(prns, N, DEVICE).correlate(frames, channels, start_phase,
                                                         phase_step, code_start, code_step)
    for on_cpu, on_gpu in zip(cpu, gpu):
        assert on_gpu.dtype == np.complex64 and on_gpu.shape == (3, FRAMES)
        assert np.allclose(on_gpu, on_cpu, rtol=1e-4, atol=1e-2)
    # Only channel 1 (as when the others are not running).
    one = GpuBlockCorrelator(prns, N, DEVICE).correlate(
        frames, channels[1:2], start_phase[1:2], phase_step[1:2], code_start[1:2],
        code_step[1:2])
    assert np.allclose(one[1], cpu[1][1:2], rtol=1e-4, atol=1e-2)


@needs_gpu
def test_gpu_tracking_matches_cpu(signal):
    """A whole tracking run with the correlations on the GPU: lock at the same time, the
    same tracked Doppler (within 0.01 Hz) and the same data-bit signs."""
    on_cpu = Tracker([PRN], FS, N)
    on_gpu = Tracker([PRN], FS, N, gpu=GpuBlockCorrelator([PRN], N, DEVICE))
    cpu_results, gpu_results = run(on_cpu, signal[0]), run(on_gpu, signal[0])
    assert [r is None for r in gpu_results] == [r is None for r in cpu_results]
    assert abs(gpu_results[-1] - cpu_results[-1]) < 0.01
    assert abs(gpu_results[-1] - DOPPLER_HZ) < 1.0
    assert np.array_equal(np.sign(on_gpu.prompts[0].real), np.sign(on_cpu.prompts[0].real))


class BrokenGpu:
    """Stands in for a GPU that fails in the middle of a run."""
    def correlate(self, *arguments):
        raise RuntimeError("device lost")


def test_tracking_falls_back_to_cpu(signal, capsys):
    """If the GPU fails, tracking says so once and goes on with numpy, as if nothing had
    happened: the same results as a tracker that never had a GPU."""
    broken = Tracker([PRN], FS, N, gpu=BrokenGpu())
    plain = Tracker([PRN], FS, N)
    assert run(broken, signal[0]) == run(plain, signal[0])
    assert broken.gpu is None
    printed = capsys.readouterr().out
    assert printed.count("GPU failed (RuntimeError: device lost); continuing on the CPU") == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
