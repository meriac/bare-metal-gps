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
# Tests: the GPU path gives the same results and pictures as the CPU path.

"""The GPU correlator must give the same answers as the numpy/scipy CPU version.

The comparison tests run only when detect_gpu() finds a usable GPU (PyTorch with CUDA or
MPS); otherwise they are skipped. The fallback tests run everywhere.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_acq import correlator_gpu  # noqa: E402
from gnss_acq.bitmap import DATA_LEVELS, Receiver, SuperframeImage  # noqa: E402
from gnss_acq.config import ALL_GPS_PRNS  # noqa: E402
from gnss_acq.correlator import Correlator, search_all_prns  # noqa: E402
from gnss_acq.doppler_mixer import DopplerMixer  # noqa: E402
from gnss_acq.gps_ca_code import CHIP_RATE_HZ  # noqa: E402
from gnss_acq.bitmap_gpu import GpuSuperframeImage  # noqa: E402
from gnss_acq.correlator_gpu import GpuCorrelator, detect_gpu, torch  # noqa: E402
from gnss_acq.navigation import Preamble  # noqa: E402
from test_correlator import FS, N, TRUE_DOPPLER_HZ, TRUE_PRN, synthetic_block  # noqa: E402

DEVICE, _ = detect_gpu()
needs_gpu = pytest.mark.skipif(DEVICE is None, reason="no GPU found by detect_gpu()")


@pytest.fixture(scope="module")
def both():
    mixer = DopplerMixer(-6000, 6000, 50, FS, N)
    return Correlator(mixer, [7, 8], FS, N), GpuCorrelator(mixer, [7, 8], FS, N, DEVICE)


@needs_gpu
def test_gpu_superframes_match_cpu(both):
    cpu, gpu = both
    block = synthetic_block()
    expected, got = cpu.superframes(block), gpu.superframes(block)
    for prn in (7, 8):
        assert got[prn].dtype == np.float32                     # single precision on the GPU too
        assert got[prn].shape == expected[prn].shape
        assert np.max(np.abs(got[prn] - expected[prn])) <= 1e-5 * expected[prn].max()


@needs_gpu
def test_gpu_peaks_match_cpu(both):
    cpu, gpu = both
    for seed in range(1, 4):
        block = synthetic_block(seed=seed)
        _, expected = cpu.acquire(block, threshold=2.5)
        superframes, got = gpu.acquire(block, threshold=2.5, keep_superframes=False)
        assert superframes is None
        for prn in (7, 8):
            assert (got[prn].bin_index, got[prn].sample_index, got[prn].detected) == \
                   (expected[prn].bin_index, expected[prn].sample_index, expected[prn].detected)
            assert got[prn].doppler_hz == expected[prn].doppler_hz
            assert got[prn].code_phase_chips == expected[prn].code_phase_chips
            assert abs(got[prn].metric - expected[prn].metric) <= 1e-5 * expected[prn].metric
            assert abs(got[prn].snr_db - expected[prn].snr_db) <= 1e-4
    assert abs(got[TRUE_PRN].doppler_hz - TRUE_DOPPLER_HZ) <= 50


@needs_gpu
@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("normalize_per_prn", [False, True])
def test_gpu_picture_is_identical_to_cpu_picture(both, tmp_path, logarithmic,
                                                 normalize_per_prn):
    """Same superframes and peaks in -> the same picture out: stripes, grid, SNR bars and
    values, red markers, with one colour scale for all PRNs and with one per PRN. Linear:
    byte-identical. Logarithmic: the GPU's log10 differs from numpy's in the last bit,
    which moves a handful of pixels by one colour level."""
    cpu, _ = both
    _, peaks = cpu.acquire(synthetic_block(), threshold=2.5)
    superframes = cpu.superframes(synthetic_block())
    image = SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ,
                            logarithmic=logarithmic, normalize_per_prn=normalize_per_prn)
    image.save(superframes, tmp_path / "cpu.bmp", peaks)
    on_gpu = torch.from_numpy(np.stack([superframes[7], superframes[8]])).to(DEVICE)
    GpuSuperframeImage(image, DEVICE).save(on_gpu, tmp_path / "gpu.bmp", peaks)
    if not logarithmic:
        assert (tmp_path / "gpu.bmp").read_bytes() == (tmp_path / "cpu.bmp").read_bytes()
    else:
        difference = (np.asarray(Image.open(tmp_path / "gpu.bmp")).astype(int)
                      - np.asarray(Image.open(tmp_path / "cpu.bmp")))
        assert np.abs(difference).max() <= 1
        assert np.count_nonzero(difference) <= 1e-4 * difference.size
    assert peaks[TRUE_PRN].detected                     # the picture has a red marker


@needs_gpu
def test_gpu_two_channel_picture_matches_cpu(both, tmp_path):
    """Two channels (channel 1 green, channel 2 magenta): the GPU paints the same picture,
    byte for byte."""
    cpu, _ = both
    skies = [cpu.acquire(synthetic_block(seed=seed), threshold=2.5) for seed in (1, 2)]
    image = SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ,
                            normalize_per_prn=True, n_receivers=2)
    image.write_bmp(image.render([Receiver(*sky) for sky in skies]), tmp_path / "cpu.bmp")
    gpu = GpuSuperframeImage(image, DEVICE)
    on_gpu = [Receiver(torch.from_numpy(np.stack([superframes[7], superframes[8]])).to(DEVICE),
                       peaks) for superframes, peaks in skies]
    gpu.write_bmp(gpu.render(on_gpu), tmp_path / "gpu.bmp")
    assert (tmp_path / "gpu.bmp").read_bytes() == (tmp_path / "cpu.bmp").read_bytes()


@needs_gpu
@pytest.mark.parametrize("normalize_per_prn", [False, True])
def test_gpu_max_hold_matches_cpu(both, normalize_per_prn):
    """The max-hold of the colour scale (max_hold_s) gives the same pictures on the GPU: a
    weaker superframe within one second is painted on the held scale, a later one on its
    own scale again."""
    cpu, _ = both
    superframes, peaks = cpu.acquire(synthetic_block(), threshold=2.5)
    # Each picture object keeps its own history of the scale: one for the CPU, one for
    # the GPU.
    image, for_gpu = (SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ,
                                      normalize_per_prn=normalize_per_prn, max_hold_s=1.0)
                      for _ in range(2))
    gpu_image = GpuSuperframeImage(for_gpu, DEVICE)
    stripes = (slice(image.stripe_y[0], image.stripe_y[0] + image.n_bins),
               slice(image.data_x, image.data_x + N))
    brightest = []
    for time_s, factor in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.5)]:
        weaker = {prn: superframe * np.float32(factor)
                  for prn, superframe in superframes.items()}
        on_gpu = torch.from_numpy(np.stack([weaker[7], weaker[8]])).to(DEVICE)
        expected = image.render([Receiver(weaker, peaks)], time_s)
        assert np.array_equal(gpu_image.render([Receiver(on_gpu, peaks)], time_s).cpu().numpy(),
                              expected)
        data = expected[stripes]
        brightest.append(int(data[data < DATA_LEVELS].max()))       # PRN 7, without the grid
    assert brightest == [DATA_LEVELS - 1, round((DATA_LEVELS - 1) / 2), DATA_LEVELS - 1]


@needs_gpu
def test_gpu_render_and_bgra_match_cpu(both):
    """render() / to_bgra() for the live view: same picture and pixels as on the CPU."""
    cpu, _ = both
    superframes, peaks = cpu.acquire(synthetic_block(), threshold=2.5)
    image = SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ)
    gpu_image = GpuSuperframeImage(image, DEVICE)
    on_gpu = torch.from_numpy(np.stack([superframes[7], superframes[8]])).to(DEVICE)
    canvas = gpu_image.render([Receiver(on_gpu, peaks)])
    assert np.array_equal(canvas.cpu().numpy(), image.render([Receiver(superframes, peaks)]))
    bgra = gpu_image.to_bgra(canvas)
    assert bgra.dtype == np.uint32 and bgra.shape == image.shape
    assert np.array_equal(bgra, image.to_bgra(image.render([Receiver(superframes, peaks)])))


@needs_gpu
def test_gpu_time_stamp_matches_cpu(both):
    """The time stamp (drawn by Pillow on the CPU, pasted on the GPU) gives the same
    picture as on the CPU."""
    cpu, _ = both
    superframes, peaks = cpu.acquire(synthetic_block(), threshold=2.5)
    image = SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ)
    on_gpu = torch.from_numpy(np.stack([superframes[7], superframes[8]])).to(DEVICE)
    text = "2026-11-20\n14:34:30.25 UTC"
    canvas = GpuSuperframeImage(image, DEVICE).render([Receiver(on_gpu, peaks)],
                                                       clock_text=text)
    assert np.array_equal(canvas.cpu().numpy(),
                          image.render([Receiver(superframes, peaks)], clock_text=text))


@needs_gpu
def test_gpu_iq_windows_match_cpu(both):
    """The IQ windows and data-bit sweeps with their preamble backdrops (drawn on the CPU
    from the tracking channels' prompts) end up in the GPU picture exactly as in the CPU
    picture."""
    cpu, _ = both
    superframes, peaks = cpu.acquire(synthetic_block(), threshold=2.5)
    image = SuperframeImage([7, 8], cpu.mixer.doppler_hz, N, FS / CHIP_RATE_HZ)
    gpu_image = GpuSuperframeImage(image, DEVICE)
    rng = np.random.default_rng(5)
    values = np.zeros((2, 6000), np.complex64)                    # stripe order: 7, 8
    values[0] = rng.choice([-50.0, 50.0], 6000) + rng.standard_normal(6000)
    valid = np.zeros((2, 6000), bool)
    valid[0, :3800] = True                                        # PRN 8: not tracked
    history = (values, valid, 3800)
    preambles = [[Preamble(start_ms=1000, subframe_id=1, tow=5)], []]
    on_gpu = torch.from_numpy(np.stack([superframes[7], superframes[8]])).to(DEVICE)
    canvas = gpu_image.render([Receiver(on_gpu, peaks, history)], preambles=preambles)
    assert np.array_equal(canvas.cpu().numpy(),
                          image.render([Receiver(superframes, peaks, history)],
                                       preambles=preambles))


@needs_gpu
def test_gpu_acquire_keeps_superframes_on_the_gpu(both):
    _, gpu = both
    superframes, _ = gpu.acquire(synthetic_block(), threshold=2.5)
    assert superframes.device.type == DEVICE and tuple(superframes.shape) == (2, 241, N)
    assert superframes.dtype == torch.float32


@needs_gpu
def test_gpu_search_all_prns():
    mixer = DopplerMixer(-2000, 2000, 100, FS, N)
    results = search_all_prns(synthetic_block(frames=100),
                              GpuCorrelator(mixer, ALL_GPS_PRNS, FS, N, DEVICE))
    assert [prn for prn, _, _ in results] == list(range(1, 33))
    assert [prn for prn, snr, _ in results if snr >= 6.0] == [TRUE_PRN]


def test_cpu_forced_by_environment(monkeypatch):
    monkeypatch.setenv("GNSS_ACQ_DEVICE", "cpu")
    device, explanation = detect_gpu()
    assert device is None and "GNSS_ACQ_DEVICE=cpu" in explanation


def test_falls_back_without_pytorch(monkeypatch):
    """No PyTorch (not installed or broken): numpy/scipy on the CPU, with the reason."""
    monkeypatch.delenv("GNSS_ACQ_DEVICE", raising=False)
    monkeypatch.setattr(correlator_gpu, "torch", None)
    monkeypatch.setattr(correlator_gpu, "TORCH_IMPORT_ERROR", "ModuleNotFoundError: torch",
                        raising=False)
    device, explanation = detect_gpu()
    assert device is None and "PyTorch not available" in explanation


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
