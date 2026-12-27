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
# Tests: the C/A codes against IS-GPS-200 and the Gold-code correlation properties.

"""Check the C/A code generator against IS-GPS-200 and the Gold code properties."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnss_acq.gps_ca_code import CODE_LENGTH, gps_ca_chips, sample_code  # noqa: E402

# IS-GPS-200 Table 3-Ia, column "First 10 Chips C/A" (octal, logic levels).
FIRST_10_CHIPS_OCTAL = {1: 0o1440, 2: 0o1620, 3: 0o1710, 4: 0o1744, 5: 0o1133,
                        6: 0o1455, 7: 0o1131, 8: 0o1454, 9: 0o1626, 10: 0o1504}


@pytest.mark.parametrize("prn, expected", FIRST_10_CHIPS_OCTAL.items())
def test_first_ten_chips_match_standard(prn, expected):
    chips = gps_ca_chips(prn)
    logic = (chips[:10] < 0).astype(int)                 # -1 -> logic 1, +1 -> logic 0
    assert int("".join(map(str, logic)), 2) == expected


def test_code_is_1023_chips_of_plus_minus_one():
    chips = gps_ca_chips(1)
    assert chips.shape == (CODE_LENGTH,)
    assert set(np.unique(chips)) == {-1, 1}


def test_gold_code_correlation_values():
    """Circular auto- and cross-correlations of Gold codes only take the values
    1023 (aligned), and -65, -1, 63 everywhere else."""
    a = gps_ca_chips(7).astype(float)
    b = gps_ca_chips(8).astype(float)
    auto = np.real(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(a)))).round()
    cross = np.real(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))).round()
    assert auto[0] == 1023
    assert set(auto[1:]) <= {-65, -1, 63}
    assert set(cross) <= {-65, -1, 63}


def test_sampled_replica_has_one_code_period():
    replica = sample_code(gps_ca_chips(1), 2.048e6, 2048)
    assert replica.dtype == np.complex64
    assert replica.shape == (2048,)
    # 2048 samples / 1023 chips = ~2.002 samples per chip; the first chip covers samples
    # 0..2 (sample 2 starts at 2 * 1023 / 2048 = 0.999 chips)
    assert np.all(replica[:3] == replica[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
