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
# The gnss_acq package: GPS L1 C/A acquisition step by step, one module per concept.

"""gnss_acq - a teaching implementation of GPS L1 C/A signal acquisition.

Module overview (in signal-flow order):
    config.py          read gnss_acq.conf
    iq_file.py         read the RTL-SDR recording as complex IQ samples
    gps_ca_code.py     generate the PRN codes the satellites transmit
    doppler_mixer.py   downmix the signal for every candidate Doppler shift
    correlator.py      FFT correlation -> frames -> superframes, peak detection (CPU)
    bitmap.py          one annotated picture per superframe (BMP file and/or window)

Optional, each falls back cleanly when its library or hardware is missing:
    correlator_gpu.py  the same correlation and peak search on a GPU (PyTorch)
    bitmap_gpu.py      the same picture painted on the GPU
    live_view.py       a window that shows the newest picture while the run goes on
    iq_live.py         samples live from an RTL-SDR stick (through rtl_tcp) instead of
                       a recording
"""
