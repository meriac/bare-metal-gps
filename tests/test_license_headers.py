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
# Tests: every source file carries the license header (config files do not).

"""gnss-acq is licensed under the Apache License 2.0 (LICENSE, NOTICE). Every source file
starts (after a shebang, if any) with the copyright and SPDX lines and the official
Apache 2.0 header, then two empty comment lines and one or two lines saying what the file
is about. Config files (*.conf) carry no license header: they are settings, and start
with their own comment."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COPYRIGHT = "Copyright 2026 Milosch Meriac <milosch@meriac.com>"
SPDX = "SPDX-License-Identifier: Apache-2.0"
# The Apache License 2.0 appendix boilerplate, word for word.
BOILERPLATE = [
    'Licensed under the Apache License, Version 2.0 (the "License");',
    "you may not use this file except in compliance with the License.",
    "You may obtain a copy of the License at",
    "",
    "    http://www.apache.org/licenses/LICENSE-2.0",
    "",
    "Unless required by applicable law or agreed to in writing, software",
    'distributed under the License is distributed on an "AS IS" BASIS,',
    "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
    "See the License for the specific language governing permissions and",
    "limitations under the License.",
]
PATTERNS = ("gnss-acq", "gnss_acq/*.py", "tests/*.py")
CONFIG_PATTERNS = ("*.conf", "recording/*.conf")


def source_files():
    return sorted(path for pattern in PATTERNS for path in ROOT.glob(pattern))


def test_license_files_exist():
    assert "Apache License" in (ROOT / "LICENSE").read_text()
    assert COPYRIGHT in (ROOT / "NOTICE").read_text()


@pytest.mark.parametrize("path", source_files(), ids=lambda path: str(path.relative_to(ROOT)))
def test_file_starts_with_the_license_header(path):
    lines = path.read_text().splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]                                   # header follows the shebang
    expected = ([f"# {COPYRIGHT}", f"# {SPDX}", "#"]
                + [f"# {line}".rstrip() for line in BOILERPLATE] + ["#", "#"])
    assert lines[:len(expected)] == expected
    explanation = []
    for line in lines[len(expected):]:
        if not line.startswith("#"):
            break
        explanation.append(line)
    assert 1 <= len(explanation) <= 2, "1 or 2 lines saying what the file is about"


def test_config_files_have_no_license_header():
    """Config files are settings, not source code: no copyright or license lines."""
    configs = sorted(path for pattern in CONFIG_PATTERNS for path in ROOT.glob(pattern))
    assert configs, "no config files found"
    for path in configs:
        text = path.read_text()
        assert "Copyright" not in text and "SPDX" not in text and "Licensed under" not in text, \
            f"{path.relative_to(ROOT)} carries a license header"


def test_tests_readme_lists_every_test():
    """tests/README.md documents the tests as a table. It must list every test function
    and name none that is gone, so the table cannot fall behind the tests."""
    existing = set()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        existing.update(re.findall(r"^def (test_\w+)\(", path.read_text(), re.MULTILINE))
    listed = set(re.findall(r"\| `(test_\w+)` \|", (ROOT / "tests" / "README.md").read_text()))
    assert listed == existing, (f"not in tests/README.md: {sorted(existing - listed)}; "
                                f"listed but gone: {sorted(listed - existing)}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
