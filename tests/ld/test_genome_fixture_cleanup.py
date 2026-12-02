"""The Byte Genome fixture modules remove their directory when the process exits.

Each makes a directory under the system temp directory on import, and every pytest worker
imports them. Left behind, a Test Panel genome is up to 1.6 GB, one per worker per run: a
shared node's temp directory filled with hundreds of them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).parent


@pytest.mark.parametrize("module", ["panel_genome", "fasta_genome"])
def test_genome_directory_is_removed_at_exit(module: str, tmp_path: Path) -> None:
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(_HERE)!r})\n"
        f"import {module}\n"
        f"({module}._DIRECTORY / 'genome.bytes').write_bytes(b'N')\n"
        f"print({module}._DIRECTORY)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "TMPDIR": str(tmp_path)},
    )
    directory = Path(done.stdout.strip())

    # Made where the test pointed TMPDIR, so its absence below is the module's doing.
    assert directory.parent == tmp_path
    assert not directory.exists(), f"{module} left {directory} behind"
