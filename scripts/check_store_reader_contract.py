"""`pixi run -e dev contract-check`: the Store Reader contract bundles are current (#474, #576).

Two checks too slow for every test run (`CONTRIBUTING.md`, Test tiers):

1. **Regeneration.** `tests/store_reader_contract/generate.py` writes both bundles into a
   temporary directory, and `git diff --no-index --exit-code` compares each one's
   `releases`, `expected` and `VERSION` with the committed ones: the 0.3.0 bundle's, and
   the 0.4.0 bundle's in `0.4.0/`, with its `genome` and `ld`. A difference means a
   builder, a planting, an input or an answer changed without the bundle: regenerate and
   commit it.
2. **Format parity, all eleven 0.3.0 releases.** `tests/test_store_reader_contract_parity.py`
   runs none of them in a test run; this runs them
   (`STORE_READER_CONTRACT_PARITY=rest`). No 0.4.0 release has a parity case: no rewrite
   writes 0.4.0.

Exits non-zero, naming the check, if either fails.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "tests" / "store_reader_contract"
#: What the generator writes, by path in the bundle: each bundle's three, and the 0.4.0
#: bundle's Byte Genome and LD resources; its `README.md` is not generated.
GENERATED = (
    *(
        f"{bundle}{name}"
        for bundle in ("", "0.4.0/")
        for name in ("releases", "expected", "VERSION")
    ),
    "0.4.0/genome",
    "0.4.0/ld",
)


def regenerated_matches(scratch: Path) -> bool:
    """Whether a fresh run of the generator writes the committed bundles, byte for byte."""
    subprocess.run(
        [sys.executable, str(BUNDLE / "generate.py"), str(scratch)],
        check=True, stdout=subprocess.DEVNULL,
    )
    same = True
    for name in GENERATED:
        diff = subprocess.run(
            ["git", "diff", "--no-index", "--exit-code", "--stat", str(BUNDLE / name),
             str(scratch / name)],
            cwd=ROOT,
        )
        same = same and diff.returncode == 0
    return same


def parity_passes() -> bool:
    """Whether the parity cases `pixi run -e dev test` leaves out pass."""
    environment = {**os.environ, "STORE_READER_CONTRACT_PARITY": "rest"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_store_reader_contract_parity.py",
         "-n", "6", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT, env=environment,
    )
    return run.returncode == 0


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        regenerated = regenerated_matches(Path(scratch))
    print("regeneration:", "the committed bundles" if regenerated else "DIFFERS (above)")
    parity = parity_passes()
    print("parity, all eleven releases:", "passed" if parity else "FAILED")
    return 0 if regenerated and parity else 1


if __name__ == "__main__":
    sys.exit(main())
