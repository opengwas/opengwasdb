"""The committed Genotype Store, placed where a test can open it (opengwas/ogquery#11).

`data/test-panel/genotype-store/` is the Test Panel's Genotype Store, the bytes ogquery's own tests
read (`data/test-panel/genotype-store.SOURCE`). It pins the pgen, psam and pvar beside it. `place`
copies the store and its inputs (all five a build read) into a tree; a test opens that copy and
never the committed files. A build test that needs a store built from scratch uses the
session-built `genotype_store` fixture instead.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST_PANEL = HERE / "data" / "test-panel"
COMMITTED = TEST_PANEL / "genotype-store"
#: What the store pins, beside it (`../panel.*`), and what a build of it reads besides.
PINNED = ("panel.pgen", "panel.psam", "panel.pvar")
BUILT_FROM = (*PINNED, "panel.keep", "pcs.eigenvec")


def place(tree: Path) -> Path:
    """A copy of the committed store under `tree`, beside its pinned inputs; the path of the
    copy."""
    store = tree / COMMITTED.name
    shutil.copytree(COMMITTED, store)
    for (
        name
    ) in BUILT_FROM:  # a read opens the pins; validation also checks the PC File and keep list
        shutil.copy2(TEST_PANEL / name, tree / name)
    return store
