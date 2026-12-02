"""What every layout's completion must do about the LD panel it reads (#327), stated once.

Each layout's test module supplies three callables over its own fixtures and calls the
checks below: ``complete(dst, panel, name=None)`` runs a completion and returns its Store;
``interrupt(dst, panel, after_a_block=False, name=None)`` runs one that dies in its first
block and returns its checkpoint directory; ``resume(checkpoint_dir)`` resumes it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from ld_blocks import add_a_table_with_no_matrix, change_a_block, regenerated_panel

from opengwasdb.completion.checkpoint import checkpoint_dir_for
from opengwasdb.completion.ld_panel import panel_digest
from opengwasdb.store.open import open_store


def interrupting(complete: Callable[..., Path], layout, monkeypatch) -> Callable[..., Path]:
    """An ``interrupt`` for a layout's `complete` module: its first block raises, or, with
    ``after_a_block``, raises once that block has run and left its checkpoint."""
    run_block = layout._run_block

    def interrupt(dst: Path, panel, after_a_block: bool = False, name=None) -> Path:
        def crash(task):
            if after_a_block:
                run_block(task)
            raise RuntimeError("simulated crash")

        monkeypatch.setattr(layout, "_run_block", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            complete(dst, panel, name)
        monkeypatch.undo()
        return checkpoint_dir_for(dst)

    return interrupt


def check_a_resume_against_an_edited_table_with_no_matrix_refuses(
    interrupt: Callable[..., Path], resume: Callable[[Path], object], tmp_path: Path,
    ld_panel: Path,
) -> None:
    """The EAF reader opens every table in a chromosome directory, matrix or not, and what
    it reads becomes the Store's `eaf_reference`: editing one is a different panel."""
    orphan = add_a_table_with_no_matrix(ld_panel)
    checkpoint_dir = interrupt(tmp_path / "a.opengwasdb", ld_panel)
    orphan.write_text(orphan.read_text().replace("\t0.", "\t0.1", 1))
    with pytest.raises(ValueError, match="digest"):
        resume(checkpoint_dir)


