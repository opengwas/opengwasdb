"""`opengwasdb ld-panel-digest PATH --ancestry ANCESTRY` (ADR 0109 §12.6, #522).

It prints the digest a completion records as `provenance.completion.ld_panel_digest`, so
the registry can attest SOURCE's panel in `--source-record` (§3). The expected digest is
the one completion recorded for the same panel, never one this command computed.
"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from opengwasdb.cli.main import app


def _recorded(release: Path) -> dict[str, str]:
    completion: dict[str, str] = json.loads(
        (release / "manifest.json").read_text())["provenance"]["completion"]
    return completion


def test_it_prints_what_completion_recorded(splice_seed: Path) -> None:
    recorded = _recorded(splice_seed)
    panel = Path(recorded["ld_panel_path"])
    assert len(recorded["ld_panel_digest"]) == 64 and panel.is_dir()
    result = CliRunner().invoke(
        app, ["ld-panel-digest", str(panel), "--ancestry", recorded["ancestry"]]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == recorded["ld_panel_digest"] + "\n"


def test_a_panel_with_no_chromosomes_is_refused(splice_seed: Path) -> None:
    """A digest of no files would be a valid-looking digest of nothing."""
    panel = Path(_recorded(splice_seed)["ld_panel_path"])
    result = CliRunner().invoke(app, ["ld-panel-digest", str(panel), "--ancestry", "AFR"])
    assert result.exit_code != 0
    assert "No chromosome directories" in result.output
