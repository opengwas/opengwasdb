"""The EAF survey phase profile records what it measured, and only that (#310)."""

from __future__ import annotations

import json
from pathlib import Path

from eaf_fixtures import dense_manifest, frequencies, write_ssf

from benchmarks.profile_eaf_survey_phase import main


def _manifest(tmp_path: Path, n: int) -> Path:
    freqs = frequencies(seed=3)
    sources = {
        f"A{i}": write_ssf(tmp_path / f"a{i}.tsv.gz", freqs, flipped=False, seed=i + 1)
        for i in range(n)
    }
    return dense_manifest(tmp_path / "manifest.tsv", sources)


def _run(tmp_path: Path, manifest: Path, stride: int, work: str = "work") -> dict:
    output = tmp_path / "artifact.json"
    main(
        [
            str(manifest),
            "--stride", str(stride),
            "--work", str(tmp_path / work),
            "--n-workers", "2",
            "--source-reader-capability", "opengwasdb.gwas-ssf",
            "--output", str(output),
        ]
    )
    return json.loads(output.read_text())


def test_the_profile_stops_after_the_phase_and_records_each_part(tmp_path) -> None:
    artifact = _run(tmp_path, _manifest(tmp_path, 4), stride=2)

    assert artifact["n_analyses_in_manifest"] == 4
    assert artifact["n_analyses_profiled"] == 2
    assert artifact["scale_to_manifest"] == 2.0
    assert set(artifact["phases"]) >= {
        "EAF site hashes",
        "EAF survey",
        "EAF orientation verification",
        "EAF survey and orientation verification",
    }
    assert isinstance(artifact["worktree_clean"], bool)
    assert artifact["nproc"] >= 1
    # Nothing after the survey ran: the build never reached the encoding plan.
    assert not (tmp_path / "work" / "store.opengwasdb").exists()
    assert len(artifact["column_split"]) == 2


