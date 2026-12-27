"""Tests for the estimate-phenotype-sd command (issue #176).

Mirrors tests/test_assign_ancestry_cli.py's shape: a synthetic source with a
known true SD, driven through the real CLI, so the test proves the command's
whole path -- canonical manifest in, SourceReader resolution, source read,
estimate, shared-core-named TSV out -- rather than any one internal function.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cli_output import normalize_cli_output
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.model.enums import OriginalSdMethod
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY

_N_SITES = 200
_SAMPLE_SIZE = 20_000.0
_SD_TRUE = 2.5

_SSF_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
    "\tstandard_error\teffect_allele_frequency"
)


def _af_series() -> np.ndarray:
    """Frequencies spread across (0, 1) so ``2f(1-f)`` genuinely varies.

    A fixture with a narrow frequency range would let a broken estimator pass
    on a near-constant ``se`` scale, so the spread is asserted meaningful
    before any estimate is.
    """
    af = np.linspace(0.05, 0.95, _N_SITES)
    assert af.size >= 50, "fixture must have enough variants to estimate over"
    assert af.max() - af.min() > 0.5, "fixture frequencies must genuinely vary"
    return af


def _se_for(af: np.ndarray, sd_true: float = _SD_TRUE) -> np.ndarray:
    """`se` implied by the ADR-0029 model, the estimator's inverse."""
    return sd_true / np.sqrt(2.0 * af * (1.0 - af) * _SAMPLE_SIZE)


def _write_ssf(path: Path, af: np.ndarray, se: np.ndarray, *, with_af: bool = True) -> None:
    header = _SSF_HEADER if with_af else _SSF_HEADER.rsplit("\t", 1)[0]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(header + "\n")
        for i, (f, s) in enumerate(zip(af, se, strict=True)):
            cells = ["1", str(100_000 + i), "A", "G", "0.1", f"{float(s):.10g}"]
            if with_af:
                cells.append(f"{float(f):.10g}")
            fh.write("\t".join(cells) + "\n")


def _write_manifest(path: Path, rows: list[tuple[str, Path, str, str, str]]) -> None:
    """`(analysis_id, source_file, capability, sample_size, method)` rows."""
    header = [
        "analysis_id",
        "source_file",
        "source_reader_capability",
        "sample_size",
        "original_sd_method",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for analysis_id, source, capability, sample_size, method in rows:
            fh.write(
                "\t".join([analysis_id, str(source), capability, sample_size, method]) + "\n"
            )


def _standard_manifest(
    tmp_path: Path,
    *,
    sample_size: str,
    method: str,
    capability: str = GWAS_SSF_CAPABILITY,
) -> Path:
    """One SSF source carrying the true SD, plus a matching manifest."""
    af = _af_series()
    source = tmp_path / "study.tsv.gz"
    _write_ssf(source, af, _se_for(af))
    manifest = tmp_path / "analyses.tsv"
    _write_manifest(manifest, [("a1", source, capability, sample_size, method)])
    return manifest


def _read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:]]
    return header, rows


def _run(manifest: Path, out: Path, *extra: str) -> Any:
    return CliRunner().invoke(
        app, ["estimate-phenotype-sd", str(manifest), str(out), *extra]
    )


def test_unknown_capability_fails_naming_the_known_ones(tmp_path):
    """Issue #176 AC2: an unknown capability fails naming the registered set."""
    from opengwasdb.build.phenotype_sd_pipeline import read_sd_manifest

    manifest = _standard_manifest(
        tmp_path,
        sample_size="20000",
        method="estimated_from_source_maf",
        capability="opengwasdb.some-future-format",
    )

    with pytest.raises(ValueError, match=r"known: .*opengwasdb\.gwas-vcf"):
        read_sd_manifest(manifest)
    with pytest.raises(ValueError, match="opengwasdb.some-future-format"):
        read_sd_manifest(manifest)


@pytest.mark.parametrize("sample_size", [""])
def test_missing_or_unusable_sample_size_reports_unavailable(tmp_path, sample_size):
    """Issue #176 AC4: no usable N is `unavailable`, never a fabricated SD."""
    manifest = _standard_manifest(
        tmp_path, sample_size=sample_size, method="estimated_from_source_maf"
    )
    out = tmp_path / "sd.tsv"

    result = _run(manifest, out)
    assert result.exit_code == 0, result.output

    _header, rows = _read_tsv(out)
    assert rows[0]["original_sd_method"] == "unavailable"
    assert rows[0]["original_sd"] == ""
    assert rows[0]["original_sd_dispersion"] == ""
    assert rows[0]["notes"], "an unavailable estimate must say why"


def test_reference_af_source_recovers_known_sd(tmp_path):
    """Issue #176: `--af-source reference` substitutes reference frequencies.

    The source carries no frequency column at all; the estimator must take AF
    from the reference table keyed by canonical ALID.
    """
    af = _af_series()
    source = tmp_path / "no_af.tsv.gz"
    _write_ssf(source, af, _se_for(af), with_af=False)

    reference = tmp_path / "ref.tsv"
    with open(reference, "w", encoding="utf-8") as fh:
        fh.write("alid\teaf\n")
        for i, f in enumerate(af):
            fh.write(f"1:{100_000 + i}:A:G\t{float(f):.10g}\n")

    manifest = tmp_path / "analyses.tsv"
    _write_manifest(
        manifest,
        [("a1", source, GWAS_SSF_CAPABILITY, "20000", "estimated_from_reference_maf")],
    )
    out = tmp_path / "sd.tsv"

    result = _run(
        manifest, out, "--af-source", "reference", "--af-reference", str(reference)
    )
    assert result.exit_code == 0, result.output

    _header, rows = _read_tsv(out)
    assert rows[0]["original_sd_method"] == "estimated_from_reference_maf"
    assert float(rows[0]["original_sd"]) == pytest.approx(_SD_TRUE, rel=1e-6)


def _with_eaf_source(manifest: Path, value: str) -> Path:
    """`manifest` with an `eaf_source` column holding `value` on its one row."""
    header, row = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text(f"{header}\teaf_source\n{row}\t{value}\n", encoding="utf-8")
    return manifest


@pytest.mark.parametrize("with_reference", [True, False], ids=["reference", "no_reference"])
def test_panel_frequencies_estimate_the_sd_from_the_files_own_frequencies(
    tmp_path, with_reference
):
    """A file whose frequencies are the LD panel's holds the frequencies of the population
    the estimate wants, by variant: they are used, not a reference looked up by ALID,
    and the tier is `estimated_from_reference_maf` (ADR 0123)."""
    manifest = _standard_manifest(
        tmp_path, sample_size="20000", method="estimated_from_reference_maf")
    other = np.clip(_af_series() * 0.5 + 0.2, 0.01, 0.99)
    reference = tmp_path / "ref.tsv"
    reference.write_text("alid\teaf\n" + "".join(
        f"1:{100_000 + i}:A:G\t{float(f):.10g}\n" for i, f in enumerate(other)),
        encoding="utf-8")
    control = tmp_path / "control.tsv"
    assert _run(manifest, control, "--af-source", "reference",
                "--af-reference", str(reference)).exit_code == 0
    assert float(_read_tsv(control)[1][0]["original_sd"]) == pytest.approx(
        2.711840779, rel=1e-6), "fixture: the reference's frequencies give another SD"
    _with_eaf_source(manifest, "reference_panel")
    extra = ("--af-source", "reference", "--af-reference", str(reference)) if (
        with_reference) else ()
    out = tmp_path / "sd.tsv"

    result = _run(manifest, out, *extra)

    assert result.exit_code == 0, result.output
    _header, rows = _read_tsv(out)
    assert rows[0]["original_sd_method"] == "estimated_from_reference_maf"
    assert float(rows[0]["original_sd"]) == pytest.approx(_SD_TRUE, rel=1e-6)


def test_panel_frequencies_refuse_a_source_maf_estimate(tmp_path):
    """An SD from the LD panel's frequencies is not the source's MAF tier (ADR 0123)."""
    from opengwasdb.build.phenotype_sd_pipeline import read_sd_manifest

    manifest = _with_eaf_source(_standard_manifest(
        tmp_path, sample_size="20000", method="estimated_from_source_maf"),
        "reference_panel")

    with pytest.raises(ValueError, match="'a1'.*reference_panel.*estimated_from_reference_maf"):
        read_sd_manifest(manifest)


def test_af_source_must_match_the_requested_tier(tmp_path):
    """Issue #176: reference AF must not be labelled with a source-MAF tier."""
    from opengwasdb.build.phenotype_sd_pipeline import (
        AfSource,
        SdManifestRow,
        estimate_manifest_phenotype_sd,
    )

    row = SdManifestRow(
        analysis_id="a1",
        source_file=tmp_path / "study.tsv.gz",
        source_reader_capability=GWAS_SSF_CAPABILITY,
        sample_size=20_000.0,
        method=OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
    )
    with pytest.raises(ValueError, match="needs --af-source source"):
        estimate_manifest_phenotype_sd(
            [row], af_source=AfSource.reference, af_reference={"1:1:A:G": 0.2}
        )


def test_reference_af_source_requires_a_reference(tmp_path):
    """Issue #176: `--af-source reference` without a table fails at parse time."""
    manifest = _standard_manifest(
        tmp_path, sample_size="20000", method="estimated_from_reference_maf"
    )
    result = _run(manifest, tmp_path / "sd.tsv", "--af-source", "reference")
    assert result.exit_code != 0
    clean = normalize_cli_output(result.output)
    assert "--af-source reference requires --af-reference" in clean


def test_malformed_sample_size_fails_loudly_naming_analysis(tmp_path):
    """Issue #176: a non-numeric N is a manifest defect, not a missing value."""
    from opengwasdb.build.phenotype_sd_pipeline import read_sd_manifest

    manifest = _standard_manifest(
        tmp_path, sample_size="31,684", method="estimated_from_source_maf"
    )
    with pytest.raises(ValueError, match=r"analysis 'a1' has invalid sample_size '31,684'"):
        read_sd_manifest(manifest)


def test_duplicate_analysis_id_fails_loudly_naming_the_id(tmp_path):
    """Issue #176: a repeated analysis_id is refused, never silently merged.

    `analysis_id` keys the output, so two rows for one Analysis would make the
    output ambiguous. The failure names the repeated ID.
    """
    from opengwasdb.build.phenotype_sd_pipeline import read_sd_manifest

    source = tmp_path / "study.tsv.gz"
    _write_ssf(source, _af_series(), _se_for(_af_series()))
    manifest = tmp_path / "duplicate_manifest.tsv"
    _write_manifest(
        manifest,
        [
            ("a1", source, GWAS_SSF_CAPABILITY, "20000", "estimated_from_source_maf"),
            ("a1", source, GWAS_SSF_CAPABILITY, "20000", "estimated_from_source_maf"),
        ],
    )
    with pytest.raises(ValueError, match=r"duplicate analysis_id: 'a1'"):
        read_sd_manifest(manifest)


def test_a_row_with_no_effect_is_not_evidence_for_any_tier():
    """A reader yields a row with no effect (a NaN z) for Association Admission
    to drop; its SE and frequency are not an association's, so no tier reads
    them."""
    import math

    from opengwasdb.build.phenotype_sd_pipeline import _gather_evidence
    from opengwasdb.model.enums import StoredEffectScale
    from opengwasdb.readers.fake import FakeReader
    from opengwasdb.readers.interface import ReaderAssociation

    reader = FakeReader(
        associations=[
            ReaderAssociation(
                "1", 100, "A", "G", 2.0, 0.1, StoredEffectScale.SD, eaf=0.3,
            ),
            ReaderAssociation(
                "1", 200, "A", "G", math.nan, 0.2, StoredEffectScale.SD, eaf=0.4,
            ),
        ]
    )

    se, af, _ = _gather_evidence(reader, OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF, None)
    assert se is not None and af is not None
    assert se.tolist() == [0.1] and af.tolist() == [0.3]
    _, _, beta = _gather_evidence(reader, OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION, None)
    assert beta is not None and beta.tolist() == pytest.approx([0.2])
