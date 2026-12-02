"""Unit tests for the BESD ESI/EPI index readers (issue #130 fix lane).

read_esi/read_epi used to share no code and silently `continue` past any
non-comment row they could not parse, so a row with too few columns, a
malformed bp, or an unparsable frequency disappeared without a trace — and
because row_idx is assigned by enumeration, every *later* row silently
shifted against the `.besd` association file. This file pins the loud
behaviour: comments and blanks stay skippable, everything else either parses
or raises a BESDMetadataError that names the file and the physical line.
"""

import pytest

from opengwasdb.layouts.ragged.besd_reader import (
    BESDMetadataError,
    read_epi,
    read_esi,
)

# ── Happy paths ──────────────────────────────────────────────────────────────


def test_read_epi_parses_rows_and_numbers_probes(tmp_path):
    p = tmp_path / "s.epi"
    p.write_text(
        "# probe index\n"
        "1\tENSG00000000001\t0\t1050000\tGENE1\t+\n"
        "\n"
        "1\tENSG00000000002\t0\t1150000\tGENE2\t-\n"
    )
    probes = read_epi(p)
    assert [pr.probe_id for pr in probes] == ["ENSG00000000001", "ENSG00000000002"]
    assert [pr.row_idx for pr in probes] == [0, 1]
    assert probes[1].probe_bp == 1150000
    assert probes[1].gene == "GENE2" and probes[1].orientation == "-"


# ── Fail loudly: file and line context ──────────────────────────────────────


def test_read_esi_rejects_malformed_bp_naming_file_line_and_value(tmp_path):
    p = tmp_path / "s.esi"
    p.write_text(
        "1\trs1\t0\t100\tA\tG\t0.1\n"
        "1\trs2\t0\tnope\tA\tG\t0.2\n"
    )
    with pytest.raises(BESDMetadataError) as excinfo:
        read_esi(p)
    msg = str(excinfo.value)
    assert "s.esi" in msg and ":2" in msg and "nope" in msg


def test_read_esi_rejects_malformed_frequency_but_accepts_na(tmp_path):
    p = tmp_path / "s.esi"
    p.write_text(
        "1\trs1\t0\t100\tA\tG\tNA\n"
        "1\trs2\t0\t200\tC\tT\t0.3\n"
        "1\trs3\t0\t300\tG\tA\tbanana\n"
    )
    with pytest.raises(BESDMetadataError) as excinfo:
        read_esi(p)
    msg = str(excinfo.value)
    assert "s.esi" in msg and ":3" in msg and "banana" in msg


def test_read_epi_rejects_malformed_probe_bp(tmp_path):
    p = tmp_path / "s.epi"
    p.write_text("1\tENSG00000000001\t0\tbp_not_int\tGENE1\t+\n")
    with pytest.raises(BESDMetadataError) as excinfo:
        read_epi(p)
    msg = str(excinfo.value)
    assert "s.epi" in msg and ":1" in msg and "bp_not_int" in msg


# ── Callers surface the failure ─────────────────────────────────────────────

def test_build_ragged_from_besd_surfaces_malformed_esi(tmp_path):
    """build_ragged_from_besd must not swallow the metadata error."""
    from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd

    (tmp_path / "bad.esi").write_text(
        "1\trs1\t0\t100\tA\tG\t0.1\n"
        "1\trs2\t0\t200\tA\n"
    )
    (tmp_path / "bad.epi").write_text("# no probes\n")
    with pytest.raises(BESDMetadataError) as excinfo:
        build_ragged_from_besd(
            tmp_path / "bad", tmp_path / "out.opengwasdb", store_id="s", release_id="r",
            association_coverage="cis_and_signals",
        )
    msg = str(excinfo.value)
    assert "bad.esi" in msg and ":2" in msg
