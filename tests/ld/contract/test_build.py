"""ogld#5's contract: the builder, on the Test Panel, against the independent reference r.

The Test Panel's `reference_r(k)` is a short numpy computation in lane 2d's script, checked
against plink2's `--r-unphased` at k = 0 by tests/ld/test_testdata.py. The builder must match it
within the quantisation step: in the Near Band pair by pair, and in which pairs beyond 3 Mb
it keeps, except where a pair's code lies on the far code floor's rounding edge.

The builder also refuses an input with a missing call, and its PC Check (the owner's
local-PC rule, `docs/spec/build-inputs.md` §8) drops a Local PC, keeps a PC with a strong
window that the rest of the genome also explains, and uses the first up to 10 PCs kept,
refusing with fewer than 5 (owner, 7 November 2026; ADR 0088). The hand-built PCs use the
Test Panel's 771 samples: the ratio cannot drop any PC below about 100.

Every test calls `opengwasdb.ld.build` before it reads the Test Panel: a build is given `PANEL`'s
paths, which need no loader, and each k is built once per worker (`built`), as is the one
build from a PC File with a Local PC (`with_a_local_pc`) that two tests read. The tests that
make their own pgen or PC File read and write pgen with pgenlib, which ogld#5 adds, after
that first build.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from functools import cache
from pathlib import Path
from typing import Any

import build_fixtures
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import support
from support import (
    PANEL,
    check_panel_paths,
    cpras,
    panel_data,
    passing_rows,
    reference,
    reference_matrix,
)

import opengwasdb.ld
from opengwasdb.ld import cli
from opengwasdb.ld.format import t_far

PANEL_ID = "test-panel-hgdp1kgp-EUR"
_WITH_A_LOCAL_PC: list[opengwasdb.ld.Provenance] = []


def inputs(k: int = support.K, **overrides: Any) -> opengwasdb.ld.BuildInputs:
    """The Test Panel as BuildInputs, from paths alone: nothing here reads a file."""
    fields: dict[str, Any] = {
        "pgen": (PANEL.pgen,),
        "keep": PANEL.keep,
        "pcs": PANEL.pcs if k else None,
        "pc_source": "the Test Panel's PC File (tests/data/test-panel/README.md)" if k else None,
        "panel_id": PANEL_ID,
        "ancestry": "EUR",
        "genotype_source": "HGDP+1kGP phased v2, the Test Panel's slice",
        "r_scale": support.R_SCALE,
        "t_partner": 0.01,
        "k": k,
        "info_min": None,
    }
    merged = {**fields, **overrides}
    merged.setdefault("byte_genome", panel_genome.genome_for(merged["pgen"]))
    return opengwasdb.ld.BuildInputs(**merged)


def built(
    k: int, tmp_path_factory: pytest.TempPathFactory
) -> tuple[opengwasdb.ld.Provenance, Path]:
    """The Test Panel built at k, once per worker and shared with ogld#5's own tests
    (tests/ld/build_fixtures.py); the first call is where a test stops until ogld#5 lands."""
    found = build_fixtures.test_panel_build(k, tmp_path_factory)
    check_panel_paths()
    return found


def near_band_matches(store: opengwasdb.ld.LDStore, k: int) -> int:
    """Assert every reference pair within 3 Mb reads back within half a step; return how many."""
    rows = tuple(int(row) for row in passing_rows())
    m = store.matrix(cpras(rows))
    ref = reference_matrix(k, rows, "alt")
    v = panel_data().variants()
    pos, chrom = v.pos[list(rows)].astype(np.int64), v.chrom[list(rows)]
    near = (np.abs(pos[:, None] - pos[None, :]) <= 3_000_000) & (chrom[:, None] == chrom[None, :])
    assert not np.isnan(ref[near]).any(), "the reference holds every pair within 3 Mb"
    worst = np.abs(m.r[near] - ref[near]).max()
    assert worst <= support.HALF_STEP + support.SLACK, f"a Near Band pair is {worst} off"
    return int(near.sum())


def test_the_near_band_at_k10_matches_the_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _, out = built(10, tmp_path_factory)
    assert near_band_matches(opengwasdb.ld.open(out), 10) > 1000


def test_the_near_band_at_k0_matches_the_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # The reference at k = 0 is held to plink2 --r-unphased by tests/ld/test_testdata.py.
    _, out = built(0, tmp_path_factory)
    assert near_band_matches(opengwasdb.ld.open(out), 0) > 1000


def test_the_far_pairs_kept_are_the_reference_s(tmp_path_factory: pytest.TempPathFactory) -> None:
    _, out = built(10, tmp_path_factory)
    ref = reference(10, signed_for="alt")
    far = ref.where((ref.distance > 3_000_000) & (ref.distance <= 10_000_000), "3–10 Mb pairs")
    rows = tuple(int(row) for row in passing_rows())
    m = opengwasdb.ld.open(out).matrix(cpras(rows))
    where = np.full(int(max(rows)) + 1, -1)
    where[list(rows)] = np.arange(len(rows))
    kept = ~np.isnan(m.r[where[far.row_i], where[far.row_j]])
    expected = np.abs(far.code) >= support.FLOOR
    assert expected.any(), "the Test Panel must hold real Far Pairs at k = 10"
    assert (~expected).any(), "the Test Panel must hold 3–10 Mb pairs below t_far"
    # Only a pair whose r × scale lies within float error of the rounding edge may differ.
    edge = np.abs(np.abs(far.r) * support.R_SCALE - (support.FLOOR - 0.5)) < 1e-6
    assert ((kept == expected) | edge).all(), "a Far Pair was kept or dropped against the reference"


def test_the_provenance_records_what_was_built(tmp_path_factory: pytest.TempPathFactory) -> None:
    provenance, _ = built(10, tmp_path_factory)
    assert provenance["panel"]["n"] == support.N_SAMPLES == panel_data().panel().n_samples
    adjustment = provenance["adjustment"]
    assert (adjustment["k_target"], adjustment["k_min"], adjustment["k"]) == (10, 5, 10)
    pc_file = adjustment["pc_file"]
    assert pc_file is not None
    assert pc_file["sha256"] == hashlib.sha256(PANEL.pcs.read_bytes()).hexdigest()
    assert isinstance(pc_file["source"], str)
    assert pc_file["source"]
    check = adjustment["pc_check"]
    assert check is not None
    names = list(panel_data().pcs().names)
    assert [scan["pc"] for scan in check["scan"]] == names
    kept = [name for name in names if name not in check["dropped"]]
    assert adjustment["covariates"] == kept[:10]
    # The reference r at k = 10 regresses out PC1–PC10, so it is the builder's only if the
    # PC Check keeps all ten on the Test Panel. If it does not, the reference must change.
    assert adjustment["covariates"] == [f"PC{i}" for i in range(1, 11)]
    assert provenance["t_far"] == support.T_FAR == t_far(771, 10)
    assert provenance["far_code_floor"] == support.FLOOR
    assert provenance["encoding"]["r_scale"] == support.R_SCALE
    assert provenance["source"]["kind"] == "genotypes"
    # Exactly what build-inputs.md §6 applies; the Test Panel is sequenced, so no INFO floor.
    assert provenance["variant_filters"] == {
        "filter": ["PASS", "."],
        "mac_min": 20,
        "info_min": None,
        "autosomes_only": True,
    }
    assert provenance["n_variants"] == len(passing_rows())
    # A CPRA build (#462) has no reversed indels to drop; it counts the records the Byte Genome
    # refuses, and the Test Panel has none.
    assert provenance["variants_dropped"]["ref_mismatch"] == 0
    assert provenance["variants_dropped"]["off_sequence"] == 0
    assert "duplicate_reversed_indel" not in provenance["variants_dropped"]
    assert provenance["format_version"] == "0.3.0"
    assert provenance["cpra_normal_form"]["signed_for"] == "alt"
    assert provenance["counts"]["partner_entries"] >= 2 * provenance["counts"]["far_pairs"]
    assert "index_entries" not in provenance["counts"], (
        "no store holds a Proxy Index (opengwas/ogld#72)"
    )


def test_an_unadjusted_build_records_k0_and_no_minimum(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # k_min applies only when PCs are used (ld-store §7): at k = 0 the default k_min = 5 refuses
    # nothing, and provenance records it as null.
    provenance, _ = built(0, tmp_path_factory)
    assert inputs(0).k_min == 5, "the build was given the default minimum"
    adjustment = provenance["adjustment"]
    assert (adjustment["k_target"], adjustment["k_min"], adjustment["k"]) == (0, None, 0)
    assert adjustment["covariates"] == []
    assert adjustment["pc_file"] is None
    assert adjustment["pc_check"] is None
    assert provenance["t_far"] == t_far(771, 0)


def test_the_provenance_records_the_diagnostic_and_the_cost(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    provenance, _ = built(10, tmp_path_factory)
    diagnostic = provenance["pc_diagnostic"]
    assert diagnostic is not None
    rates = [
        diagnostic["rate_r2_ge_0_01_unadjusted"],
        diagnostic["rate_r2_ge_0_01_adjusted"],
        diagnostic["rate_r2_ge_0_01_sampling"],
    ]
    assert all(isinstance(rate, float) and 0.0 <= rate <= 1.0 for rate in rates)
    assert diagnostic["pairs"]["n_pairs"] > 0
    assert set(diagnostic["near_100kb_change"]) == {"0", "0.5", "0.9", "0.99", "1"}
    build = provenance["build"]
    assert isinstance(build["created_at"], str)
    assert build["created_at"].endswith("Z")
    assert build["wall_seconds"] > 0
    assert build["peak_memory_bytes"] > 0
    assert build["threads"] >= 1


def test_the_variant_set_is_the_test_panel_s_passing_rows(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _, out = built(10, tmp_path_factory)
    v = panel_data().variants()
    failing = np.flatnonzero(~v.passes_filters)
    assert len(failing), "the Test Panel must hold variants the filters remove"
    m = opengwasdb.ld.open(out).matrix(cpras(np.arange(len(v.pos))))
    assert set(m.absent) == set(cpras(failing))


def test_a_pgen_without_info_refuses_an_info_floor(tmp_path: Path) -> None:
    # A sequenced panel has no INFO: info_min must be None, said on purpose, not skipped.
    with pytest.raises(opengwasdb.ld.InputError, match="INFO"):
        opengwasdb.ld.build(inputs(10, info_min=0.8), tmp_path / "store")


def test_a_build_whose_partner_threshold_is_above_t_far_is_refused_naming_both(
    tmp_path: Path,
) -> None:
    # t_partner is never above t_far (partner-rows §3): with a larger one, a pair between the two
    # within near_bp would be in neither component, so the build refuses before writing a store.
    above = 0.5
    assert above > support.T_FAR, "the fixture must be above the panel's t_far to mean anything"
    out = tmp_path / "store"
    with pytest.raises(opengwasdb.ld.InputError) as refused:
        opengwasdb.ld.build(inputs(support.K, t_partner=above), out)
    assert str(above) in str(refused.value), refused.value
    assert str(support.T_FAR) in str(refused.value), refused.value
    assert not out.exists(), "nothing is written before the refusal"


def test_ogld_build_writes_a_store_that_validates(tmp_path: Path) -> None:
    out = tmp_path / "store"
    argv = ["build", str(out), "--pgen", str(PANEL.pgen), "--keep", str(PANEL.keep)]
    argv += ["--pcs", str(PANEL.pcs), "--pc-source", "the Test Panel's PC File"]
    argv += ["--panel-id", PANEL_ID, "--ancestry", "EUR", "--genotype-source", "Test Panel"]
    argv += ["--r-scale", str(support.R_SCALE), "--t-partner", "0.01"]
    argv += ["--byte-genome", str(panel_genome.genome_for((PANEL.pgen,)))]
    assert cli.main([*argv, "--info-min", "none"]) == 0
    assert not any(opengwasdb.ld.validate(out).values())


# ------------------------------------------------------------- complete genotypes, local PCs


def read_genotypes(pgen: Path) -> npt.NDArray[np.int8]:
    """Every hard call of a pgen, variants by samples: 0, 1, 2, or −9 where missing."""
    import pgenlib  # the builder's pgen reader, which ogld#5 adds

    reader = pgenlib.PgenReader(str(pgen).encode())
    out = np.empty((reader.get_variant_ct(), reader.get_raw_sample_ct()), dtype=np.int8)
    reader.read_range(0, reader.get_variant_ct(), out)
    reader.close()
    return out


def write_pgen(genotypes: npt.NDArray[np.int8], prefix: Path) -> Path:
    """The Test Panel's pvar and psam beside a pgen of `genotypes`; the new .pgen's path."""
    import pgenlib

    pgen = prefix.with_name(prefix.name + ".pgen")
    writer = pgenlib.PgenWriter(str(pgen).encode(), genotypes.shape[1], genotypes.shape[0], False)
    for row in genotypes:
        writer.append_biallelic(np.ascontiguousarray(row))
    writer.close()
    shutil.copyfile(PANEL.pvar, prefix.with_name(prefix.name + "".join(PANEL.pvar.suffixes)))
    shutil.copyfile(PANEL.psam, prefix.with_name(prefix.name + ".psam"))
    return pgen


def psam_iids(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    header = lines[0].lstrip("#").split()
    return [line.split()[header.index("IID")] for line in lines[1:]]


def standard(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (x - x.mean()) / x.std()


@cache
def local_axis() -> npt.NDArray[np.float64]:
    """The genotype axis of chr22's densest 2 Mb stretch, in the PC File's sample order.

    The first principal component of the stretch's standardised genotypes. A stretch of at
    most 2 Mb lies wholly in one of the PC Check's windows (4 Mb stepped by 2 Mb), so that
    window explains most of the axis and the rest of the genome about what chance does.
    Computed once per worker, and read-only, since every caller shares it.
    """
    v = panel_data().variants()
    rows = passing_rows()[v.chrom[passing_rows()] == "22"]
    pos = v.pos[rows]
    counts = np.searchsorted(pos, pos + 2_000_000, side="left") - np.arange(len(pos))
    start = int(np.argmax(counts))
    stretch = rows[start : start + int(counts[start])]
    assert len(stretch) >= 100, "the Test Panel must hold a dense 2 Mb stretch on chr22"
    z = read_genotypes(PANEL.pgen)[stretch].astype(np.float64).T
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    axis = np.linalg.svd(z, full_matrices=False)[0][:, 0]
    order = [psam_iids(PANEL.psam).index(iid) for iid in panel_data().pcs().iids]
    out = standard(axis[order])
    out.flags.writeable = False
    return out


def ancestry_pcs(count: int) -> list[npt.NDArray[np.float64]]:
    """The Test Panel's own PC1…PC<count>, which its PC Check keeps (manifest `pc_check`)."""
    values = panel_data().pcs().values
    return [values[:, i] for i in range(count)]


def pc_file(tmp_path: Path, columns: list[npt.NDArray[np.float64]]) -> Path:
    """A PC File of `columns`, PC1 first, for the Test Panel's samples."""
    out = tmp_path / "pcs.eigenvec"
    lines = ["\t".join(["#IID", *[f"PC{i}" for i in range(1, len(columns) + 1)]])]
    for row, iid in enumerate(panel_data().pcs().iids):
        lines.append("\t".join([iid, *(f"{column[row]:.8g}" for column in columns)]))
    out.write_text("\n".join(lines) + "\n")
    return out


def scan_of(provenance: opengwasdb.ld.Provenance) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The PC Check's scan by PC, and its dropped PCs, each held to the owner's rule."""
    check = provenance["adjustment"]["pc_check"]
    assert check is not None
    rule = (check["window_bp"], check["step_bp"], check["min_share"], check["max_ratio"])
    assert rule == (4_000_000, 2_000_000, 0.1, 0.05)
    assert check["windows"] > 0, "the scan records how many windows it read"
    assert check["null"], "how chance was made is recorded"
    for scan in check["scan"]:
        assert scan["ratio"] == pytest.approx(scan["rest_share"] / scan["window_share"], rel=1e-9)
        local = (
            scan["window_share"] >= check["min_share"]
            and scan["window_share"] > scan["window_null_q99"]
            and scan["ratio"] <= check["max_ratio"]
        )
        assert scan["local"] is local, f"{scan['pc']}: the scan disagrees with the rule"
        assert (scan["pc"] in check["dropped"]) is scan["local"]
        assert isinstance(scan["rest_null_q99"], float), "reported, deciding nothing"
    return {scan["pc"]: dict(scan) for scan in check["scan"]}, list(check["dropped"])


def with_a_local_pc(tmp_path_factory: pytest.TempPathFactory) -> opengwasdb.ld.Provenance:
    """One build, once per worker, from a PC File whose PC1 is local and whose other 7 survive.

    PC1 is one stretch's axis: its window explains most of it, the rest only by chance. PC2 is
    the Test Panel's ancestry PC1 with 30% of its variance from that axis, as EUR's PC2 carries
    LCT: one window explains much of it, and so does the rest of the genome. PC3–PC8 are the
    Test Panel's PC2–PC7. Lane 2d's reference scan (scripts/test_panel/pc_check.py) drops PC1
    alone, with a window share of 0.999 at a ratio of 0.009, and keeps PC2 at 0.203 and 0.142:
    each clear of its bar by about 2x. So 7 PCs survive, and k = 7.
    """
    if not _WITH_A_LOCAL_PC:
        built(10, tmp_path_factory)
        axis = local_axis()
        ancestry = standard(ancestry_pcs(1)[0])
        # An SVD's sign is arbitrary, and the axis correlates about −0.2 with ancestry PC1, so
        # fix its sign: the mix then has the same shares on every implementation.
        if np.corrcoef(axis, ancestry)[0, 1] > 0:
            axis = -axis
        mixed = np.sqrt(0.3) * axis + np.sqrt(0.7) * ancestry
        # Not ancestry PC1 itself as well: with it and the mix both covariates, the dropped
        # axis would lie in their span and be regressed out after all.
        out = tmp_path_factory.mktemp("with-a-local-pc")
        pcs = pc_file(out, [axis, mixed, *ancestry_pcs(7)[1:]])
        _WITH_A_LOCAL_PC.append(opengwasdb.ld.build(inputs(10, pcs=pcs), out / "store"))
    return _WITH_A_LOCAL_PC[0]


def test_an_input_with_a_missing_call_is_refused(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    built(0, tmp_path_factory)
    genotypes = read_genotypes(PANEL.pgen)
    assert (genotypes >= 0).all(), "the Test Panel's genotypes must be complete"
    row = int(passing_rows()[0])
    genotypes[row, 0] = -9
    pgen = write_pgen(genotypes, tmp_path / "one-missing")
    with pytest.raises(opengwasdb.ld.InputError, match="missing") as refused:
        opengwasdb.ld.build(inputs(0, pgen=(pgen,)), tmp_path / "store")
    assert str(panel_data().variants().id[row]) in str(refused.value), "it names the variant"
    assert PANEL_ID in str(refused.value), "it names the panel"


def test_an_insertion_and_a_deletion_at_one_site_are_two_variants(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # `T>TA` and `TA>T` at one position were one sorted ALID, `T:TA`, and a 0.2.0 build kept only
    # the insertion (#462's defect: the deletion was absent, or answered by the insertion's row).
    # As CPRAs they are two variants, each looked up by its own key.
    built(0, tmp_path_factory)
    first, second = (int(row) for row in passing_rows()[:2])
    assert second == first + 1, "two consecutive Test Panel records are rewritten"
    lines = PANEL.pvar.read_text().splitlines()
    fields = lines[1 + first].split("\t")
    position = fields[1]
    for row, (ref, alt) in ((first, ("TA", "T")), (second, ("T", "TA"))):
        chrom = lines[1 + row].split("\t")[0]
        lines[1 + row] = "\t".join(
            [chrom, position, f"{chrom}:{position}:{ref}:{alt}", ref, alt, "."]
        )
    prefix = tmp_path / "reversed"
    pgen = write_pgen(read_genotypes(PANEL.pgen), prefix)
    pgen.with_suffix(".pvar").write_text("\n".join(lines) + "\n")
    out = tmp_path / "store"
    provenance = opengwasdb.ld.build(inputs(0, pgen=(pgen,)), out)
    assert "duplicate_reversed_indel" not in provenance["variants_dropped"]
    assert provenance["n_variants"] == len(passing_rows())
    insertion, deletion = f"{fields[0]}:{position}:T:TA", f"{fields[0]}:{position}:TA:T"
    store = opengwasdb.ld.open(out)
    m = store.matrix([insertion, deletion])
    assert m.absent == (), "both are in the Variant Set"
    assert list(m.variants.keys) == [insertion, deletion]


def test_a_local_pc_is_dropped_and_an_ancestry_pc_with_a_strong_window_is_kept(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    provenance = with_a_local_pc(tmp_path_factory)
    scans, dropped = scan_of(provenance)
    local, kept = scans["PC1"], scans["PC2"]
    assert local["window_share"] >= 0.1
    assert local["window_share"] > local["window_null_q99"]
    assert local["ratio"] <= 0.05
    assert dropped == ["PC1"]
    assert kept["window_share"] >= 0.1, "the first two conditions hold for PC2 too"
    assert kept["window_share"] > kept["window_null_q99"]
    assert kept["ratio"] > 0.05, "so the ratio is what keeps it"
    assert provenance["adjustment"]["covariates"][0] == "PC2"


def test_seven_surviving_pcs_are_used_with_t_far_at_k7(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # Owner, 7 November 2026: the first up to 10 PCs kept; fewer are used if at least 5 are.
    provenance = with_a_local_pc(tmp_path_factory)
    _, dropped = scan_of(provenance)
    assert dropped == ["PC1"]
    adjustment = provenance["adjustment"]
    assert adjustment["covariates"] == [f"PC{i}" for i in range(2, 9)]
    assert (adjustment["k_target"], adjustment["k_min"], adjustment["k"]) == (10, 5, 7)
    assert provenance["t_far"] == t_far(771, 7)
    assert provenance["far_code_floor"] == support.FLOOR_K7


def test_fewer_than_five_surviving_pcs_are_refused(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    built(10, tmp_path_factory)
    pcs = pc_file(tmp_path, [local_axis(), *ancestry_pcs(4)])
    with pytest.raises(opengwasdb.ld.InputError, match=r"\b4\b") as refused:
        opengwasdb.ld.build(inputs(10, pcs=pcs), tmp_path / "store")
    message = str(refused.value)
    # PC5 is in this PC File and kept, so a bare "5" would pass on its name alone.
    assert re.search(r"\b5\b", message), "it names the minimum it needed"
    assert re.search(r"\bPC1\b", message), "it names the dropped PC"
