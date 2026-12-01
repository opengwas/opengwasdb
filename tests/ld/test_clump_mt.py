"""#519: an Analysis's chromosome MT rows clump against its ancestry's MT Store, as Y's do.

MT is built from its own keep, the unrelated keep less the samples with no chrM call (owner's
ruling, 28 November 2026), and a store has one sample axis (ADR 0109 decision 5), so MT sits in
a Store of its own: the MT Store, of either sex. `opengwasdb clump` takes it per ancestry
beside the ancestry's LD Store (`--ld-store-mt`), and routes MT rows as it routes Y rows to a
Y Store (`test_clump_y`): through one owner, parameterised by the chromosome.

The stores are real builds from the Test Panel's chr22 calls relabelled (`test_build_ploidy`);
the expected leads come from `LDStore.clump` called directly on the MT Store.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import panel_genome
import pytest
import zarr
from clump_stores import set_ancestry
from ogquery.ld.query.ldstore import open as open_ld_store
from ogquery.ld.store import StoreReader
from pass2_fixtures import write_vcf
from splice_releases import copied
from test_build_ploidy import (
    N,
    chr22,
    hemizygous,
    males_keep,
    mt_positions,
    table,
    write,
    x_calls,
)
from test_clump_y import ANCESTRY, ROWS, _rewritten, dense_of, slice_of
from test_clumps import _slices
from test_cpra_hybrid import _HEADER, _VCF, _row
from typer.testing import CliRunner, Result

import opengwasdb.ld
from opengwasdb.cli.main import app
from opengwasdb.clumps import (
    ABSENT,
    HAPLOID_MT,
    KB,
    ClumpRefusal,
    MappedLDStore,
    _clump_routed,
    close_ld_stores,
    clump_store,
    open_haploid_ld_stores,
    open_ld_stores,
)
from opengwasdb.layouts.hybrid.splice import SpliceError, splice_release
from opengwasdb.ld.build import build_genotypes
from opengwasdb.store.fingerprint import release_fingerprint


def _mt_calls() -> np.ndarray:
    """chr22's calls, haploid in everyone (coded 0/2), as MT's are."""
    return hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """An LD Store of X, an LD Store of X and MT together, an MT Store (an LD Store) and an MT
    Genotype Store, each of both sexes from the Test Panel's keep, and a males-only Y Store.
    Built once."""
    root = tmp_path_factory.mktemp("clump_mt")
    x = write(root / "x", "X", x_calls())
    mt = write(root / "mt", "MT", _mt_calls(), positions=mt_positions())
    y = write(root / "y", "Y", _mt_calls())
    placed = panel_genome.records((x, mt, y))
    held = {chrom for chrom, _, _ in placed}
    primary = (*map(str, range(1, 23)), "X", "Y", "MT")
    other_contigs = [(chrom, 1, "A") for chrom in primary if chrom not in held]
    genome = panel_genome.write_genome(root / "genome.bytes", [*placed, *other_contigs])
    opengwasdb.ld.build(fx.inputs(x, byte_genome=genome), root / "genome")
    opengwasdb.ld.build(fx.inputs(x, pgen=(x, mt), byte_genome=genome), root / "genome_mt")
    opengwasdb.ld.build(fx.inputs(mt, byte_genome=genome), root / "mt_store")
    build_genotypes(fx.inputs(mt, byte_genome=genome), root / "mt_genotypes")
    opengwasdb.ld.build(fx.inputs(y, keep=males_keep(root), byte_genome=genome), root / "y_store")
    return {
        **{name: root / name
           for name in ("genome", "genome_mt", "mt_store", "mt_genotypes", "y_store")},
        "byte_genome": genome,
    }


def _assembly(store: Path) -> str:
    with open_ld_store(store) as ld:
        return str(ld.provenance["reference_assembly"])


@pytest.fixture
def mapped(stores: dict[str, Path]) -> Iterator[dict[str, MappedLDStore]]:
    opened = open_ld_stores({ANCESTRY: stores["genome"]},
                            reference_assembly=_assembly(stores["genome"]))
    yield opened
    close_ld_stores(opened)


def _open_mt(location: Path, mapped: dict[str, MappedLDStore]) -> dict[str, MappedLDStore]:
    return open_haploid_ld_stores(HAPLOID_MT, {ANCESTRY: location}, mapped,
                                  reference_assembly=_assembly(location))


def _chromosomes(store: Path) -> set[str]:
    return {a.split(":")[0] for a in table(store).keys.tolist()}


def test_the_fixture_holds_mt_in_its_own_store_of_both_sexes(stores: dict[str, Path]) -> None:
    assert _chromosomes(stores["genome"]) == {"X"}
    assert _chromosomes(stores["genome_mt"]) == {"X", "MT"}
    assert _chromosomes(stores["mt_store"]) == {"MT"}
    with open_ld_store(stores["mt_store"]) as ld:
        ploidy = ld.provenance["variant_filters"]["ploidy"]
        assert ploidy["chromosomes"] == ["MT"]
        assert ploidy["males"] > 0 and ploidy["females"] > 0, "MT is of either sex"


def test_without_an_mt_store_an_analysis_s_mt_rows_are_absent(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    part, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    lead, _ = _clump_routed(part, identity, mapped[ANCESTRY], {HAPLOID_MT.chromosome: None})
    assert (lead[:ROWS] >= 0).all(), "every X row is clumped against the LD Store"
    assert (lead[ROWS:] == ABSENT).all(), "the LD Store holds no MT"


@pytest.mark.parametrize(
    ("which", "chromosome", "option"),
    [("genome_mt", "MT", "--ld-store-mt"), ("y_store", "Y", "--ld-store-y")],
)
def test_an_ld_store_holding_y_or_mt_is_refused_as_an_ld_store(
    stores: dict[str, Path], which: str, chromosome: str, option: str
) -> None:
    """A Y or MT row clumps only against its own store, so an LD Store holding Y or MT would have
    those rows marked absent where 0.29.0 clumped them: it is refused, naming the store, the
    chromosome and the option that takes it (standards review 1, round 1)."""
    with StoreReader.open(stores[which]) as reader:
        alids = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64)).keys
    names = [a for a in alids.tolist() if a.startswith(f"{chromosome}:")]
    with open_ld_store(stores[which]) as ld:
        found = ld.clump(names[:ROWS], np.arange(ROWS, 0, -1, dtype=np.float64), r2=ld.t_far,
                         kb=KB)
    assert names and len(found.absent) == 0, f"the store itself would clump its {chromosome} rows"
    with pytest.raises(ClumpRefusal) as refused:
        open_ld_stores({ANCESTRY: stores[which]}, reference_assembly=_assembly(stores[which]))
    message = str(refused.value)
    assert str(stores[which]) in message and f"holds {chromosome}" in message
    assert option in message


@pytest.mark.parametrize("which", ["mt_store", "mt_genotypes"])
def test_with_an_mt_store_the_mt_rows_clump_against_it(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], which: str
) -> None:
    """An MT Store may be an LD Store or a Genotype Store, as a Y Store may (decision 14). Both
    are built from one fileset, so the slice's MT rows are the LD Store's."""
    part, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    mt_opened = _open_mt(stores[which], mapped)
    try:
        kind = "genotype_store" if which == "mt_genotypes" else "ld_store"
        assert mt_opened[ANCESTRY].identity["kind"] == kind
        own = {HAPLOID_MT.chromosome: mt_opened[ANCESTRY]}
        lead, r = _clump_routed(part, identity, mapped[ANCESTRY], own)
        scale = mt_opened[ANCESTRY].identity["r_scale"]
    finally:
        close_ld_stores(mt_opened)
    assert (lead[:ROWS] >= 0).all() and (lead[:ROWS] < ROWS).all(), "X leads stay on X"
    names = list(identity.key[ROWS:])
    with open_ld_store(stores[which]) as ld:
        found = ld.clump(names, np.arange(ROWS, 0, -1, dtype=np.float64), r2=ld.t_far, kb=KB)
    offset = {name: ROWS + k for k, name in enumerate(names)}
    assert len(found.absent) == 0
    assert lead[ROWS:].tolist() == [offset[str(a)] for a in found.lead]
    assert r[ROWS:].tolist() == np.rint(found.r * scale).astype(int).tolist()
    assert len(set(lead[ROWS:].tolist())) < ROWS, "the fixture clumps some MT rows together"


def test_an_mt_store_is_refused_without_its_ancestry_s_ld_store(stores: dict[str, Path]) -> None:
    with pytest.raises(ClumpRefusal, match="MT Store .* without an LD Store for EUR"):
        _open_mt(stores["mt_store"], {})


@pytest.mark.parametrize("which", ["genome", "genome_mt", "y_store"])
def test_a_store_not_of_mt_alone_is_refused_as_an_mt_store(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], which: str
) -> None:
    """X alone, X with MT, and Y: none records chromosomes ["MT"]."""
    with pytest.raises(ClumpRefusal, match="an MT Store holds chromosome MT alone"):
        _open_mt(stores[which], mapped)


def test_an_mt_store_without_a_ploidy_record_is_refused(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    def unrecorded(provenance: dict[str, Any]) -> None:
        del provenance["variant_filters"]["ploidy"]

    store = _rewritten(stores["mt_store"], tmp_path / "unrecorded", unrecorded)
    with pytest.raises(ClumpRefusal, match="records no variant_filters.ploidy"):
        _open_mt(store, mapped)


def test_an_mt_store_at_another_r_scale_than_its_ld_store_s_is_refused(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    mt = write(tmp_path / "mt", "MT", _mt_calls(), positions=mt_positions())
    half = fx.R_SCALE // 2
    opengwasdb.ld.build(fx.inputs(mt, r_scale=half), tmp_path / "s")
    with pytest.raises(ClumpRefusal, match=f"MT Store .* codes r at r_scale {half}"):
        _open_mt(tmp_path / "s", mapped)


def test_clump_takes_an_mt_store_through_ld_store_mt_and_validates(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    """`opengwasdb clump --ld-store-mt EUR=<MT Store>` clumps the MT rows, records the MT Store
    in `ld_stores_mt` (and prints it), and the Store's clumps rules pass, the re-clump with the
    same MT Store included."""
    from opengwasdb.clumps import read_clumps
    from opengwasdb.store import open_store
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.rules.clumps import RULES

    _, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    store = dense_of(
        identity, tmp_path / "xmt.opengwasdb", _assembly(stores["genome"]),
        byte_genome=stores["byte_genome"],
    )
    genome, mt = f"EUR={stores['genome']}", f"EUR={stores['mt_store']}"
    done = CliRunner().invoke(app, ["clump", str(store), "--ld-store", genome,
                                    "--ld-store-mt", mt])
    assert done.exit_code == 0, done.output
    printed = json.loads(done.stdout)
    assert printed["ld_stores_mt"]["EUR"]["name"] == printed["ld_stores"]["EUR"]["name"]
    assert printed["ld_stores_mt"]["EUR"]["location"] == str(stores["mt_store"])
    assert printed["ld_stores_y"] == {}
    assert printed["markers"]["absent"] == 0, "no MT row is absent: the MT Store holds them"
    (component,) = read_clumps(open_store(store))
    assert component.clumps is not None
    assert (component.clumps.lead >= 0).all()
    assert set(component.clumps.attribute["ld_stores_mt"]) == {"EUR"}
    rules = [rule.name for rule in RULES]
    result = validate_store(store, rules=rules, ld_stores={ANCESTRY: stores["genome"]},
                            ld_stores_mt={ANCESTRY: stores["mt_store"]})
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped, "the re-clump ran, with the MT Store"
    unmapped = validate_store(store, rules=rules, ld_stores={ANCESTRY: stores["genome"]})
    messages = [f.message for f in unmapped.of("clumps.reclump")]
    # The Analysis whose MT Store is recorded but not given is not re-clumped: re-clumped, its MT
    # rows would be absent and fail "lead and r differ" (standards review 2, mutation M2).
    assert messages == [
        "ld_stores_mt records an MT Store for EUR, and no --ld-store-mt EUR was given, so its "
        "Analyses are not re-clumped"
    ]


def test_an_mt_store_on_another_sequence_is_refused_in_clumping_and_validation(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    from opengwasdb.validation import validate_store

    def wrong_sequence(provenance: dict[str, Any]) -> None:
        provenance["cpra_normal_form"]["sequence"]["digest"] = "a" * 64

    mt = stores["mt_store"]
    other = _rewritten(mt, tmp_path / "other", wrong_sequence)
    _, identity = slice_of(stores["genome"], "X", mt, "MT")
    release = dense_of(
        identity, tmp_path / "xmt.opengwasdb", _assembly(stores["genome"]),
        byte_genome=stores["byte_genome"],
    )
    genome = f"EUR={stores['genome']}"
    args = ["clump", str(release), "--ld-store", genome, "--ld-store-mt"]
    refused = CliRunner().invoke(app, [*args, f"EUR={other}"])
    assert refused.exit_code == 1 and str(other) in refused.output
    assert "cannot look up release" in refused.output
    assert CliRunner().invoke(app, [*args, f"EUR={mt}"]).exit_code == 0
    result = validate_store(
        release, rules=["clumps.reclump"], ld_stores={ANCESTRY: stores["genome"]},
        ld_stores_mt={ANCESTRY: other},
    )
    assert result.failed() == {"clumps.reclump"}
    (finding,) = result.of("clumps.reclump")
    assert str(other) in finding.message and "cannot look up release" in finding.message


def test_clump_refuses_ld_store_mt_without_an_ld_store_for_its_ancestry(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    _, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    store = dense_of(
        identity, tmp_path / "xmt.opengwasdb", _assembly(stores["genome"]),
        byte_genome=stores["byte_genome"],
    )
    done = CliRunner().invoke(app, ["clump", str(store), "--ld-store", f"AFR={stores['genome']}",
                                    "--ld-store-mt", f"EUR={stores['mt_store']}"])
    assert done.exit_code == 1, done.output
    assert "without an LD Store for EUR" in done.output
    assert not (store / "data.zarr/top_hits/p_5e_08/clumps").exists(), "nothing is written"


@pytest.fixture(scope="module")
def haploid_source(stores: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Reference-Completed 0.4.0 Hybrid whose two EUR Analyses each have one X, one Y and
    one MT hit its chromosome's CPRA Store holds, clumped against the X LD Store, the Y Store
    and the MT Genotype Store. A 0.3 Hybrid cannot be: every LD Store a build writes is a
    CPRA Store, which no 0.3 release joins (ADR 0108 §9, ADR 0112 §11)."""
    root = tmp_path_factory.mktemp("splice_haploid")
    genome = stores["byte_genome"]
    keys = [_first_key(stores["genome"], "X"), _first_key(stores["y_store"], "Y"),
            _first_key(stores["mt_store"], "MT")]
    dbsnp = _haploid_dbsnp(root / "dbsnp", genome, keys[0])
    rows = [(*key.split(":")[:1], int(key.split(":")[1]), *key.split(":")[2:]) for key in keys]
    manifest = root / "source.tsv"
    manifest.write_text(_HEADER + "".join(
        _row(name, write_vcf(root / f"{name}.vcf", [
            (chrom, pos, ref, alt, 8.0, 1.0, 0.3 + 0.01 * k) for chrom, pos, ref, alt in rows
        ]), _VCF)
        for k, name in enumerate(("a", "b"))
    ), encoding="utf-8")
    references = ["--byte-genome", str(genome), "--dbsnp", str(dbsnp)]
    axis = root / "axis.tsv.gz"
    observed, source = root / "observed", root / "source"
    _ok("extract-variant-reference", str(manifest), "--output-path", str(axis),
        *references[:2])
    _ok("build-hybrid", str(manifest), str(observed), *references, "--variant-reference",
        str(axis), "--store-id", "haploid-clumps", "--release-id", "haploid-observed",
        "--admission-record", str(root / "admission"))
    set_ancestry(observed, {"a": "EUR", "b": "EUR"})
    _ok("complete-hybrid", str(observed), str(source), *references, "--ld-panel",
        str(_x_panel(root / "ld_panel", rows[0])), "--min-cor", "0",
        "--release-id", "haploid-completed")
    clump_store(source, {"EUR": stores["genome"]}, {"EUR": stores["y_store"]},
                {"EUR": stores["mt_genotypes"]})
    return source


def _ok(*args: str) -> None:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)


def _first_key(store: Path, chrom: str) -> str:
    return next(str(key) for key in table(store).keys.tolist() if key.startswith(f"{chrom}:"))


def _haploid_dbsnp(directory: Path, genome: Path, named: str) -> Path:
    """A derived dbSNP table on the stores' Byte Genome naming the X hit alone."""
    import bz2

    import pysam

    from opengwasdb.variants.dbsnp import derive_dbsnp_rsids

    directory.mkdir()
    chrom, pos, ref, alt = named.split(":")
    vcf = directory / "dbsnp.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##dbSNP_BUILD_ID=157\n##reference=GRCh38.p14\n"
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">\n'
        "##contig=<ID=NC_000023.11>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"NC_000023.11\t{pos}\trs1\t{ref}\t{alt}\t.\t.\tdbSNPBuildID=157\n",
        encoding="utf-8",
    )
    zipped = Path(pysam.tabix_index(str(vcf), preset="vcf"))
    merged = directory / "merged.json.bz2"
    merged.write_bytes(bz2.compress(b""))
    output = directory / "table"
    derive_dbsnp_rsids(zipped, merged, genome, output, command="test", version="test",
                       commit="test", workers=1)
    return output


def _x_panel(root: Path, row: tuple[Any, ...]) -> Path:
    """A one-variant CPRA LD panel block on X holding the X hit, so completion runs."""
    chrom, pos, ref, alt = row
    block = root / "EUR" / chrom
    block.mkdir(parents=True)
    (block / f"{pos}-{pos}.tsv").write_text(
        f"CHR\tSNP\tOA\tEA\tEAF\tBP\tREF\n{chrom}\t{chrom}:{pos}:{ref}:{alt}\t{ref}\t{alt}"
        f"\t0.3\t{pos}\t{ref}\n", encoding="utf-8")
    np.savez_compressed(block / f"{pos}-{pos}.ldeig", values=np.ones(1), vectors=np.ones((1, 1)))
    return root


def _splice_args(
    source: Path, destination: Path, stores: dict[str, Path], built: Path | None = None,
) -> list[str]:
    """`--drop a` from `source`, with the references `built` (the fixture, by default
    `source` itself) was built on."""
    return ["splice-release", str(source), str(destination), "--drop", "a",
            "--ld-store", f"EUR={stores['genome']}", *_references(stores, built or source)]


def _references(stores: dict[str, Path], source: Path) -> list[str]:
    return ["--byte-genome", str(stores["byte_genome"]),
            "--dbsnp", str(source.parent / "dbsnp" / "table")]


@pytest.mark.timeout(30)
@pytest.mark.parametrize(("option", "other", "given"), [
    ("--ld-store-y", None, None),
    ("--ld-store-y", "--ld-store-mt", "mt_genotypes"),
    ("--ld-store-mt", "--ld-store-y", "y_store"),
])
def test_splice_plan_requires_each_recorded_haploid_store(
    haploid_source: Path, stores: dict[str, Path], tmp_path: Path,
    option: str, other: str | None, given: str | None,
) -> None:
    args = [*_splice_args(haploid_source, tmp_path / "destination", stores), "--plan"]
    if other is not None and given is not None:
        args.extend((other, f"EUR={stores[given]}"))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output
    assert f"{option} EUR=PATH" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.timeout(30)
@pytest.mark.parametrize("problem", ["different identity", "extra ancestry"])
def test_splice_refuses_an_unpinned_haploid_store(
    haploid_source: Path, stores: dict[str, Path], tmp_path: Path, problem: str
) -> None:
    mt = {"EUR": stores["mt_store"]}
    match = r"--ld-store-mt EUR=.*(kind|provenance_sha256).*differ"
    if problem == "extra ancestry":
        mt = {"EUR": stores["mt_genotypes"], "AFR": stores["mt_genotypes"]}
        match = r"--ld-store-mt AFR.*mapped no MT Store"
    with pytest.raises(SpliceError, match=match):
        splice_release(
            haploid_source, tmp_path / "destination", drop=["a"],
            ld_stores={"EUR": stores["genome"]}, ld_stores_y={"EUR": stores["y_store"]},
            ld_stores_mt=mt, byte_genome=stores["byte_genome"],
            dbsnp=haploid_source.parent / "dbsnp" / "table",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.timeout(30)
@pytest.mark.parametrize("key", ["ld_stores", "ld_stores_mt"])
def test_splice_refuses_disagreement_between_components_clump_pins(
    haploid_source: Path, stores: dict[str, Path], tmp_path: Path, key: str,
) -> None:
    source = copied(haploid_source, tmp_path)
    path = source / "data.zarr/top_hits/p_5e_08/clumps/default"
    attrs = zarr.open_group(str(path), mode="r+").attrs
    clumps = dict(attrs["clumps"])
    assert set(clumps[key]) == {"EUR"}
    if key == "ld_stores":
        assert clumps[key]["EUR"]["provenance_sha256"] != "0" * 64
        clumps[key]["EUR"]["provenance_sha256"] = "0" * 64
    else:
        del clumps[key]
    attrs["clumps"] = clumps
    destination = tmp_path / "destination"
    args = [
        *_splice_args(source, destination, stores, haploid_source), "--plan",
        "--ld-store-y", f"EUR={stores['y_store']}",
        "--ld-store-mt", f"EUR={stores['mt_genotypes']}",
    ]

    refused = CliRunner().invoke(app, args)

    assert refused.exit_code == 1, refused.output
    assert key in refused.stderr
    assert "Dense Component and Ragged Overflow" in refused.stderr
    assert not destination.exists()


@pytest.mark.timeout(30)
def test_splice_retains_haploid_assignments_and_reclumps_in_both_verdicts(
    haploid_source: Path, stores: dict[str, Path], tmp_path: Path
) -> None:
    destination = tmp_path / "destination"
    args = [
        *_splice_args(haploid_source, destination, stores),
        "--ld-store-y", f"EUR={stores['y_store']}",
        "--ld-store-mt", f"EUR={stores['mt_genotypes']}",
    ]
    before = release_fingerprint(haploid_source)
    source_clumps = _haploid_assignments(haploid_source)
    result = CliRunner().invoke(app, args)
    _assert_reclump_ran(result)
    assert _haploid_assignments(destination) == source_clumps

    published = release_fingerprint(destination)
    proof = CliRunner().invoke(app, [*args, "--prove-only"])
    _assert_reclump_ran(proof)
    assert release_fingerprint(haploid_source) == before
    assert release_fingerprint(destination) == published


def _haploid_assignments(release: Path) -> dict[str, tuple[str, int]]:
    rows = _slices(release)["b"]
    assignments = {}
    for label in ("Y", "MT"):
        (i,) = [i for i, alid in enumerate(rows["alid"]) if alid.startswith(f"{label}:")]
        lead = int(rows["lead"][i])
        assert lead == i and rows["r"][i] > 0, f"{label}'s only row must be its own lead"
        assignments[rows["alid"][i]] = (rows["alid"][lead], int(rows["r"][i]))
    return assignments


def _assert_reclump_ran(result: Result) -> None:
    assert result.exit_code == 0, result.output
    verdict = json.loads(result.stdout)["validate"]
    assert verdict["ok"], verdict
    findings = [f for f in verdict["findings"] if f["rule"] == "clumps.reclump"]
    assert not findings, findings
