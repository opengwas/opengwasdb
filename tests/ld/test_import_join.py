"""#519 round 2, R3 option B (owner, 29 November 2026): a Pan-UKB X import joined onto a published
Store's autosomes, making a new Store Release with both.

The published Store is the worked Pan-UKB fixture's import (`tests/ld/data/panukb`, its README):
chromosomes 1 and 2 closed in one Store. X is imported alone from a BlockMatrix of its own one
block, `part-1`'s worked covariance (README: codes ±512, ±1024 and 2047 signed for ALT),
under the same panel, covariates and encoding. The published Store is made read-only for every
join, as `/data/opengwasdb/ld-stores/` is, and hashed before and after.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fasta_genome import fasta_genome
from ogquery.ld.store import StoreReader
from test_import_resume import fixture_inputs

import opengwasdb.ld
from opengwasdb.ld.build.importing import run
from opengwasdb.ld.build.importing.run import ImportInputs, import_panukb, plan_panukb
from opengwasdb.ld.format import provenance_sha256
from opengwasdb.ld.query.validation import validate_at
from opengwasdb.ld.store import StoreWriter

FIXTURE = Path(__file__).parent / "data" / "panukb"
X_PART = "part-x0"


def _read_only(root: Path, writable: bool) -> None:
    mode = stat.S_IWUSR if writable else 0
    for path in [root, *root.rglob("*")]:
        current = path.stat().st_mode
        path.chmod((current & ~stat.S_IWUSR) | mode)


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The autosomes, imported and closed in one Store, then read-only."""
    root = tmp_path_factory.mktemp("published")
    inputs = replace(fixture_inputs(root / "work"), byte_genome=_join_genome(root))
    store = root / "panukb.store"
    import_panukb(inputs, store)
    with StoreReader.open(store) as reader:
        assert set(reader.variants(np.arange(6)).chrom.tolist()) == {"1", "2"}
    _read_only(store, writable=False)
    yield store
    _read_only(store, writable=True)


def x_inputs(where: Path, published: Path) -> ImportInputs:
    """X alone: three variants on X at 1, 2 and 4,000,001, `part-1`'s covariance as one block."""
    where.mkdir(parents=True, exist_ok=True)
    (where / "parts").mkdir(exist_ok=True)
    shutil.copyfile(FIXTURE / "part-1", where / "parts" / X_PART)
    digest = hashlib.sha256((FIXTURE / "part-1").read_bytes()).hexdigest()
    ledger = [{"name": X_PART, "bytes": (FIXTURE / "part-1").stat().st_size, "sha256": digest}]
    (where / "ledger.json").write_text(json.dumps(ledger))
    metadata = {"blockSize": 3, "nRows": 3, "nCols": 3, "maybeFiltered": [0]}
    metadata["partFiles"] = [X_PART]
    (where / "metadata.json").write_text(json.dumps(metadata))
    rows = [
        'X:1\t["A", "C"]\t0.25\t0',
        'X:2\t["G", "A"]\t0.25\t1',
        'X:4000001\t["A", "G"]\t0.25\t2',
    ]
    (where / "variants-X.tsv").write_text("locus\talleles\tAF\tidx\n" + "\n".join(rows) + "\n")
    (where / "x.chain").write_text(
        "chain 100 chrX 5000000 + 0 5000000 chrX 5000000 + 0 5000000 1\n5000000\n\n"
    )
    return ImportInputs(
        metadata=where / "metadata.json",
        variants=where / "variants-X.tsv",
        chain=where / "x.chain",
        byte_genome=_join_genome(where),
        ledger=where / "ledger.json",
        parts=where / "parts",
        work=where / "work",
        join_onto=published,
    )


def _join_genome(where: Path) -> Path:
    """One Byte Genome for both the published autosomes and the new X import."""
    fasta = where / "join.fa"
    with gzip.open(FIXTURE / "reference.fa.gz", "rt") as source, fasta.open("w") as target:
        shutil.copyfileobj(source, target)
        target.write("\n>chrX\nAG" + "A" * 4_000_010 + "\n")
    return fasta_genome(fasta)


def file_hashes(root: Path) -> dict[str, str]:
    """Every file under `root`, by its relative path: its SHA-256."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def joined(tmp_path_factory: pytest.TempPathFactory, published: Path) -> tuple[Path, Path, dict]:
    where = tmp_path_factory.mktemp("join")
    before = file_hashes(published)
    out = where / "panukb-x.store"
    import_panukb(x_inputs(where / "x", published), out)
    assert file_hashes(published) == before, "the published Store is never written"
    return out, published, before


def test_the_joined_store_holds_the_autosomes_and_x(joined: tuple[Path, Path, dict]) -> None:
    out, published, _ = joined
    with StoreReader.open(out) as reader:
        variants = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64))
    assert variants.chrom.tolist() == ["1"] * 3 + ["2"] * 3 + ["X"] * 3
    assert variants.position.tolist()[-3:] == [1, 2, 4_000_001]
    assert not any(validate_at(out).values()), "ld validate passes"


def test_the_autosomes_are_byte_identical_and_hard_linked(joined: tuple[Path, Path, dict]) -> None:
    out, published, before = joined
    for component in ("near", "far", "partners"):
        for chromosome in ("1", "2"):
            theirs = published / component / chromosome
            mine = out / component / chromosome
            assert file_hashes(mine) == file_hashes(theirs), f"{component}/{chromosome}"
            for path in theirs.rglob("*"):
                if path.is_file():
                    assert os.path.samefile(path, mine / path.relative_to(theirs))
    with StoreReader.open(out) as joined_reader, StoreReader.open(published) as source:
        rows = np.arange(6, dtype=np.int64)
        theirs, mine = source.variants(rows), joined_reader.variants(rows)
        for column in ("keys", "position", "ref", "alt", "alt_frequency"):
            assert np.array_equal(getattr(theirs, column), getattr(mine, column)), column


def test_x_s_r_is_its_own_block_s(joined: tuple[Path, Path, dict]) -> None:
    """`part-1`'s worked correlations (README): 1/4, 1/2 and −1/2 for the original ALT alleles."""
    out, _, _ = joined
    cpras = ["X:1:A:C", "X:2:G:A", "X:4000001:A:G"]
    with opengwasdb.ld.open(out) as store:
        r = store.matrix(cpras).r
    expected = np.array([[2047, 512, 1024], [512, 2047, -1024], [1024, -1024, 2047]]) / 2047
    np.testing.assert_allclose(r, expected)


def test_the_joined_record_says_what_it_holds(joined: tuple[Path, Path, dict]) -> None:
    out, published, _ = joined
    with StoreReader.open(out) as reader, StoreReader.open(published) as source:
        mine, theirs = dict(reader.provenance), dict(source.provenance)
    filters: Any = mine["variant_filters"]
    assert filters["autosomes_only"] is False and filters["ploidy"]["chromosomes"] == ["X"]
    assert mine["far_bp"] == theirs["far_bp"]
    for key in ("panel", "adjustment", "encoding", "t_far", "t_partner", "near_bp"):
        assert mine[key] == theirs[key], key
    description = json.loads(mine["source"]["description"])
    assert description["joined_onto"] == {
        "provenance_sha256": provenance_sha256(theirs),
        "chromosomes": ["1", "2"],
    }
    assert set(description["far_bp_by_chromosome"]) == {"1", "2", "X"}
    sha = mine["source"]["sha256"]
    assert set(theirs["source"]["sha256"].items()) <= set(sha.items()), "the autosomes' pins kept"
    assert X_PART in sha and "variants:X" in sha, "X's own pins, its variants by chromosome"


@pytest.fixture(scope="module")
def x_alone(tmp_path_factory: pytest.TempPathFactory, published: Path) -> Path:
    """X imported alone, joined onto nothing: a closed store of X at its own radius."""
    where = tmp_path_factory.mktemp("x-alone")
    alone = replace(x_inputs(where / "x", published), join_onto=None)
    import_panukb(alone, where / "x-alone.store")
    return where / "x-alone.store"


def test_the_joined_counts_are_the_published_store_s_and_x_s(
    joined: tuple[Path, Path, dict], x_alone: Path
) -> None:
    """Each source store's counts are added once, however many chromosomes it gives."""
    out, published, _ = joined
    stores = (out, published, x_alone)
    counts = []
    for store in stores:
        with StoreReader.open(store) as reader:
            counts.append(dict(reader.provenance["counts"]))
    assert counts[2]["near_pairs"] > 0, "X alone holds pairs"
    for key in ("near_pairs", "far_candidates", "far_pairs", "partner_entries"):
        assert counts[0][key] == counts[1][key] + counts[2][key], key


def test_x_is_imported_at_the_published_far_bp_not_its_own_radius(
    tmp_path: Path, published: Path
) -> None:
    """X's own lift radius is 10,000,000; a published Store at 9,000,000 sets X's far_bp."""
    narrower = _edited_copy(published, tmp_path, lambda p: p.update(far_bp=9_000_000))
    plan = plan_panukb(x_inputs(tmp_path / "x", narrower), tmp_path / "out.store")
    assert plan["chromosomes"]["X"]["far_bp"] == 10_000_000
    assert plan["far_bp"] == 9_000_000


def test_an_x_radius_below_the_published_far_bp_is_refused(
    tmp_path: Path, published: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "far_distance", lambda source, target: 7_000_000)
    with pytest.raises(ValueError, match=r"chromosome X: liftover reaches 7,000,000 bp"):
        plan_panukb(x_inputs(tmp_path / "x", published), tmp_path / "out.store")


Edit = Callable[[dict[str, Any]], object]


def _edited_copy(store: Path, where: Path, edit: Edit) -> Path:
    copy = where / "published-copy.store"
    shutil.copytree(store, copy)
    _read_only(copy, writable=True)
    doc = copy / "zarr.json"
    meta = json.loads(doc.read_text())
    edit(meta["attributes"]["ld_store"])
    doc.write_text(json.dumps(meta))
    return copy


@pytest.mark.parametrize(
    ("edit", "field"),
    [
        (lambda p: p["panel"].update(n=1000), "panel.n"),
        (lambda p: p["adjustment"].update(k=14), "adjustment.k"),
        (lambda p: p["encoding"].update(r_scale=1023), "encoding.r_scale"),
        (lambda p: p["adjustment"]["covariates"].reverse(), "adjustment.covariates"),
        (lambda p: p.update(reference_assembly="GRCh37"), "reference_assembly"),
    ],
)
def test_a_published_store_that_differs_is_refused_naming_the_field(
    tmp_path: Path, published: Path, edit: Edit, field: str
) -> None:
    other = _edited_copy(published, tmp_path, edit)
    inputs = x_inputs(tmp_path / "x", other)
    with pytest.raises(ValueError, match=field.replace(".", r"\.")):
        import_panukb(inputs, tmp_path / "out.store")
    assert not (tmp_path / "out.store").exists()
    assert not (inputs.work / "plan.json").exists(), "refused before X is planned or read"


def test_a_published_store_already_holding_x_is_refused(
    tmp_path: Path, joined: tuple[Path, Path, dict]
) -> None:
    out, _, _ = joined
    with pytest.raises(ValueError, match="already holds X"):
        plan_panukb(x_inputs(tmp_path / "x", out), tmp_path / "again.store")


def test_join_onto_is_part_of_the_work_directory_s_identity(
    tmp_path: Path, published: Path
) -> None:
    """A work directory planned onto one Store is never resumed onto another."""
    inputs = x_inputs(tmp_path / "x", published)
    plan_panukb(inputs, tmp_path / "out.store")
    other = _edited_copy(published, tmp_path, lambda p: p.update(far_bp=9_000_000))
    with pytest.raises(ValueError, match="different inputs"):
        plan_panukb(replace(inputs, join_onto=other), tmp_path / "out.store")


def test_the_cli_takes_join_onto(
    tmp_path: Path, published: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from opengwasdb.ld import cli

    inputs = x_inputs(tmp_path / "x", published)
    argv = ["import", str(tmp_path / "out.store"), "--plan-only"]
    for name in ("metadata", "variants", "chain", "byte_genome", "work", "ledger", "parts"):
        argv += [f"--{name.replace('_', '-')}", str(getattr(inputs, name))]
    argv += ["--join-onto", str(published)]
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["far_bp"] == 10_000_000 and printed["chromosomes"] == ["X"]
    saved = json.loads(Path(printed["plan"]).read_text())
    assert saved["identity"]["join_onto"]["path"] == str(published.resolve())


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (
            lambda p: p["variant_filters"].update(mac_min=10),
            "variant_filters.mac_min: the Store has 10, the import 20",
        ),
        (
            lambda p: p["variant_filters"].update(info_min=0.9),
            "variant_filters.info_min: the Store has 0.9, the import 0.8",
        ),
        (
            lambda p: p["variant_filters"].update(filter=["PASS"]),
            "variant_filters.filter: the Store has ['PASS'], the import ['PASS', '.']",
        ),
        (
            lambda p: p["variant_filters"].update(autosomes_only=False),
            "variant_filters.autosomes_only: False",
        ),
    ],
)
def test_a_published_store_s_filters_are_reconciled_only_as_ruled(
    tmp_path: Path, published: Path, edit: Edit, says: str
) -> None:
    """Only `autosomes_only` and `ploidy.chromosomes` may differ, and only as the chromosomes
    held say: a store of autosomes alone with no `ploidy` says `autosomes_only` true. Refused
    before X is planned, naming the sub-field and both values (spec review round 2, a1 and c)."""
    other = _edited_copy(published, tmp_path, edit)
    inputs = x_inputs(tmp_path / "x", other)
    with pytest.raises(ValueError) as refused:
        import_panukb(inputs, tmp_path / "out.store")
    assert says in str(refused.value)
    assert not (inputs.work / "plan.json").exists(), "refused before X is planned or read"


def _sourced_of(store: Path) -> Any:
    with StoreReader.open(store) as reader:
        return dict(reader.provenance)


def test_the_join_refuses_closed_stores_at_different_far_bp(
    tmp_path: Path, published: Path, x_alone: Path
) -> None:
    """The join's own check, without the import's early one in front of it."""
    narrower = _edited_copy(published, tmp_path, lambda p: p.update(far_bp=9_000_000))
    says = r"on far_bp: chromosome X's store has 10000000, chromosome 1's store 9000000"
    with pytest.raises(ValueError, match=says):
        StoreWriter.join(tmp_path / "j.store", [narrower, x_alone], _sourced_of(narrower))
    assert not (tmp_path / "j.store").exists()


def test_the_join_refuses_closed_stores_of_other_covariates(
    tmp_path: Path, published: Path, x_alone: Path
) -> None:
    other = _edited_copy(published, tmp_path, lambda p: p["adjustment"]["covariates"].reverse())
    with pytest.raises(ValueError, match=r"on adjustment\.covariates: "):
        StoreWriter.join(tmp_path / "j.store", [other, x_alone], _sourced_of(other))


def test_the_join_refuses_a_chromosome_closed_twice(tmp_path: Path, published: Path) -> None:
    with pytest.raises(ValueError, match="chromosome 1 is also closed in"):
        StoreWriter.join(tmp_path / "j.store", [published, published], _sourced_of(published))


@pytest.mark.parametrize("sorted_store", [True, False], ids=["sorted", "other-sequence"])
def test_a_store_with_an_incompatible_form_is_refused_before_planning(
    tmp_path: Path, published: Path, sorted_store: bool
) -> None:
    def incompatible(record: dict[str, Any]) -> None:
        if sorted_store:
            record["format_version"] = "0.2.0"
            del record["cpra_normal_form"]
        else:
            record["cpra_normal_form"]["sequence"]["digest"] = "a" * 64

    target = _edited_copy(published, tmp_path, incompatible)
    inputs = x_inputs(tmp_path / "x", target)
    with pytest.raises(ValueError, match=r"has the form .* and the import has") as refused:
        plan_panukb(inputs, tmp_path / "out.store")
    assert str(target) in str(refused.value)
    assert not (inputs.work / "plan.json").exists()


def test_one_path_with_another_record_is_another_work_identity(
    tmp_path: Path, published: Path
) -> None:
    """WORK pins the Store's provenance_sha256, not its path alone (review round 2, J5)."""
    store = _edited_copy(published, tmp_path, lambda p: None)
    inputs = x_inputs(tmp_path / "x", store)
    plan_panukb(inputs, tmp_path / "out.store")
    doc = store / "zarr.json"
    meta = json.loads(doc.read_text())
    meta["attributes"]["ld_store"]["build"]["wall_seconds"] += 1
    doc.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different inputs"):
        plan_panukb(inputs, tmp_path / "out.store")


def _modes(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mode for p in [root, *root.rglob("*")]}


def test_a_retry_after_a_failed_join_removes_its_partial_output(
    tmp_path: Path, published: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The join makes its directories new and writable, so a retry can remove a failed join's
    `assembled.store`; it copies no directory mode from the source and changes no file's. The
    source's modes and bytes are unchanged (spec review round 2, d)."""
    modes, hashes = _modes(published), file_hashes(published)
    assert not modes["near"] & stat.S_IWUSR, "the source's directories are read-only"
    finish = StoreWriter.finish

    def failing(self: StoreWriter, *args: Any, **kwargs: Any) -> Any:
        if "assembled.store" in str(self._root.store):
            raise RuntimeError("the join's finish failed")
        return finish(self, *args, **kwargs)

    inputs = x_inputs(tmp_path / "x", published)
    with monkeypatch.context() as patched:
        patched.setattr(StoreWriter, "finish", failing)
        with pytest.raises(RuntimeError, match="finish failed"):
            import_panukb(inputs, tmp_path / "out.store")
    assembled = inputs.work / "assembled.store"
    assert (assembled / "near" / "1").is_dir(), "the failed join got as far as its links"
    import_panukb(inputs, tmp_path / "out.store")
    assert _modes(published) == modes and file_hashes(published) == hashes
    out = tmp_path / "out.store"
    for directory in [out, *(p for p in out.rglob("*") if p.is_dir())]:
        assert directory.stat().st_mode & stat.S_IWUSR, directory
    linked = out / "near" / "1"
    for path in linked.rglob("*"):
        if path.is_file():
            source = published / "near" / "1" / path.relative_to(linked)
            assert path.stat().st_mode == source.stat().st_mode, "no joined file is chmod-ed"


def _linkable_copy(published: Path, where: Path) -> Path:
    """A writable copy of the published Store, to plant what a published Store must not hold."""
    return _edited_copy(published, where, lambda p: None)


def test_the_join_refuses_a_symlink_in_a_source_naming_it(
    tmp_path: Path, published: Path, x_alone: Path, joined: tuple[Path, Path, dict]
) -> None:
    """A symlink would be followed, or linked as a link, into the joined store: refused, by path
    (review round 3, 2)."""
    copy = _linkable_copy(published, tmp_path)
    for name, target in (("file-link", "zarr.json"), ("dir-link", "..")):
        link = copy / "near" / "1" / name
        link.symlink_to(target)
        with pytest.raises(ValueError, match=f"{link}: a symlink"):
            StoreWriter.join(tmp_path / "j.store", [copy, x_alone], _sourced_of(joined[0]))
        link.unlink()
        _remove(tmp_path / "j.store")


def test_the_join_raises_on_a_directory_it_cannot_walk(
    tmp_path: Path, published: Path, x_alone: Path, joined: tuple[Path, Path, dict]
) -> None:
    """os.walk skips what it cannot read unless told to raise (review round 3, 2)."""
    copy = _linkable_copy(published, tmp_path)
    locked = copy / "near" / "1" / "locked"
    locked.mkdir()
    (locked / "chunk").write_bytes(b"0")
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError, match=str(locked)):
            StoreWriter.join(tmp_path / "j.store", [copy, x_alone], _sourced_of(joined[0]))
    finally:
        locked.chmod(0o755)


def _remove(store: Path) -> None:
    if store.exists():
        _read_only(store, writable=True)
        shutil.rmtree(store)
