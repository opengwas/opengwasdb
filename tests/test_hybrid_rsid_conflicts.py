"""Sources that name one stored variant differently (issues #306, #379).

A Hybrid routing key upper-cases alleles, so a source written in lower case
lands on the same stored variant as an upper-case one. When the two name that
variant with different rsids, the build cannot tell which name is right. Its
default is to refuse (issue #255 round 4); `--on-rsid-conflict drop` instead
stores the variant with no rsid, so it is found by ALID and position but never
answers to a name its sources disagree on, and says how many keys it dropped.
A single-pass build (`--variant-reference`) and a two-pass one
(`--reference-panel`) follow the one rule.

The fixtures mirror the GWAS Catalog shape that forced the choice (stores
#225): an upper-case harmonised GWAS-SSF file listed first, a lower-case one
after it, both naming the variant in `variant_id` and carrying no `rsid`
column. Every expected value below is written out by hand from the fixture.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from extraction_fixtures import extract_from_manifest
from store_assertions import assert_hybrid_stores_match
from test_hybrid_build import _hybrid_axis_rsids
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.checkpoint import (
    BUILD_PARAMS,
    RSID_CONFLICTS,
    checkpoint_dir_for,
    read_json,
    write_json,
)
from opengwasdb.query import query_store
from opengwasdb.readers import GWAS_SSF_CAPABILITY
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis
from opengwasdb.variants.reference import read_variant_reference

#: On the reference: the variant the two sources name differently.
CONFLICT_ON = "1:100000:A:G"
#: On the reference: a variant both sources name alike, so a drop is seen to
#: touch only the variant whose names disagree.
AGREED = "1:1564620:A:G"
#: Off the reference, so the variant is placed by the fold, not the reference.
CONFLICT_OFF = "1:2000000:C:T"

#: The two competing names, as the upper-case and the lower-case source spell them.
UPPER_NAME = "rs144434394"
LOWER_NAME = "rs780023594"

_HEADER = (
    "chromosome",
    "base_pair_location",
    "other_allele",
    "effect_allele",
    "beta",
    "standard_error",
    "variant_id",
)


def _write_ssf(path: Path, rows: list[tuple[str, int, str, str, float, float, str]]) -> Path:
    """A harmonised GWAS-SSF file with no `rsid` column: the name is `variant_id`."""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\t".join(_HEADER) + "\n")
        for row in rows:
            handle.write("\t".join(str(cell) for cell in row) + "\n")
    return path


def _manifest(tmp_path: Path, sources: list[tuple[str, Path]]) -> Path:
    """Manifest rows in rank order; every source is hg38 GWAS-SSF."""
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_assembly\tsource_reader_capability"
    ]
    for trait_id, path in sources:
        lines.append(
            f"{trait_id}\t{path}\t{trait_id}\t1000\tsd\tdeclared_standardised\t"
            f"\thg38\t{GWAS_SSF_CAPABILITY}"
        )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _reference(tmp_path: Path) -> Path:
    """A plain ALID list: it names no rsids, so the build harvests the sources'."""
    reference = tmp_path / "reference.txt"
    reference.write_text(f"{CONFLICT_ON}\n{AGREED}\n", encoding="utf-8")
    return reference


def _conflict_fixture(tmp_path: Path, conflict: str) -> tuple[Path, Path]:
    """Two sources disagreeing on `conflict` and agreeing on `AGREED`."""
    chrom, pos, ref, alt = conflict.split(":")
    upper = _write_ssf(
        tmp_path / "upper.tsv.gz",
        [
            (chrom, int(pos), ref, alt, 0.5, 0.1, UPPER_NAME),
            ("1", 1564620, "A", "G", 0.2, 0.1, "rs3"),
        ],
    )
    lower = _write_ssf(
        tmp_path / "lower.tsv.gz",
        [
            (chrom, int(pos), ref.lower(), alt.lower(), 0.4, 0.1, LOWER_NAME),
            ("1", 1564620, "a", "g", 0.3, 0.1, "rs3"),
        ],
    )
    return _manifest(tmp_path, [("upper", upper), ("lower", lower)]), _reference(tmp_path)


#: How each Hybrid mode is given its axis: a reference naming none of its
#: variants routes a single-pass build, and the same ALID list as a Dense panel
#: partitions a two-pass build's own union.
MODES = {"single-pass": "--variant-reference", "two-pass": "--reference-panel"}


def _cli(
    manifest: Path, reference: Path, store: Path, *extra: str, mode: str = "single-pass"
):
    return CliRunner().invoke(
        app,
        [
            "build-hybrid", str(manifest), str(store),
            MODES[mode], str(reference),
            "--admission-record", f"{store}.admission",
            "--store-id", "s", "--release-id", "r", *extra,
        ],
    )


def _table_rsid_cells(store: Path) -> dict[str, str]:
    """ALID -> the `rsid` cell exactly as `variants.tsv.gz` writes it."""
    with gzip.open(store / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("#")]
    return {row[5]: row[6] for row in rows}


def _summary(output: str) -> dict:
    """The build's JSON summary: the last line it prints."""
    return json.loads(output.strip().splitlines()[-1])


def _assert_one_variant_unnamed(
    result, store: Path, key: str, names: tuple[str, ...], alid: str
) -> None:
    """A `drop` build that met one disputed key reaching one variant: it says
    so, and the variant answers to its ALID, with both sources' associations,
    but to none of the names."""
    assert result.exit_code == 0, result.output
    assert _summary(result.output)["rsid_conflicts"] == {
        "policy": "drop",
        "n_keys": 1,
        "n_variants": 1,
        "sample": [{"key": key, "names": list(names)}],
    }
    assert validate_store(store).ok, validate_store(store).errors
    axis = VariantAxis(store)
    try:
        assert all(axis.by_identifier(name) is None for name in names)
        assert axis.by_identifier(alid) is not None
    finally:
        axis.close()
    with query_store(store) as query:
        hit = query.lookup([alid], ["upper", "lower"])
    assert len(hit["z"]) == 2


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("conflict", [CONFLICT_ON, CONFLICT_OFF], ids=["reference", "fold"])
class TestConflictingNames:
    def test_refuse_is_the_default_and_names_the_key_and_both_rsids(
        self, tmp_path, conflict, mode
    ):
        manifest, reference = _conflict_fixture(tmp_path, conflict)
        store = tmp_path / "refused.opengwasdb"

        result = _cli(manifest, reference, store, mode=mode)

        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)
        message = str(result.exception)
        assert f"case-fold to one routing key {conflict!r} with different rsids" in message
        assert repr(UPPER_NAME) in message and repr(LOWER_NAME) in message
        assert not store.exists()

    def test_drop_stores_the_variant_with_no_rsid_and_reports_it(self, tmp_path, conflict, mode):
        manifest, reference = _conflict_fixture(tmp_path, conflict)
        store = tmp_path / "dropped.opengwasdb"

        result = _cli(manifest, reference, store, "--on-rsid-conflict", "drop", mode=mode)

        _assert_one_variant_unnamed(result, store, conflict, (UPPER_NAME, LOWER_NAME), conflict)
        # The fixture is meaningful: the agreed variant keeps its name, so the
        # store does carry rsids and only the disputed one is missing. The
        # reference's variants are stored whether or not a source observes them.
        expected = {CONFLICT_ON: "", AGREED: "rs3"} | {conflict: ""}
        assert _hybrid_axis_rsids(store) == expected
        # "No rsid" is the table's own `.`, as for a variant no source names.
        assert _table_rsid_cells(store)[conflict] == "."
        axis = VariantAxis(store)
        try:
            assert axis.by_identifier("rs3") == axis.by_identifier(AGREED) is not None
        finally:
            axis.close()


class TestNormalisedNamesDoNotConflict:
    """A compound `rsN:pos:a:b` id and a `;` list name the same variant as
    their plain `rsN`, so a source spelling it that way is no conflict."""

    @pytest.mark.parametrize("policy", ["refuse", "drop"])
    @pytest.mark.parametrize(
        ("upper_id", "lower_id", "stored"),
        [
            # GCST004988 vs GCST010723 at 1:905 (stores #225), on the reference here.
            ("rs199633771:13122834:A:G", "rs199633771", "rs199633771"),
            ("rs34994416;rs199928265", "rs34994416", "rs34994416"),
        ],
        ids=["compound", "list"],
    )
    def test_builds_and_stores_the_plain_name(
        self, tmp_path, policy, upper_id, lower_id, stored
    ):
        upper = _write_ssf(
            tmp_path / "upper.tsv.gz", [("1", 100000, "A", "G", 0.5, 0.1, upper_id)]
        )
        lower = _write_ssf(
            tmp_path / "lower.tsv.gz", [("1", 100000, "a", "g", 0.4, 0.1, lower_id)]
        )
        manifest = _manifest(tmp_path, [("upper", upper), ("lower", lower)])
        store = tmp_path / "normalised.opengwasdb"

        result = _cli(manifest, _reference(tmp_path), store, "--on-rsid-conflict", policy)

        assert result.exit_code == 0, result.output
        assert _summary(result.output)["rsid_conflicts"] == {
            "policy": policy,
            "n_keys": 0,
            "n_variants": 0,
            "sample": [],
        }
        assert _hybrid_axis_rsids(store) == {CONFLICT_ON: stored, AGREED: ""}


#: A variant one source reports in both allele orders under different names,
#: and another names in one order as the first does: GCST004988 and GCST010723
#: did so for the indel `T`/`TTTTG` (stores #225). An indel's two orders are two
#: variants since its ALID is spelt reference first (ADR 0079), and GWAS-SSF
#: declares no reference, so the case is an SNV's.
SNV_ALID = "1:154311889:C:T"


@pytest.mark.parametrize("on_reference", [True, False], ids=["reference", "fold"])
def test_drop_blanks_a_variant_another_allele_order_still_names(tmp_path, on_reference):
    """The variant, not just the disputed key, stores no rsid: here the
    `T`/`C` key is disputed (rs376674031 against rs113800458) while the
    `C`/`T` key, which routes to the same variant, names rs113800458 alone.
    Before the variant was blanked it kept that name."""
    upper = _write_ssf(
        tmp_path / "upper.tsv.gz",
        [
            ("1", 154311889, "C", "T", 0.5, 0.1, "rs113800458:154284365:C:T"),
            ("1", 154311889, "T", "C", -0.5, 0.1, "rs376674031:154284365:T:C"),
            ("1", 1564620, "A", "G", 0.2, 0.1, "rs3"),
        ],
    )
    lower = _write_ssf(
        tmp_path / "lower.tsv.gz",
        [
            ("1", 154311889, "t", "c", 0.4, 0.1, "rs113800458"),
            ("1", 1564620, "a", "g", 0.3, 0.1, "rs3"),
        ],
    )
    manifest = _manifest(tmp_path, [("upper", upper), ("lower", lower)])
    reference = tmp_path / "reference.txt"
    alids = [SNV_ALID, AGREED] if on_reference else [AGREED]
    reference.write_text("".join(f"{alid}\n" for alid in alids), encoding="utf-8")
    store = tmp_path / "indel.opengwasdb"

    result = _cli(manifest, reference, store, "--on-rsid-conflict", "drop")

    names = ("rs376674031", "rs113800458")
    _assert_one_variant_unnamed(result, store, "1:154311889:T:C", names, SNV_ALID)
    assert _hybrid_axis_rsids(store) == {SNV_ALID: "", AGREED: "rs3"}
    # From 0.3.0 the Dense Component has no table of its own to rewrite when the fold
    # renames a panel row after the skeleton (#472): it names its rows through the
    # shared table, which `_hybrid_axis_rsids` read.
    assert not (store / "dense" / "variants.tsv.gz").exists()


def _agreeing_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Mixed-case sources that name every shared variant alike."""
    upper = _write_ssf(
        tmp_path / "upper.tsv.gz",
        [
            ("1", 100000, "A", "G", 0.5, 0.1, "rs1"),
            ("1", 1564620, "A", "G", 0.2, 0.1, "rs3"),
            ("1", 2000000, "C", "T", 0.6, 0.1, "rs4"),
        ],
    )
    lower = _write_ssf(
        tmp_path / "lower.tsv.gz",
        [
            ("1", 100000, "a", "g", 0.4, 0.1, "rs1"),
            ("1", 1564620, "a", "g", 0.3, 0.1, "."),
            ("1", 2000000, "c", "t", 0.7, 0.1, "rs4"),
        ],
    )
    return _manifest(tmp_path, [("upper", upper), ("lower", lower)]), _reference(tmp_path)


def test_conflict_free_build_keeps_data_identical_and_records_each_policy(tmp_path):
    manifest, reference = _agreeing_fixture(tmp_path)
    refused = tmp_path / "refuse.opengwasdb"
    dropped = tmp_path / "drop.opengwasdb"

    by_refuse = _cli(manifest, reference, refused)
    by_drop = _cli(manifest, reference, dropped, "--on-rsid-conflict", "drop")

    assert by_refuse.exit_code == 0, by_refuse.output
    assert by_drop.exit_code == 0, by_drop.output
    assert _summary(by_refuse.output)["rsid_conflicts"] == {
        "policy": "refuse", "n_keys": 0, "n_variants": 0, "sample": []
    }
    assert _summary(by_drop.output)["rsid_conflicts"] == {
        "policy": "drop", "n_keys": 0, "n_variants": 0, "sample": []
    }
    expected = {CONFLICT_ON: "rs1", AGREED: "rs3", CONFLICT_OFF: "rs4"}
    assert _hybrid_axis_rsids(refused) == expected
    assert_hybrid_stores_match(refused, dropped)
    # Splice checks the policy recorded by the root build even when there were no disputes.
    for name in ("manifest.json", "dense/manifest.json"):
        refuse_manifest = json.loads((refused / name).read_text(encoding="utf-8"))
        drop_manifest = json.loads((dropped / name).read_text(encoding="utf-8"))
        refuse_manifest.pop("created_at")
        drop_manifest.pop("created_at")
        if name == "manifest.json":
            refuse_inputs = refuse_manifest["provenance"]["build_inputs"]
            drop_inputs = drop_manifest["provenance"]["build_inputs"]
            assert refuse_inputs.pop("rsid_conflict_policy") == "refuse"
            assert drop_inputs.pop("rsid_conflict_policy") == "drop"
        assert refuse_manifest == drop_manifest, name
    for name in ("variant_rsid_bytes.npy", "variant_rsid_rows.npy"):
        assert (refused / name).read_bytes() == (dropped / name).read_bytes(), name


@pytest.mark.parametrize("policy", ["refuse", "drop"])
def test_harvest_that_finds_no_names_counts_zero(tmp_path, policy):
    """A harvest that ran and found no names compared them all and found no
    dispute: 0 keys and 0 variants, not the null of a comparison never made."""
    source = _write_ssf(
        tmp_path / "unnamed.tsv.gz",
        [
            ("1", 100000, "A", "G", 0.5, 0.1, "."),
            ("1", 1564620, "a", "g", 0.2, 0.1, "."),
        ],
    )
    manifest = _manifest(tmp_path, [("unnamed", source)])
    store = tmp_path / "unnamed.opengwasdb"

    result = _cli(manifest, _reference(tmp_path), store, "--on-rsid-conflict", policy)

    assert result.exit_code == 0, result.output
    assert _summary(result.output)["rsid_conflicts"] == {
        "policy": policy, "n_keys": 0, "n_variants": 0, "sample": []
    }
    assert _hybrid_axis_rsids(store) == {CONFLICT_ON: "", AGREED: ""}


@pytest.mark.parametrize("policy", ["refuse", "drop"])
@pytest.mark.parametrize("mode", list(MODES))
def test_swapping_the_sources_changes_no_name(tmp_path, mode, policy):
    """The disputed variant is refused or left unnamed whichever source is
    listed first, and the variant both name alike keeps its name: no name
    depends on the manifest's order (issue #379)."""
    manifest, reference = _conflict_fixture(tmp_path, CONFLICT_ON)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    swapped = tmp_path / "swapped.tsv"
    swapped.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n", encoding="utf-8")
    assert [line.split("\t")[0] for line in swapped.read_text().splitlines()[1:]] == [
        "lower", "upper"
    ]

    outcomes = []
    for name, ordered in (("listed", manifest), ("swapped", swapped)):
        store = tmp_path / f"{name}.opengwasdb"
        result = _cli(ordered, reference, store, "--on-rsid-conflict", policy, mode=mode)
        if result.exit_code != 0:
            assert f"one routing key {CONFLICT_ON!r} with different rsids" in str(
                result.exception
            )
            outcomes.append(None)
            continue
        report = _summary(result.output)["rsid_conflicts"]
        outcomes.append((_hybrid_axis_rsids(store), report["n_keys"], report["n_variants"]))

    expected = None if policy == "refuse" else ({CONFLICT_ON: "", AGREED: "rs3"}, 1, 1)
    assert outcomes == [expected, expected]


def test_a_named_reference_reports_the_harvests_count(tmp_path):
    """A reference that names its variants still has its sources' names compared
    (#258), so the count is the harvest's: zero here, not the null of a comparison
    never made."""
    source = _write_ssf(tmp_path / "upper.tsv.gz", [("1", 100000, "A", "G", 0.5, 0.1, "rs1")])
    manifest = _manifest(tmp_path, [("upper", source)])
    named = tmp_path / "named.variant-ref.tsv.gz"
    extract_from_manifest(manifest, named)
    assert read_variant_reference(named).rsid_by_alid == {CONFLICT_ON: "rs1"}
    store = tmp_path / "named.opengwasdb"

    result = build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=named, store_id="s", release_id="r"
    )

    assert _hybrid_axis_rsids(store)[CONFLICT_ON] == "rs1"
    assert result.rsid_conflicts.as_dict() == {
        "policy": "refuse", "n_keys": 0, "n_variants": 0, "sample": []
    }


def test_sample_is_the_first_keys_in_genomic_order(tmp_path):
    """More conflicts than the sample holds: the count is all of them, the
    sample the first `RSID_CONFLICT_SAMPLE_SIZE` in genomic order -- not text
    order, which puts `2:1000000` before `2:100001` and chromosome 10 before 2,
    and not the harvest's `(rank, site)` order, which also puts 10 first."""
    from opengwasdb.variants.rsid import RSID_CONFLICT_SAMPLE_SIZE

    positions = [
        *range(100001, 100001 + RSID_CONFLICT_SAMPLE_SIZE + 2),
        # Sorts before the rest as text, after them on the genome.
        1_000_000,
    ]
    upper = _write_ssf(
        tmp_path / "upper.tsv.gz",
        [("2", pos, "A", "G", 0.5, 0.1, f"rsU{pos}") for pos in positions]
        + [("10", 5, "A", "G", 0.5, 0.1, "rsU10")],
    )
    lower = _write_ssf(
        tmp_path / "lower.tsv.gz",
        [("2", pos, "a", "g", 0.4, 0.1, f"rsL{pos}") for pos in positions]
        + [("10", 5, "a", "g", 0.4, 0.1, "rsL10")],
    )
    manifest = _manifest(tmp_path, [("upper", upper), ("lower", lower)])

    result = build_hybrid_from_vcf_manifest(
        manifest, tmp_path / "many.opengwasdb", variant_reference=_reference(tmp_path),
        store_id="s", release_id="r", on_rsid_conflict="drop",
    )

    report = result.rsid_conflicts.as_dict()
    assert report["n_keys"] == len(positions) + 1
    # Every disputed key is one off-reference variant of its own.
    assert report["n_variants"] == len(positions) + 1
    expected_keys = [f"2:{pos}:A:G" for pos in positions][:RSID_CONFLICT_SAMPLE_SIZE]
    assert [entry["key"] for entry in report["sample"]] == expected_keys
    assert report["sample"][0]["names"] == ["rsU100001", "rsL100001"]


def _build(manifest: Path, reference: Path, store: Path, **overrides: object):
    return build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=reference, store_id="s", release_id="r", **overrides
    )


def _crash_after_the_fold(
    monkeypatch: pytest.MonkeyPatch, manifest: Path, reference: Path, store: Path,
    **overrides: object,
) -> None:
    """Run a checkpointed build until the joint SE fit, which runs after the
    fold is recorded, and fail it there."""

    def _explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated crash in the joint SE fit")

    monkeypatch.setattr(hybrid_build, "_fit_joint_se", _explode)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _build(manifest, reference, store, checkpoint=True, **overrides)
    monkeypatch.undo()
    assert (checkpoint_dir_for(store) / "fold.done").exists()


class TestCheckpointedConflicts:
    def test_resume_after_the_fold_reports_the_first_run_s_conflicts(
        self, tmp_path, monkeypatch
    ):
        """A resumed run does not harvest again once the fold is recorded, so
        the count must come from the checkpoint, not be lost."""
        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_OFF)
        plain_store = tmp_path / "plain.opengwasdb"
        plain = _build(manifest, reference, plain_store, on_rsid_conflict="drop")
        assert plain.rsid_conflicts.n_keys == 1
        store = tmp_path / "resumed.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict="drop")

        resumed = _build(
            manifest, reference, store, on_rsid_conflict="drop", checkpoint=True, resume=True
        )

        assert resumed.rsid_conflicts == plain.rsid_conflicts
        assert _hybrid_axis_rsids(store) == _hybrid_axis_rsids(plain_store)

    def test_resume_after_the_fold_keeps_the_variants_its_disputes_reached(
        self, tmp_path, monkeypatch
    ):
        """`build_inputs.rsid_disputes` names the variants a disputed key reached, which a
        splice withholds a name at (ADR 0112 §7): a run resumed after the fold harvests
        nothing again, so the checkpoint keeps them, or the disputed blank would read as
        an ordinary one."""
        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_ON)
        plain_store = tmp_path / "plain.opengwasdb"
        _build(manifest, reference, plain_store, on_rsid_conflict="drop")
        store = tmp_path / "resumed.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict="drop")

        _build(manifest, reference, store, on_rsid_conflict="drop", checkpoint=True, resume=True)

        def disputes(release: Path) -> dict:
            manifest = json.loads((release / "manifest.json").read_text())
            return manifest["provenance"]["build_inputs"]["rsid_disputes"]

        assert disputes(plain_store) == {"n_keys": 1, "alids": [CONFLICT_ON]}
        assert disputes(store) == disputes(plain_store)

    def test_a_counted_dispute_without_its_variants_is_refused_before_staging(
        self, tmp_path, monkeypatch
    ):
        """The checkpoint counted a disputed key and lost the variants it reached: refused
        before the staged release is adopted (#522 fix round 2, 2)."""
        from opengwasdb.store.open import OpenGWASDBStore

        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_ON)
        store = tmp_path / "resumed.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict="drop")
        (checkpoint_dir_for(store) / "rsid_disputed.json").unlink()

        def staged(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("the staged release was adopted before the refusal")

        monkeypatch.setattr(OpenGWASDBStore, "staging", staged)
        with pytest.raises(FileNotFoundError, match=r"counted 1 disputed rsid key"):
            _build(manifest, reference, store, on_rsid_conflict="drop", checkpoint=True,
                   resume=True)

    @pytest.mark.parametrize("record", [{"alids": []}, {"alids": "1:100000:A:G"}])
    def test_a_torn_dispute_record_is_refused(self, tmp_path, monkeypatch, record):
        """The count says a disputed key reached one stored variant: a record holding none,
        or not a list of ALIDs at all, is refused, never read as no dispute or as a set of
        characters (#522 fix round 3, 1)."""
        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_ON)
        store = tmp_path / "resumed.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict="drop")
        write_json(checkpoint_dir_for(store) / "rsid_disputed.json", record)
        with pytest.raises(FileNotFoundError, match=r"rsid_disputed\.json"):
            _build(manifest, reference, store, on_rsid_conflict="drop", checkpoint=True,
                   resume=True)

    def test_resume_under_a_different_policy_is_refused(self, tmp_path, monkeypatch):
        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_OFF)
        store = tmp_path / "resumed.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict="drop")

        with pytest.raises(ValueError, match="Differing: on_rsid_conflict"):
            _build(manifest, reference, store, checkpoint=True, resume=True)

    def test_checkpoint_recorded_before_the_option_resumes_as_refuse(
        self, tmp_path, monkeypatch
    ):
        """A checkpoint written before the option existed records no policy and
        no counts; every harvest that compared names until then refused a
        conflict, and the counts it never kept are unknown, not zero."""
        manifest, reference = _agreeing_fixture(tmp_path)
        store = tmp_path / "old.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store)
        checkpoint = checkpoint_dir_for(store)
        params = read_json(checkpoint / BUILD_PARAMS)
        assert params.pop("on_rsid_conflict") == "refuse"
        write_json(checkpoint / BUILD_PARAMS, params)
        (checkpoint / RSID_CONFLICTS).unlink()

        with pytest.raises(ValueError, match="Differing: on_rsid_conflict"):
            _build(
                manifest, reference, store, on_rsid_conflict="drop", checkpoint=True, resume=True
            )
        resumed = _build(manifest, reference, store, checkpoint=True, resume=True)

        assert resumed.rsid_conflicts.as_dict() == {
            "policy": "refuse", "n_keys": None, "n_variants": None, "sample": []
        }
        assert validate_store(store).ok

    @pytest.mark.parametrize("policy", ["refuse", "drop"])
    def test_modern_checkpoint_without_its_counts_is_refused(
        self, tmp_path, monkeypatch, policy
    ):
        """A checkpoint that records the policy wrote its counts at the fold, so
        their absence is lost evidence: the resume refuses rather than report a
        count it no longer has."""
        manifest, reference = _conflict_fixture(tmp_path, CONFLICT_OFF)
        if policy == "refuse":
            manifest, reference = _agreeing_fixture(tmp_path)
        store = tmp_path / "lost.opengwasdb"
        _crash_after_the_fold(monkeypatch, manifest, reference, store, on_rsid_conflict=policy)
        (checkpoint_dir_for(store) / RSID_CONFLICTS).unlink()

        with pytest.raises(FileNotFoundError, match=RSID_CONFLICTS):
            _build(
                manifest, reference, store, on_rsid_conflict=policy, checkpoint=True,
                resume=True,
            )
        assert not store.exists()
