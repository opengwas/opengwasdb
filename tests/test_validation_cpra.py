"""`validate` judges a 0.4.0 release by spec §20.0a (#517).

Every release below is a tiny 0.4.0 build, through `build-dense-vcf --byte-genome` on the
test genome (`tests/cpra_genome.py`), with one array or manifest field then changed. Each
rule has a release that passes it and a planted fault that fails it with the rule's own
message; the plant is asserted before the verdict is. The dbSNP fixture has one valid
site outside the study axis so the real writer produces empty naming indexes (§4.0).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pysam
import pytest
from ogquery import format as reader_format
from ogquery.release import StoreRelease, open_release
from ogquery.rsid_index import MalformedRsidIndex, MissingRsidIndex

from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE, ADMISSION_COUNTS_SHA256
from opengwasdb.store.open import open_store_for_validation
from opengwasdb.validation import RULES, validate_store
from opengwasdb.validation.rule import Severity, ValidationResult
from opengwasdb.variants.axis import CPRA_AXIS, write_variant_axis
from opengwasdb.variants.normalise import CanonicalVariant
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.test_cpra_builds import build_study
from tests.test_cpra_hybrid import _build_hybrid
from tests.test_cpra_hybrid import study as study

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

CPRA_RULES = (
    "manifest.cpra_normal_form",
    "manifest.reference_sequence",
    "manifest.cpra_admission",
    "manifest.lift_reference_changed",
    "manifest.dbsnp",
    "variant_table.cpra_sidecar",
    "variant_table.source_cpra_sidecar",
    "variant_table.cpra_shape",
    "variant_table.cpra_unique",
    "variant_table.source_cpra",
    "variant_table.ref_alt",
    "variant_table.indel_left_aligned",
    "variant_table.rsid_integer_index",
    "variant_table.rsid_alias_index",
    "variant_table.rsid_dbsnp",
)
#: The rules that need no reference or dbSNP table, and so are judged on every run.
UNGIVEN = {"variant_table.rsid_dbsnp"}
#: The table's columns as tabix indexes them: chromosome, then position, `#` a header.
TABIX_COLUMNS: dict[str, Any] = {
    "seq_col": 0,
    "start_col": 1,
    "end_col": 1,
    "meta_char": "#",
    "zerobased": False,
}
#: What fails beside a manifest rule when the Store Reader refuses the declaration it judges:
#: every rule that opens the Variant Axis, which it then cannot.
AXIS_READERS = {
    "grid.eaf_side_lengths",
    "grid.planes",
    "subsets.indexed",
    "variant_table.rows",
    "manifest.dbsnp",
}
N_VARIANTS = 6
DIGEST = "a" * 64
DBSNP_REFUSAL: type[Exception] | None = getattr(reader_format, "MalformedDbsnpProvenance", None)


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


def _read_manifest(store: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((store / "manifest.json").read_text())
    return manifest


def _write_manifest(store: Path, manifest: dict[str, Any]) -> None:
    (store / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _dbsnp(digest: str, named: int = 0, aliases: int = 0) -> dict[str, Any]:
    """`provenance.dbsnp` (spec §4.0) for a release of `N_VARIANTS` rows naming `named`."""
    file = {"name": "x.gz", "bytes": 1, "md5": "b" * 32, "sha256": "c" * 64}
    return {
        "build": "157",
        "reference": "GRCh38.p14",
        "vcf": file,
        "merged": file,
        "table": {
            "format": "opengwasdb-dbsnp-rsids",
            "format_version": 2,
            "sequence_digest": digest,
        },
        "variants": {"named": named, "absent": N_VARIANTS - named, "disputed": 0},
        "aliases": aliases,
    }


def _write_rsid_files(
    store: Path,
    numbers: list[int],
    rows: list[int],
    merged: list[int],
    current: list[int],
    *,
    n_variants: int = N_VARIANTS,
) -> None:
    np.save(store / "variant_rsid_index.npy", np.array(numbers, dtype="<u4"))
    np.save(store / "variant_rsid_index_rows.npy", np.array(rows, dtype="<i4"))
    np.save(store / "variant_rsid_alias_merged.npy", np.array(merged, dtype="<u4"))
    np.save(store / "variant_rsid_alias_current.npy", np.array(current, dtype="<u4"))
    _declare_rsid_counts(store, named=len(numbers), aliases=len(merged), n_variants=n_variants)


def _declare_rsid_counts(
    store: Path, *, named: int, aliases: int, n_variants: int = N_VARIANTS
) -> None:
    manifest = _read_manifest(store)
    dbsnp = manifest["provenance"]["dbsnp"]
    dbsnp["variants"].update(named=named, absent=n_variants - named)
    dbsnp["aliases"] = aliases
    _write_manifest(store, manifest)


@pytest.fixture(scope="module")
def built(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A writer-native 0.4.0 release with a valid dbSNP table that names no study variant."""
    directory = tmp_path_factory.mktemp("study")
    table = dbsnp_writer_table(directory / "dbsnp", genome, include_study_sites=False)
    store = build_study(directory, genome, dbsnp=table)
    record = _read_manifest(store)["provenance"]["dbsnp"]
    assert record["variants"] == {"named": 0, "absent": N_VARIANTS, "disputed": 0}
    assert record["aliases"] == 0
    return store


@pytest.fixture
def release(built: Path, tmp_path: Path) -> Path:
    """A copy of the release a test may change."""
    copy = tmp_path / "release.opengwasdb"
    shutil.copytree(built, copy)
    return copy


def judge(store: Path, genome: Path | None = None, **options: Any) -> ValidationResult:
    return validate_store(store, byte_genome=genome, **options)


def verdict(result: ValidationResult, rule: str) -> str:
    """`fail`, `skip` or `pass` for one rule on the release: a rule with neither is a pass."""
    found = {f.severity for f in result.findings if f.rule == rule and f.target == "."}
    if Severity.ERROR in found:
        return "fail"
    return "skip" if Severity.SKIP in found else "pass"


def messages(result: ValidationResult, rule: str) -> list[str]:
    return [f.message for f in result.findings if f.rule == rule and f.severity is Severity.ERROR]


def rows_of(store: Path) -> list[list[str]]:
    with gzip.open(store / "variants.tsv.gz", "rt") as handle:
        return [line.rstrip("\n").split("\t") for line in handle]


def rewrite_table(store: Path, rows: list[list[str]]) -> None:
    """The Variant Table (and its tabix index) with `rows`, the sidecars as they were."""
    plain = store / "variants.tsv"
    plain.write_text("".join("\t".join(row) + "\n" for row in rows))
    pysam.tabix_compress(str(plain), str(store / "variants.tsv.gz"), force=True)
    plain.unlink()
    pysam.tabix_index(str(store / "variants.tsv.gz"), force=True, **TABIX_COLUMNS)


def rewrite_axis(store: Path, cpras: list[str], sources: list[str | None]) -> None:
    """The whole axis (table, tabix, CPRA, position and source sidecars) from `cpras`."""
    variants = [
        CanonicalVariant(c.split(":")[0], int(c.split(":")[1]), *c.split(":")[2:]) for c in cpras
    ]
    write_variant_axis(store, variants, {}, sources, series=CPRA_AXIS)


def current_cpras(store: Path) -> list[str]:
    return [row[5] for row in rows_of(store)[1:]]


def current_sources(store: Path) -> list[str | None]:
    return [None if row[7] == "." else row[7] for row in rows_of(store)[1:]]


def test_the_release_that_passes_is_what_the_tests_plant_in(release: Path, genome: Path) -> None:
    # The fixture is meaningful before anything is asserted about it: six variants, one of
    # them an indel in the AAAA run, one lifted, every rule judged and none failing.
    assert current_cpras(release) == [
        "1:100003:T:C",
        "1:100004:CA:C",
        "1:100011:C:T",
        "1:100013:C:T",
        "3:100004:CA:C",
        "3:100009:G:A",
    ]
    assert current_sources(release)[4] == "3:100007:AA:A"
    result = judge(release, genome)
    assert result.errors == []
    for rule in CPRA_RULES:
        expected = "skip" if rule in UNGIVEN else "pass"
        assert verdict(result, rule) == expected, rule


def test_every_rule_of_section_20_0a_is_registered() -> None:
    assert set(CPRA_RULES) <= {rule.name for rule in RULES}


# ---- the planted faults -----------------------------------------------------------------


def _manifest_fault(change: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
    def plant(store: Path) -> None:
        manifest = _read_manifest(store)
        change(manifest)
        _write_manifest(store, manifest)

    return plant


def _digest_upper(manifest: dict[str, Any]) -> None:
    manifest["cpra_normal_form"]["sequence"]["digest"] = manifest["cpra_normal_form"]["sequence"][
        "digest"
    ].upper()


def _assembly_grch37(manifest: dict[str, Any]) -> None:
    manifest["reference_assembly"] = "GRCh37"


def _alleles_changed(manifest: dict[str, Any]) -> None:
    manifest["cpra_normal_form"]["alleles"] = "a1_a2"


def _sha_short(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["reference_sequence"]["sha256"] = "abc"


def _reference_digest_other(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["reference_sequence"]["digest"] = "0" * 64


def _format_unknown(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["reference_sequence"]["format"] = "fasta"


def _reason_missing(manifest: dict[str, Any]) -> None:
    del manifest["provenance"]["admission"]["dropped"]["ref_mismatch"]


def _reason_extra(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["admission"]["dropped"]["invented"] = 0


def _reason_negative(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["admission"]["dropped"]["off_axis"] = -1


def _rules_old(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["admission"]["rules"] = "admission/16"


def _rules_17(manifest: dict[str, Any]) -> None:
    # A rule set the validator knows, but one that dropped lifted SNVs whose GRCh38 REF is
    # the source's other allele (#540). It never had #543's reason, so it counts none.
    manifest["provenance"]["admission"]["rules"] = "admission/17"
    del manifest["provenance"]["admission"]["dropped"]["lift_rsid_disagrees"]


def _lift_rsid_count_missing(manifest: dict[str, Any]) -> None:
    # An `admission/18` release built before #543 counted no lift_rsid_disagrees.
    del manifest["provenance"]["admission"]["dropped"]["lift_rsid_disagrees"]


def _rules_17_counting_lift_rsid(manifest: dict[str, Any]) -> None:
    # `admission/17` has no lift_rsid_disagrees: a count of it is not that rule set's.
    manifest["provenance"]["admission"]["rules"] = "admission/17"


def _rules_unknown(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["admission"]["rules"] = "admission/99"


def _dbsnp_absent(manifest: dict[str, Any]) -> None:
    del manifest["provenance"]["dbsnp"]


def _dbsnp_sum(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["dbsnp"]["variants"]["absent"] = N_VARIANTS - 1


def _dbsnp_negative(manifest: dict[str, Any]) -> None:
    # Summing right (-1 + 7 + 0 = 6) does not pass a negative count.
    manifest["provenance"]["dbsnp"]["variants"] = {
        "named": -1,
        "absent": N_VARIANTS + 1,
        "disputed": 0,
    }


def _dbsnp_named(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["dbsnp"]["variants"] = {
        "named": 2,
        "absent": N_VARIANTS - 2,
        "disputed": 0,
    }


def _dbsnp_disputed_unnamed(manifest: dict[str, Any]) -> None:
    # Under table version 2 `disputed` counts named variants; this release names none.
    assert manifest["provenance"]["dbsnp"]["table"]["format_version"] == 2
    manifest["provenance"]["dbsnp"]["variants"]["disputed"] = 1


def _dbsnp_version_1_sum(manifest: dict[str, Any]) -> None:
    # The same counts under table version 1, whose `disputed` is unnamed: they sum to 7.
    _dbsnp_disputed_unnamed(manifest)
    manifest["provenance"]["dbsnp"]["table"]["format_version"] = 1


def _dbsnp_digest(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["dbsnp"]["table"]["sequence_digest"] = "d" * 64


def _dbsnp_checksum(manifest: dict[str, Any]) -> None:
    manifest["provenance"]["dbsnp"]["vcf"]["md5"] = "B" * 32


MANIFEST_FAULTS = [
    ("manifest.cpra_normal_form", _digest_upper, "64 lower-case hex"),
    ("manifest.cpra_normal_form", _assembly_grch37, "reference_assembly 'GRCh37'"),
    (
        "manifest.cpra_normal_form",
        _alleles_changed,
        "cpra_normal_form.alleles of this release must be 'ref_alt'",
    ),
    ("manifest.reference_sequence", _sha_short, "provenance.reference_sequence.sha256 must be 64"),
    (
        "manifest.reference_sequence",
        _reference_digest_other,
        "not cpra_normal_form.sequence.digest",
    ),
    ("manifest.reference_sequence", _format_unknown, "not a Byte Genome format ogquery reads"),
    ("manifest.cpra_admission", _reason_missing, "has no key 'ref_mismatch'"),
    ("manifest.cpra_admission", _reason_extra, "has the key 'invented'"),
    (
        "manifest.cpra_admission",
        _reason_negative,
        "provenance.admission.dropped must be an object of reasons to JSON integers of at least 0",
    ),
    ("manifest.cpra_admission", _lift_rsid_count_missing, "has no key 'lift_rsid_disagrees'"),
    ("manifest.cpra_admission", _rules_old, "a rule set before admission/17"),
    ("manifest.cpra_admission", _rules_unknown, "a rule set this validator does not know"),
    ("manifest.dbsnp", _dbsnp_absent, "declares no provenance.dbsnp"),
    ("manifest.dbsnp", _dbsnp_sum, "names 5 variants"),
    ("manifest.dbsnp", _dbsnp_disputed_unnamed, "disputed is 1, more than named 0"),
    ("manifest.dbsnp", _dbsnp_version_1_sum, "names 7 variants"),
    ("manifest.dbsnp", _dbsnp_negative, "variants.named must be a JSON integer of at least 0"),
    (
        "manifest.dbsnp",
        _dbsnp_named,
        "variants.named is 2, but variant_rsid_index.npy holds 0 entries",
    ),
    ("manifest.dbsnp", _dbsnp_digest, "not cpra_normal_form.sequence.digest"),
    ("manifest.dbsnp", _dbsnp_checksum, "vcf.md5 must be 32 lower-case hex"),
]


@pytest.mark.parametrize(
    ("rule", "change", "words"),
    MANIFEST_FAULTS,
    ids=[f"{r}:{c.__name__}" for r, c, _ in MANIFEST_FAULTS],
)
def test_a_manifest_rule_fails_its_planted_fault(
    release: Path, genome: Path, rule: str, change: Callable[[dict[str, Any]], None], words: str
) -> None:
    before = _read_manifest(release)
    _manifest_fault(change)(release)
    assert _read_manifest(release) != before, "the fault is planted"
    result = judge(release, genome)
    assert verdict(result, rule) == "fail"
    # Nothing but the rule and, where the Store Reader refuses the declaration it judges,
    # the rules that read the Variant Axis it will not open.
    assert result.failed() - {rule} <= AXIS_READERS, result.failed()
    assert any(words in message for message in messages(result, rule)), messages(result, rule)


def _rules_17_and_a_reason_missing(manifest: dict[str, Any]) -> None:
    _rules_17(manifest)
    _reason_missing(manifest)


@pytest.mark.parametrize(
    ("change", "failing"),
    [
        (_rules_17, {"manifest.lift_reference_changed"}),
        # The rebuild finding stands on its own: a fault elsewhere in the Admission
        # declaration fails its own rule beside it, and hides nothing.
        (
            _rules_17_and_a_reason_missing,
            {"manifest.cpra_admission", "manifest.lift_reference_changed"},
        ),
        # #543's count is not one admission/17 has.
        (
            _rules_17_counting_lift_rsid,
            {"manifest.cpra_admission", "manifest.lift_reference_changed"},
        ),
    ],
    ids=["alone", "beside-a-missing-reason", "counting-lift-rsid"],
)
def test_a_release_built_under_admission_17_is_found_to_need_a_rebuild(
    release: Path, genome: Path, change: Callable[[dict[str, Any]], None], failing: set[str]
) -> None:
    """#540: a 0.4.0 release whose rules are `admission/17` dropped every lifted SNV whose
    GRCh38 REF is its source's other allele, and (#542) every hm 14-16 row, so
    `manifest.lift_reference_changed` fails it, and no other rule does."""
    _manifest_fault(change)(release)
    assert _read_manifest(release)["provenance"]["admission"]["rules"] == "admission/17"
    result = judge(release, genome)
    assert result.failed() == failing
    if change is _rules_17_counting_lift_rsid:
        assert any(
            "has the key 'lift_rsid_disagrees'" in message
            for message in messages(result, "manifest.cpra_admission")
        ), messages(result, "manifest.cpra_admission")
    [message] = messages(result, "manifest.lift_reference_changed")
    assert message.startswith(
        "provenance.admission.rules is 'admission/17': this release was built before lifted "
        "SNVs whose GRCh38 REF is the source's other allele were kept"
    )
    # #542: it also dropped every hm 14-16 row, which admission/18 keeps where it checks
    # out against dbSNP.
    assert "every GWAS-SSF row whose hm_code is 14, 15 or 16 as hm_unplaced" in message


def test_a_stamp_of_0_4_0_without_cpra_normal_form_fails_the_stamp_rule(release: Path) -> None:
    _manifest_fault(lambda m: m.pop("cpra_normal_form"))(release)
    result = judge(release)
    assert verdict(result, "manifest.format_stamp") == "fail"
    assert "carries no cpra_normal_form" in messages(result, "manifest.format_stamp")[0]
    # the rules that read the declaration are skipped behind it, not passed
    assert verdict(result, "manifest.cpra_normal_form") == "skip"


def test_an_earlier_stamp_carrying_cpra_normal_form_fails_the_stamp_rule(release: Path) -> None:
    _manifest_fault(lambda m: m.update(format_version="0.3.0"))(release)
    result = judge(release)
    assert verdict(result, "manifest.format_stamp") == "fail"
    assert "carries cpra_normal_form" in messages(result, "manifest.format_stamp")[0]


# ---- the Variant Table rules ------------------------------------------------------------


def _cell(store: Path, row: int, column: int, value: str) -> None:
    rows = rows_of(store)
    assert rows[row + 1][column] != value, "the fault is planted"
    rows[row + 1][column] = value
    rewrite_table(store, rows)


def _ref_column_not_the_cpras(store: Path) -> None:
    _cell(store, 3, 3, "G")


def _table_cpra_unshaped(store: Path) -> None:
    # 1:100013:C:T -> 1:100013:CA:TA: `trim_alleles` would trim it; sidecars follow the table
    cpras = current_cpras(store)
    cpras[3] = "1:100013:CA:TA"
    rewrite_axis(store, cpras, current_sources(store))


def _table_repeats_a_cpra(store: Path) -> None:
    rows = rows_of(store)
    rows[4] = [*rows[3][:2], rows[4][2], *rows[3][3:]]  # variant 2's CPRA again, as variant 3
    rewrite_table(store, rows)


def _state_flipped(store: Path) -> None:
    state = np.load(store / "variant_source_cpra_state.npy")
    state[0] = 0
    np.save(store / "variant_source_cpra_state.npy", state)


def _lift_without_any_source(store: Path) -> None:
    rewrite_axis(store, current_cpras(store), [None] * N_VARIANTS)


def _unlifted_with_another_locus(store: Path) -> None:
    _manifest_fault(
        lambda m: (m["provenance"].pop("chain_file"), m["provenance"].pop("lift", None))
    )(store)


def _wrong_ref(store: Path) -> None:
    cpras = current_cpras(store)
    cpras[0] = "1:100003:G:C"  # the genome carries T at 100003
    rewrite_axis(store, cpras, current_sources(store))


def _unaligned_indel(store: Path) -> None:
    cpras = current_cpras(store)
    cpras[1] = "1:100007:AA:A"  # REF is right, but the deletion shifts left to 100004:CA:C
    rewrite_axis(store, cpras, current_sources(store))


#: What a fault planted in the table alone also fails: the sidecars then disagree with it.
_TABLE_ONLY = {
    "variant_table.cpra_sidecar",
    "variant_table.position_sidecar",
    "variant_table.sequence",
}
TABLE_FAULTS = [
    ("variant_table.cpra_sidecar", _ref_column_not_the_cpras, "is not their CPRA's own field"),
    ("variant_table.cpra_shape", _table_cpra_unshaped, "would name '1:100013:C:T'"),
    (
        "variant_table.cpra_unique",
        _table_repeats_a_cpra,
        "two rows of variants.tsv.gz hold one CPRA",
    ),
    ("variant_table.source_cpra_sidecar", _state_flipped, "the source_cpra sidecar names 1 row(s)"),
    ("variant_table.source_cpra", _lift_without_any_source, "none of the 6 rows"),
    (
        "variant_table.source_cpra",
        _unlifted_with_another_locus,
        "records no liftover, but 1 row(s)",
    ),
]


@pytest.mark.parametrize(
    ("rule", "plant", "words"), TABLE_FAULTS, ids=[f"{r}:{p.__name__}" for r, p, _ in TABLE_FAULTS]
)
def test_a_table_rule_fails_its_planted_fault(
    release: Path, genome: Path, rule: str, plant: Callable[[Path], None], words: str
) -> None:
    before = {p.name: p.read_bytes() for p in release.iterdir() if p.is_file()}
    plant(release)
    after = {p.name: p.read_bytes() for p in release.iterdir() if p.is_file()}
    assert after != before, "the fault is planted"
    result = judge(release, genome)
    assert verdict(result, rule) == "fail"
    # Nothing fails beside the rule but what a fault planted in the table alone leaves
    # disagreeing with the sidecars beside it.
    also = _TABLE_ONLY - {rule} if plant is _table_repeats_a_cpra else set()
    assert result.failed() - {rule} == also, result.failed()
    assert any(words in message for message in messages(result, rule)), messages(result, rule)


def test_the_repeated_cpra_is_named_with_both_rows(release: Path) -> None:
    _table_repeats_a_cpra(release)
    [message] = messages(judge(release), "variant_table.cpra_unique")
    assert "'1:100011:C:T' is held by rows 2 and 3" in message


# ---- the sampled REF check, and --byte-genome ---------------------------------------------


def test_a_planted_wrong_ref_fails_ref_alt_with_the_byte_genome_and_is_skipped_without_it(
    release: Path, genome: Path
) -> None:
    _wrong_ref(release)
    assert current_cpras(release)[0] == "1:100003:G:C"
    with_genome = judge(release, genome)
    assert verdict(with_genome, "variant_table.ref_alt") == "fail"
    assert (
        "1:100003:G:C has REF 'G', but the sequence carries 'T'"
        in messages(with_genome, "variant_table.ref_alt")[0]
    )
    # the indel rule runs after it, so it is skipped behind it, not passed
    assert verdict(with_genome, "variant_table.indel_left_aligned") == "skip"
    without = judge(release)
    for rule in ("variant_table.ref_alt", "variant_table.indel_left_aligned"):
        assert verdict(without, rule) == "skip"
    [skip] = [f for f in without.findings if f.rule == "variant_table.ref_alt"]
    assert "--byte-genome" in skip.message


def test_a_byte_genome_of_another_sequence_fails_ref_alt_naming_both_digests(
    release: Path, genome: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.bytes"
    from ogquery.genome import ByteGenome, write_byte_genome

    bases = "ACGT" * 50_000
    write_byte_genome(other, [("1", [bases]), ("3", [bases])], assembly="GRCh38", provenance={})
    with ByteGenome.open(other) as ours, ByteGenome.open(genome) as theirs:
        assert ours.digest() != theirs.digest()
        both = (ours.digest(), theirs.digest())
    result = judge(release, other)
    assert verdict(result, "variant_table.ref_alt") == "fail"
    message = messages(result, "variant_table.ref_alt")[0]
    assert all(digest in message for digest in both)


def test_an_indel_that_can_shift_left_fails_indel_left_aligned(release: Path, genome: Path) -> None:
    _unaligned_indel(release)
    assert current_cpras(release)[1] == "1:100007:AA:A"
    result = judge(release, genome)
    assert verdict(result, "variant_table.ref_alt") == "pass"
    assert verdict(result, "variant_table.indel_left_aligned") == "fail"
    assert (
        "1:100007:AA:A normalises to 1:100004:CA:C"
        in messages(result, "variant_table.indel_left_aligned")[0]
    )


def test_the_sample_is_every_row_up_to_its_size_and_is_the_seeds_above_it() -> None:
    from opengwasdb.validation.rules.cpra_reference import sample

    rows = np.arange(10, dtype=np.int64)
    assert sample(rows, 10, 0).tolist() == rows.tolist()
    drawn = sample(rows, 4, 7)
    assert len(drawn) == 4 and drawn.tolist() == sorted(drawn.tolist())
    assert sample(rows, 4, 7).tolist() == drawn.tolist()
    assert sample(rows, 4, 8).tolist() != drawn.tolist()


# ---- the rsid rules -----------------------------------------------------------------------


def _name_a_row(
    store: Path, *, numbers: list[int], rows: list[int], table_rows: dict[int, str]
) -> None:
    """The index names `rows` by `numbers`, and the table's rsid cells are `table_rows`."""
    _write_rsid_files(store, numbers, rows, [], [])
    table = rows_of(store)
    for row, rsid in table_rows.items():
        table[row + 1][6] = rsid
    rewrite_table(store, table)


def test_a_release_whose_index_names_rows_the_table_names_passes(
    release: Path, genome: Path
) -> None:
    _name_a_row(
        release, numbers=[5, 5, 9], rows=[0, 3, 2], table_rows={0: "rs5", 3: "rs5", 2: "rs9"}
    )
    result = judge(release, genome)
    assert verdict(result, "variant_table.rsid_integer_index") == "pass"
    assert verdict(result, "manifest.dbsnp") == "pass"


def _index_unsorted(store: Path) -> None:
    _write_rsid_files(store, [9, 5], [0, 1], [], [])


def test_an_unsorted_integer_index_does_not_stop_independent_validation(
    release: Path, genome: Path
) -> None:
    _index_unsorted(release)
    _write_rsid_files_alias_only(release)
    _declare_rsid_counts(release, named=2, aliases=1)
    if DBSNP_REFUSAL is not None:
        with pytest.raises(MalformedRsidIndex, match="must be sorted"):
            open_release(release).query()

    result = judge(release, genome)
    assert result.failed() == {"variant_table.rsid_integer_index"}
    assert result.skipped["variant_table.rsid_alias_index"] == (
        "variant_table.rsid_integer_index",
    )
    assert "variant_table.rsid_integer_index" in result.skipped["variant_table.rsid_dbsnp"]
    assert verdict(result, "variant_table.cpra_sidecar") == "pass"


@pytest.mark.parametrize("has_aliases", [False, True], ids=["empty", "merged"])
def test_selecting_only_the_alias_rule_still_fails_with_an_unsorted_integer_index(
    release: Path, has_aliases: bool,
) -> None:
    _index_unsorted(release)
    if has_aliases:
        _write_rsid_files_alias_only(release)
        _declare_rsid_counts(release, named=2, aliases=1)

    assert np.load(release / "variant_rsid_index.npy").tolist() == [9, 5]
    alias_count = int(has_aliases)
    assert np.load(release / "variant_rsid_alias_merged.npy").size == alias_count
    assert np.load(release / "variant_rsid_alias_current.npy").size == alias_count

    integer, alias = "variant_table.rsid_integer_index", "variant_table.rsid_alias_index"
    inversion = "falls at entry 1: rs5 after rs9"
    result = validate_store(release, rules=[alias])
    assert result.failed() == {alias}
    assert inversion in messages(result, alias)[0]
    both = validate_store(release, rules=[integer, alias])
    assert both.failed() == {integer}
    assert inversion in messages(both, integer)[0]
    assert both.skipped[alias] == (integer,)


@pytest.mark.parametrize("aliases", [[], [(2, 5)]], ids=["empty", "merged"])
def test_selecting_only_the_alias_rule_checks_the_integer_index_against_the_table(
    release: Path, aliases: list[tuple[int, int]],
) -> None:
    integer, alias = "variant_table.rsid_integer_index", "variant_table.rsid_alias_index"
    empty = validate_store(release, rules=[integer, alias])
    assert empty.ok and not empty.skipped
    _release_naming(release, {1: 5}, aliases)
    assert validate_store(release, rules=[alias]).ok
    np.save(release / "variant_rsid_index_rows.npy", np.array([0], dtype="<i4"))

    mismatch = "row 0: the index names rs5, variants.tsv.gz None"
    single = validate_store(release, rules=[alias])
    assert single.failed() == {alias}
    assert mismatch in messages(single, alias)[0]
    both = validate_store(release, rules=[integer, alias])
    assert both.failed() == {integer}
    assert mismatch in messages(both, integer)[0]
    assert both.skipped[alias] == (integer,)


def _index_zero(store: Path) -> None:
    _write_rsid_files(store, [0], [0], [], [])


def _index_row_outside(store: Path) -> None:
    _write_rsid_files(store, [5], [N_VARIANTS], [], [])


def _index_dtype(store: Path) -> None:
    np.save(store / "variant_rsid_index.npy", np.array([], dtype="<u8"))


def _index_names_a_row_the_table_does_not(store: Path) -> None:
    _write_rsid_files(store, [5], [0], [], [])


def _index_missing(store: Path) -> None:
    (store / "variant_rsid_index_rows.npy").unlink()


def test_missing_dbsnp_with_sidecars_is_attributed_to_the_manifest_rule(
    release: Path, genome: Path
) -> None:
    _manifest_fault(_dbsnp_absent)(release)
    if DBSNP_REFUSAL is not None:
        with pytest.raises(DBSNP_REFUSAL, match="must declare provenance.dbsnp"):
            open_release(release)
    result = judge(release, genome)
    assert result.failed() == {"manifest.dbsnp"}
    assert verdict(result, "variant_table.rows") == "pass"
    assert result.skipped["variant_table.rsid_dbsnp"] == ("manifest.dbsnp",)


def test_missing_alias_sidecar_is_attributed_to_the_alias_rule(
    release: Path, genome: Path
) -> None:
    (release / "variant_rsid_alias_merged.npy").unlink()
    if DBSNP_REFUSAL is not None:
        with pytest.raises(MissingRsidIndex, match="variant_rsid_alias_merged.npy"):
            open_release(release)
    result = judge(release, genome)
    assert result.failed() == {"variant_table.rsid_alias_index"}
    assert messages(result, "variant_table.rsid_alias_index") == [
        "variant_rsid_alias_merged.npy is missing"
    ]
    assert result.skipped["variant_table.rsid_dbsnp"] == ("variant_table.rsid_alias_index",)


def _index_rows_tied_falling(store: Path) -> None:
    _write_rsid_files(store, [5, 5], [3, 1], [], [])


INDEX_FAULTS = [
    (_index_unsorted, "falls at entry 1"),
    (_index_zero, "is rs0"),
    (_index_row_outside, "not a row of the release"),
    (_index_dtype, "is <u8, not <u4"),
    (_index_names_a_row_the_table_does_not, "names 1 row(s) otherwise than variants.tsv.gz does"),
    (_index_missing, "variant_rsid_index_rows.npy is missing"),
    (_index_rows_tied_falling, "does not rise at entry 1, within rs5"),
]


@pytest.mark.parametrize(
    ("plant", "words"), INDEX_FAULTS, ids=[p.__name__ for p, _ in INDEX_FAULTS]
)
def test_the_rsid_integer_index_fails_each_planted_fault(
    release: Path, genome: Path, plant: Callable[[Path], None], words: str
) -> None:
    plant(release)
    result = judge(release, genome)
    assert result.failed() == {"variant_table.rsid_integer_index"}
    assert any(words in m for m in messages(result, "variant_table.rsid_integer_index"))


def test_a_release_with_no_rsid_index_fails_the_rules_that_require_it(release: Path) -> None:
    # What the builders write today, before #524 stage B: no index, no `provenance.dbsnp`.
    for name in (
        "variant_rsid_index.npy",
        "variant_rsid_index_rows.npy",
        "variant_rsid_alias_merged.npy",
        "variant_rsid_alias_current.npy",
    ):
        (release / name).unlink()
    _manifest_fault(_dbsnp_absent)(release)
    result = judge(release)
    for rule in (
        "manifest.dbsnp",
        "variant_table.rsid_integer_index",
        "variant_table.rsid_alias_index",
    ):
        assert verdict(result, rule) == "fail", rule


def test_the_alias_index_passes_when_every_current_rsid_is_in_the_store(
    release: Path, genome: Path
) -> None:
    _name_a_row(release, numbers=[5], rows=[0], table_rows={0: "rs5"})
    _write_rsid_files(release, [5], [0], [2, 3], [5, 5])
    result = judge(release, genome)
    assert result.ok
    assert verdict(result, "variant_table.rsid_alias_index") == "pass"


def _alias_current_absent(store: Path) -> None:
    _name_a_row(store, numbers=[5], rows=[0], table_rows={0: "rs5"})
    _write_rsid_files(store, [5], [0], [2], [7])


def _alias_merged_is_a_name(store: Path) -> None:
    _name_a_row(store, numbers=[5], rows=[0], table_rows={0: "rs5"})
    _write_rsid_files(store, [5], [0], [5], [5])


def _alias_not_rising(store: Path) -> None:
    _name_a_row(store, numbers=[5], rows=[0], table_rows={0: "rs5"})
    _write_rsid_files(store, [5], [0], [3, 3], [5, 5])


def _alias_rs0(store: Path) -> None:
    _write_rsid_files(store, [], [], [0], [0])


def _alias_lengths(store: Path) -> None:
    np.save(store / "variant_rsid_alias_current.npy", np.array([1], dtype="<u4"))


ALIAS_FAULTS = [
    (_alias_current_absent, "alias rs2 -> rs7: the current rsid is not in"),
    (_alias_merged_is_a_name, "alias rs5 -> rs5: the merged rsid is in"),
    (_alias_not_rising, "does not strictly rise at entry 1"),
    (_alias_rs0, "is rs0"),
    (
        _alias_lengths,
        "variant_rsid_alias_merged.npy has 0 entries but variant_rsid_alias_current.npy has 1",
    ),
]


@pytest.mark.parametrize(
    ("plant", "words"), ALIAS_FAULTS, ids=[p.__name__ for p, _ in ALIAS_FAULTS]
)
def test_the_rsid_alias_index_fails_each_planted_fault(
    release: Path, genome: Path, plant: Callable[[Path], None], words: str
) -> None:
    plant(release)
    result = judge(release, genome)
    assert result.failed() == {"variant_table.rsid_alias_index"}
    assert any(words in m for m in messages(result, "variant_table.rsid_alias_index"))


def test_rsid_dbsnp_is_not_run_without_a_table(release: Path, genome: Path) -> None:
    result = judge(release, genome)
    [skip] = [f for f in result.findings if f.rule == "variant_table.rsid_dbsnp"]
    assert skip.severity is Severity.SKIP
    assert "--dbsnp" in skip.message


# ---- series dispatch and the envelope -----------------------------------------------------


def _judged_rules(store: Path) -> set[str]:
    from opengwasdb.store.open import open_store
    from opengwasdb.validation.rule import Kind, ValidationOptions
    from opengwasdb.validation.validate import release_targets

    opened = open_store(store, refuse_declarations=False)
    [release, *_rest] = release_targets(opened, ValidationOptions())
    return {rule.name for rule in RULES if Kind.RELEASE in rule.kinds and rule.applies_to(release)}


ALID_RULES = {
    "variant_table.alid_index",
    "variant_table.alid_sidecar",
    "variant_table.source_alid_sidecar",
    "variant_table.rsid_index",
    "variant_table.rsid_rows",
    "variant_table.indel_order",
    "variant_table.source_alid",
    "sqlite.variant_aliases",
}


def test_a_0_4_0_release_is_not_judged_by_the_0_3_rules_that_name_an_alid(
    release: Path, genome: Path, tmp_path: Path
) -> None:
    judged = _judged_rules(release)
    assert not judged & ALID_RULES
    assert set(CPRA_RULES) <= judged
    assert not any("alid" in e.lower() for e in judge(release, genome).errors)


def test_a_0_3_0_release_is_judged_by_the_0_3_rules_and_by_none_of_0_4_0s(tmp_path: Path) -> None:
    from tests.test_cpra_builds import build_study as build

    bundle = build(tmp_path / "bundle", None, hg19_rows=[])
    assert _read_manifest(bundle)["format_version"] == "0.3.0"
    judged = _judged_rules(bundle)
    assert {
        "variant_table.alid_sidecar",
        "variant_table.source_alid_sidecar",
        "variant_table.rsid_index",
        "variant_table.indel_order",
    } <= judged
    assert not judged & set(CPRA_RULES)
    assert judge(bundle).ok


def test_the_envelope_of_a_0_4_0_release_has_the_cpra_files_and_never_the_alid_names() -> None:
    from opengwasdb.store.open import envelope_at
    from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout

    for layout in PrimaryStorageLayout:
        files = envelope_at(layout, "0.4.0", CompletionState.OBSERVED_ONLY, dense_component=False)
        assert {
            "variant_cpra_utf8.npy",
            "variant_cpra_offsets.npy",
            "variant_cpra_keys.npy",
            "variant_cpra_order.npy",
            "variant_source_cpra_state.npy",
            "variant_source_cpra_utf8.npy",
            "variant_source_cpra_offsets.npy",
            "variant_position.npy",
            "variant_rsid_index.npy",
            "variant_rsid_index_rows.npy",
            "variant_rsid_alias_merged.npy",
            "variant_rsid_alias_current.npy",
        } <= files, layout
        assert not {
            f
            for f in files
            if "alid" in f or f.startswith(("variant_rsid_bytes", "variant_rsid_rows"))
        }
        before = envelope_at(layout, "0.3.0", CompletionState.OBSERVED_ONLY, dense_component=False)
        assert "variant_alid_keys.npy" in before and not {f for f in before if "cpra" in f}


def test_a_release_of_0_4_0_carrying_an_alid_file_fails_the_closed_envelope(release: Path) -> None:
    (release / "variant_alid_keys.npy").write_bytes(b"")
    result = judge(release)
    assert verdict(result, "envelope.closed") == "fail"


# ---- review fixes, round 1 -----------------------------------------------------------------


def test_a_reference_sequence_fault_does_not_fail_manifest_dbsnp_with_its_message(
    release: Path, genome: Path
) -> None:
    _manifest_fault(_reference_digest_other)(release)
    result = judge(release, genome)
    assert verdict(result, "manifest.reference_sequence") == "fail"
    assert verdict(result, "manifest.dbsnp") == "skip"


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("table", "format_version", 3, "format_version must be the integer 1 or 2"),
        ("table", "format_version", True, "format_version must be the integer 1 or 2"),
        ("table", "format_version", 2.0, "format_version must be the integer 1 or 2"),
        ("table", "format", "other", "format must be 'opengwasdb-dbsnp-rsids'"),
        ("vcf", "bytes", -1, "vcf.bytes must be a JSON integer of at least 0"),
        ("merged", "bytes", -1, "merged.bytes must be a JSON integer of at least 0"),
    ],
)
def test_manifest_dbsnp_rejects_the_same_declarations_as_the_reader(
    release: Path, section: str, field: str, value: object, message: str
) -> None:
    rule = "manifest.dbsnp"
    assert validate_store(release, rules=[rule]).ok
    manifest = _read_manifest(release)
    manifest["provenance"]["dbsnp"][section][field] = value
    _write_manifest(release, manifest)
    if DBSNP_REFUSAL is not None:
        with pytest.raises(DBSNP_REFUSAL, match=message):
            with open_release(release).query():
                pass
    result = validate_store(release, rules=[rule])
    assert result.failed() == {rule}
    assert message in messages(result, rule)[0]


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_manifest_dbsnp_compares_lengths_without_mapping_the_rsid_arrays(
    release: Path, monkeypatch: pytest.MonkeyPatch, version: tuple[int, int]
) -> None:
    _declare_rsid_counts(release, named=2, aliases=0)
    with (release / "variant_rsid_index.npy").open("wb") as stream:
        np.lib.format.write_array(stream, np.array([], dtype="<u4"), version=version)
    original = np.lib.format.open_memmap

    def open_other_sidecar(filename: str | Path, *args: Any, **kwargs: Any) -> np.memmap:
        assert not Path(filename).name.startswith("variant_rsid_")
        return original(filename, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", open_other_sidecar)
    rule = "manifest.dbsnp"
    result = validate_store(release, rules=[rule])
    assert result.failed() == {rule}
    assert messages(result, rule) == [
        "provenance.dbsnp.variants.named is 2, but variant_rsid_index.npy holds 0 entries"
    ]


def test_manifest_dbsnp_bounds_the_header_read(
    release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = release / "variant_rsid_index.npy"
    sidecar.write_bytes(np.lib.format.magic(2, 0) + (2**32 - 1).to_bytes(4, "little"))
    opened = Path.open
    reads = []

    def guard(path: Path, *args: Any, **kwargs: Any) -> BinaryIO:
        stream = opened(path, *args, **kwargs)
        if path == sidecar:
            read = stream.read

            def bounded(size: int = -1) -> bytes:
                reads.append(size)
                assert 0 <= size <= 10_000, f"requested {size} bytes from the rsid sidecar"
                return read(size)

            monkeypatch.setattr(stream, "read", bounded)
        return stream

    monkeypatch.setattr(Path, "open", guard)
    result = validate_store(release, rules=["manifest.dbsnp"])
    assert reads
    assert result.ok, result.errors


def _repeat_across_blocks(store: Path) -> None:
    """70,000 distinct CPRAs, three of them at one position (rows 65,534 to 65,536), then
    row 65,536 given row 65,534's CPRA: a repeat that neither sits beside its twin nor shares
    a block of 65,536 rows with it, and that keeps the table in position order."""
    site = 100 + 65_534
    cpras = [f"1:{100 + i}:A:C" for i in range(65_534)]
    cpras += [f"1:{site}:A:{alt}" for alt in "CGT"]
    cpras += [f"1:{site + 1 + i}:A:C" for i in range(70_000 - len(cpras))]
    rewrite_axis(store, cpras, [None] * len(cpras))
    _declare_rsid_counts(store, named=0, aliases=0, n_variants=len(cpras))
    rows = rows_of(store)
    assert len({row[5] for row in rows[1:]}) == 70_000, "distinct before the plant"
    rows[65_537] = [*rows[65_535][:2], rows[65_537][2], *rows[65_535][3:]]
    rewrite_table(store, rows)


def test_a_repeated_cpra_across_blocks_fails_cpra_unique_naming_both_rows(
    release: Path,
) -> None:
    _repeat_across_blocks(release)
    result = validate_store(release, rules=["variant_table.cpra_unique"])
    [message] = messages(result, "variant_table.cpra_unique")
    assert "'1:65634:A:C' is held by rows 65534 and 65536" in message


def test_an_alias_whose_index_is_absent_fails_the_alias_rule(release: Path, genome: Path) -> None:
    for name in ("variant_rsid_index.npy", "variant_rsid_index_rows.npy"):
        (release / name).unlink()
    _write_rsid_files_alias_only(release)
    _declare_rsid_counts(release, named=0, aliases=1)
    result = judge(release, genome)
    assert [f.rule for f in result.findings if f.severity is Severity.ERROR] == [
        "variant_table.rsid_integer_index",
        "variant_table.rsid_integer_index",
        "variant_table.rsid_alias_index",
    ]
    assert any(
        "absent or unreadable" in m for m in messages(result, "variant_table.rsid_alias_index")
    )


def _write_rsid_files_alias_only(store: Path) -> None:
    np.save(store / "variant_rsid_alias_merged.npy", np.array([2], dtype="<u4"))
    np.save(store / "variant_rsid_alias_current.npy", np.array([7], dtype="<u4"))


def test_a_0_4_0_sidecar_message_says_cpra(release: Path, genome: Path) -> None:
    keys = np.load(release / "variant_cpra_keys.npy")
    np.save(release / "variant_cpra_keys.npy", keys[::-1].copy())
    state = np.load(release / "variant_source_cpra_state.npy")
    state[0] = 7
    np.save(release / "variant_source_cpra_state.npy", state)
    result = judge(release, genome)
    shown = messages(result, "variant_table.cpra_sidecar") + messages(
        result, "variant_table.source_cpra_sidecar"
    )
    assert shown and not any("alid" in m.lower() for m in shown), shown


VCF_SHA = "c" * 64
MERGED_SHA = "e" * 64


def _derived_table(
    out: Path, digest: str, snvs: dict[str, int], merges: list[tuple[int, int]]
) -> Path:
    """A derived dbSNP table (`DbsnpRsids` reads it) holding SNVs `snvs` (CPRA -> rs number)
    and `merges` (merged, current), written to the layout `variants/dbsnp.py` documents and
    refused by its reader if it is wrong."""
    from ogquery.identity import chromosome_rank

    from opengwasdb.variants import dbsnp

    out.mkdir()
    keys = sorted(
        (
            int(
                dbsnp.snv_keys(
                    [chromosome_rank(c.split(":")[0])],
                    [int(c.split(":")[1])],
                    [dbsnp.BASE_CODE[c.split(":")[2]]],
                    [dbsnp.BASE_CODE[c.split(":")[3]]],
                )[0]
            ),
            rs,
        )
        for c, rs in snvs.items()
    )
    arrays = {
        dbsnp.SNV_KEY: np.array([k for k, _ in keys], dtype="<u8"),
        dbsnp.SNV_RSID: np.array([r for _, r in keys], dtype=dbsnp.RSID_DTYPE),
        dbsnp.OTHER_SITE: np.zeros(0, dtype="<u8"),
        dbsnp.OTHER_ALLELES_UTF8: np.zeros(0, dtype="u1"),
        dbsnp.OTHER_ALLELES_OFFSETS: np.zeros(1, dtype="<u8"),
        dbsnp.OTHER_RSID: np.zeros(0, dtype=dbsnp.RSID_DTYPE),
        dbsnp.MERGED_RSID: np.array([m for m, _ in sorted(merges)], dtype=dbsnp.RSID_DTYPE),
        dbsnp.MERGED_CURRENT_RSID: np.array([c for _, c in sorted(merges)], dtype=dbsnp.RSID_DTYPE),
    }
    for name, array in arrays.items():
        np.save(out / name, array)
    for name in (dbsnp.DISPUTES, dbsnp.NOT_FORMED, dbsnp.RESPELT):
        with gzip.open(out / name, "wt") as handle:
            handle.write("")
    (out / dbsnp.PROVENANCE).write_text(
        json.dumps(
            {
                "format": dbsnp.FORMAT_NAME,
                "format_version": dbsnp.FORMAT_VERSION,
                "dbsnp": {"vcf": {"sha256": VCF_SHA}, "merged": {"sha256": MERGED_SHA}},
                "byte_genome": {"sequence_digest": digest},
            }
        )
    )
    dbsnp.DbsnpRsids(out)  # the reader's own checks: the fixture is a table it accepts
    return out


def _release_naming(store: Path, named: dict[int, int], aliases: list[tuple[int, int]]) -> None:
    """The release names rows `named` (row -> rs number) in table and index, holds `aliases`,
    and declares the dbSNP release the table above derives from."""
    rows = sorted(named.items(), key=lambda item: (item[1], item[0]))
    _write_rsid_files(
        store,
        [rs for _, rs in rows],
        [row for row, _ in rows],
        [m for m, _ in sorted(aliases)],
        [c for _, c in sorted(aliases)],
    )
    table = rows_of(store)
    for row, rs in named.items():
        table[row + 1][6] = f"rs{rs}"
    rewrite_table(store, table)
    manifest = _read_manifest(store)
    digest = manifest["cpra_normal_form"]["sequence"]["digest"]
    entry = _dbsnp(digest, named=len(named), aliases=len(aliases))
    entry["vcf"] = {**entry["vcf"], "sha256": VCF_SHA}
    entry["merged"] = {**entry["merged"], "sha256": MERGED_SHA}
    manifest["provenance"]["dbsnp"] = entry
    _write_manifest(store, manifest)


def _digest(store: Path) -> str:
    digest: str = _read_manifest(store)["cpra_normal_form"]["sequence"]["digest"]
    return digest


def test_rsid_dbsnp_passes_when_every_sampled_rsid_is_the_tables(
    release: Path, genome: Path, tmp_path: Path
) -> None:
    _release_naming(release, {0: 5, 3: 9}, [(2, 5)])
    table = _derived_table(
        tmp_path / "t",
        _digest(release),
        {"1:100003:T:C": 5, "1:100013:C:T": 9},
        [(2, 5), (3, 99)],  # (3 -> 99): its current rsid is not in this release: left out
    )
    result = judge(release, genome, dbsnp=table)
    assert result.errors == []
    assert verdict(result, "variant_table.rsid_dbsnp") == "pass"


def test_rsid_dbsnp_fails_a_row_named_otherwise_than_the_table_names_it(
    release: Path, genome: Path, tmp_path: Path
) -> None:
    _release_naming(release, {0: 5, 3: 9}, [])
    table = _derived_table(
        tmp_path / "t", _digest(release), {"1:100003:T:C": 6, "1:100013:C:T": 9}, []
    )
    result = judge(release, genome, dbsnp=table)
    assert verdict(result, "variant_table.rsid_dbsnp") == "fail"
    [message] = messages(result, "variant_table.rsid_dbsnp")
    assert "row 0: 1:100003:T:C has rs5 in the index, but dbSNP's is rs6" in message


def test_rsid_dbsnp_fails_a_missing_alias_and_another_dbsnp_release(
    release: Path, genome: Path, tmp_path: Path
) -> None:
    _release_naming(release, {0: 5}, [])
    table = _derived_table(tmp_path / "t", _digest(release), {"1:100003:T:C": 5}, [(2, 5)])
    result = judge(release, genome, dbsnp=table)
    assert any(
        "alias index holds 0 pair(s)" in m for m in messages(result, "variant_table.rsid_dbsnp")
    )
    other = _derived_table(tmp_path / "u", "f" * 64, {"1:100003:T:C": 5}, [])
    result = judge(release, genome, dbsnp=other)
    assert any("sequence digest" in m for m in messages(result, "variant_table.rsid_dbsnp"))
    # A release named from a version-1 table (disputes withheld) is not this table's.
    manifest = _read_manifest(release)
    manifest["provenance"]["dbsnp"]["table"]["format_version"] = 1
    _write_manifest(release, manifest)
    result = judge(release, genome, dbsnp=table)
    assert any(
        "format_version is 2, but the release's provenance.dbsnp names 1" in m
        for m in messages(result, "variant_table.rsid_dbsnp")
    )


def test_a_hybrids_declarations_are_equal_in_both_manifests(cpra_hybrid: Path) -> None:
    rule = "manifest.cpra_admission"
    assert validate_store(cpra_hybrid, rules=[rule]).ok
    component = cpra_hybrid / "dense"
    manifest = _read_manifest(component)
    manifest["provenance"]["admission"]["dropped"]["ref_mismatch"] += 1
    _write_manifest(component, manifest)
    result = validate_store(cpra_hybrid, rules=[rule])
    assert result.failed() == {"manifest.loads"}
    [finding] = result.findings
    assert str(cpra_hybrid / "manifest.json") in finding.message
    assert str(component / "manifest.json") in finding.message
    assert "provenance.admission must each be equal in its two manifests" in finding.message


@pytest.fixture
def cpra_hybrid(study: tuple[Path, Path, Path, Path], tmp_path: Path) -> Path:
    """An actual CPRA Hybrid with the writer's shared axis and Dense manifest."""
    return _build_hybrid(tmp_path, study)


def test_a_healthy_cpra_hybrid_validates_its_dense_grid(cpra_hybrid: Path) -> None:
    with open_release(cpra_hybrid).query():
        pass
    result = validate_store(cpra_hybrid, rules=["grid.planes", "hybrid.component"])
    assert result.ok, result.errors
    assert not result.skipped
    result = validate_store(cpra_hybrid)
    assert result.ok, result.errors


def test_a_consistent_admission_17_hybrid_fails_only_the_rebuild_rule(cpra_hybrid: Path) -> None:
    """A Hybrid built under `admission/17` whose two manifests, shared counts file and its
    digest all agree is consistent: its membership is judged against the rule set it
    records, and only `manifest.lift_reference_changed` reports it, to be rebuilt (#540)."""
    counts = cpra_hybrid / ADMISSION_COUNTS_FILE
    data = json.loads(counts.read_bytes())
    assert data["rules"] == "admission/18", "fixture: the writer's own rule set"
    data["rules"] = "admission/17"
    # admission/17 never counted #543's reason: the writer leaves a zero count out of the
    # rows, and the manifests' totals below drop its key.
    assert all("lift_rsid_disagrees" not in row for row in data["analyses"].values())
    content = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    counts.write_bytes(content)
    for path in (cpra_hybrid, cpra_hybrid / "dense"):
        manifest = _read_manifest(path)
        manifest["provenance"]["admission"]["rules"] = "admission/17"
        del manifest["provenance"]["admission"]["dropped"]["lift_rsid_disagrees"]
        manifest["provenance"][ADMISSION_COUNTS_SHA256] = hashlib.sha256(content).hexdigest()
        _write_manifest(path, manifest)
    result = validate_store(cpra_hybrid)
    assert result.failed() == {"manifest.lift_reference_changed"}, result.errors


def test_an_admission_18_hybrid_counting_no_lift_rsid_disagrees_is_refused(
    cpra_hybrid: Path,
) -> None:
    """#543: an `admission/18` Hybrid whose totals lack `lift_rsid_disagrees` was built
    before lifted sites were checked against dbSNP's placements: the membership read
    refuses it, and the Admission rule names the missing count. An `admission/17`
    Hybrid whose shared counts give an Analysis that reason is refused too, naming the
    Analysis and the reason: per-Analysis counts are judged against the recorded rule
    set's reasons, not the writer's (spec §20.0a)."""
    for path in (cpra_hybrid, cpra_hybrid / "dense"):
        manifest = _read_manifest(path)
        admission = manifest["provenance"]["admission"]
        assert admission["rules"] == "admission/18", "fixture: the writer's own rule set"
        del admission["dropped"]["lift_rsid_disagrees"]
        _write_manifest(path, manifest)
    from opengwasdb.admission.membership import AdmissionMembershipError, read_membership_counts
    from opengwasdb.store.open import open_store

    ids = list(json.loads((cpra_hybrid / ADMISSION_COUNTS_FILE).read_bytes())["analyses"])
    with pytest.raises(AdmissionMembershipError, match="do not cover the reasons of admission/18"):
        read_membership_counts(open_store(cpra_hybrid, refuse_declarations=False), ids)
    result = validate_store(cpra_hybrid)
    # The membership rule runs behind the Admission rule, which names the missing count.
    assert "manifest.cpra_admission" in result.failed(), result.errors
    assert any(
        "has no key 'lift_rsid_disagrees'" in message
        for message in messages(result, "manifest.cpra_admission")
    ), messages(result, "manifest.cpra_admission")

    counts = cpra_hybrid / ADMISSION_COUNTS_FILE
    data = json.loads(counts.read_bytes())
    data["rules"] = "admission/17"
    first = sorted(data["analyses"])[0]
    data["analyses"][first]["lift_rsid_disagrees"] = 1
    content = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    counts.write_bytes(content)
    for path in (cpra_hybrid, cpra_hybrid / "dense"):
        manifest = _read_manifest(path)
        manifest["provenance"]["admission"]["rules"] = "admission/17"
        manifest["provenance"][ADMISSION_COUNTS_SHA256] = hashlib.sha256(content).hexdigest()
        _write_manifest(path, manifest)
    with pytest.raises(
        AdmissionMembershipError,
        match=rf"{first}: lift_rsid_disagrees is not a reason of admission/17",
    ):
        read_membership_counts(open_store(cpra_hybrid, refuse_declarations=False), ids)


def test_a_cpra_hybrid_checks_dense_grid_rows_with_a_malformed_shared_rsid_index(
    cpra_hybrid: Path,
) -> None:
    index = cpra_hybrid / "variant_rsid_index_rows.npy"
    index.unlink()
    index.mkdir()
    if DBSNP_REFUSAL is not None:
        with pytest.raises(MalformedRsidIndex, match=index.name):
            open_release(cpra_hybrid)

    rule = "grid.planes"
    result = validate_store(cpra_hybrid, rules=[rule, "hybrid.component"])
    assert result.ok, result.errors
    assert not result.skipped

    mismatch = _shorten_dense_eaf_plane(cpra_hybrid)
    result = validate_store(cpra_hybrid, rules=[rule, "variant_table.rsid_integer_index"])
    assert result.failed() == {rule, "variant_table.rsid_integer_index"}
    assert messages(result, rule) == [mismatch]


def test_a_cpra_hybrid_opens_its_panel_map_before_its_validation_axis(
    cpra_hybrid: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    component = open_store_for_validation(cpra_hybrid / "dense")
    (component.path / "dense_to_shared.npy").unlink()

    def unopened(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a missing panel map must fail before the shared Variant Axis opens")

    monkeypatch.setattr(StoreRelease, "own_variant_axis", unopened)
    with pytest.raises(FileNotFoundError, match="dense_to_shared.npy"):
        component.validation_variant_axis()


def test_a_cpra_hybrid_component_must_open_without_its_own_dbsnp(
    cpra_hybrid: Path,
) -> None:
    component = cpra_hybrid / "dense"
    rule = "hybrid.component"
    assert validate_store(cpra_hybrid, rules=[rule]).ok
    manifest = _read_manifest(component)
    manifest["provenance"]["dbsnp"] = _read_manifest(cpra_hybrid)["provenance"]["dbsnp"]
    _write_manifest(component, manifest)
    if DBSNP_REFUSAL is not None:
        with pytest.raises(DBSNP_REFUSAL, match="belongs in the root manifest"):
            open_release(cpra_hybrid)
    result = validate_store(cpra_hybrid, rules=[rule])
    assert result.failed() == {rule}
    assert "belongs in the root manifest" in messages(result, rule)[0]
    result = validate_store(cpra_hybrid, rules=["manifest.dbsnp"])
    [finding] = result.findings
    assert (finding.rule, finding.severity, finding.target) == (
        "manifest.dbsnp", Severity.ERROR, "dense"
    )

    rows = rows_of(cpra_hybrid)
    rewrite_table(cpra_hybrid, rows[:-1])
    result = validate_store(cpra_hybrid, rules=[rule, "variant_table.rows"])
    assert result.failed() == {rule, "variant_table.rows"}


def test_a_cpra_hybrid_with_a_forbidden_component_declaration_has_no_grid_target(
    cpra_hybrid: Path,
) -> None:
    grid = "grid.planes"
    component = cpra_hybrid / "dense"
    _shorten_dense_eaf_plane(cpra_hybrid)
    assert validate_store(cpra_hybrid, rules=[grid]).failed() == {grid}

    manifest = _read_manifest(component)
    manifest["provenance"]["dbsnp"] = _read_manifest(cpra_hybrid)["provenance"]["dbsnp"]
    _write_manifest(component, manifest)
    rules = [grid, "hybrid.component", "manifest.dbsnp"]
    result = validate_store(cpra_hybrid, rules=rules)
    assert result.failed() == {"hybrid.component", "manifest.dbsnp"}
    assert all(f.target != "dense/data.zarr" for f in result.findings)


def _shorten_dense_eaf_plane(hybrid: Path) -> str:
    plane = hybrid / "dense" / "data.zarr" / "eaf" / "zarr.json"
    metadata = json.loads(plane.read_text())
    before = tuple(metadata["shape"])
    assert before[0] > 1 and before[1] > 1
    metadata["shape"][0] -= 1
    plane.write_text(json.dumps(metadata))
    return f"eaf shape {tuple(metadata['shape'])} does not match {before}"
