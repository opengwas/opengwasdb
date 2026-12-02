"""Long indel ALIDs must not resolve each other's lookups (issue #127).

The ALID search index is a fixed-width mmap'd array, which is what makes
`np.searchsorted` possible on it. Anything wider than a slot used to be cast
into one silently: two indels at one position whose alleles agree over the
slot width collapsed to a single key, and a lookup by either full ALID
returned whichever row sorted first. Found on the published
`finngen-r13/r13-pilot-20` release -- 6,216 truncated ALIDs, 248 keys shared
by more than one variant, 342 variants answering to another's name.
"""

from __future__ import annotations

import gzip
import hashlib
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from bare_release import BARE
from format_0_2_3 import as_0_2_3, with_fixed_width_alid_index

from opengwasdb.store_reader.alid import ALID_WIDTH, is_indexable_alid
from opengwasdb.store_reader.alid_index import FixedWidthAlidIndex
from opengwasdb.store_reader.format import CURRENT_FORMAT_VERSION
from opengwasdb.variants.axis import CPRA_AXIS, AxisRows, VariantAxis, write_variant_axis
from opengwasdb.variants.dbsnp import DbsnpRsids
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.normalise import CanonicalVariant
from opengwasdb.variants.routing.keys import split_raw_site_key
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp


def _variant(chrom: str, pos: int, a1: str, a2: str) -> CanonicalVariant:
    return CanonicalVariant(chromosome=chrom, position=pos, effect_allele=a1, other_allele=a2)


def _shared_prefix_pair(pos: int = 1_175_982) -> tuple[CanonicalVariant, CanonicalVariant]:
    """Two indels at one position, identical well past the index slot width.

    The shape of the real collision: `10:1175982:G:GGCC…` twice, the second an
    extension of the first.
    """
    shared = "G" + "GCCTGGCCTGAAGGGAGGTAGGGTGGGACTGGAGACGCGGGGTGGACGAG" * 2
    return (
        _variant("10", pos, "G", shared),
        _variant("10", pos, "G", shared + "AGCAACACCTCCAAACGCAGGCACCCGCA"),
    )


def test_the_fixture_alids_are_wider_than_the_index_slot():
    """Meaningfulness: a pair that fits the slot would never collide."""
    short, long_ = _shared_prefix_pair()
    assert len(short.alid) > ALID_WIDTH, (short.alid, ALID_WIDTH)
    assert short.alid[:ALID_WIDTH] == long_.alid[:ALID_WIDTH], "the pair must share a full slot"
    assert not is_indexable_alid(short.alid)
    assert not is_indexable_alid(long_.alid)


#: The ALID index a release carries: 0.3.0's sidecar, or the 0.2 series' fixed-width pair.
FORMS = ["sidecar", "fixed_width"]


#: The `format_version` that carries each form, which a bare axis directory names.
VERSION = {"sidecar": CURRENT_FORMAT_VERSION, "fixed_width": "0.2.3"}


def _write(tmp_path, variants, form: str) -> VariantAxis:
    write_variant_axis(tmp_path, variants, {})
    if form == "fixed_width":
        with_fixed_width_alid_index(tmp_path)
    return VariantAxis(tmp_path, format_version=VERSION[form], identity=BARE)


@pytest.mark.parametrize("form", FORMS)
def test_a_long_indel_resolves_to_itself_not_its_neighbour(tmp_path, form):
    """Each ALID returns its own row, or nothing -- never the other variant's."""
    short, long_ = _shared_prefix_pair()
    va = _write(tmp_path, [short, long_], form)
    try:
        for expected in (short, long_):
            got = va.by_identifier(expected.alid)
            assert got is not None, f"{expected.alid[:40]}… became unreachable"
            assert got.alid == expected.alid, (
                f"asked for {expected.alid[-20:]!r}, got {got.alid[-20:]!r} -- "
                "one variant answered to another's name"
            )
    finally:
        va.close()


def test_variants_that_fit_the_slot_still_use_the_fast_index(tmp_path):
    """The exact-scan fallback must not become the normal path."""
    short, long_ = _shared_prefix_pair()
    ordinary = _variant("10", 2_000_000, "A", "G")
    va = _write(tmp_path, [short, long_, ordinary], "fixed_width")  # the 0.2 index
    try:
        assert is_indexable_alid(ordinary.alid)
        assert va.by_identifier(ordinary.alid).alid == ordinary.alid
        assert isinstance(va.alid_index, FixedWidthAlidIndex)
        # The index holds only the indexable one; the wide pair is not truncated into it.
        assert len(va.alid_index.keys) == 1, "over-wide ALIDs must be left out, not truncated in"
    finally:
        va.close()


@pytest.mark.parametrize("form", FORMS)
def test_the_batched_lookup_path_resolves_long_indels_too(tmp_path, form):
    """`indices_by_identifiers` is the fast path dense `lookup()` uses (#3).

    It cast every query to the slot width in one vectorised `searchsorted`, so
    it carried the same collision as `by_alid` -- and it is the path that
    serves bulk queries.
    """
    short, long_ = _shared_prefix_pair()
    ordinary = _variant("10", 2_000_000, "A", "G")
    va = _write(tmp_path, [short, long_, ordinary], form)
    try:
        got = va.indices_by_identifiers([short.alid, long_.alid, ordinary.alid])
        assert sorted(int(i) for i in got) == [0, 1, 2], (
            "each ALID must resolve to its own row"
        )
        # And asked for only the longer one, it must not return the shorter one's row.
        only_long = va.indices_by_identifiers([long_.alid])
        assert [int(i) for i in only_long] == [1], only_long
    finally:
        va.close()


#: The rules that stream the Store Variant Table.
_TABLE_RULES = {
    "variant_table.rows",
    "variant_table.alid_index",
    "variant_table.rsid_index",
    "variant_table.sequence",
    "variant_table.representatives",
}


def test_validation_rejects_an_index_that_truncated_two_variants_together(dense_store_path):
    """The detection rule for stores built before the guard (issue #128).

    A store carrying the old truncated index answers one variant's lookup with
    another's row. Nothing said so; `validate_store` passed. It is checked
    against the ALID index rather than SQLite because that is the structure a
    query actually reads.
    """
    import numpy as np

    from opengwasdb.store_reader.variant_axis import variant_alid_bytes_path, variant_alid_rows_path
    from opengwasdb.validation import validate_store

    short, long_ = _shared_prefix_pair()
    write_variant_axis(dense_store_path, [short, long_], {})
    as_0_2_3(dense_store_path)  # the fixed-width index is a 0.2 release's

    # Rebuild the index the old way: both wide ALIDs cast in, and so truncated
    # to the same key -- exactly what the published finngen-r13 release holds.
    keys = np.array([short.alid, long_.alid], dtype=f"|S{ALID_WIDTH}")
    np.save(variant_alid_bytes_path(dense_store_path), keys)
    np.save(variant_alid_rows_path(dense_store_path), np.array([0, 1], dtype="int32"))
    assert keys[0] == keys[1], "fixture must actually collide, or nothing is under test"

    result = validate_store(dense_store_path, rules=_TABLE_RULES)

    assert result.failed() == {"variant_table.alid_index"}
    assert any("shared by more than one variant" in e for e in result.errors), result.errors


def test_validation_streams_the_variant_table_instead_of_materialising_it(
    dense_store_path, monkeypatch
):
    """The variant-table rules must not build `VariantAxis.all()`'s list (issue #254).

    Materialising one `VariantRecord` object per row was the dominant remaining
    source of the `validate` peak once the Dense band was bounded. `.all()` is
    the one call that builds the full list, so refusing it here pins the fix:
    on the pre-#254 code this raises, because validation began with
    ``records = variant_axis.all()``.
    """
    from opengwasdb.validation import validate_store

    short, long_ = _shared_prefix_pair()
    write_variant_axis(dense_store_path, [short, long_], {})
    monkeypatch.setattr(
        VariantAxis,
        "all",
        lambda self: (_ for _ in ()).throw(AssertionError("must not materialise the table")),
    )

    result = validate_store(dense_store_path, rules=_TABLE_RULES)

    assert result.ok, result.errors
    assert result.skipped == {}


def test_validation_streams_the_variant_table_once(dense_store_path, monkeypatch):
    """Every variant-table rule reads one stream of the table (issue #55).

    The representative offset and tabix checks used to stream it a second time to
    reach their last row; on OGS-00008 the two streams were 39 s of a 70 s
    `validate`. Random access by offset reads one line at a time and is not a
    stream, so only lines iterated are counted.
    """
    import pysam

    from opengwasdb.validation import validate_store

    n_rows = 5_000  # more than the 1,000 rows every row of which is a representative
    positions = range(10_000, 10_000 + n_rows)
    write_variant_axis(dense_store_path, [_variant("1", pos, "A", "G") for pos in positions], {})
    streamed: list[bytes] = []
    real = pysam.BGZFile

    class CountingBGZFile:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._handle = real(*args, **kwargs)

        def __enter__(self) -> CountingBGZFile:
            self._handle.__enter__()
            return self

        def __exit__(self, *exc: object) -> object:
            return self._handle.__exit__(*exc)

        def __iter__(self) -> Iterator[bytes]:
            for line in self._handle:
                streamed.append(line)
                yield line

        def __getattr__(self, name: str) -> object:
            return getattr(self._handle, name)

    monkeypatch.setattr(pysam, "BGZFile", CountingBGZFile)

    result = validate_store(dense_store_path, rules=_TABLE_RULES)

    assert result.ok, result.errors
    rows = [line for line in streamed if not line.startswith(b"#")]
    assert len(rows) == n_rows


@pytest.mark.parametrize("window", [1, 2, 3, 1_000_000])
def test_repeated_index_keys_are_counted_across_window_boundaries(tmp_path, monkeypatch, window):
    """The collision count reads the index a window at a time; a repeat straddling
    two windows must still be counted, and a key compared with itself must not be."""
    import numpy as np

    # The module that owns `_KEY_WINDOW`: patching a re-export would change nothing (#475).
    from ogquery import alid_index

    keys = np.array([b"a", b"b", b"b", b"c", b"d", b"d", b"d"], dtype="|S4")
    index = alid_index.FixedWidthAlidIndex(keys, np.arange(len(keys), dtype="int32"))
    monkeypatch.setattr(alid_index, "_KEY_WINDOW", window)
    assert index.repeated_keys() == 3


@pytest.mark.parametrize("form", FORMS)
def test_alids_come_back_in_the_order_asked_on_either_index(tmp_path, form):
    """`[long, short]` gives `[1, 0]`: the short ALID is row 0 and the long one row 1.

    The 0.2 path once answered the index's hits first and appended the scanned long
    ALIDs, giving `[0, 1]`; the same lookup of the 0.3.0 release rewritten from it
    gave `[1, 0]`, so the two formats disagreed (#467).
    """
    short = _variant("1", 100, "A", "G")
    long_ = _variant("1", 200, "A", "A" + "C" * (ALID_WIDTH + 8))
    assert not is_indexable_alid(long_.alid) and is_indexable_alid(short.alid)
    va = _write(tmp_path, [short, long_], form)
    try:
        assert va.indices_by_identifiers([long_.alid, short.alid]).tolist() == [1, 0]
        assert va.indices_by_identifiers([short.alid, long_.alid]).tolist() == [0, 1]
    finally:
        va.close()


#: A CPRA axis two of whose keys agree past any fixed-width key slot, a source CPRA that
#: is the row's own, another, and none, and two rows dbSNP names (rs10, rs14).
_CPRA_KEYS = [
    "1:100003:T:C", "1:100004:CA:C", "1:100013:C:T",
    *(f"10:{v.position}:{v.effect_allele}:{v.other_allele}" for v in _shared_prefix_pair()),
    "X:5:A:G",
]
_SOURCE_CPRAS = ["1:100003:T:C", "1:100007:AA:A", None, _CPRA_KEYS[3], None, "X:5:G:A"]
#: A hash of each file `write_variant_axis` wrote of that axis at 7e7c2f8, from one
#: `CanonicalVariant` per row as `build-dense-vcf` then built it (#537): each `.npy`
#: file's bytes, and `variants.tsv.gz`'s decompressed lines; not the tabix index.
_CPRA_AXIS_DIGESTS = {
    "variant_cpra_keys.npy": "2cc209b619565ec38c4473379ea94fa3b5ae8c8fa799cf2d6d221c8376c97a4a",
    "variant_cpra_offsets.npy": "00476fffb14e190bb72c9a0a2ee7dba8f32b1702a5607f29b823fb11dd7bb790",
    "variant_cpra_order.npy": "536cd353dc8ea2cde198be6ebfed9c75f9c0d3c7edf06519f7fb1d39dcdbe75b",
    "variant_cpra_utf8.npy": "bbfd0481b0665694acae76d12b6fdcbc8e6e9d2866c2c0ac83875c691c40e9a0",
    "variant_position.npy": "f66eb77326f2973016459b608f7ab2305068ed61c46f5cafef45071ac7d7eb7f",
    "variant_position_chromosome_offsets.npy":
        "0c067660e6ad03ea489b05ee0d0c9b73bd57934afef7b868c3fa4ba1a69ca261",
    "variant_position_chromosomes.npy":
        "1cdb8f5de789a4edb03309001fc06781f59dabd4a38d4d0d4460eb038cc7dac4",
    "variant_rsid_alias_current.npy":
        "6688cf7525a854413a9bd657ed9001ec891780c507be4d51ef0c1aad2bc09f9a",
    "variant_rsid_alias_merged.npy":
        "b14f740008e3ab3f89a5fef6894ecf2110be7efa3e2e76a159b299a3dd79747c",
    "variant_rsid_index.npy": "6688cf7525a854413a9bd657ed9001ec891780c507be4d51ef0c1aad2bc09f9a",
    "variant_rsid_index_rows.npy":
        "7b6e41449d02117d77a1f78b18af2272441a926db06c1fd691de21271cf604ff",
    "variant_source_cpra_offsets.npy":
        "1816c754f056920bba8462710c31f172486843b4f9bb2fbabf9e549b0b142be2",
    "variant_source_cpra_state.npy":
        "911ada3a3135eb3abfb41fbf4f67c689423a08fdb0ece3636184cce4bb9cbbcd",
    "variant_source_cpra_utf8.npy":
        "4c5fac1fae8323cbb7ce521d2652bd49feeab3d7d54a6b3f9469727781090a88",
    "variants.tsv.gz": "21d3f4c4c6a2e9883c45ef4b8448e3a80226fe05341fb69f0852838b5e4cb5af",
}


@pytest.mark.parametrize("given", ["rows", "variants"])
def test_a_cpra_axis_written_from_its_keys_holds_what_the_per_row_writer_wrote(
    tmp_path, given
):
    """#537: `build-dense-vcf` and `build-hybrid` give `write_variant_axis` their CPRAs as
    `AxisRows`, split once, where they gave one `CanonicalVariant` per row. Either way each
    sidecar (`.npy`) is the bytes the per-row writer wrote, and the Variant Table the same
    lines (`_CPRA_AXIS_DIGESTS`). The table is compared decompressed, its BGZF bytes being
    zlib's, and the tabix index not at all; OGS-00009's real-data comparison is of raw
    bytes, those files included."""
    long_keys = [key for key in _CPRA_KEYS if len(key.encode()) > ALID_WIDTH]
    assert len(long_keys) == 2 and long_keys[0][:ALID_WIDTH] == long_keys[1][:ALID_WIDTH]
    table = DbsnpRsids(study_dbsnp(primary_genome(tmp_path / "grch38.bytes")))
    assert table.lookup(_CPRA_KEYS).rsid.tolist()[:3] == [10, 0, 14]
    variants = (
        AxisRows(_CPRA_KEYS) if given == "rows"
        else [CanonicalVariant(*split_raw_site_key(key)) for key in _CPRA_KEYS]
    )
    store = tmp_path / "axis"
    store.mkdir()
    write_variant_axis(
        store, variants, {}, _SOURCE_CPRAS, series=CPRA_AXIS, dbsnp=BuildDbsnp(table, {}),
    )
    written = {
        path.name: hashlib.sha256(
            gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        ).hexdigest()
        for path in sorted(store.iterdir()) if path.suffix != ".tbi"
    }
    assert written == _CPRA_AXIS_DIGESTS


def test_axis_rows_are_their_keys_and_cannot_be_given_columns_that_contradict_them(tmp_path):
    """#537 review: an axis row given position 100 and alleles A/C beside the key
    `1:200:G:T` wrote an axis whose CPRA and position indexes disagreed. A row is its key:
    its columns are read from it, never given beside it, nor changed after."""
    columns_and_key: list[list[Any]] = [["1"], [100], ["A"], ["C"], ["1:200:G:T"]]
    with pytest.raises(TypeError):
        AxisRows(*columns_and_key)
    rows = AxisRows(["1:200:G:T"])
    assert (rows.chromosome, rows.position, rows.first, rows.second) == (
        ["1"], [200], ["G"], ["T"],
    )
    for column in ("key", "chromosome", "position", "first", "second"):
        with pytest.raises(FrozenInstanceError):
            setattr(rows, column, [100])


@pytest.mark.parametrize(("key", "refusal"), [
    ("1:200:G", r"^'1:200:G' is not chrom:pos:a:b$"),
    ("1:200:G:T:A", r"^'1:200:G:T:A' is not chrom:pos:a:b$"),
    ("1:0200:G:T", r"^'1:0200:G:T': position '0200' is not spelt as an integer$"),
])
def test_a_key_the_axis_cannot_restate_as_held_is_refused_before_any_file_is_written(
    tmp_path, key, refusal
):
    """A key of other than four fields, or whose position is not spelt as the integer it
    reads as, is refused: the table and sidecars would restate it otherwise."""
    with pytest.raises(ValueError, match=refusal):
        write_variant_axis(tmp_path, AxisRows(["1:100:A:C", key]), {}, series=CPRA_AXIS)
    assert list(tmp_path.iterdir()) == []
