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
import os
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from bare_release import BARE
from format_0_2_3 import as_0_2_3, with_fixed_width_alid_index
from ogquery.variant_axis import CpraVariantRecord, VariantRecord

from opengwasdb.store_reader.alid import ALID_WIDTH
from opengwasdb.store_reader.format import CURRENT_FORMAT_VERSION
from opengwasdb.variants.axis import (
    CPRA_AXIS,
    AxisRows,
    NotAnAlidRecord,
    VariantAxis,
    alid_record,
    write_variant_axis,
)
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


#: The `format_version` that carries each form, which a bare axis directory names.
VERSION = {"sidecar": CURRENT_FORMAT_VERSION, "fixed_width": "0.2.3"}


def _write(tmp_path, variants, form: str) -> VariantAxis:
    write_variant_axis(tmp_path, variants, {})
    if form == "fixed_width":
        with_fixed_width_alid_index(tmp_path)
    return VariantAxis(tmp_path, format_version=VERSION[form], identity=BARE)


def test_a_long_indel_resolves_to_itself_not_its_neighbour(tmp_path):
    """Each ALID returns its own row, or nothing -- never the other variant's
    (asked of 0.3.0's sidecar index)."""
    form = "sidecar"
    short, long_ = _shared_prefix_pair()
    assert short.alid[:ALID_WIDTH] == long_.alid[:ALID_WIDTH], "the pair must share a full slot"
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


def test_repeated_index_keys_are_counted_across_window_boundaries(tmp_path, monkeypatch):
    """The collision count reads the index a window at a time; a repeat straddling
    two windows must still be counted, and a key compared with itself must not be."""
    import numpy as np

    # The module that owns `_KEY_WINDOW`: patching a re-export would change nothing (#475).
    from ogquery import alid_index

    window = 2  # the `b` pair and the `d` run each straddle a window edge
    keys = np.array([b"a", b"b", b"b", b"c", b"d", b"d", b"d"], dtype="|S4")
    index = alid_index.FixedWidthAlidIndex(keys, np.arange(len(keys), dtype="int32"))
    monkeypatch.setattr(alid_index, "_KEY_WINDOW", window)
    assert index.repeated_keys() == 3


# ── `alid_record`: the 0.3 series' record narrowed, a 0.4.0 one refused (#517) ──
# ogquery types a Store Variant Table row by either series; the engine's 0.3 code
# reads an ALID, which a 0.4.0 row does not have, so it is refused rather than read
# as one.


def test_a_0_3_record_passes_and_a_0_4_record_is_refused() -> None:
    record = VariantRecord(7, "1:9:A:G", "1", 9, "A", "G", None)
    assert alid_record(record) is record
    cpra = CpraVariantRecord(7, "1", 9, "G", "A", "1:9:G:A", None)
    with pytest.raises(NotAnAlidRecord, match="variant 7 is a CpraVariantRecord"):
        alid_record(cpra)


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


@pytest.mark.parametrize(("given", "n_workers"),
                         [("rows", 1), ("variants", 1), ("rows", 2), ("rows", 224)])
def test_a_cpra_axis_written_from_its_keys_holds_what_the_per_row_writer_wrote(
    tmp_path, given, n_workers, monkeypatch
):
    """#537: `build-dense-vcf` and `build-hybrid` give `write_variant_axis` their CPRAs as
    `AxisRows`, split once, where they gave one `CanonicalVariant` per row. Either way each
    sidecar (`.npy`) is the bytes the per-row writer wrote, and the Variant Table the same
    lines (`_CPRA_AXIS_DIGESTS`). The table is compared decompressed, its BGZF bytes being
    zlib's, and the tabix index not at all; OGS-00009's real-data comparison is of raw
    bytes, those files included. #599: the dbSNP lookup, two keys a span here, runs on
    ``n_workers`` forked workers (on OGS-00011 it was 458 s of the splice's axis in one
    process), and the files are the same. Never on more workers than it has spans: a
    splice's default is every CPU (224 on the IEU node), and a fixture's few keys forked
    them all, one of which deadlocked the pool under load (#599 round 5)."""
    from opengwasdb.build import ordered_pool
    from opengwasdb.variants import dbsnp_build

    monkeypatch.setattr(dbsnp_build, "_LOOKUP_ROWS", 2)
    looked_up_in = tmp_path / "looked-up-in"
    real_lookup = DbsnpRsids.lookup

    def lookup(self: DbsnpRsids, cpras: Any) -> Any:
        with looked_up_in.open("a") as out:
            out.write(f"{os.getpid()}\n")
        return real_lookup(self, cpras)

    monkeypatch.setattr(DbsnpRsids, "lookup", lookup)
    forked: list[int] = []
    real_fork_pool = ordered_pool.fork_pool

    def fork_pool(workers: int, **options: Any) -> Any:
        forked.append(workers)
        return real_fork_pool(workers, **options)

    monkeypatch.setattr(ordered_pool, "fork_pool", fork_pool)
    long_keys = [key for key in _CPRA_KEYS if len(key.encode()) > ALID_WIDTH]
    assert len(long_keys) == 2 and long_keys[0][:ALID_WIDTH] == long_keys[1][:ALID_WIDTH]
    table = DbsnpRsids(study_dbsnp(primary_genome(tmp_path / "grch38.bytes")))
    assert table.lookup(_CPRA_KEYS).rsid.tolist()[:3] == [10, 0, 14]
    looked_up_in.unlink()
    variants = (
        AxisRows(_CPRA_KEYS) if given == "rows"
        else [CanonicalVariant(*split_raw_site_key(key)) for key in _CPRA_KEYS]
    )
    store = tmp_path / "axis"
    store.mkdir()
    write_variant_axis(
        store, variants, {}, _SOURCE_CPRAS, series=CPRA_AXIS, dbsnp=BuildDbsnp(table, {}),
        n_workers=n_workers,
    )
    spans = -(-len(_CPRA_KEYS) // 2)
    assert 2 < spans < 224, "several spans to look up, fewer than the most workers"
    # Which worker takes which span is the pool's: the forks requested are exact.
    pids = set(looked_up_in.read_text().split())
    assert forked == ([] if n_workers == 1 else [min(n_workers, spans)]), forked
    assert pids == {str(os.getpid())} if n_workers == 1 else str(os.getpid()) not in pids
    written = {
        path.name: hashlib.sha256(
            gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        ).hexdigest()
        for path in sorted(store.iterdir()) if path.suffix != ".tbi"
    }
    assert written == _CPRA_AXIS_DIGESTS


def test_the_variant_table_is_compressed_on_threads_into_the_bytes_htslib_writes(
    tmp_path, monkeypatch
):
    """#599: the Variant Table's BGZF blocks are deflated on ``n_workers`` threads, each
    block the 65,280 bytes of the stream htslib would put in it, and the file is the bytes
    pysam's single-threaded writer makes of the same lines, end-of-file block included (on
    OGS-00011, 3.4 GB of lines in 16 s on 24 threads, where htslib took 146 s)."""
    import threading

    import pysam

    from opengwasdb.variants import axis

    header = "#chrom\tpos\n"
    lines = [f"{1 + i % 22}\t{1000 + 37 * i}\tsome text to deflate {i * 7919}\n"
             for i in range(12_000)]
    assert len("".join(lines).encode()) > 4 * 65_280, "several blocks"
    expected = tmp_path / "expected.tsv.gz"
    with pysam.BGZFile(str(expected), "w", None) as handle:
        handle.write(header.encode())
        handle.write("".join(lines).encode())
    threads: set[int] = set()
    real_block = axis._bgzf_block
    # The first two blocks wait for each other, so one quick thread cannot take them all.
    meet, calls = threading.Barrier(2, timeout=30), iter(range(len(lines)))

    def block(data: bytes) -> bytes:
        threads.add(threading.get_ident())
        if next(calls) < 2:
            meet.wait()
        return real_block(data)

    monkeypatch.setattr(axis, "_bgzf_block", block)
    monkeypatch.setattr(axis, "_index_table", lambda _path: None)
    written = tmp_path / "written.tsv.gz"
    axis._write_bgzf_table(written, header, iter(lines), n_workers=2)
    assert written.read_bytes() == expected.read_bytes()
    assert len(threads) == 2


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
