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

import pytest
from bare_release import BARE
from format_0_2_3 import as_0_2_3, with_fixed_width_alid_index
from ogquery.variant_axis import CpraVariantRecord, VariantRecord

from opengwasdb.store_reader.alid import ALID_WIDTH
from opengwasdb.store_reader.format import CURRENT_FORMAT_VERSION
from opengwasdb.variants.axis import (
    NotAnAlidRecord,
    VariantAxis,
    alid_record,
    write_variant_axis,
)
from opengwasdb.variants.normalise import CanonicalVariant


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
