"""#516 / ADR 0121: a completion panel from Pan-UKB's published LD matrix.

The release is a hand-made one behind a fetch that serves it by URL: the worked BlockMatrix of
`data/panukb` (two chromosomes of three variants) and a variant table encoded here, row by row,
from Hail's codec, never by the decoder under test. The covariances are the fixture's own, so each
block's r is worked by hand: chr1's [[4, 1, -3], [1, 1, 0.75], [-3, 0.75, 9]] gives 1/2, -1/2 and
1/4, and chr2's [[16, 2, 2], [2, 4, -1], [2, -1, 1]] gives 1/4, 1/2 and -1/2.
"""

from __future__ import annotations

import gzip
import io
import json
import shutil
import struct
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lz4.block
import numpy as np
import pytest
from fasta_genome import fasta_genome
from ogquery.ld.format import InputError

from opengwasdb.completion.ld_panel import open_cpra_panel_at
from opengwasdb.ld.build.cpra_panel import BlockSpan, Jobs, SourceGenome
from opengwasdb.ld.build.importing import variant_table
from opengwasdb.ld.build.importing.lift import SourceVariant
from opengwasdb.ld.build.panukb_panel import BlockSet, Resources, build_panukb_panel
from opengwasdb.ld.build.panukb_source import Reference, _within_band

FIXTURE = Path(__file__).parent / "data" / "panukb"
SPANS = [BlockSpan("1", 1, 5_000_000), BlockSpan("2", 1, 5_000_000)]
N = 1000
R = {"1": [[1, 0.5, -0.5], [0.5, 1, 0.25], [-0.5, 0.25, 1]],
     "2": [[1, 0.25, 0.5], [0.25, 1, -0.5], [0.5, -0.5, 1]]}
CODEC = variant_table._CODEC
pytestmark = pytest.mark.timeout(60)


def _leb(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def _text(value: str) -> bytes:
    return _leb(len(value)) + value.encode()


def _stream(raw: bytes) -> bytes:
    packed = lz4.block.compress(raw, store_size=False)
    return struct.pack("<ii", len(packed) + 4, len(raw)) + packed


def _encoded(rows: list[SourceVariant], rsid: str | None = "rs1") -> bytes:
    out = b""
    for row in rows:
        out += b"\x01" + (b"\x00" if rsid else b"\x04") + _text(row.chrom) + _leb(row.position)
        out += b"\x02\x00" + _text(row.ref) + _text(row.alt) + (_text(rsid) if rsid else b"")
        out += struct.pack("<d", row.af) + _leb(row.index)
    return _stream(out + b"\x00")


def _rows(af: float = 0.25) -> list[SourceVariant]:
    alleles = [(1, "A", "C"), (2, "G", "A"), (4_000_001, "A", "G")]
    rows = [SourceVariant(3 * i + j, chrom, position, ref, alt, 0.25)
            for i, chrom in enumerate("12") for j, (position, ref, alt) in enumerate(alleles)]
    rows[4] = SourceVariant(4, "2", 2, "G", "A", af)
    return rows


def _key(row: SourceVariant) -> dict[str, Any]:
    return {"locus": {"contig": row.chrom, "position": row.position}, "alleles": [row.ref, row.alt]}


def _documents(pieces: list[list[SourceVariant]]) -> tuple[dict[str, Any], dict[str, Any]]:
    table = {"components": {"partition_counts": {"counts": [len(piece) for piece in pieces]}}}
    rows = {
        "_codecSpec": {"_eType": CODEC},
        "_partFiles": [f"rows-{i}" for i in range(len(pieces))],
        "_jRangeBounds": [{"start": _key(p[0]), "end": _key(p[-1])} for p in pieces],
    }
    return table, rows


@dataclass
class Bucket:
    """The release's files under a folder, served by URL, and its listing."""

    folder: Path
    asked: list[str]
    group: str = "AFR"

    def __call__(self, url: str) -> io.BytesIO:
        path, _, query = url.partition("?")
        name = urllib.parse.unquote(path).rpartition(f"UKBB.{self.group}.ldadj.")[2]
        self.asked.append(name or "listing")
        if query:
            return io.BytesIO(self._listing(urllib.parse.parse_qs(query)["prefix"][0]))
        return io.BytesIO((self.folder / name).read_bytes())

    def _listing(self, prefix: str) -> bytes:
        parts = self.folder / prefix.rpartition(f"UKBB.{self.group}.ldadj.")[2]
        entries = "".join(
            f"<Contents><Key>{prefix}{p.name}</Key><Size>{p.stat().st_size}</Size></Contents>"
            for p in sorted(parts.iterdir()))
        return (f'<R xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{entries}'
                "<IsTruncated>false</IsTruncated></R>").encode()


def _bucket(folder: Path, rows: list[SourceVariant], group: str = "AFR") -> Bucket:
    """The release, its table cut so its middle partition straddles the two chromosomes."""
    pieces = [rows[:2], rows[2:4], rows[4:]]
    table, row_document = _documents(pieces)
    files = {
        "bm/metadata.json": (FIXTURE / "metadata.json").read_bytes(),
        "bm/parts/part-0": (FIXTURE / "part-0").read_bytes(),
        "bm/parts/part-1": (FIXTURE / "part-1").read_bytes(),
        "variant.ht/metadata.json.gz": gzip.compress(json.dumps(table).encode()),
        "variant.ht/rows/metadata.json.gz": gzip.compress(json.dumps(row_document).encode()),
        "variant.ht/globals/parts/part-0": _stream(b"\x01" + _leb(N) + _text(group) + b"\x00"),
    }
    for i, piece in enumerate(pieces):
        files[f"variant.ht/rows/parts/rows-{i}"] = _encoded(piece, None if i == 1 else "rs1")
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    return Bucket(folder, [], group)


@pytest.fixture
def bucket(tmp_path: Path) -> Bucket:
    return _bucket(tmp_path / "bucket", _rows())


def _reference() -> Reference:
    return Reference(FIXTURE / "identity.chain", fasta_genome(FIXTURE / "reference.fa.gz"))


def _build(
    bucket: Bucket, tmp_path: Path, spans: list[BlockSpan] = SPANS, ancestry: str = "AFR"
) -> Any:
    return build_panukb_panel(
        BlockSet(spans, [{"path": "regions.tsv", "sha256": "0" * 64}]), tmp_path / "out",
        ancestry=ancestry, reference=_reference(), work=tmp_path / "work",
        resources=Resources(Jobs(1, 1), 1, 2), fetch=bucket,
    )


def _r_of(panel: Path, span: BlockSpan) -> Any:
    with np.load(panel / f"{span.name}.ldeig.npz") as saved:
        values, vectors = saved["values"], saved["vectors"]
    return (vectors * values[: vectors.shape[1]]) @ vectors.T


def test_a_panel_s_blocks_are_the_published_covariance_as_r(
    bucket: Bucket, tmp_path: Path
) -> None:
    made = _build(bucket, tmp_path)
    panel = tmp_path / "out" / "AFR"
    for span in SPANS:
        # Every eigenvalue is well above 1% of the trace's, so 0.99 keeps all three.
        assert made.provenance["blocks"][span.name]["components"] == 3
        np.testing.assert_allclose(_r_of(panel, span), R[span.chrom], atol=1e-12)
    table = (panel / "2" / "1-5000000.tsv").read_text().splitlines()[1:]
    assert table == ["2:1:A:C\t1\t0.25", "2:2:G:A\t2\t0.25", "2:4000001:A:G\t4000001\t0.25"]
    block = made.provenance["blocks"][SPANS[0].name]
    assert (block["n"], block["n_variants"], block["rank"]) == (N, 3, 3)
    [source] = made.provenance["sources"]
    assert (source["kind"], source["id"]) == ("panukb_matrix", "UKBB.AFR.ldadj")
    assert made.provenance["rules"]["regions"] == [{"path": "regions.tsv", "sha256": "0" * 64}]
    opened = open_cpra_panel_at(panel, "AFR", SourceGenome(made.provenance["sequence_digest"]))
    assert opened.digest == made.digest
    assert not list((tmp_path / "work" / "stages").iterdir())  # no part outlives its chromosome


def test_a_sas_panel_is_read_from_the_release_s_csa_group(tmp_path: Path) -> None:
    """Pan-UKB names South Asians in its CSA group; a Store, and the panel X, Y and MT come from,
    say SAS. The panel is SAS's and its source says which release it was."""
    bucket = _bucket(tmp_path / "bucket", _rows(), "CSA")
    made = _build(bucket, tmp_path, ancestry="SAS")
    assert made.provenance["ancestry"] == "SAS"
    [source] = made.provenance["sources"]
    assert source["id"] == "UKBB.CSA.ldadj" and "UKBB.CSA.ldadj." in source["location"]
    genome = SourceGenome(made.provenance["sequence_digest"])
    assert open_cpra_panel_at(tmp_path / "out" / "SAS", "SAS", genome).digest == made.digest
    with pytest.raises(InputError, match="ask for SAS"):
        _build(bucket, tmp_path / "again", ancestry="CSA")


def test_a_row_below_the_panel_s_floor_is_dropped_and_counted(tmp_path: Path) -> None:
    """0.02 of 2,000 copies is 40, below the panel's 50; the release has no floor of its own."""
    made = _build(_bucket(tmp_path / "bucket", _rows(af=0.02)), tmp_path)
    block = made.provenance["blocks"][SPANS[1].name]
    assert (block["n_variants"], block["n_dropped_mac"], block["source_mac_floor"]) == (2, 1, 0)
    np.testing.assert_allclose(
        _r_of(tmp_path / "out" / "AFR", SPANS[1]), [[1, 0.5], [0.5, 1]], atol=1e-12)


def test_a_build_resumes_past_its_finished_chromosomes(bucket: Bucket, tmp_path: Path) -> None:
    second = bucket.folder / "bm/parts/part-1"
    data = second.read_bytes()
    second.write_bytes(b"\x00" * len(data))  # the size listed, and no matrix
    with pytest.raises(ValueError, match="part-1"):
        _build(bucket, tmp_path)
    assert not (tmp_path / "out").exists()
    shutil.rmtree(tmp_path / "work" / "stages" / "2")
    second.write_bytes(data)
    bucket.asked.clear()
    made = _build(bucket, tmp_path)
    assert len(made.provenance["blocks"]) == 2
    assert "bm/parts/part-1" in bucket.asked and "bm/parts/part-0" not in bucket.asked


def test_a_work_directory_of_another_block_set_is_refused(bucket: Bucket, tmp_path: Path) -> None:
    _build(bucket, tmp_path, SPANS[:1])
    (tmp_path / "out").rename(tmp_path / "first")
    with pytest.raises(InputError, match="another release, lift or block set"):
        _build(bucket, tmp_path, [BlockSpan("1", 1, 4_000_000)])


def _matrix_part(covariance: Any) -> bytes:
    values = np.asarray(covariance, dtype="<f8")
    return _stream(struct.pack("<iiB", 3, 3, 0) + values.tobytes(order="F"))


@pytest.mark.parametrize(
    ("covariance", "named"),
    [
        ([[4, 0, -3], [0, 1, 0.75], [-3, 0.75, 9]], "2 pairs Pan-UKB did not measure"),
        ([[0, 1, -3], [1, 1, 0.75], [-3, 0.75, 9]], "no usable variance"),
        ([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]], "no covariance matrix's"),
    ],
)
def test_a_block_whose_covariance_is_not_whole_is_refused(
    bucket: Bucket, tmp_path: Path, covariance: Any, named: str
) -> None:
    (bucket.folder / "bm/parts/part-0").write_bytes(_matrix_part(covariance))
    with pytest.raises(InputError, match=named):
        _build(bucket, tmp_path)
    assert not (tmp_path / "out").exists()


def test_a_block_needing_a_matrix_block_the_release_lacks_is_refused(
    bucket: Bucket, tmp_path: Path
) -> None:
    metadata = json.loads((FIXTURE / "metadata.json").read_text())
    metadata.update(maybeFiltered=[3], partFiles=["part-1"])
    (bucket.folder / "bm/metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(InputError, match=r"published no matrix block \(0, 0\)"):
        _build(bucket, tmp_path)


def test_only_autosomes_are_read(bucket: Bucket, tmp_path: Path) -> None:
    with pytest.raises(InputError, match="one autosome at a time"):
        _build(bucket, tmp_path, [BlockSpan("X", 3_000_000, 4_000_000)])


def test_a_segment_past_the_band_of_the_rest_is_outside_the_window() -> None:
    """Three rows within 10 Mb, and one a base further, whose pair the matrix stores as 0."""
    low, high = _within_band(np.array([10_000_006, 5, 700, 9_000_000]))
    assert (low, high) == (5, 10_000_005)


def _partition(held: list[SourceVariant], **changes: Any) -> variant_table.Partition:
    table, documents = _documents([held])
    [found] = variant_table.partitions(table, documents, len(held))
    return variant_table.Partition(**{**found.__dict__, **changes})


def test_a_partition_that_is_not_what_its_metadata_says_is_refused_by_name() -> None:
    rows = _rows()[:3]
    data = _encoded(rows)
    assert variant_table.read_partition(_partition(rows), data) == rows
    for changes, named in [({"first": 1}, "matrix rows"), ({"rows": 2}, "matrix rows"),
                           ({"end": (0, 2)}, "key range")]:
        with pytest.raises(ValueError, match=f"rows-0.*{named}"):
            variant_table.read_partition(_partition(rows, **changes), data)
    raw = lz4.block.decompress(data[8:], uncompressed_size=struct.unpack("<i", data[4:8])[0])
    for broken in (raw[:-1], raw[:-9], raw + b"\x00"):
        with pytest.raises(ValueError, match="rows-0"):
            variant_table.read_partition(_partition(rows), _stream(broken))


def test_a_table_of_another_encoding_size_or_ancestry_is_refused() -> None:
    table, documents = _documents([_rows()])
    with pytest.raises(InputError, match="holds 6 rows, its matrix 7"):
        variant_table.partitions(table, documents, 7)
    documents["_codecSpec"]["_eType"] = CODEC.replace("+EFloat64", "+EFloat32")
    with pytest.raises(InputError, match="is encoded as"):
        variant_table.partitions(table, documents, 6)


def test_the_sample_size_is_read_from_the_release_s_own_globals() -> None:
    """The published AFR and EAS globals parts, byte for byte: 6,637 and 2,709 samples."""
    afr = bytes.fromhex("0d000000080000008001ed330341465200")
    eas = bytes.fromhex("0d00000008000000800195150345415300")
    assert variant_table.sample_size(afr, "AFR") == 6637
    assert variant_table.sample_size(eas, "EAS") == 2709
    with pytest.raises(InputError, match="is of 'EAS', not 'AFR'"):
        variant_table.sample_size(eas, "AFR")
