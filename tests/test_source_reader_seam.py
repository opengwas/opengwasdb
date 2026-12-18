"""Every Source Reader presents every projection, through the registry (#56).

A batch carries its format's declaration of the reference allele unchanged and
refuses alleles that do not line up with its rows; a BESD file set is a
registered reader, one probe per Analysis, whose lift keeps each projection's z
on its own alleles; and every projection signs its statistics through the one
orientation rule (`readers.orientation`).
"""

from __future__ import annotations

import gzip
from dataclasses import replace
from pathlib import Path
from subprocess import run
from typing import Any

import numpy as np
import pytest

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers import ReferenceAllele
from opengwasdb.readers.association_tsv import AssociationTsvReader
from opengwasdb.readers.besd import BESD_CAPABILITY, BesdProbeReader
from opengwasdb.readers.column_map import load_column_map
from opengwasdb.readers.column_map_reader import ColumnMapReader
from opengwasdb.readers.finngen import FinnGenR13Reader
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.gwas_vcf import GWAS_VCF_CAPABILITY, GwasVcfReader
from opengwasdb.readers.interface import (
    SourceReader,
    StreamTally,
    batched,
)
from opengwasdb.readers.registry import SourceSpec, open_source, resolve_reader
from opengwasdb.readers.rows import SourceRow, stream_batches
from opengwasdb.readers.tabular import stream_associations
from tests.besd_fixtures import write_besd_sparse_3f, write_epi, write_esi

_VCF_HEADER = """\
##fileformat=VCFv4.2
##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">
##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">
##FORMAT=<ID=AF,Number=A,Type=Float,Description="Alt frequency">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1
"""


def _first(lower: bool) -> tuple[str, str]:
    """The first row's ref and alt, spelt in lower case when ``lower``."""
    return ("a", "g") if lower else ("A", "G")


def _vcf(tmp_path: Path, *, lower: bool = False) -> Path:
    ref, alt = _first(lower)
    path = tmp_path / "study.vcf"
    path.write_text(
        _VCF_HEADER
        + f"1\t100\trs1\t{ref}\t{alt}\t.\tPASS\t.\tES:SE:AF\t0.5:0.1:0.2\n"
        + "1\t200\trs2\tGGGGCC\tG\t.\tPASS\t.\tES:SE:AF\t-0.3:0.15:0.4\n"
        + "2\t300\t.\tT\tC\t.\tPASS\t.\tES:SE:AF\t0.2:0.0:0.6\n",
        encoding="utf-8",
    )
    return path


def _ssf(tmp_path: Path, *, lower: bool = False) -> Path:
    other, effect = _first(lower)
    path = tmp_path / "study.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
            "standard_error\teffect_allele_frequency\trsid\n"
            f"1\t100\t{effect}\t{other}\t0.5\t0.1\t0.2\trs1\n"
            "1\t200\tG\tGGGGCC\t-0.3\t0.15\t0.4\trs2\n"
            "2\t300\tC\tT\t0.2\t0\t0.6\t.\n"
        )
    return path


def _association_tsv(tmp_path: Path, *, lower: bool = False) -> Path:
    other, effect = _first(lower)
    path = tmp_path / "associations.tsv"
    path.write_text(
        "chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\teaf\trsid\n"
        f"1\t100\t{effect}\t{other}\t0.5\t0.1\t0.2\trs1\n"
        "1\t200\tG\tGGGGCC\t-0.3\t0.15\t0.4\trs2\n"
        "2\t300\tC\tT\t0.2\t0\t0.6\t.\n",
        encoding="utf-8",
    )
    return path


def _finngen(tmp_path: Path, *, lower: bool = False) -> Path:
    ref, alt = _first(lower)
    path = tmp_path / "finngen.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "#chrom\tpos\tref\talt\trsids\tbeta\tsebeta\taf_alt\n"
            f"1\t100\t{ref}\t{alt}\trs1\t0.5\t0.1\t0.2\n"
            "1\t200\tGGGGCC\tG\trs2\t-0.3\t0.15\t0.4\n"
            "2\t300\tT\tC\t\tinf\t0.2\t0.6\n"
        )
    return path


def _indexed(vcf: Path) -> Path:
    """The VCF bgzipped and indexed, which a restricted bcftools query needs."""
    out = vcf.with_suffix(".vcf.gz")
    run(
        ["bcftools", "view", str(vcf), "-Oz", "-o", str(out), "--write-index=tbi"], check=True
    )
    return out


#: The fixture's rows as a reader that declares its `ref` the reference stores
#: them: the deletion `GGGGCC>G` spelt reference first (ADR 0079).
_DECLARED_ALIDS = ["1:100:A:G", "1:200:GGGGCC:G", "2:300:C:T"]
#: And as one that declares none, which drops the deletion: it names no ALID.
_UNDECLARED_ALIDS = ["1:100:A:G", "2:300:C:T"]


def _alids(declared: ReferenceAllele) -> list[str]:
    return _UNDECLARED_ALIDS if declared is ReferenceAllele.UNDECLARED else _DECLARED_ALIDS


def _readers(
    tmp_path: Path, *, lower: bool = False
) -> dict[str, tuple[SourceReader, ReferenceAllele]]:
    return {
        "gwas-vcf": (GwasVcfReader(_indexed(_vcf(tmp_path, lower=lower))), ReferenceAllele.REF),
        "gwas-ssf": (GwasSsfReader(_ssf(tmp_path, lower=lower)), ReferenceAllele.UNDECLARED),
        "finngen-r13": (
            FinnGenR13Reader(_finngen(tmp_path, lower=lower)),
            ReferenceAllele.REF,
        ),
        "association-tsv": (
            AssociationTsvReader(_association_tsv(tmp_path, lower=lower), StoredEffectScale.SD),
            ReferenceAllele.UNDECLARED,
        ),
        "column-map": (
            ColumnMapReader(_finngen(tmp_path, lower=lower), load_column_map("finngen-r13")),
            ReferenceAllele.REF,
        ),
    }


@pytest.mark.parametrize("name", ["finngen-r13"])
def test_a_declared_deletion_spells_its_reference_first_in_a_batch(
    tmp_path: Path, name: str
) -> None:
    reader, declared = _readers(tmp_path)[name]
    (batch,) = reader.stream_batches(StreamTally())
    # A declared deletion GGGGCC>G spells its reference allele first in its
    # ALID, 1:200:GGGGCC:G (ADR 0079); an undeclared one names none.
    assert batch.alid.tolist() == _alids(declared)


def test_site_extraction_keeps_one_chromosome_on_every_reader(tmp_path: Path) -> None:
    for reader, _reference in _readers(tmp_path).values():
        sites = reader.extract_at_sites({"1:100:A:G", "2:300:C:T"}, region="1")
        assert set(sites) == {"1:100:A:G"}
        assert sites["1:100:A:G"].af == pytest.approx(0.8)


def _besd(tmp_path: Path, *, lower: bool = False) -> Path:
    a2, a1 = _first(lower)
    prefix = tmp_path / "eqtl"
    write_esi(
        Path(f"{prefix}.esi"),
        [
            {"chr": "1", "snp_id": "rs1", "bp": 100, "a1": a1, "a2": a2, "freq": "0.2"},
            {"chr": "NA", "snp_id": "rs2", "bp": 200, "a1": "C", "a2": "T", "freq": "0.4"},
            {"chr": "2", "snp_id": "2:300", "bp": 300, "a1": "C", "a2": "T", "freq": "1"},
        ],
    )
    write_epi(
        Path(f"{prefix}.epi"),
        [{"chr": "1", "probe_id": "P1", "bp": 1000}, {"chr": "2", "probe_id": "P2", "bp": 2000}],
    )
    write_besd_sparse_3f(
        Path(f"{prefix}.besd"),
        2,
        [[(0, 0.5, 0.1), (1, 0.2, 0.1), (2, 0.3, 0.1)], [(2, -0.4, 0.2)]],
    )
    return prefix


def _besd_spec(prefix: Path, probe_id: str | None) -> SourceSpec:
    return SourceSpec(
        probe_id or "x", str(prefix), BESD_CAPABILITY, "hg38", StoredEffectScale.SD,
        probe_id=probe_id,
    )


def test_a_besd_source_names_its_probe_and_no_other_source_does(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must name its .epi probe"):
        _besd_spec(_besd(tmp_path), None)
    with pytest.raises(ValueError, match="names no probe"):
        SourceSpec("a", "x.vcf", GWAS_VCF_CAPABILITY, "hg38", StoredEffectScale.SD, probe_id="P1")
    reader = open_source(_besd_spec(_besd(tmp_path), "P1"))
    assert isinstance(reader, BesdProbeReader)


class _ReverseStrandLift:
    """A chain that maps every position 1,000 bp on, onto the reverse strand."""

    def convert_coordinate(self, chrom: str, pos0: int) -> list[tuple[str, int, str, float]]:
        return [(chrom, pos0 + 1000, "-", 1.0)]


def test_a_lifted_besd_reader_keeps_each_projections_z_on_its_own_alleles(
    tmp_path: Path,
) -> None:
    """The associations and batches stay in the `.esi`'s assembly; the metric
    blocks and sites are on the reference build. A reverse-strand lift makes
    the other allele A1, so the two orientations' z differ in sign."""
    prefix = tmp_path / "lifted"
    write_esi(Path(f"{prefix}.esi"), [
        {"chr": "1", "snp_id": "rs1", "bp": 100, "a1": "G", "a2": "A", "freq": "0.2"},
    ])
    write_epi(Path(f"{prefix}.epi"), [{"chr": "1", "probe_id": "P1", "bp": 1000}])
    write_besd_sparse_3f(Path(f"{prefix}.besd"), 1, [[(0, 0.5, 0.1)]])
    reader = resolve_reader(
        BESD_CAPABILITY, prefix, StoredEffectScale.SD, liftover=_ReverseStrandLift(),
        probe_id="P1",
    )
    # In the .esi's assembly the effect allele G is A2 of A/G: z is negated.
    (association,) = reader.stream_associations()
    assert (association.position, association.ref, association.alt) == (100, "A", "G")
    assert association.z == pytest.approx(-5.0)
    assert association.eaf == pytest.approx(0.8)
    (batch,) = reader.stream_batches()
    assert batch.alid.tolist() == ["1:100:A:G"]
    np.testing.assert_allclose(batch.z, [-5.0])
    # Lifted, G/A reads C/T on the forward strand, and the effect allele C is A1.
    (chunk,) = reader.stream_metric_chunks()
    assert chunk.alid.tolist() == ["1:1100:C:T"]
    assert chunk.flipped.tolist() == [False]
    np.testing.assert_allclose(chunk.a1_frequency(), [0.2])
    assert reader.extract_at_sites({"1:1100:C:T"})["1:1100:C:T"].af == pytest.approx(0.2)


@pytest.mark.parametrize("short", ["alid"])
def test_a_batch_refuses_alleles_that_do_not_line_up_with_its_rows(short: str) -> None:
    """The rsid harvest pairs each row's ALID with its ref and alt (#379). A
    column one row short would hand every later row its neighbour's spelling."""
    rows = [
        SourceRow(
            chromosome="1", position=position, ref="A", alt="G", alid=f"1:{position}:A:G",
            flipped=False, af_alt=None, beta=0.4, se=0.2,
        )
        for position in (100, 200)
    ]
    (batch,) = stream_batches(rows)
    assert len(batch) == len(batch.ref) == len(batch.alt) == 2
    with pytest.raises(ValueError, match="ref and alt must each hold one allele per row"):
        replace(batch, **{short: getattr(batch, short)[:-1]})


def _oriented_row(*, flipped: bool) -> SourceRow:
    # The effect allele is `alt` and A1 is A, so the row whose alt is G is flipped.
    ref, alt = ("G", "A") if not flipped else ("A", "G")
    return SourceRow(
        chromosome="1", position=100, ref=ref, alt=alt, alid="1:100:A:G",
        flipped=flipped, af_alt=0.3, beta=0.4, se=0.2,
    )


@pytest.mark.parametrize("flipped", [False, True])
def test_the_association_stream_orients_through_the_rule(flipped: bool) -> None:
    """`readers.orientation` signs every projection: a flipped row's z is negated and
    its frequency complemented, an unflipped row's untouched."""
    (association,) = stream_associations([_oriented_row(flipped=flipped)], StoredEffectScale.SD)
    assert association.z == pytest.approx(-2.0 if flipped else 2.0)
    assert association.eaf == pytest.approx(0.7 if flipped else 0.3)
    # The source's own labelling is kept, whichever allele is stored.
    assert (association.ref, association.alt) == (("A", "G") if flipped else ("G", "A"))


def _with_n(tmp_path: Path, name: str, column: str) -> Path:
    """The two-row ``name`` source with a per-row N column: 1,000 on the first row and
    none on the second."""
    if name == "association-tsv":
        path = tmp_path / "n.tsv"
        path.write_text(
            f"chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\t{column}\n"
            "1\t100\tG\tA\t0.5\t0.1\t1000\n"
            "2\t300\tC\tT\t0.2\t0.1\tNA\n",
            encoding="utf-8",
        )
        return path
    path = tmp_path / "n.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
            f"standard_error\teffect_allele_frequency\t{column}\n"
            "1\t100\tG\tA\t0.5\t0.1\t0.2\t1000\n"
            "2\t300\tC\tT\t0.2\t0.1\t0.6\tNA\n"
        )
    return path


def _n_readers(path: Path) -> dict[str, SourceReader]:
    return {
        "gwas-ssf": GwasSsfReader(path),
        "column-map": ColumnMapReader(path, load_column_map("gwas-ssf")),
    }


def _held_n(batches: list[Any]) -> list[float] | None:
    """Every row's N across ``batches``, or None where no batch holds any."""
    held = [batch.n for batch in batches]
    if all(n is None for n in held):
        return None
    return [
        float(value) for batch, n in zip(batches, held, strict=True)
        for value in (np.full(len(batch), np.nan) if n is None else n)
    ]


@pytest.mark.parametrize("name", ["gwas-ssf", "column-map", "association-tsv"])
def test_a_source_s_per_row_n_reaches_its_batches(tmp_path: Path, name: str) -> None:
    """Every row's N rides on its batch, NaN where the row has none (ADR 0117); a source with no
    N column holds none. Both batch forms carry it: a Ragged or Dense build's, and Pass 2's."""
    with_n = tmp_path / "with"
    with_n.mkdir()
    path = _with_n(with_n, name, "n")
    readers = (
        {name: AssociationTsvReader(path, StoredEffectScale.SD)}
        if name == "association-tsv" else _n_readers(path)
    )
    reader = readers[name]
    held = _held_n(list(reader.stream_batches(StreamTally())))
    assert held is not None and held[0] == 1000.0 and np.isnan(held[1])
    if hasattr(reader, "stream_association_batches"):
        pass2 = _held_n(list(reader.stream_association_batches(StreamTally())))
        assert pass2 is not None and pass2[0] == 1000.0 and np.isnan(pass2[1])
    without: dict[str, SourceReader] = {
        "gwas-ssf": GwasSsfReader(_ssf(tmp_path)),
        "column-map": ColumnMapReader(_ssf(tmp_path), load_column_map("gwas-ssf")),
        "association-tsv": AssociationTsvReader(_association_tsv(tmp_path), StoredEffectScale.SD),
    }
    assert _held_n(list(without[name].stream_batches(StreamTally()))) is None


_SS_HEADER = _VCF_HEADER.replace(
    "#CHROM", '##FORMAT=<ID=SS,Number=A,Type=Float,Description="Sample size">\n#CHROM'
)


def _vcf_with_ss(tmp_path: Path, cells: tuple[str, str, str] | None) -> Path:
    """`_vcf`'s three records, each with FORMAT `SS` ``cells[i]``, its header declaring the
    tag; ``None`` writes the records and header without it."""
    rows = [
        ("1\t100\trs1\tA\tG", "0.5:0.1:0.2"),
        ("1\t200\trs2\tGGGGCC\tG", "-0.3:0.15:0.4"),
        ("2\t300\t.\tT\tC", "0.2:0.0:0.6"),
    ]
    header = _VCF_HEADER if cells is None else _SS_HEADER
    body = "".join(
        f"{site}\t.\tPASS\t.\tES:SE:AF\t{values}\n" if cells is None
        else f"{site}\t.\tPASS\t.\tES:SE:AF:SS\t{values}:{cells[i]}\n"
        for i, (site, values) in enumerate(rows)
    )
    path = tmp_path / ("ss.vcf" if cells is not None else "no-ss.vcf")
    path.write_text(header + body, encoding="utf-8")
    return path


#: `SS` cells as a source spells them, and the N each is, written by hand.
_SS_SPELLINGS: list[tuple[tuple[str, str, str], list[float]]] = [
    (("1000001", "1000002", "1234567"), [1_000_001.0, 1_000_002.0, 1_234_567.0]),
    (("0.9999999", ".", "+10000"), [0.9999999, np.nan, 10_000.0]),
    (("10000.", "2000.5", "5"), [10_000.0, 2000.5, 5.0]),
]


def test_a_gwas_vcf_s_ss_is_read_as_the_source_wrote_it(tmp_path: Path) -> None:
    """An `SS` reaches the build as its source spells it, plain, BGZF or ordinary gzip:
    htslib keeps a declared Float in 32 bits and prints six digits, so 1000001 and 1000002
    would both read 1e+06, 1234567 1.23457e+06 and 0.9999999 1, and a varying N would go
    unflagged, be stored more than 0.5 off, or slip past the N-below-1 refusal (ADR 0117,
    spec §8). A header without `SS` holds no N in any of the three."""
    for case, (cells, want) in enumerate(_SS_SPELLINGS):
        (tmp_path / str(case)).mkdir()
        for path in _compressions(_vcf_with_ss(tmp_path / str(case), cells)):
            held = _held_n(list(GwasVcfReader(path).stream_batches(StreamTally())))
            assert np.array_equal(held, want, equal_nan=True), (path, held)
    for path in _compressions(_vcf_with_ss(tmp_path, None)):
        reader = GwasVcfReader(path)
        assert _held_n(list(reader.stream_batches(StreamTally()))) is None, path
        assert reader.sample_size_column is None


@pytest.mark.parametrize(
    ("cells", "row", "cell"),
    [
        (("12,14", ".", "5"), "1:100:A:G", "12,14"),
        (("1000", "abc", "5"), "1:200:GGGGCC:G", "abc"),
        (("1000", ".", "inf"), "2:300:T:C", "inf"),
        (("1000", "nan", "5"), "1:200:GGGGCC:G", "nan"),
    ],
    ids=["two-values", "text", "infinite", "nan"],
)
def test_a_gwas_vcf_ss_that_is_no_sample_size_stops_the_read_naming_its_row(
    tmp_path: Path, cells: tuple[str, str, str], row: str, cell: str
) -> None:
    """Only `.` is a missing `SS`: two values on a biallelic record, text, an infinite or a
    NaN is no sample size, and the read stops naming the record (ADR 0117). htslib prints
    an empty cell as `.`, as it does a dropped trailing field, so that reads as missing.
    The text case is read from ordinary gzip too, the one compression whose `SS` passes
    through another process first."""
    plain = _vcf_with_ss(tmp_path, cells)
    for path in (plain, _gzipped(plain)) if cell == "abc" else (plain,):
        with pytest.raises(ValueError, match="SS") as refused:
            list(GwasVcfReader(path).stream_batches(StreamTally()))
        assert row in str(refused.value) and repr(cell) in str(refused.value), path


def _bgzipped(vcf: Path) -> Path:
    """The VCF bgzipped byte for byte, as a source arrives: `_indexed` writes it through
    htslib, which would already have re-encoded each Float."""
    out = vcf.with_suffix(".vcf.gz")
    with out.open("wb") as compressed:
        run(["bgzip", "-c", str(vcf)], check=True, stdout=compressed)
    return out


def _gzipped(vcf: Path) -> Path:
    """The VCF as ordinary gzip, one deflate member as `gzip.open` writes it: not BGZF, so
    neither indexable nor read by `bcftools reheader`, and named as a BGZF source is."""
    out = vcf.with_suffix(".gzip.vcf.gz")
    out.write_bytes(gzip.compress(vcf.read_bytes()))
    return out


def _compressions(vcf: Path) -> tuple[Path, Path, Path]:
    """The VCF as plain text, BGZF and ordinary gzip, each as htsfile names it."""
    forms = (vcf, _bgzipped(vcf), _gzipped(vcf))
    seen = [run(["htsfile", str(p)], check=True, capture_output=True, text=True).stdout
            for p in forms]
    assert "variant calling text" in seen[0], seen
    assert "BGZF-compressed" in seen[1] and " gzip-compressed" in seen[2], seen
    return forms


def _statistics(batches: list[Any]) -> list[tuple[float, float, float]]:
    return [
        (float(z), float(se), float(eaf))
        for batch in batches
        for z, se, eaf in zip(batch.z, batch.se, batch.eaf, strict=True)
    ]


def test_a_gwas_vcf_s_ss_is_each_row_s_n(tmp_path: Path) -> None:
    """A header declaring FORMAT `SS` gives each row its own N on both batch forms, NaN where
    the record's `SS` is `.`, and nothing else of the row changes; a header without `SS`
    carries none, and its N is never derived from another tag (ADR 0117)."""
    with_ss = GwasVcfReader(_vcf_with_ss(tmp_path, ("1000", ".", "2000.5")))
    without = GwasVcfReader(_vcf_with_ss(tmp_path, None))
    held = list(with_ss.stream_batches(StreamTally()))
    assert np.array_equal(_held_n(held), [1000.0, np.nan, 2000.5], equal_nan=True)
    pass2 = list(batched(with_ss.stream_associations(StreamTally()), rows=2))
    assert np.array_equal(_held_n(pass2), [1000.0, np.nan, 2000.5], equal_nan=True)
    bare = list(without.stream_batches(StreamTally()))
    assert _held_n(bare) is None
    assert _held_n(list(batched(without.stream_associations(StreamTally()), rows=2))) is None
    assert np.array_equal(_statistics(held), _statistics(bare), equal_nan=True)
    assert with_ss.sample_size_column == "SS" and without.sample_size_column is None
    unread = resolve_reader(
        GWAS_VCF_CAPABILITY, _vcf_with_ss(tmp_path, ("0.5", ".", "-3")), StoredEffectScale.SD,
        sample_size=False,
    )
    assert _held_n(list(unread.stream_batches(StreamTally()))) is None
    assert getattr(unread, "sample_size_column", "unset") is None


def test_a_column_the_manifest_says_is_not_n_is_never_read(tmp_path: Path) -> None:
    """`sample_size_column_exclusion_reason` opens the reader without its N (ADR 0117); a
    z-score source, whose SE is derived from that column, is refused instead."""
    reader = GwasSsfReader(_with_n(tmp_path, "gwas-ssf", "n"), sample_size=False)
    assert _held_n(list(reader.stream_batches(StreamTally()))) is None
    assert _held_n(list(reader.stream_association_batches(StreamTally()))) is None
    z_score = tmp_path / "z.tsv"
    z_score.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tz_score\t"
        "effect_allele_frequency\tn\n1\t100\tG\tA\t-2.0\t0.2\t1000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="derives each row's SE from its N column"):
        list(GwasSsfReader(z_score, sample_size=False).stream_batches(StreamTally()))


def _unreadable_n(tmp_path: Path, name: str) -> Path:
    """``name``'s two-row source whose header names N twice and whose first N cell is no
    number: unreadable as a sample size in two ways."""
    if name == "association-tsv":
        path = tmp_path / "unreadable.tsv"
        path.write_text(
            "chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\tn\tsample_size\n"
            "1\t100\tG\tA\t0.5\t0.1\tunknown-label\t900\n"
            "2\t300\tC\tT\t0.2\t0.1\t1000\t900\n",
            encoding="utf-8",
        )
        return path
    path = tmp_path / "unreadable.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
            "standard_error\teffect_allele_frequency\tn\tN\n"
            "1\t100\tG\tA\t0.5\t0.1\t0.2\tunknown-label\t900\n"
            "2\t300\tC\tT\t0.2\t0.1\t0.6\t1000\t900\n"
        )
    return path


@pytest.mark.parametrize("name", ["gwas-ssf", "column-map", "association-tsv"])
def test_an_n_column_the_manifest_excludes_is_neither_resolved_nor_parsed(
    tmp_path: Path, name: str
) -> None:
    """With `sample_size_column_exclusion_reason` a reader reads nothing of the column
    (spec §7a): neither a header naming it twice nor a cell that is no number stops any of
    its streams."""
    path = _unreadable_n(tmp_path, name)
    reader: Any = (
        AssociationTsvReader(path, StoredEffectScale.SD, sample_size=False)
        if name == "association-tsv"
        else ColumnMapReader(path, load_column_map("gwas-ssf"), sample_size=False)
        if name == "column-map"
        else GwasSsfReader(path, sample_size=False)
    )
    batches = list(reader.stream_batches(StreamTally()))
    assert sum(len(batch) for batch in batches) == 2 and _held_n(batches) is None
    assert len(list(reader.stream_associations(StreamTally()))) == 2
    if name == "association-tsv":
        assert reader.sample_size_column is None
    else:
        assert _held_n(list(reader.stream_association_batches(StreamTally()))) is None
        assert len(reader.extract_at_sites(["1:100:A:G"])) == 1


def test_a_header_naming_two_n_columns_is_refused_unless_its_n_is_not_read(
    tmp_path: Path,
) -> None:
    """Every source's N column is resolved, so a beta/SE source naming N twice stops the
    build, naming the manifest's `sample_size_column_exclusion_reason`, which lets it build
    without N (ADR 0117). A padded spelling is the same column."""
    both = tmp_path / "both.tsv"
    both.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
        "standard_error\teffect_allele_frequency\tn\tN\n"
        "1\t100\tG\tA\t0.2\t0.1\t0.2\t1000\t900\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Ambiguous sample-size column.*sample_size_column_exclusion_reason"
    ):
        list(GwasSsfReader(both).stream_batches(StreamTally()))
    held = list(GwasSsfReader(both, sample_size=False).stream_batches(StreamTally()))
    assert [len(batch) for batch in held] == [1] and _held_n(held) is None
    for header in ("n\tsample_size", "n\tN", "n\tn ", "sample_size\tSample_Size"):
        tsv = tmp_path / "both-association.tsv"
        tsv.write_text(
            f"chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\t{header}\n"
            "1\t100\tG\tA\t0.2\t0.1\t1000\t900\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="sample_size_column_exclusion_reason"):
            list(AssociationTsvReader(tsv, StoredEffectScale.SD).stream_batches(StreamTally()))
        unread = AssociationTsvReader(tsv, StoredEffectScale.SD, sample_size=False)
        assert _held_n(list(unread.stream_batches(StreamTally()))) is None
