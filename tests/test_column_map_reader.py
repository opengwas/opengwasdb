"""The generic tabular reader, driven by a built-in Column Map (issue #281).

The built-in `gwas-ssf` and `finngen-r13` maps exist to say, as data, what the
two dedicated readers have always done. So the bar is byte identity: every
stream either reader offers, read through the built-in map, is the same value
the dedicated reader gives on the same file -- on the fixtures the dedicated
readers' own tests already found worth covering.
"""

from __future__ import annotations

import gzip
import math
from collections.abc import Callable
from pathlib import Path

import pytest
from admission_helpers import admitted
from column_map_fixtures import ssf_streams
from test_imputation_score_reader import _declared
from test_imputation_score_reader import _file as _scored_file
from test_projected_metric_chunks import _HEADER, _Z_HEADER, _write

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.column_map import COLUMN_MAP_CAPABILITY, load_column_map
from opengwasdb.readers.column_map_reader import ColumnMapReader
from opengwasdb.readers.finngen import FINNGEN_R13_CAPABILITY, FinnGenR13Reader
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.registry import resolve_reader

_FIXTURES = Path(__file__).parent / "fixtures"


def _quoted_ragged_file(tmp_path: Path) -> Path:
    rows = [
        ["1", "100", "A", "G", "0.1", "0.05", "0.2"],
        ["1", "200", "A"],
        ["1", "300", '"A\tG"', "C", "0.1", "0.05", "0.2"],
        ["1", "400", "A", "C", "0.1", "0.05"],
        ["1", "500", "A", "C", '"0.2"', "0.05", "0.3"],
    ]
    return _write(tmp_path / "ragged.tsv.gz", _HEADER, rows)


def _z_file(tmp_path: Path) -> Path:
    rows = [
        ["1", "100", "A", "G", "-2.0", "0.25", "1000"],
        ["1", "200", "A", "C", "1.5", "0.4", "25000"],
        ["1", "400", "A", "C", "-1.0", "0", "1000"],
        ["1", "700", "A", "C", "NA", "0.25", "1000"],
    ]
    return _write(tmp_path / "z.tsv.gz", _Z_HEADER, rows)


_SSF_FIXTURES: dict[str, Callable[[Path], Path]] = {
    "quoted and ragged": _quoted_ragged_file,
    "signed z": _z_file,
}


@pytest.mark.parametrize(
    ("fixture", "scale"),
    [("signed z", StoredEffectScale.SD), ("quoted and ragged", StoredEffectScale.LOG_OR)],
)
def test_the_gwas_ssf_built_in_map_reads_what_the_gwas_ssf_reader_reads(
    tmp_path: Path, fixture: str, scale: StoredEffectScale
) -> None:
    path = _SSF_FIXTURES[fixture](tmp_path)
    reference = ssf_streams(GwasSsfReader(path, scale, chunk_rows=2))
    assert reference["associations"] != "[]", "the fixture must yield associations"

    mapped = ColumnMapReader(path, load_column_map("gwas-ssf"), scale, chunk_rows=2)

    assert ssf_streams(mapped) == reference


def test_a_signed_z_is_refused_on_a_case_control_scale_through_the_map(tmp_path: Path) -> None:
    path = _z_file(tmp_path)
    reader = ColumnMapReader(path, load_column_map("gwas-ssf"), StoredEffectScale.LOG_OR)

    with pytest.raises(ValueError, match="log_or"):
        list(reader.stream_associations())


def test_a_declared_imputation_score_reads_identically_through_the_map(tmp_path: Path) -> None:
    values = ["0", "0.6", "1", "", "NA", "#NA", "bogus", "inf", "-0.1", "1.01"]
    path = _scored_file(tmp_path / "quality.tsv", "info", values)
    declared = _declared()
    reference = ssf_streams(
        GwasSsfReader(path, chunk_rows=3, imputation_score_declaration=declared)
    )
    assert "usable" in repr(reference["metrics"]), "the fixture must carry a usable score"

    mapped = ColumnMapReader(
        path, load_column_map("gwas-ssf"), chunk_rows=3, imputation_score_declaration=declared
    )

    assert ssf_streams(mapped) == reference


def _finngen_streams(reader: FinnGenR13Reader | ColumnMapReader) -> dict[str, str]:
    associations = list(reader.stream_associations())
    variants = list(reader.stream_variants())
    alids = sorted({f"{v.chromosome}:{v.position}:{min(v.ref, v.alt).upper()}:"
                    f"{max(v.ref, v.alt).upper()}" for v in variants})
    return {
        "associations": repr(associations),
        "variants": repr(variants),
        "sites": repr(sorted(reader.extract_at_sites(alids).items())),
    }


def _finngen_crafted(tmp_path: Path) -> Path:
    path = tmp_path / "finngen.tsv.bgz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chrom\tpos\tref\talt\trsids\tnearest_genes\tpval\tmlogp\tbeta\tsebeta\taf_alt\n"
            "1\t100\tG\tA\trs100,rs101\tGENE1\t0.1\t1\t0.5\t0.2\t0.3\n"
            "1\t200\ta\tg\t.\tGENE2\t0.1\t1\t-0.5\t0.2\t0.6\n"
            # An unusable standard error and no p-value: neither the dedicated
            # reader nor the map recovers one, so Admission drops the row. With a
            # usable `pval` the map recovers a standard error from it (ADR 0055);
            # see the test below.
            "23\t300\tA\tC\trs300\tGENEX\tNA\t1\t0.1\t0\t0.1\n"
            "1\t400\tA\tC\trs400\tG\t0.1\t1\tNA\t0.5\tNA\n"
            "1\tbad\tA\tG\trs500\tG\t0.1\t1\t1.0\t0.5\t0.2\n"
            "1\t600\tA\tN\trs600\tG\t0.1\t1\t1.0\t0.5\t0.2\n"
            "1\t700\tT\tA\t rs700 ,rs701\tG\t0.1\t1\t1.0\t0.5\t0.0\n"
        )
    return path


def _finngen_quoted(tmp_path: Path) -> Path:
    path = tmp_path / "quoted.tsv"
    path.write_text(
        '"extra"\t"alt"\t"rsids"\t"pos"\t"#chrom"\t"ref"\t'
        '"beta"\t"sebeta"\t"af_alt"\t"pval"\t"mlogp"\t"nearest_genes"\n'
        "x\tA\trs100,rs101\t100\t1\tG\t0.1\t0.2\t0.3\t0.1\t1\tGENE1\n"
        "x\tC\trsX\t300\t23\tA\t0.2\t0.1\t0.4\t0.1\t1\tGENEX\n"
        '"x"\t"A"\t"rsQuoted"\t"600"\t"1"\t"G"\t0.3\t0.1\t0.5\t0.1\t1\tGENE\n',
        encoding="utf-8",
    )
    return path


_FINNGEN_FIXTURES: dict[str, Callable[[Path], Path]] = {
    "published fixture": lambda _tmp: _FIXTURES / "finngen_r13.tsv",
    "crafted, bgzipped, legacy chrom": _finngen_crafted,
    "quoted": _finngen_quoted,
}


@pytest.mark.parametrize("fixture", ["quoted"])
def test_the_finngen_built_in_map_reads_what_the_finngen_reader_reads(
    tmp_path: Path, fixture: str
) -> None:
    path = _FINNGEN_FIXTURES[fixture](tmp_path)
    reference = _finngen_streams(FinnGenR13Reader(path))
    assert reference["associations"] != "[]", "the fixture must yield associations"

    mapped = ColumnMapReader(path, load_column_map("finngen-r13"), StoredEffectScale.LOG_OR)

    assert _finngen_streams(mapped) == reference


def test_the_finngen_map_recovers_a_standard_error_from_pval_where_sebeta_is_unusable(
    tmp_path: Path,
) -> None:
    """The one deliberate difference from the dedicated reader (ADR 0069).

    Mapping `pval` for the effect-consistency check also enables ADR 0055's
    recovery, as it does for every mapped GWAS-SSF source.
    """
    path = tmp_path / "recover.tsv"
    path.write_text(
        "#chrom\tpos\tref\talt\trsids\tpval\tbeta\tsebeta\taf_alt\n"
        "1\t100\tG\tA\trs1\t0.05\t0.5\t0\t0.3\n",
        encoding="utf-8",
    )
    mapped = ColumnMapReader(path, load_column_map("finngen-r13"), StoredEffectScale.LOG_OR)

    (row,) = mapped.stream_associations()

    assert row.se == pytest.approx(0.5 / 1.959964, rel=1e-5)
    (unrecovered,) = FinnGenR13Reader(path).stream_associations()
    assert math.isnan(unrecovered.se)
    assert admitted([unrecovered]) == []


_PLAIN_MAP = """\
column_map_version = 1
name = "plain"

[columns]
chromosome = "chr"
position = "bp"
effect_allele = "a1"
other_allele = "a2"
beta = "b"
standard_error = "se"

[optional_columns]
frequency = "freq"

[conventions]
missing_values = "any_non_numeric"
unmapped_columns = "ignore"
alleles = "effect_and_other"
frequency_allele = "effect_allele"
position_notation = "integer"
chromosome_spelling = "adr-0052"
genome_build = "GRCh37"
"""


def _plain_map(tmp_path: Path, text: str = _PLAIN_MAP) -> Path:
    path = tmp_path / "plain.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_declared_column_the_file_lacks_is_a_loud_failure(tmp_path: Path) -> None:
    path = tmp_path / "plain.tsv"
    path.write_text("chr\tbp\ta1\ta2\tb\n1\t100\tA\tG\t0.2\n", encoding="utf-8")
    reader = ColumnMapReader(path, load_column_map(_plain_map(tmp_path)))

    with pytest.raises(ValueError, match="'se'"):
        list(reader.stream_associations())


def test_a_field_the_file_names_twice_is_refused(tmp_path: Path) -> None:
    """`se ` and `se` are one column named twice (the GCST006329 shape, ADR 0049)."""
    path = tmp_path / "plain.tsv"
    path.write_text(
        "chr\tbp\ta1\ta2\tb\tse \tse\n1\t100\tA\tG\t0.2\t0.1\tNA\n", encoding="utf-8"
    )
    reader = ColumnMapReader(path, load_column_map(_plain_map(tmp_path)))

    with pytest.raises(ValueError, match="named 2 times"):
        list(reader.stream_metric_chunks())


def test_the_registry_reads_a_column_map_source_only_through_its_map(tmp_path: Path) -> None:
    """A map can be neither forgotten nor handed to a reader that would not use it."""
    path = _FIXTURES / "finngen_r13.tsv"
    column_map = load_column_map("finngen-r13")

    reader = resolve_reader(
        COLUMN_MAP_CAPABILITY, path, StoredEffectScale.LOG_OR, column_map=column_map
    )

    assert isinstance(reader, ColumnMapReader)
    with pytest.raises(ValueError, match="needs a Column Map"):
        resolve_reader(COLUMN_MAP_CAPABILITY, path, StoredEffectScale.LOG_OR)
    with pytest.raises(ValueError, match="reads only"):
        resolve_reader(
            FINNGEN_R13_CAPABILITY, path, StoredEffectScale.LOG_OR, column_map=column_map
        )
