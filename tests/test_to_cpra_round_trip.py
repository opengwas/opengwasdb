"""The alignment tool's done-when (#518): its CPRAs are a built 0.4.0 Store's rows.

A fixture study goes through #517's real Dense VCF build (`build-dense-vcf --byte-genome`
and its derived dbSNP table, on the synthetic genome used by `tests/test_cpra_builds.py`).
Then `to-cpra`'s
`cpra` for each source row equals, by string, a row the Store holds, and `effect_is_alt`
agrees with the stored sign: a statistic the source signs for its effect allele is stored as
it is where that allele is ALT, and negated where it is REF.

The study plants both orientations, and asserts it does: Source A, a GWAS-VCF, declares REF
and its effect allele is its ALT; Source B, an unharmonised GWAS-SSF file, declares nothing,
and some of its effect alleles are the genome's REF.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from ogquery.genome import ByteGenome
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.variants.naming import to_cpra
from tests.cpra_genome import write_genome
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.pass2_fixtures import write_vcf

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

#: The genome window (tests/cpra_genome.py), 1-based: 100003 T, 100004 C, 100005-8 AAAA,
#: 100009 G, 100010 T, 100011 C, 100013 C. Contig 1 only.
#: Source A, a GWAS-VCF: (chrom, pos, REF, ALT, ES, SE, AF); the effect allele is ALT.
_VCF_ROWS = [
    ("1", 100_011, "C", "T", -0.2, 0.1, 0.7),  # SNV, REF sorts first: effect T is ALT
    ("1", 100_003, "T", "C", 0.5, 0.1, 0.2),  # SNV, ALT sorts first: effect C is ALT
    ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),  # a deletion, left-aligned to 1:100004:CA:C
]
#: Source B, a GWAS-SSF file declaring no REF: (chrom, pos, effect, other, beta, SE, EAF).
_SSF_ROWS = [
    ("1", 100_009, "G", "A", 0.3, 0.1, 0.4),  # the effect allele G is the genome's REF
    ("1", 100_013, "T", "C", 0.6, 0.2, 0.3),  # the effect allele T is ALT (genome C)
    ("1", 100_010, "T", "C", 0.4, 0.2, 0.5),  # the effect allele T is the genome's REF
]


def _ssf(path: Path) -> Path:
    lines = [
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
        "\tstandard_error\teffect_allele_frequency\tp_value"
    ]
    lines += [f"{c}\t{p}\t{a}\t{o}\t{b}\t{s}\t{f}\t0.5" for c, p, a, o, b, s, f in _SSF_ROWS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _stored(store: Path) -> dict[tuple[str, str], float]:
    """Every (CPRA, Analysis) cell the Store holds and its z, through ogquery's 0.4.0 reader
    (the CPRA strings are the Store's own variant axis; `query-phewas` is not 0.4.0's yet)."""
    release = open_release(store)
    axis = release.variant_axis(aliases=False)
    assert axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    out: dict[tuple[str, str], float] = {}
    with release.query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        found = q.lookup(cpras, ids)
        for k in range(found.count):
            key = (cpras[int(found["variant_index"][k])], ids[int(found["analysis_index"][k])])
            out[key] = float(found["z"][k])
    return out


def test_to_cpra_is_what_a_0_4_0_store_holds(tmp_path: Path) -> None:
    genome_path = primary_genome(tmp_path / "grch38.bytes")
    dbsnp = dbsnp_writer_table(tmp_path / "dbsnp", genome_path)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_reader_capability\tsource_assembly\n"
        f"a\t{write_vcf(tmp_path / 'a.vcf', _VCF_ROWS)}\tA\t10000\tsd\tdeclared_standardised"
        "\topengwasdb.gwas-vcf\thg38\n"
        f"b\t{_ssf(tmp_path / 'b.tsv')}\tB\t10000\tsd\tdeclared_standardised"
        "\topengwasdb.gwas-ssf\thg38\n",
        encoding="utf-8",
    )
    store = tmp_path / "store.opengwasdb"
    built = CliRunner().invoke(
        app,
        ["build-dense-vcf", str(manifest), str(store), "--store-id", "round-trip",
         "--release-id", "v1", "--admission-record", f"{store}.admission",
         "--byte-genome", str(genome_path), "--dbsnp", str(dbsnp)],
    )
    assert built.exit_code == 0, built.output
    assert json.loads((store / "manifest.json").read_text())["format_version"] == "0.4.0"

    # One table of every source row, as the tool is given it: a1 the effect allele, a2 the
    # other, and A's REF declared.
    table = [(r[0], r[1], r[3], r[2], r[2], "a", r[4] / r[5]) for r in _VCF_ROWS]
    table += [(r[0], r[1], r[2], r[3], None, "b", r[4] / r[5]) for r in _SSF_ROWS]
    with ByteGenome.open(genome_path) as held:
        aligned = to_cpra(
            held, [r[0] for r in table], np.array([r[1] for r in table]),
            [r[2] for r in table], [r[3] for r in table], [r[4] for r in table],
        )
    assert aligned.status.tolist() == ["ok"] * len(table)

    # The fixture plants both orientations, so a constant `effect_is_alt` cannot pass.
    flags = aligned.effect_is_alt.tolist()
    assert True in flags and False in flags
    assert {flags[i] for i, r in enumerate(table) if r[5] == "a"} == {True}
    assert {flags[i] for i, r in enumerate(table) if r[5] == "b"} == {True, False}

    stored = _stored(store)
    assert len(stored) == len(table)  # every source row is a stored cell, and no other is
    for (_, _, _, _, _, analysis, z), cpra, ref, alt, effect_is_alt in zip(
        table, aligned.cpra.tolist(), aligned.ref.tolist(), aligned.alt.tolist(), flags,
        strict=True,
    ):
        assert (cpra, analysis) in stored  # by string
        assert cpra.split(":")[2:] == [ref, alt]
        # The Store signs for ALT: the source's z, negated where its effect allele is REF.
        assert stored[cpra, analysis] == pytest.approx(z * (1 if effect_is_alt else -1), abs=1e-3)


def test_the_cli_agrees_with_the_library_on_the_study(tmp_path: Path) -> None:
    genome_path = write_genome(tmp_path / "grch38.bytes")
    table = tmp_path / "t.tsv"
    table.write_text(
        "chr\tpos\ta1\ta2\tREF\n1\t100011\tT\tC\tC\n1\t100009\tG\tA\t\n1\t100007\tA\tAA\tAA\n"
    )
    out = tmp_path / "o.tsv"
    result = CliRunner().invoke(
        app, ["to-cpra", str(table), "--byte-genome", str(genome_path), "--ref-column", "REF",
              "--output", str(out)],
    )
    assert result.exit_code == 0, result.output
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["cpra"], r["effect_is_alt"]) for r in rows] == [
        ("1:100011:C:T", "true"), ("1:100009:G:A", "false"), ("1:100004:CA:C", "true"),
    ]
