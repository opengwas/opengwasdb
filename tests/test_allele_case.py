"""A lower-case allele is the same base as an upper-case one (issue #360).

Spec §4: alleles are upper-cased before identity assignment, on every build
path and in extraction. A source spelling `a`/`g` therefore reaches the ALID a
source spelling `A`/`G` reaches, so two spellings that name the site differently
are a dispute (issue #379), and a variant takes the first non-empty rsid among
the rows admitted for it (#400).

Each fixture is checked to carry the case it claims before anything is said
about where it lands.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.variants.axis import VariantAxis
from tests.ssf_builds import build_ragged_from_ssf

#: The one variant every fixture names, in the case-insensitive spelling.
SITE = ("1", 100_000)
ALID = "1:100000:A:G"

_SSF_COLUMNS = ("chromosome", "base_pair_location", "effect_allele", "other_allele",
                "beta", "standard_error", "rsid")


def _ssf(path: Path, effect: str, other: str, beta: float, se: float, rsid: str = "") -> Path:
    chrom, pos = SITE
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(_SSF_COLUMNS) + "\n")
        fh.write(f"{chrom}\t{pos}\t{effect}\t{other}\t{beta}\t{se}\t{rsid}\n")
    return path


def _alleles(path: Path) -> list[tuple[str, str]]:
    """Each data row's alleles as the source spells them: a GWAS-VCF's
    ``(REF, ALT)``, a GWAS-SSF's ``(effect_allele, other_allele)``."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        lines = [line.rstrip("\n").split("\t") for line in fh if not line.startswith("##")]
    header, rows = lines[0], lines[1:]
    if header[0] == "#CHROM":
        return [(row[3], row[4]) for row in rows]
    effect, other = header.index("effect_allele"), header.index("other_allele")
    return [(row[effect], row[other]) for row in rows]


def _ragged_manifest(tmp_path: Path, analyses: list[str]) -> Path:
    """A Ragged SSF manifest of ``analyses``, in that order, each read from
    ``<analysis>.tsv.gz`` in the filtered directory."""
    lines = ["analysis_index\tanalysis_id\ttrait_id\tanalysis_label\tn\tfiltered_file"
             "\tsource_genome_build"]
    lines += [f"{i}\t{a}\t{a}\t{a}\t1000\t{a}.tsv.gz\tGRCh38" for i, a in enumerate(analyses)]
    manifest = tmp_path / "ragged.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _ragged_build(manifest: Path, filtered: Path, store: Path) -> None:
    build_ragged_from_ssf(
        manifest, filtered, store, store_id="s", release_id="r", association_coverage="gwas"
    )


def test_a_ragged_ssf_build_names_a_variant_by_its_first_non_empty_rsid(tmp_path):
    """Spec §4: a variant takes the first non-empty rsid among the rows a build
    admits for it (#400). A row that names nothing gives way to a later one,
    whether that row spells the site the same way or the other way, and
    whichever Analysis is listed first. Here the blank row is listed first and
    spells the site the same way."""
    blank_case, blank_first = "upper", True
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    blank_alleles = ("g", "a") if blank_case == "lower" else ("G", "A")
    _ssf(filtered / "blank.tsv.gz", *blank_alleles, 2.0, 0.5, rsid="")
    _ssf(filtered / "named.tsv.gz", "G", "A", 1.0, 0.5, rsid="rs1")
    assert _alleles(filtered / "blank.tsv.gz") == [blank_alleles]
    analyses = ["named", "blank"]
    manifest = _ragged_manifest(tmp_path, analyses[::-1] if blank_first else analyses)
    store = tmp_path / "ragged.opengwasdb"

    _ragged_build(manifest, filtered, store)

    (variant,) = VariantAxis(store).all()
    assert (variant.alid, variant.rsid) == (ALID, "rs1")


def test_a_ragged_ssf_build_refuses_a_tab_in_a_source_allele(tmp_path):
    """The harvest keys a site as ``alid<TAB>ref<TAB>alt`` (#379), and a quoted
    GWAS-SSF cell can carry a TAB that the ALID's normalisation strips. Such a
    site is refused by name, not keyed under another site's spelling."""
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    chrom, pos = SITE
    with gzip.open(filtered / "tab.tsv.gz", "wt", encoding="utf-8") as fh:
        fh.write("\t".join(_SSF_COLUMNS) + "\n")
        fh.write(f'{chrom}\t{pos}\tG\t"A\t"\t1.0\t0.5\trs1\n')
    (association,) = GwasSsfReader(filtered / "tab.tsv.gz").stream_associations()
    assert {association.ref, association.alt} == {"A\t", "G"}
    store = tmp_path / "ragged.opengwasdb"

    refusal = f"Ragged SSF build: a source allele of {ALID} holds a TAB"
    with pytest.raises(ValueError, match=refusal):
        _ragged_build(_ragged_manifest(tmp_path, ["tab"]), filtered, store)
    assert not store.exists()


def _association_tsv(path: Path, effect: str, other: str, rsid: str) -> Path:
    """One Analysis's association TSV, holding the one site as given."""
    chrom, pos = SITE
    path.write_text(
        "chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\trsid\n"
        f"{chrom}\t{pos}\t{effect}\t{other}\t1.0\t0.5\t{rsid}\n",
        encoding="utf-8",
    )
    return path


def _dense_manifest(tmp_path: Path, analyses: list[str], name: str) -> Path:
    """A `build-dense` manifest of ``analyses``, in that order, each read from
    ``sources/<analysis>.tsv``."""
    manifest = tmp_path / f"{name}.manifest.tsv"
    manifest.write_text(
        "analysis_id\tsource_file\tstored_effect_scale\toriginal_sd_method\n"
        + "".join(
            f"{a}\t{tmp_path / 'sources' / f'{a}.tsv'}\tsd\tdeclared_standardised\n"
            for a in analyses
        ),
        encoding="utf-8",
    )
    return manifest


def _dense_build(tmp_path: Path, analyses: list[str], name: str = "dense") -> Path:
    """A `build-dense` Store of ``analyses``, in that manifest order."""
    store = tmp_path / f"{name}.opengwasdb"
    build_dense_observed_from_manifest(
        _dense_manifest(tmp_path, analyses, name), store, store_id="s", release_id="r",
        admission_record=tmp_path / f"{name}.admission",
    )
    return store


def _dense_spellings(tmp_path: Path, lower_rsid: str, upper_rsid: str) -> None:
    """Two Analyses' TSVs, ``lower`` and ``upper``, each spelling the one site
    in its own case and naming it as given."""
    sources = tmp_path / "sources"
    sources.mkdir()
    _association_tsv(sources / "lower.tsv", "g", "a", lower_rsid)
    _association_tsv(sources / "upper.tsv", "G", "A", upper_rsid)
    assert _alleles(sources / "lower.tsv") == [("g", "a")]
    assert _alleles(sources / "upper.tsv") == [("G", "A")]


def _dense_refusal(tmp_path: Path, analyses: list[str], name: str = "dense") -> str:
    """The message `build-dense` refuses ``analyses`` with; nothing is published."""
    refusal = "Dense build: .* one routing key '1:100000:A:G'"
    with pytest.raises(ValueError, match=refusal) as caught:
        _dense_build(tmp_path, analyses, name)
    assert not (tmp_path / f"{name}.opengwasdb").exists()
    return str(caught.value)


def test_a_dense_build_refuses_two_spellings_named_differently(tmp_path):
    """`build-dense` compares a site's spellings as every other harvest does
    (issue #379). Like `build-dense-vcf` it has no `--on-rsid-conflict`, so it
    refuses, naming the routing key and both rsids, whichever Analysis is
    listed first. Here the lower-case spelling is listed first."""
    lower_first = True
    _dense_spellings(tmp_path, lower_rsid="rs2", upper_rsid="rs1")
    analyses = ["upper", "lower"]

    message = _dense_refusal(tmp_path, analyses[::-1] if lower_first else analyses)

    assert "'rs1'" in message and "'rs2'" in message


