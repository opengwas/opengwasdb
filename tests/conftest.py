from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path
from shutil import copytree
from typing import IO, TYPE_CHECKING

import pytest
import shared_releases

from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from tests.assembly_gap_fixtures import grch38_without_gaps, read_committed_grch38
from tests.ld.tier_markers import unasked
from tests.ssf_builds import build_ragged_from_ssf

if TYPE_CHECKING:
    from test_ragged_residual_completion import RaggedResidualScenario

SOURCE_HEADER = "\t".join(
    [
        "analysis_id",
        "phenotype_id",
        "phenotype_label",
        "analysis_label",
        "chromosome",
        "position",
        "effect_allele",
        "other_allele",
        "z",
        "se",
        "rsid",
        "stored_effect_scale",
    ]
)


SOURCE_ROWS = [
    # Generated tiny fixture. Shape intentionally has overlap and missing cells.
    "a1\tp1\tHeight\tHeight primary\t1\t100\tA\tG\t2.0\t0.1\trs1\tsd",
    "a2\tp2\tDisease\tDisease primary\t1\t100\tA\tG\t6.0\t0.2\trs1\tlog_or",
    # Source effect allele is not canonical A1, so stored z is negated.
    "a1\tp1\tHeight\tHeight primary\t1\t200\tT\tC\t3.0\t0.2\trs2\tsd",
    # Source effect allele is not canonical A1, so stored z becomes positive.
    "a2\tp2\tDisease\tDisease primary\t1\t300\tG\tA\t-6.0\t0.5\trs3\tlog_or",
]


#: The chains pyliftover's built-in lifts read in the test suite: UCSC's hg19 -> hg38
#: (`tests/data/liftover/README.md`).
LIFTOVER_CHAINS = Path(__file__).resolve().parent / "data" / "liftover"


@pytest.fixture(scope="session", autouse=True)
def _builtin_liftover_reads_the_committed_chain() -> Iterator[None]:
    """pyliftover's built-in lift (`LiftOver("hg19", "hg38")`) opens the committed chain,
    never `~/.pyliftover` and never UCSC: a runner whose download failed failed 347 tests
    (#474). A build pair with no chain committed finds none and fails loudly. A build given
    a `chain_file` reads that file, as it does outside the tests."""
    import pyliftover.liftover
    from pyliftover.chainfile import open_liftover_chain_file

    def committed(from_db: str, to_db: str, **_where: object) -> IO[bytes] | None:
        opened: IO[bytes] | None = open_liftover_chain_file(
            from_db, to_db, search_dir=str(LIFTOVER_CHAINS), cache_dir=None, use_web=False,
            write_cache=False,
        )
        return opened

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pyliftover.liftover, "open_liftover_chain_file", committed)
        yield


@pytest.fixture(scope="session", autouse=True)
def _grch38_without_gaps(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Every test reads a GRCh38 table with its contigs' lengths and no gaps, unless it
    is marked `assembly_gaps` (#410).

    The suite's synthetic sources place GRCh38 rows at positions like `1:100`, which
    lie in chr1's first gap (1-10,000), where the real table would have every build
    drop them: 475 tests failed under it. Their positions stand for any position, so
    they keep it, and the tests of the gap rule itself run against the committed
    table (`_real_grch38_gaps`)."""
    with grch38_without_gaps(tmp_path_factory.mktemp("grch38")):
        yield


@pytest.fixture(autouse=True)
def _real_grch38_gaps(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test marked `assembly_gaps` reads the committed GRCh38 table, gaps and all."""
    if request.node.get_closest_marker("assembly_gaps") is None:
        return
    read_committed_grch38(monkeypatch)


@pytest.fixture(autouse=True)
def _completion_commands_run_inline(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completion command, `build-dense-rho` or `build-indexed-subset` given no
    --n-workers runs on one worker here, as it did before #599 made the default every
    usable CPU (`_default_workers`): the fixtures' blocks are tiny, and a test's in-process
    kill or spy reaches only the process it runs in. A test marked `completion_workers`
    sees the real default."""
    if request.node.get_closest_marker("completion_workers") is not None:
        return
    from opengwasdb.cli import main

    monkeypatch.setattr(main, "_default_workers", lambda n_workers: n_workers or 1)


#: Test modules whose every GWAS-SSF read is also made as batches and compared
#: (`batch_fixtures.shadow_gwas_ssf`, #319): the ones that write their own sources.
_SHADOWED_MODULES = {"test_readers", "test_effect_recovery"}


@pytest.fixture(autouse=True)
def _gwas_ssf_batches_match_the_associations(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.module.__name__ in _SHADOWED_MODULES:
        import batch_fixtures

        batch_fixtures.shadow_gwas_ssf(monkeypatch)


@pytest.fixture
def source_path(tmp_path: Path) -> Path:
    path = tmp_path / "associations.tsv"
    path.write_text(SOURCE_HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def dense_fixture_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`shared_releases.dense_fixture_store`, built once per session."""
    return shared_releases.dense_fixture_store(tmp_path_factory.mktemp("dense-fixture"))


@pytest.fixture(scope="session")
def cpra_dense_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`shared_releases.cpra_dense_store`, built once per session: read it, never write it."""
    return shared_releases.cpra_dense_store(tmp_path_factory.mktemp("cpra-dense"))


@pytest.fixture(scope="session")
def digest_releases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The six `store_reader_digests` fixture releases -- Dense, Ragged and Hybrid, each
    Observed-Only and Reference-Completed -- built once per session and shared by every
    module that asks them questions. Never written to: copy one to change it."""
    from store_reader_digests import build_releases

    return build_releases(tmp_path_factory.mktemp("digest-releases"))


@pytest.fixture(scope="session")
def range_releases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """`one_source_releases.LAYOUTS` -- Dense, Ragged and Hybrid 0.3.0 releases over
    three chromosomes, posing every range question -- built once per session. Never
    written to: copy one to change it."""
    from one_source_releases import LAYOUTS

    return {name: build(tmp_path_factory.mktemp(name)) for name, build in LAYOUTS.items()}


@pytest.fixture(scope="session")
def rsid_releases(
    digest_releases: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """`digest_releases`, copied once per session, each row naming an rsID
    (`rsid_releases.with_rsids`). Never written to: copy one to change it."""
    from rsid_releases import with_rsids

    root = tmp_path_factory.mktemp("rsid-releases")
    copies = {name: Path(copytree(path, root / name)) for name, path in digest_releases.items()}
    for path in copies.values():
        with_rsids(path)
    return copies


@pytest.fixture
def dense_store_path(tmp_path: Path, dense_fixture_store: Path) -> Path:
    """A private copy of the shared fixture Store, which is never written to."""
    return Path(copytree(dense_fixture_store, tmp_path / "store.opengwasdb"))


@pytest.fixture
def ragged_store_path(tmp_path: Path, _ragged_seed: Path) -> Path:
    """A private copy of a minimal Ragged Observed-Only store (SSF ingestion path)."""
    return Path(copytree(_ragged_seed, tmp_path / "ragged.opengwasdb"))


@pytest.fixture(scope="session")
def _ragged_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`ragged_store_path`'s Store, built once per session and never written to."""
    tmp_path = tmp_path_factory.mktemp("ragged-seed")
    header = [
        "chromosome", "base_pair_location", "effect_allele", "other_allele",
        "beta", "standard_error", "rsid",
    ]
    rows = [
        {"chromosome": "1", "base_pair_location": 100, "effect_allele": "A",
         "other_allele": "G", "beta": 0.3, "standard_error": 0.1, "rsid": "rs1"},
        {"chromosome": "1", "base_pair_location": 200, "effect_allele": "A",
         "other_allele": "G", "beta": -0.2, "standard_error": 0.1, "rsid": "rs2"},
    ]
    filtered_dir = tmp_path / "filtered"
    filtered_dir.mkdir()
    with gzip.open(filtered_dir / "t1.tsv.gz", "wt", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row[c]) for c in header) + "\n")

    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "analysis_index\tanalysis_id\ttrait_id\t"
        "analysis_label\ttrait_ontology_id\ttrait_ontology_label\ttrait_chr\ttrait_bp\t"
        "n\ttissue\tcontext\tmhc\tfiltered_file\tsource_genome_build\n"
        "0\tt1\tT1\tGENE1\tENSEMBL:ENSG1\tEnsembl\t1\t150\t1000\tBlood\t\tFALSE\tt1.tsv.gz\tGRCh38\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "ragged.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered_dir, store_path, store_id="fixture", release_id="v1",
        association_coverage="cis_and_signals",
    )
    return store_path


@pytest.fixture
def hybrid_store_path(tmp_path: Path, _hybrid_seed: Path) -> Path:
    """A private copy of a minimal Hybrid store: two on-panel analyses, so its Dense
    Component (dense_component_path) is where index.sqlite/analyses.tsv actually live."""
    return Path(copytree(_hybrid_seed, tmp_path / "hybrid.opengwasdb"))


@pytest.fixture(scope="session")
def _hybrid_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`hybrid_store_path`'s Store, built once per session and never written to."""
    tmp_path = tmp_path_factory.mktemp("hybrid-seed")
    header = (
        "##fileformat=VCFv4.2\n"
        "##FORMAT=<ID=ES,Number=A,Type=Float,Description=\"Effect size\">\n"
        "##FORMAT=<ID=SE,Number=A,Type=Float,Description=\"Standard error\">\n"
        "##SAMPLE=<ID=S,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
    )
    vcf_a = tmp_path / "trait_a.vcf"
    vcf_a.write_text(header + "1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n", encoding="utf-8")
    vcf_b = tmp_path / "trait_b.vcf"
    vcf_b.write_text(header + "1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.4\n", encoding="utf-8")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\n"
        f"trait_a\t{vcf_a}\tTrait A\t1000\tsd\tdeclared_standardised\t\n"
        f"trait_b\t{vcf_b}\tTrait B\t1000\tsd\tdeclared_standardised\t\n",
        encoding="utf-8",
    )
    panel = tmp_path / "panel.txt"
    panel.write_text("1:100000:A:G\n", encoding="utf-8")
    store_path = tmp_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=panel, store_id="fixture", release_id="v1"
    )
    return store_path


@pytest.fixture(scope="session")
def residual_ragged_scenario(
    tmp_path_factory: pytest.TempPathFactory,
) -> RaggedResidualScenario:
    """`shared_releases.residual_ragged`, built once per session."""
    return shared_releases.residual_ragged(tmp_path_factory)


@pytest.fixture(scope="session")
def panel_only_eaf_ragged_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`shared_releases.panel_only_eaf_ragged`, built once per session."""
    return shared_releases.panel_only_eaf_ragged(
        tmp_path_factory.mktemp("panel-only-eaf-ragged")
    )


@pytest.fixture(scope="module")
def small_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A release whose EAF exception table crosses pages, with a subset of every
    variant: its table is 400 entries over a grid of 4,000 variants (#387, #314)."""
    from eaf_tables import SMALL_VARIANTS, build_table_store, publish_every_variant

    root = tmp_path_factory.mktemp("eaf-small")
    store = build_table_store(root / "store.opengwasdb", SMALL_VARIANTS, "eaf-small")
    return publish_every_variant(store, SMALL_VARIANTS)


@pytest.fixture
def small_copy(tmp_path: Path, small_seed: Path) -> Path:
    """A copy of the small release, so a test cannot change the module's."""
    return copytree(small_seed, tmp_path / "store.opengwasdb")


@pytest.fixture(scope="module")
def completed_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Reference-Completed residual release of 200 variants by two Analyses, with
    a published subset `hm3` of every third variant, built once (#314, #315)."""
    from residual_stores import dense_completed
    from test_indexed_subsets import _build

    from opengwasdb.variants.axis import VariantAxis

    root = tmp_path_factory.mktemp("one-pass")
    store, _observed, _panel = dense_completed(root)
    axis = VariantAxis(store)
    try:
        alids = [
            axis.by_index(row, expect_space=axis.index_space).alid
            for row in range(0, axis.n_variants, 3)
        ]
    finally:
        axis.close()
    listing = root / "subset.alid.txt"
    listing.write_text("\n".join(alids) + "\n", encoding="utf-8")
    _build(store, "hm3", listing)
    return store


#: The varied release's variants: 120, by two Analyses.
VARIED_VARIANTS = 120


@pytest.fixture(scope="module")
def varied_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """120 variants by two Analyses, each cell a different Z, with a published subset
    `hm3` of every other variant (#314, #315). Its Z climbs past the loosest Top-Hit
    cutoff in its last rows, so its Top-Hit Index holds cells there."""
    from dense_sources import build_dense_from_records
    from test_indexed_subsets import _build

    from opengwasdb.layouts.dense.build import NormalisedAssociation
    from opengwasdb.variants import CanonicalVariant

    root = tmp_path_factory.mktemp("varied")
    records = [
        NormalisedAssociation(
            analysis_id=f"a{col}",
            variant=CanonicalVariant("1", row + 1, "A", "G"),
            z=0.01 + 0.03 * row + 0.5 * col,
            se=0.2,
            eaf=0.3,
        )
        for col in range(2)
        for row in range(VARIED_VARIANTS)
    ]
    store = root / "store.opengwasdb"
    build_dense_from_records(
        records, store, store_id="varied", release_id="varied-v1",
        reference_assembly="GRCh38", chunk_shape=(VARIED_VARIANTS, 2),
    )
    listing = root / "subset.alid.txt"
    listing.write_text(
        "\n".join(f"1:{row + 1}:A:G" for row in range(0, VARIED_VARIANTS, 2)) + "\n",
        encoding="utf-8",
    )
    _build(store, "hm3", listing)
    return store


@pytest.fixture(scope="module")
def rich_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """#387's rich release, 320 variants by four Analyses -- residual SE, an overflow
    Z, an EAF and an SE exception, missing cells -- with its standard subset."""
    from test_indexed_subsets import _build, _write_standard_variant_list, build_rich_store

    root = tmp_path_factory.mktemp("rich")
    store = build_rich_store(root / "store.opengwasdb")
    _build(store, "hm3", _write_standard_variant_list(root / "subset.alid.txt"))
    return store


#: The Hybrid seed's on-panel variants, and the off-panel ones each trait adds.
PANEL_VARIANTS = 40
OFF_PANEL = 4


@pytest.fixture(scope="session")
def clump_seeds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """`clump_stores`' four Stores on Test Panel positions, built once per session for the
    Clumps' tests (#418): Dense, Dense Reference-Completed, Ragged and Hybrid. Never
    written to: copy one to change it."""
    from clump_stores import build_dense, build_dense_completed, build_hybrid, build_ragged

    root = tmp_path_factory.mktemp("clump-seeds")
    return {
        "completed": build_dense_completed(root / "completed"),
        "dense": build_dense(root / "dense" / "dense.opengwasdb"),
        "ragged": build_ragged(root / "ragged"),
        "hybrid": build_hybrid(root / "hybrid"),
    }


@pytest.fixture(scope="session")
def clumped_seeds(
    clump_seeds: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """`clump_seeds`, each copied once a session and clumped against the Test Panel's LD
    Store for EUR (#418). The completed one is first held to what the Clumps' tests assert
    of it (`require_meaningful`). Never written to: copy one to change it."""
    from clump_stores import LD_STORE, copied, require_meaningful

    from opengwasdb.clumps import clump_store

    root = tmp_path_factory.mktemp("clumped-seeds")
    out = {}
    for name, store in clump_seeds.items():
        out[name] = copied(store, root / name)
        clump_store(out[name], {"EUR": LD_STORE})
    require_meaningful(out["completed"])
    return out


@pytest.fixture(scope="module")
def hybrid_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Hybrid release of three traits over a 40-variant panel, each with four
    off-panel variants in its Overflow, and a subset of every other panel variant."""
    from test_hybrid_build import make_manifest, make_vcf

    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    root = tmp_path_factory.mktemp("hybrid")
    entries = []
    for trait in range(3):
        rows = [
            f"1\t{1_000 * (i + 1)}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t"
            f"{0.05 * (i + 1) * (trait + 1):.4f}:{0.1 + 0.01 * trait:.3f}:{0.1 + 0.015 * i:.4f}\n"
            for i in range(PANEL_VARIANTS + (OFF_PANEL if trait else 0) * (trait + 1))
        ]
        entries.append((f"t{trait}", make_vcf(root, f"t{trait}", rows), f"Trait {trait}"))
    panel = root / "panel.txt"
    panel.write_text(
        "".join(f"1:{1_000 * (i + 1)}:A:G\n" for i in range(PANEL_VARIANTS)), encoding="utf-8"
    )
    store = root / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        make_manifest(root, entries),
        store,
        reference_panel=panel,
        store_id="h",
        release_id="v1",
        source_assembly="GRCh38",
    )
    listing = root / "subset.alid.txt"
    listing.write_text(
        "".join(f"1:{1_000 * (i + 1)}:A:G\n" for i in range(0, PANEL_VARIANTS, 2)),
        encoding="utf-8",
    )
    build_indexed_subset(store, "hm3", listing, reference_assembly="GRCh38", n_workers=1)
    return store


@pytest.fixture(scope="session")
def splice_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`splice_releases`' Reference-Completed Hybrid with every post step, built once a
    session for `splice-release` (#521). Never written to: copy it to change it."""
    from splice_releases import build_published

    return build_published(tmp_path_factory.mktemp("splice-seed"))


@pytest.fixture(scope="session")
def splice_increment(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`splice_increments`' completed Increment of `splice_seed` (f, g and a new `a`), built
    once a session for `splice-release --add` (#522). Never written to: copy it."""
    from splice_increments import build_increment

    return build_increment(tmp_path_factory.mktemp("splice-increment"), splice_seed)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the opt-in tiers (`realdata`, `acceptance`) out of any run that does not name them.

    A command line's `-m` replaces an `addopts` one, so a default written there is lost to
    `-m ld`, which would run the HGDP+1kGP tier on a machine without the panels. The deselection
    is here instead, after every conftest has added its marks, and `-m realdata` still asks."""
    dropped = unasked(items, config.getoption("markexpr") or "")
    if dropped:
        items[:] = [item for item in items if item not in dropped]
        config.hook.pytest_deselected(items=dropped)
