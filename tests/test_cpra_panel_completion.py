"""#535 / ADR 0114: completing a 0.4.0 Store against a CPRA-native panel.

The study and the on-read panel are `test_cpra_completion`'s, less the one row no CPRA names
(`1:100022:A:G`), so both panels hold the same five rows. The CPRA-native panel is that block as
`generate_panel` writes it from a source holding those rows already keyed and signed for ALT,
each worked from `test_cpra_completion`'s docstring, never by the on-read loader:

| on-read row (`EA`)      | CPRA            | ALT is EA | ALT frequency |
|-------------------------|-----------------|-----------|---------------|
| 1:100003:C:T (C)        | 1:100003:T:C    | yes       | 0.8           |
| 1:100005:A:AA (A, REF AA) | 1:100004:CA:C | yes       | 0.2           |
| 1:100011:C:T (C)        | 1:100011:C:T    | no        | 0.2           |
| 1:100016:A:G (A)        | 1:100016:A:G    | no        | 0.8           |
| 1:100021:A:G (G)        | 1:100021:A:G    | yes       | 0.2           |

The on-read block's LD is a correlation matrix `R` for each row's `EA`; the CPRA-native block's is
`S R S`, `S` the diagonal of +1 where ALT is EA and -1 where not. The fit is
`test_cpra_completion`'s projection on the first eigenvector, so the two completions agree only
if the on-read path's flips and the CPRA-native panel's signs agree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.genome import ByteGenome

from opengwasdb.ld.build.cpra_panel import BlockSpan, SourceRows, generate_panel
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.ploidy import Zone
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.test_cpra_completion import (
    _BLOCK,
    _PANEL,
    _cells,
    _complete,
    _manifest,
    _project_on_the_first_eigenvector,
    _write_panel_block,
    genome,
    source,
)
from tests.test_validation_cpra import messages

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
#: The study and its genome, `test_cpra_completion`'s module fixtures, registered here by import.
STUDY_FIXTURES = (genome, source)

ON_READ = [row for row in _PANEL if row[0] != "1:100022:A:G"]
#: (CPRA, position, REF, ALT, ALT frequency, ALT is the on-read row's EA), as tabled above.
NATIVE = [
    ("1:100003:T:C", 100_003, "T", "C", 0.8, True),
    ("1:100004:CA:C", 100_004, "CA", "C", 0.2, True),
    ("1:100011:C:T", 100_011, "C", "T", 0.2, False),
    ("1:100016:A:G", 100_016, "A", "G", 0.8, False),
    ("1:100021:A:G", 100_021, "A", "G", 0.2, True),
]
#: The EA-signed LD of the five rows: a correlation matrix with both signs.
R_EA = np.array([
    [1.0, 0.6, -0.4, 0.3, 0.2],
    [0.6, 1.0, -0.5, 0.25, 0.1],
    [-0.4, -0.5, 1.0, -0.35, 0.15],
    [0.3, 0.25, -0.35, 1.0, 0.45],
    [0.2, 0.1, 0.15, 0.45, 1.0],
])
SIGNS = np.array([1.0 if alt_is_ea else -1.0 for *_, alt_is_ea in NATIVE])
R_ALT = SIGNS[:, None] * R_EA * SIGNS[None, :]


class _Rows:
    """An `LdSource` holding the five rows, keyed and signed for ALT on the study's genome."""

    def __init__(self, genome: Path) -> None:
        with ByteGenome.open(genome) as opened:
            self.sequence_digest = opened.digest()

    @property
    def record(self) -> fmt.SourceRecord:
        return {"kind": "test_rows", "id": "five rows", "digest": "0" * 64, "location": "here"}

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        assert zone is Zone.DIPLOID
        return SourceRows(
            rows=np.arange(len(NATIVE), dtype=np.int64),
            cpra=np.array([row[0] for row in NATIVE]),
            position=np.array([row[1] for row in NATIVE], dtype=np.int64),
            ref=np.array([row[2] for row in NATIVE]),
            alt=np.array([row[3] for row in NATIVE]),
            alt_frequency=np.array([row[4] for row in NATIVE]),
            mac=None,
            source_floor=fmt.MAC_MIN,
        )

    def r(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        return R_ALT[np.ix_(rows, rows)]


def on_read_panel(root: Path) -> Path:
    _write_panel_block(root, _BLOCK, ON_READ)
    stem = root / "EUR" / "1" / _BLOCK
    values, vectors = np.linalg.eigh(R_EA)
    np.savez_compressed(stem.with_suffix(".ldeig"), values=values[::-1], vectors=vectors[:, ::-1])
    return root


def native_panel(root: Path, genome: Path) -> Path:
    generate_panel(_Rows(genome), [BlockSpan("1", 100_003, 100_022)], root, ancestry="EUR")
    return root


@pytest.fixture
def both(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    _project_on_the_first_eigenvector(monkeypatch)
    out = []
    for name, panel in (
        ("on-read", on_read_panel(tmp_path / "on-read")),
        ("native", native_panel(tmp_path / "native", genome)),
    ):
        _complete(source, tmp_path / f"{name}.opengwasdb", panel, genome)
        out.append(tmp_path / f"{name}.opengwasdb")
    return out[0], out[1]


def test_the_fixture_signs_what_it_names() -> None:
    assert [row[0] for row in ON_READ] == [
        "1:100003:C:T", "1:100005:A:AA", "1:100011:C:T", "1:100016:A:G", "1:100021:A:G"
    ]
    assert (SIGNS < 0).sum() == 2 and np.allclose(np.linalg.eigvalsh(R_EA).min() > 0, True)
    # The flips change the first eigenvector's direction in more than its overall sign.
    first = np.linalg.eigh(R_EA)[1][:, -1]
    flipped = np.linalg.eigh(R_ALT)[1][:, -1]
    assert not np.allclose(np.abs(first @ flipped), 1.0)


def test_the_native_panel_and_the_on_read_path_impute_the_same_z(
    both: tuple[Path, Path],
) -> None:
    on_read, native = (_cells(store) for store in both)
    imputed = sorted(cpra for cpra, cell in on_read.items() if cell[4] == 1)
    assert imputed == ["1:100016:A:G", "1:100021:A:G"]
    assert sorted(cpra for cpra, cell in native.items() if cell[4] == 1) == imputed
    assert sorted(native) == sorted(on_read)
    for cpra in imputed:
        assert abs(on_read[cpra][1]) > 0.1, cpra
        assert native[cpra][1] == pytest.approx(on_read[cpra][1], abs=1e-6), cpra
        assert native[cpra][2] == pytest.approx(on_read[cpra][2], abs=1e-6), cpra
        assert native[cpra][3] == pytest.approx(on_read[cpra][3], abs=1e-6), cpra


def test_the_completion_records_the_panel_s_genome_and_lineage(
    both: tuple[Path, Path], genome: Path
) -> None:
    on_read, native = (_manifest(store)["provenance"]["completion"] for store in both)
    with ByteGenome.open(genome) as opened:
        digest = opened.digest()
    assert native["ld_panel_sequence_digest"] == digest
    assert native["ld_panel_format"] == f"{fmt.FORMAT} {fmt.VERSION}"
    assert native["ld_panel_sources"] == [
        {"kind": "test_rows", "id": "five rows", "digest": "0" * 64, "location": "here",
         "n_blocks": 1}
    ]
    assert native["panel_indels"]["unplaced"]["no_reference"] == 0
    assert native["panel_indels"]["reference_from"] == "cpra"
    assert "ld_panel_sequence_digest" not in on_read


def _set_panel_genome(store: Path, digest: str) -> None:
    path = store / "manifest.json"
    manifest: dict[str, Any] = json.loads(path.read_text())
    manifest["provenance"]["completion"]["ld_panel_sequence_digest"] = digest
    path.write_text(json.dumps(manifest, indent=2))


def test_validate_passes_a_store_completed_against_its_own_genome(
    both: tuple[Path, Path], genome: Path
) -> None:
    result = validate_store(both[1], byte_genome=genome, dbsnp=study_dbsnp(genome))
    assert not messages(result, "completion.ld_panel_genome")
    assert "completion.ld_panel_genome" not in result.skipped


def test_validate_fails_a_store_whose_panel_was_on_another_genome(
    both: tuple[Path, Path],
) -> None:
    other = "f" * 64
    _set_panel_genome(both[1], other)
    [finding] = messages(validate_store(both[1]), "completion.ld_panel_genome")
    assert other in finding
    own = _manifest(both[1])["cpra_normal_form"]["sequence"]["digest"]
    assert own in finding
