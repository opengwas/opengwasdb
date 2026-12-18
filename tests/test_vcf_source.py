"""The GWAS-VCF reader's one record query and the rows it parses (#56).

Every projection but the variant one reads the file through one streaming
``bcftools query``, so these drive the reader itself: its z (`EZ`, else
`ES/SE`), the flip onto A1, and what it refuses. `stored_effect_scale` is
never read from the header (issue #17); `study_type` is in the fixture only as
the realism of a ``##SAMPLE`` line.
"""

from __future__ import annotations

import itertools
import os
import signal
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.gwas_vcf import GwasVcfReader, _record_rows
from opengwasdb.readers.interface import StreamTally
from opengwasdb.store_reader.identity import VariantNormalisationError
from opengwasdb.variants.normalise import orient_to_canonical, oriented_alid

#: The FORMAT meta-lines a GWAS-VCF declares when it carries both spellings of
#: an effect. `_write_vcf` takes them as a parameter so a test can write a file
#: whose header cannot give a record its z (issue #363).
_ES_SE_EZ = (
    '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size relative to ALT">\n'
    '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error of effect size">\n'
    '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score, if used to derive EFFECT/SE">\n'
)
_ES_ONLY = '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size relative to ALT">\n'


def _write_vcf(
    path: Path,
    body: str,
    study_type: str = "Continuous",
    samples: str = "STUDY1",
    formats: str = _ES_SE_EZ,
) -> None:
    """Write a minimal GWAS-VCF fixture to ``path``."""
    header = (
        "##fileformat=VCFv4.2\n"
        '##FILTER=<ID=PASS,Description="All filters passed">\n'
        f"{formats}"
        f"##SAMPLE=<ID=STUDY1,StudyType={study_type}>\n"
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{samples}\n"
    )
    path.write_text(header + body, encoding="utf-8")


def _declared_format_ids(vcf: Path) -> set[str]:
    """The FORMAT tags the fixture's own text declares, read back without the reader."""
    prefix = "##FORMAT=<ID="
    return {
        line[len(prefix) :].split(",", 1)[0]
        for line in vcf.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefix)
    }


def _associations(vcf: Path) -> list:
    return list(GwasVcfReader(vcf, StoredEffectScale.SD).stream_associations())


def test_multi_allelic_records_are_skipped_and_a_chr_prefix_normalised(tmp_path: Path) -> None:
    vcf = tmp_path / "test.vcf"
    _write_vcf(
        vcf,
        "chr1\t100\trs1\tA\tG,T\t.\tPASS\t.\tES:SE\t0.5:0.1\n"
        "chr1\t200\trs2\tC\tT\t.\tPASS\t.\tES:SE\t0.3:0.15\n",
    )
    reader = GwasVcfReader(vcf)
    assert [(v.chromosome, v.position, v.rsid) for v in reader.stream_variants()] == [
        ("1", 200, "rs2")
    ]
    assert [(a.chromosome, a.position) for a in reader.stream_associations()] == [("1", 200)]


def test_the_variant_query_yields_exactly_the_rows_records(tmp_path: Path) -> None:
    """The fast variant projection and the record rows drop the same records."""
    vcf = tmp_path / "test.vcf"
    _write_vcf(
        vcf,
        "1\t100\trs1\tA\tG\t.\tPASS\t.\tES:SE\t0.5:0.1\n"
        "1\t150\t.\tA\ta\t.\tPASS\t.\tES:SE\t0.5:0.1\n"  # one allele, two spellings
        "1\t175\t.\tA\tN\t.\tPASS\t.\tES:SE\t0.5:0.1\n"  # malformed identity
        "NA\t180\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.5:0.1\n"  # missing chromosome
        "2\t200\tfoo\tCT\tC\t.\tPASS\t.\tES:SE\t0.3:0.15\n",
    )
    variants = [v.site for v in GwasVcfReader(vcf).stream_variants()]
    tally = StreamTally()
    rows = list(_record_rows(vcf, tally=tally))
    assert variants == [(r.chromosome, r.position, r.ref, r.alt) for r in rows]
    assert variants == [("1", 100, "A", "G"), ("2", 200, "CT", "C")]
    assert [row.source_id for row in rows] == ["rs1", "foo"]
    assert [reason for _key, reason in tally.faults.rows] == [
        "allele_invalid", "chromosome_missing"
    ]


def test_a_vcf_with_two_samples_is_refused(tmp_path: Path) -> None:
    vcf = tmp_path / "test.vcf"
    _write_vcf(
        vcf, "1\t100\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.5:0.1\t0.4:0.1\n", samples="S1\tS2"
    )
    with pytest.raises(ValueError, match="exactly one sample column, found 2"):
        _associations(vcf)


def test_every_projection_needs_bcftools(tmp_path: Path) -> None:
    vcf = tmp_path / "test.vcf"
    _write_vcf(vcf, "1\t100\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n")
    reader = GwasVcfReader(vcf)
    for stream in (reader.stream_variants, reader.stream_associations):
        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="bcftools"):
                list(stream())


# --- Refusals that name the file (issue #363) ---

#: Every projection that turns records into associations: the two the builders
#: store, and the resolver's metric blocks.
def _read(reader: GwasVcfReader, projection: str) -> list:
    stream = {
        "associations": reader.stream_associations,
        "batches": reader.stream_batches,
        "metric_chunks": reader.stream_metric_chunks,
    }[projection]
    return list(stream())


@pytest.mark.parametrize("projection", ["batches"])
def test_a_header_with_es_but_no_se_is_refused(tmp_path: Path, projection: str) -> None:
    """ES without SE derives no z, so it is refused as the missing pair it is."""
    vcf = tmp_path / "es-without-se.vcf"
    _write_vcf(vcf, "1\t100\t.\tA\tG\t.\tPASS\t.\tES\t0.5\n", formats=_ES_ONLY)
    assert _declared_format_ids(vcf) == {"ES"}
    assert "SE" not in _declared_format_ids(vcf)
    with pytest.raises(ValueError, match="FORMAT/ES with FORMAT/SE") as raised:
        _read(GwasVcfReader(vcf), projection)
    assert str(vcf) in str(raised.value)


_HEADER_FAILS = """\
#!{python}
import sys

sys.stderr.write("synthetic bcftools header failure\\n")
raise SystemExit(3)
"""


def _install_stub_bcftools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> Path:
    """Put a fake ``bcftools`` first on PATH, ahead of the real one."""
    binary = tmp_path / "stub-bin" / "bcftools"
    binary.parent.mkdir()
    binary.write_text(script.format(python=sys.executable), encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    return binary


def test_a_failing_header_probe_names_the_file(tmp_path: Path, monkeypatch) -> None:
    vcf = tmp_path / "study.vcf"
    _write_vcf(vcf, "1\t100\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.5:0.1\n")
    # The fixture is readable: what fails below is bcftools, not the file.
    assert len(_associations(vcf)) == 1
    _install_stub_bcftools(tmp_path, monkeypatch, _HEADER_FAILS)
    with pytest.raises(OSError) as raised:
        _associations(vcf)
    message = str(raised.value)
    assert str(vcf) in message
    assert "bcftools header query failed (3)" in message
    assert "synthetic bcftools header failure" in message


def test_oriented_alid_is_orient_to_canonicals_answer() -> None:
    """The VCF reader's fast orientation, against the rule it stands in for."""
    alleles = ["A", "c", "G", "t", "AC", "Tg", "GGGGCC", "g"]
    declared_indels = 0
    for effect, other in itertools.product(alleles, repeat=2):
        for declared in (True, False):
            try:
                expected = orient_to_canonical(
                    "1", 100, effect, other, other_is_reference=declared
                )
            except VariantNormalisationError:
                assert oriented_alid("1", 100, effect, other, other_is_reference=declared) is None
                continue
            declared_indels += declared and len(effect) != len(other)
            assert oriented_alid("1", 100, effect, other, other_is_reference=declared) == (
                expected.variant.alid, expected.flipped
            )
    # The pairs must reach a declared indel, whose ALID is spelt reference first.
    assert declared_indels
    assert oriented_alid("1", 100, "G", "GGGGCC", other_is_reference=True) == (
        "1:100:GGGGCC:G", True
    )


# ── LP, the p-value the effect-consistency check compares (#510) ─────────────




# ── An ordinary gzip source, read through every stage of its pipe (#585) ─────
#
# A source compressed by gzip rather than bgzip is read in one streaming pass through the
# interpreter's own gzip into `bcftools reheader` and the query, with bcftools the only
# tool on PATH. Each stage's failure fails the read, and a read stopped early stops every
# stage.

_SS_FORMAT = _ES_SE_EZ + '##FORMAT=<ID=SS,Number=A,Type=Float,Description="Sample size">\n'
#: Records in the large fixture, each `SS` a different N past a Float's six digits.
_MANY = 20_000


def _pipe_capacity() -> int:
    import fcntl

    read_end, write_end = os.pipe()
    try:
        return fcntl.fcntl(write_end, fcntl.F_GETPIPE_SZ)
    finally:
        os.close(read_end)
        os.close(write_end)


def _many_records(tmp_path: Path) -> bytes:
    """The large fixture's text: more than four pipes' worth at every stage."""
    vcf = tmp_path / "text" / "many.vcf"
    vcf.parent.mkdir()
    _write_vcf(
        vcf,
        "".join(
            f"1\t{100 + i}\t.\tA\tG\t.\tPASS\t.\tES:SE:EZ:SS\t0.5:0.1:5:{1_000_001 + i}\n"
            for i in range(_MANY)
        ),
        formats=_SS_FORMAT,
    )
    text = vcf.read_bytes()
    assert len(text) > 4 * _pipe_capacity()
    return text


def _source(tmp_path: Path, data: bytes, name: str = "many.vcf.gz") -> Path:
    """``data`` alone in a directory of its own, so whatever a read leaves beside it shows."""
    path = tmp_path / "source" / name
    path.parent.mkdir()
    path.write_bytes(data)
    return path


def _sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from a working directory, and with a ``PYTHONPATH``, each holding a `gzip.py`
    that would write nothing and exit 0, with bcftools alone on PATH (no bgzip, gzip or
    htsfile): the read must need neither another tool nor a module from either place."""
    import shutil

    bcftools = shutil.which("bcftools")
    assert bcftools is not None
    tools = tmp_path / "only-bcftools"
    tools.mkdir()
    (tools / "bcftools").symlink_to(bcftools)
    planted = tmp_path / "planted"
    planted.mkdir()
    (planted / "gzip.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("PYTHONPATH", str(planted))
    monkeypatch.chdir(planted)
    for tool in ("bgzip", "gzip", "htsfile"):
        assert shutil.which(tool) is None, tool


def _damaged(text: bytes, damage: str) -> bytes:
    """``text`` as ordinary gzip, damaged: its trailer lost or its checksum wrong, every
    record still inflating; or cut three quarters through."""
    import gzip
    import zlib

    data = gzip.compress(text)
    assert data[3] & 4 == 0, "no FEXTRA: not BGZF"
    body, crc, size = data[:-8], data[-8:-4], data[-4:]
    assert int.from_bytes(crc, "little") == zlib.crc32(text)
    inflater = zlib.decompressobj(-zlib.MAX_WBITS)
    assert inflater.decompress(body[10:]) == text and inflater.eof
    if damage == "trailer-lost":
        return body
    if damage.startswith("checksum-wrong"):
        return body + bytes([crc[0] ^ 1]) + crc[1:] + size
    return data[: len(data) * 3 // 4]


def _block_aligned(text: bytes) -> bytes:
    """``text`` padded by a header comment to a whole number of the gzip command line's
    read blocks, so every record it inflates reaches the query whole and the read can
    fail by the decompressor's exit alone."""
    import gzip

    block = gzip.READ_BUFFER_SIZE
    comment = b"##comment=\n"
    pad = -(len(text) + len(comment)) % block
    aligned = text.replace(b"#CHROM", comment[:-1] + b"x" * pad + b"\n#CHROM", 1)
    assert len(aligned) % block == 0
    return aligned


#: What the interpreter's gzip says of each damage.
_DIAGNOSTIC = {
    "trailer-lost": "EOFError: Compressed file ended before the end-of-stream marker",
    "checksum-wrong": "BadGzipFile: CRC check failed",
    "cut": "EOFError: Compressed file ended before the end-of-stream marker",
    "checksum-wrong-every-record-whole": "BadGzipFile: CRC check failed",
}


@pytest.mark.parametrize("damage", list(_DIAGNOSTIC))
def test_a_damaged_ordinary_gzip_fails_the_read_after_its_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Only the decompressor sees the damage, after the query has passed on the records
    before it. The read fails naming the file, by the decompressor's exit or by the query
    refusing the partial record it let through, either way with the decompressor's own
    diagnostic, rather than a short stream passing as the whole source."""
    text = _many_records(tmp_path)
    whole = damage.endswith("every-record-whole")
    path = _source(tmp_path, _damaged(_block_aligned(text) if whole else text, damage))
    _sealed(tmp_path, monkeypatch)
    rows = 0
    failed = r"(gzip -d feeding the|bcftools) record query failed \((1|255)\)"
    with pytest.raises(OSError, match=failed) as refused:
        for batch in GwasVcfReader(path, chunk_rows=1000).stream_batches(StreamTally()):
            assert batch.n is not None and batch.n[0] == 1_000_001 + rows
            rows += len(batch)
    assert str(path) in str(refused.value)
    assert _DIAGNOSTIC[damage] in str(refused.value)
    if whole:  # the query read every record and exited 0: only gzip's exit is left
        assert rows == _MANY
        assert "gzip -d feeding the record query failed (1)" in str(refused.value)
    else:
        assert 0 < rows < _MANY, "the damage is seen late, and the read is not passed whole"
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_the_decompressor_stopped_by_its_reader_ends_by_sigpipe_not_an_error(
    tmp_path: Path,
) -> None:
    """A read that stops early must not be told apart from a corrupt source by a race:
    the gzip stage dies by SIGPIPE, as a C tool does, never exits 1 as it does on damage."""
    import gzip
    import subprocess

    from opengwasdb.readers.gwas_vcf import _gunzip_argv

    path = _source(tmp_path, gzip.compress(_many_records(tmp_path)))
    with path.open("rb") as compressed:
        stage = subprocess.Popen(
            _gunzip_argv(), stdin=compressed, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    assert stage.stdout is not None and stage.stderr is not None
    assert stage.stdout.read(1000).startswith(b"##fileformat=VCFv4.2")
    stage.stdout.close()
    assert stage.wait(timeout=30) == -signal.SIGPIPE
    assert stage.stderr.read() == b""


def _compressed(tmp_path: Path, text: bytes, form: str) -> Path:
    """``text`` as plain text, BGZF or ordinary gzip; both of the last named ``.vcf.gz``."""
    import gzip
    import subprocess

    if form == "gzip":
        return _source(tmp_path, gzip.compress(text))
    if form == "plain":
        return _source(tmp_path, text, "many.vcf")
    bgzf = subprocess.run(["bgzip", "-c"], input=text, capture_output=True, check=True)
    return _source(tmp_path, bgzf.stdout)


#: The processes each form is read through: only ordinary gzip is decompressed apart.
_STAGES = {
    "plain": {"bcftools reheader", "bcftools query"},
    "bgzf": {"bcftools reheader", "bcftools query"},
    "gzip": {"python gzip -d", "bcftools reheader", "bcftools query"},
}


def _stage(argv: list[str]) -> str:
    if argv[0] == sys.executable:
        assert argv[1] == "-I" and "'gzip'" in argv[3] and argv[4:] == ["-d"], argv
        return "python gzip -d"
    return f"{Path(argv[0]).name} {argv[1]}"


@pytest.mark.parametrize("form", list(_STAGES))
def test_an_early_close_stops_every_stage_of_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """A reader that stops after its first batch, with every pipe full behind it, returns
    promptly and quietly, and leaves no stage of the read running or unreaped and nothing
    beside its source."""
    import subprocess
    import threading

    path = _compressed(tmp_path, _many_records(tmp_path), form)
    _sealed(tmp_path, monkeypatch)
    started: list[subprocess.Popen[Any]] = []

    class _Recorded(subprocess.Popen[Any]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", _Recorded)
    outcome: list[object] = []

    def _first_batch() -> None:
        try:
            batches = GwasVcfReader(path, chunk_rows=10).stream_batches(StreamTally())
            outcome.append(next(batches).n.tolist())
            batches.close()
        except Exception as exc:  # handed to the test thread
            outcome.append(exc)

    reader = threading.Thread(target=_first_batch, daemon=True)
    reader.start()
    reader.join(timeout=30)
    assert not reader.is_alive(), "the read did not stop"
    assert outcome == [[1_000_001.0 + i for i in range(10)]], outcome
    assert {_stage(p.args) for p in started} - {"bcftools view"} == _STAGES[form]
    assert [p.args for p in started if p.returncode is None] == []
    (query,) = (p for p in started if p.args[1] == "query")
    assert query.returncode < 0, "the query was stopped, not run to its end"
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_a_read_whose_query_cannot_start_reaps_its_feeds_and_raises_that(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query that cannot start is the read's error, not a feed's exit, and the feeds
    already started are stopped and reaped rather than left running."""
    import gzip
    import subprocess

    path = _source(tmp_path, gzip.compress(_many_records(tmp_path)))
    started: list[subprocess.Popen[Any]] = []

    class _QueryWillNotStart(subprocess.Popen[Any]):
        def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:
            if args[1] == "query":
                raise PermissionError("synthetic: the query cannot start")
            super().__init__(args, *rest, **kwargs)
            started.append(self)

    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", _QueryWillNotStart)
    with pytest.raises(PermissionError, match="synthetic"):
        list(GwasVcfReader(path).stream_batches(StreamTally()))
    feeds = [p for p in started if p.args[1] != "view"]
    assert {_stage(p.args) for p in feeds} == {"python gzip -d", "bcftools reheader"}
    assert [p.args for p in feeds if p.returncode is None] == []
