"""The GWAS-VCF reader's one record query and the rows it parses (#56).

Every projection but the variant one reads the file through one streaming
``bcftools query``, so these drive the reader itself: its z (`EZ`, else
`ES/SE`), the flip onto A1, and what it refuses. `stored_effect_scale` is
never read from the header (issue #17); `study_type` is in the fixture only as
the realism of a ``##SAMPLE`` line.
"""

from __future__ import annotations

import itertools
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Generator
from pathlib import Path
from typing import IO, Any, cast
from unittest.mock import patch

import numpy as np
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
# A source compressed by gzip rather than bgzip is streamed by `_gunzip`, every member
# checked, into `bcftools reheader` and the query, with bcftools the only tool on PATH.
# Each stage's failure fails the read, a read stopped early stops every stage, and one
# that cannot start stops what it started and raises its own error.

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


def _records(tmp_path: Path, count: int = _MANY) -> bytes:
    """A GWAS-VCF's text of ``count`` records, record i's `SS` 1000001 + i."""
    vcf = tmp_path / "text" / "records.vcf"
    vcf.parent.mkdir(exist_ok=True)
    _write_vcf(
        vcf,
        "".join(
            f"1\t{100 + i}\t.\tA\tG\t.\tPASS\t.\tES:SE:EZ:SS\t0.5:0.1:5:{1_000_001 + i}\n"
            for i in range(count)
        ),
        formats=_SS_FORMAT,
    )
    return vcf.read_bytes()


def _many_records(tmp_path: Path) -> bytes:
    """The large fixture's text: more than four pipes' worth at every stage."""
    text = _records(tmp_path)
    assert len(text) > 4 * _pipe_capacity()
    return text


def _member(
    data: bytes, *, flags: int = 0, extra: bytes = b"", name: bytes = b"",
    comment: bytes = b"", header_crc: int | None = None,
) -> bytes:
    """One gzip member of ``data`` (RFC 1952), with the optional fields given;
    ``header_crc`` is XORed into its FHCRC, which it then carries (0: a valid one)."""
    import struct
    import zlib

    fields = b""
    if extra:
        flags |= 4
        fields += struct.pack("<H", len(extra)) + extra
    if name:
        flags |= 8
        fields += name + b"\0"
    if comment:
        flags |= 16
        fields += comment + b"\0"
    if header_crc is not None:
        flags |= 2
    header = b"\x1f\x8b\x08" + bytes([flags]) + b"\0\0\0\0\0\xff" + fields
    if header_crc is not None:
        header += struct.pack("<H", (zlib.crc32(header) & 0xFFFF) ^ header_crc)
    deflate = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = deflate.compress(data) + deflate.flush()
    return header + body + struct.pack("<II", zlib.crc32(data), len(data))


def _every_field(data: bytes) -> bytes:
    """``data`` in a member carrying FEXTRA, FNAME, FCOMMENT and a valid FHCRC."""
    return _member(data, extra=b"XY\x02\x00ab", name=b"a.vcf", comment=b"c", header_crc=0)


#: A second member, after a valid first, damaged in each way htslib refuses, as bytes
#: after the first member; with zlib's reason, or `_gunzip`'s for an input that ends.
_DAMAGE: dict[str, tuple[Callable[[bytes], bytes], str]] = {
    "header-checksum": (lambda d: _member(d, name=b"b", header_crc=1), "header crc mismatch"),
    "reserved-flag": (lambda d: _member(d, flags=0x20), "unknown header flags set"),
    "not-deflate": (lambda d: (m := _member(d))[:2] + b"\x07" + m[3:],
                    "unknown compression method"),
    "header-cut": (lambda d: b"\x1f\x8b", "ends inside a gzip member"),
    "data-cut": (lambda d: (m := _member(d))[: len(m) // 2], "ends inside a gzip member"),
    "trailer-lost": (lambda d: _member(d)[:-8], "ends inside a gzip member"),
    "data-checksum": (lambda d: (m := _member(d))[:-8] + bytes([m[-8] ^ 1]) + m[-7:],
                      "incorrect data check"),
    "length": (lambda d: (m := _member(d))[:-4] + bytes([m[-4] ^ 1]) + m[-3:],
               "incorrect length check"),
    "zero-padding": (lambda d: _member(d) + b"\0" * 10, "incorrect header check"),
    "trailing-bytes": (lambda d: _member(d) + b"junk", "incorrect header check"),
}


def _inflated(
    data: bytes, read_size: int, write_size: int
) -> tuple[bytes, list[int], Exception | None]:
    """`_gunzip.inflate` over ``data`` in reads of ``read_size``: what it wrote, each
    write's size, and the failure that stopped it, if one did."""
    import zlib

    from opengwasdb.readers import _gunzip

    reads = iter([data[i : i + read_size] for i in range(0, len(data), read_size)] + [b""])
    written: list[bytes] = []
    failure: Exception | None = None
    try:
        _gunzip.inflate(lambda: next(reads), written.append, write_size)
    except (zlib.error, _gunzip.GzipError) as stopped:
        failure = stopped
    return b"".join(written), [len(w) for w in written], failure


@pytest.mark.parametrize(("read_size", "write_size"), [(1, 7), (1 << 16, 1 << 18)])
def test_every_member_inflates_whole_however_its_bytes_are_split(
    read_size: int, write_size: int
) -> None:
    """Members with every optional header field, an empty member and a plain one inflate
    to their data, each read and write bounded, the input split at every byte or at none."""
    import gzip

    first, second = b"##first member\n" * 50, b"second\n" * 40
    data = _every_field(first) + gzip.compress(b"") + gzip.compress(second)
    output, writes, failure = _inflated(data, read_size, write_size)
    assert failure is None and output == first + second
    assert max(writes) <= write_size


def test_a_very_compressible_member_is_written_a_bounded_block_at_a_time() -> None:
    import gzip

    from opengwasdb.readers import _gunzip

    data = gzip.compress(bytes(16 << 20))
    assert len(data) < 1 << 16, "the fixture expands more than 256-fold"
    output, writes, failure = _inflated(data, _gunzip.READ_SIZE, _gunzip.WRITE_SIZE)
    assert failure is None and len(output) == 16 << 20 and max(writes) == _gunzip.WRITE_SIZE


@pytest.mark.parametrize("damage", list(_DAMAGE))
def test_a_damaged_member_stops_the_stream_after_the_valid_one(damage: str) -> None:
    """Each damage htslib refuses in a member after a valid one stops the stream with
    the reason, after everything the valid member holds and nothing past the damage,
    however the bytes are split."""
    first, second = b"##valid\n" * 30, b"damaged\n" * 20
    damaged, reason = _DAMAGE[damage]
    for read_size, write_size in ((1, 7), (1 << 16, 1 << 18)):
        output, _writes, failure = _inflated(
            _every_field(first) + damaged(second), read_size, write_size
        )
        assert failure is not None and reason in str(failure), failure
        assert output.startswith(first) and (first + second).startswith(output)


def _source(tmp_path: Path, data: bytes, name: str = "many.vcf.gz") -> Path:
    """``data`` alone in a directory of its own, so whatever a read leaves beside it shows."""
    path = tmp_path / "source" / name
    path.parent.mkdir()
    path.write_bytes(data)
    return path


def _sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from a working directory, and with a ``PYTHONPATH``, each holding a `zlib.py`
    and a `gzip.py` that would write nothing and exit 0, with bcftools alone on PATH (no
    bgzip, gzip or htsfile): the read must need neither another tool nor a module from
    either place."""
    import shutil

    bcftools = shutil.which("bcftools")
    assert bcftools is not None
    tools = tmp_path / "only-bcftools"
    tools.mkdir()
    (tools / "bcftools").symlink_to(bcftools)
    planted = tmp_path / "planted"
    planted.mkdir()
    for module in ("gzip.py", "zlib.py"):
        (planted / module).write_text("raise SystemExit(0)\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("PYTHONPATH", str(planted))
    monkeypatch.chdir(planted)
    for tool in ("bgzip", "gzip", "htsfile"):
        assert shutil.which(tool) is None, tool


def test_the_decompressor_imports_nothing_from_the_checkout_site_or_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_gunzip` runs isolated: no site-packages (an editable install's `.pth` puts the
    checkout on the path), no working directory and no ``PYTHONPATH`` on its module path."""
    import subprocess

    from opengwasdb.readers.gwas_vcf import _gunzip_argv

    _sealed(tmp_path, monkeypatch)
    *interpreter, script = _gunzip_argv()
    assert Path(script).is_absolute() and Path(script).name == "_gunzip.py"
    probe = "import json, sys; print(json.dumps(['site' in sys.modules, sys.path]))"
    seen = subprocess.run(
        [*interpreter, "-c", probe], capture_output=True, text=True, check=True
    ).stdout
    site_loaded, path = json.loads(seen)
    forbidden = {"", str(tmp_path / "planted"), str(Path(__file__).resolve().parents[1])}
    assert not site_loaded
    assert not [p for p in path if p in forbidden or "site-packages" in p], path


def _read_until_refused(path: Path) -> tuple[int, OSError]:
    rows = 0
    with pytest.raises(OSError, match=r"record query failed \((1|255)\)") as refused:
        for batch in GwasVcfReader(path, chunk_rows=1000).stream_batches(StreamTally()):
            assert batch.n is not None and batch.n[0] == 1_000_001 + rows
            rows += len(batch)
    assert str(path) in str(refused.value)
    return rows, refused.value


@pytest.mark.parametrize("damage", ["header-checksum", "zero-padding"])
def test_a_damaged_member_after_every_record_fails_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Every record arrives whole and the query exits 0: only the decompressor's exit is
    left to refuse the source, as htslib refused it read directly."""
    damaged, reason = _DAMAGE[damage]
    path = _source(tmp_path, _member(_many_records(tmp_path)) + damaged(b""))
    _sealed(tmp_path, monkeypatch)
    rows, refused = _read_until_refused(path)
    assert rows == _MANY
    assert "gzip -d feeding the record query failed (1)" in str(refused) and reason in str(refused)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_a_member_cut_mid_record_fails_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The query is handed a partial record: whichever stage refuses first, the read fails
    with the decompressor's reason, after some records and before the last."""
    member = _member(_many_records(tmp_path))
    path = _source(tmp_path, member[: len(member) * 3 // 4])
    _sealed(tmp_path, monkeypatch)
    rows, refused = _read_until_refused(path)
    assert 0 < rows < _MANY and "ends inside a gzip member" in str(refused)


def test_an_extensionless_source_of_many_members_reads_every_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Members a thousand records long, the first with every optional field, end and
    begin across the decompressor's reads; every N arrives as spelt."""
    lines = _many_records(tmp_path).splitlines(keepends=True)
    header = [line for line in lines if line.startswith(b"#")]
    body = lines[len(header):]
    data = _every_field(b"".join(header) + b"".join(body[:1000])) + b"".join(
        _member(b"".join(body[i : i + 1000])) for i in range(1000, len(body), 1000)
    )
    path = _source(tmp_path, data, "source")
    _sealed(tmp_path, monkeypatch)
    batches = list(GwasVcfReader(path, chunk_rows=5000).stream_batches(StreamTally()))
    assert all(batch.n is not None for batch in batches)
    held = [float(n) for batch in batches for n in cast(np.ndarray, batch.n)]
    assert held == [1_000_001.0 + i for i in range(_MANY)]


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
    "gzip": {"gunzip", "bcftools reheader", "bcftools query"},
}


def _stage(argv: Any) -> str:
    if argv[0] == sys.executable:
        assert argv[1:3] == ["-I", "-S"] and Path(argv[3]).name == "_gunzip.py", argv
        return "gunzip"
    return f"{Path(argv[0]).name} {argv[1]}"


class _Faults:
    """`subprocess.Popen` as the reader starts it, recording every process and failing
    where told: a stage that cannot start, a parent's pipe end that cannot close (after
    the next stage holds it), or a stage whose stop raises once it has stopped it."""

    def __init__(self, *, start: str = "", close: str = "", stop: str = "") -> None:
        self.started: list[subprocess.Popen[Any]] = []
        faults = self

        class _CloseFails:
            def __init__(self, stream: Any) -> None:
                self.stream, self.failed = stream, False

            def close(self) -> None:
                if not self.failed:
                    self.failed = True
                    raise OSError("synthetic: the parent's pipe end will not close")
                self.stream.close()

            def __getattr__(self, name: str) -> Any:
                return getattr(self.stream, name)

        class _Popen(subprocess.Popen[Any]):
            def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:
                if _stage(args) == start:
                    raise PermissionError(f"synthetic: {start} cannot start")
                super().__init__(args, *rest, **kwargs)
                faults.started.append(self)
                if _stage(args) == close:
                    self.stdout = cast(IO[Any], _CloseFails(self.stdout))

            def terminate(self) -> None:
                super().terminate()
                if _stage(self.args) == stop:
                    raise OSError(f"synthetic: stopping {stop} failed")

        self.popen = _Popen

    def unreaped(self) -> list[str]:
        return [_stage(p.args) for p in self.started if p.returncode is None]


def _bounded(action: Callable[[], object], seconds: float = 30) -> object:
    """``action``'s result or exception, from a thread that must end within ``seconds``."""
    import threading

    outcome: list[object] = []

    def _run() -> None:
        try:
            outcome.append(action())
        except Exception as exc:  # handed to the test thread
            outcome.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=seconds)
    assert not worker.is_alive(), "the read did not stop"
    return outcome[0]


def _first_batch_then_close(path: Path) -> list[float]:
    batches = GwasVcfReader(path, chunk_rows=10).stream_batches(StreamTally())
    first = next(batches).n
    assert first is not None
    cast(Generator[Any, None, None], batches).close()
    return first.tolist()


@pytest.mark.parametrize("form", list(_STAGES))
def test_an_early_close_stops_every_stage_of_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """A reader that stops after its first batch, with every pipe full behind it, returns
    promptly and quietly, and leaves no stage of the read running or unreaped and nothing
    beside its source."""
    path = _compressed(tmp_path, _many_records(tmp_path), form)
    _sealed(tmp_path, monkeypatch)
    faults = _Faults()
    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", faults.popen)
    assert _bounded(lambda: _first_batch_then_close(path)) == [
        1_000_001.0 + i for i in range(10)
    ]
    assert {_stage(p.args) for p in faults.started} - {"bcftools view"} == _STAGES[form]
    assert faults.unreaped() == []
    (query,) = (p for p in faults.started if p.args[1] == "query")
    assert query.returncode < 0, "the query was stopped, not run to its end"
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_an_early_close_whose_stop_fails_still_reaps_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage whose stop raises does not keep the stages upstream of it running: each is
    reaped, and the failure reaches the reader that closed."""
    import gzip

    path = _source(tmp_path, gzip.compress(_many_records(tmp_path)))
    faults = _Faults(stop="bcftools query")
    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", faults.popen)
    refused = _bounded(lambda: _first_batch_then_close(path))
    assert isinstance(refused, OSError) and "stopping bcftools query failed" in str(refused)
    assert faults.unreaped() == []


#: Where a read fails to start, and the error it must raise for it.
_START_FAULTS: dict[str, tuple[dict[str, str], type[Exception], str]] = {
    "reheader-cannot-start": ({"start": "bcftools reheader"}, PermissionError, "cannot start"),
    "query-cannot-start": ({"start": "bcftools query"}, PermissionError, "cannot start"),
    "gzip-link-will-not-close": ({"close": "gunzip"}, OSError, "will not close"),
    "query-link-will-not-close": ({"close": "bcftools reheader"}, OSError, "will not close"),
    "query-cannot-start-and-a-stop-fails": (
        {"start": "bcftools query", "stop": "gunzip"}, PermissionError, "cannot start"
    ),
}


@pytest.mark.parametrize("fault", list(_START_FAULTS))
def test_a_read_that_cannot_start_stops_what_it_started_and_raises_its_own_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Whatever stops a read from starting is the error raised, not a stage's exit or a
    failure to stop one, which is noted on it; every stage already started is reaped."""
    import gzip

    path = _source(tmp_path, gzip.compress(_records(tmp_path, 10)))
    where, raised, message = _START_FAULTS[fault]
    faults = _Faults(**where)
    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", faults.popen)
    refused = _bounded(lambda: list(GwasVcfReader(path).stream_batches(StreamTally())))
    assert type(refused) is raised and message in str(refused), refused
    assert faults.unreaped() == []
    assert "gunzip" in {_stage(p.args) for p in faults.started}
    if "stop" in where:
        assert any("stopping gzip -d also failed" in n for n in getattr(refused, "__notes__", []))
