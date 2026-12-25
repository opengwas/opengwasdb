"""A Store Release's content fingerprint (`store.fingerprint`, ADR 0112 §9, #521) and its
opt-in full-byte content digest (#579, opengwas/opengwasdb-stores#627)."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from cli_output import normalize_cli_output
from splice_releases import RHO_MIN_NULLS, RHO_WINDOW_BP, copied

from opengwasdb.store.fingerprint import FingerprintError, content_digest, release_fingerprint


def test_the_fingerprint_is_stable_and_sees_a_post_addition(
    splice_seed: Path, tmp_path: Path
) -> None:
    from opengwasdb.layouts.dense.rho import build_dense_rho

    copy = copied(splice_seed, tmp_path)
    before = release_fingerprint(copy)
    assert release_fingerprint(copy) == before
    assert before["algorithm"] == "opengwasdb-release-fingerprint-v1"
    shutil.rmtree(copy / "dense" / "data.zarr" / "rho")
    without = release_fingerprint(copy)
    assert without != before
    build_dense_rho(copy, window_bp=RHO_WINDOW_BP * 10, min_nulls=RHO_MIN_NULLS, n_workers=1)
    assert release_fingerprint(copy) not in (before, without)


def test_the_fingerprint_sees_a_same_size_metadata_edit(
    splice_seed: Path, tmp_path: Path
) -> None:
    copy = copied(splice_seed, tmp_path)
    before = release_fingerprint(copy)
    before_sizes = [(e[0], e[1].stat().st_size) for e in _files_of(copy)]
    table = copy / "analyses.tsv"
    # Bytes, not text: a text round trip turns the table's `\r\n` into `\n`, which changes
    # its size, and then the size listing, not the metadata hash, is what sees the edit.
    data = table.read_bytes()
    edited = data.replace(b"\tb\tb\t", b"\tb\tB\t", 1)
    assert edited != data and len(edited) == len(data)
    table.write_bytes(edited)
    assert [(e[0], e[1].stat().st_size) for e in _files_of(copy)] == before_sizes
    assert release_fingerprint(copy)["sha256"] != before["sha256"]


def _files_of(release: Path) -> list[tuple[str, Path]]:
    return sorted((p.relative_to(release).as_posix(), p) for p in release.rglob("*")
                  if p.is_file())


def test_a_directory_the_scan_cannot_read_is_refused_by_name(tmp_path: Path) -> None:
    """A partial inventory is not a fingerprint: a directory the walk cannot list is
    refused, naming it, never skipped."""
    release = tmp_path / "release"
    hidden = release / "data.zarr" / "z"
    hidden.mkdir(parents=True)
    (release / "manifest.json").write_text("{}\n")
    (hidden / "c0").write_bytes(b"\0" * 8)
    os.chmod(hidden, 0)
    try:
        assert not os.access(hidden, os.R_OK), "fixture: the directory is unreadable"
        with pytest.raises(FingerprintError, match=str(hidden)):
            release_fingerprint(release)
    finally:
        os.chmod(hidden, 0o755)


def test_a_link_to_a_directory_is_listed_by_its_target(tmp_path: Path) -> None:
    """The walk does not follow a symbolic link to a directory; the fingerprint lists it
    by its path and target, so pointing it elsewhere changes the fingerprint."""
    release = tmp_path / "release"
    release.mkdir()
    (release / "manifest.json").write_text("{}\n")
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    link = release / "dense"
    link.symlink_to(tmp_path / "one", target_is_directory=True)
    before = release_fingerprint(release)
    link.unlink()
    link.symlink_to(tmp_path / "two", target_is_directory=True)
    assert release_fingerprint(release)["sha256"] != before["sha256"]
    assert before["n_files"] == 2


# ── The opt-in content digest: every path and every byte (#579, stores#627) ──────────────

#: An independent vector: `sha256sum` over the framing the spec gives (§ `info`), written by
#: `printf` in a shell, not by the engine, for the three files `_vector_tree` writes. The
#: registry's fixture checks its reader of `info --content-digest` against the same value.
VECTOR_SHA256 = "4226027e2b45308b4865e7a12438d261d7e80f0ffde82997c792dd014b0d0826"


def _vector_tree(root: Path) -> Path:
    (root / "d").mkdir(parents=True)
    (root / "manifest.json").write_bytes(b"{}\n")
    (root / "a\tb\nc").write_bytes(b"xyz")
    (root / "d" / "e").write_bytes(b"")
    return root


def _tree(root: Path, files: dict[bytes, bytes]) -> Path:
    """A release-shaped directory of `files`, keyed by raw relative path bytes."""
    root.mkdir(parents=True)
    (root / "manifest.json").write_bytes(b"{}\n")
    for relative, content in files.items():
        path = os.path.join(os.fsencode(root), relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(content)
    return root


def test_the_content_digest_matches_the_independent_vector_wherever_it_lies(
    tmp_path: Path,
) -> None:
    """Paths and bytes only: the same files moved elsewhere, with every timestamp changed,
    give the recorded vector."""
    from opengwasdb.store.fingerprint import content_digest

    release = _vector_tree(tmp_path / "one")
    expected = {"algorithm": "opengwasdb-store-content-sha256-v1", "sha256": VECTOR_SHA256}
    assert content_digest(release) == expected
    moved = tmp_path / "elsewhere" / "two"
    moved.parent.mkdir()
    shutil.move(release, moved)
    for path in [moved, *moved.rglob("*")]:
        os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    assert content_digest(moved) == expected


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({b"ab": b"c"}, {b"a": b"bc"}),
        ({b"x": b"same"}, {b"y": b"same"}),
        ({b"d/x": b"same"}, {b"x": b"same"}),
        ({b"n\xff": b""}, {b"n\xfe": b""}),
        ({b"a\n": b"b"}, {b"a": b"\nb"}),
    ],
    ids=["boundary", "renamed", "moved-into-a-directory", "non-utf8-names", "newline-name"],
)
def test_the_content_digest_frames_names_and_bytes_apart(
    tmp_path: Path, left: dict[bytes, bytes], right: dict[bytes, bytes]
) -> None:
    """Two trees a naive concatenation of names and bytes would confuse differ."""
    from opengwasdb.store.fingerprint import content_digest

    one, two = _tree(tmp_path / "l", left), _tree(tmp_path / "r", right)
    assert content_digest(one)["sha256"] != content_digest(two)["sha256"]


def _flip(path: Path, offset: int = 0) -> None:
    """Flip one byte of `path` in place, keeping its size and timestamps."""
    stat = path.stat()
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size


#: A Dense plane chunk and an Overflow plane chunk of `splice_seed`, relative to the release.
DENSE_PLANE = "dense/data.zarr/z/c/0/0"
OVERFLOW_PLANE = "data.zarr/ragged/z/c/0"


def test_the_content_digest_sees_a_nested_plane_byte_flip_the_fingerprint_misses(
    splice_seed: Path, tmp_path: Path
) -> None:
    from opengwasdb.store.fingerprint import content_digest

    copy = copied(splice_seed, tmp_path)
    assert (copy / DENSE_PLANE).stat().st_size > 0, "fixture: the Dense z plane has a chunk"
    before, digest = release_fingerprint(copy), content_digest(copy)
    _flip(copy / DENSE_PLANE)
    assert release_fingerprint(copy) == before, "the lightweight fingerprint's known gap"
    assert content_digest(copy) != digest
    assert content_digest(splice_seed) == digest


def _info(*args: str) -> Any:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    return CliRunner().invoke(app, ["info", *args])


def test_info_prints_the_content_digest_only_when_asked_and_only_as_json(
    splice_seed: Path, tmp_path: Path
) -> None:
    """The key is opt-in, beside `--fingerprint` and unchanged by it; text output refuses
    the flag rather than drop it; a Hybrid and its Dense Component each answer through
    `info`, and a copy elsewhere answers the same."""
    from opengwasdb.store.fingerprint import content_digest

    plain = _info(str(splice_seed), "--format", "json")
    assert plain.exit_code == 0, plain.output
    assert not {"content_digest", "fingerprint"} & set(json.loads(plain.stdout))
    both = _info(str(splice_seed), "--format", "json", "--fingerprint", "--content-digest")
    assert both.exit_code == 0, both.output
    payload = json.loads(both.stdout)
    assert set(payload) == set(json.loads(plain.stdout)) | {"content_digest", "fingerprint"}
    assert payload["fingerprint"] == release_fingerprint(splice_seed)
    assert payload["content_digest"] == content_digest(splice_seed)

    text = _info(str(splice_seed), "--content-digest")
    assert text.exit_code == 2 and text.stdout == ""
    # Rich colours, boxes and wraps the refusal by terminal; compare the words only.
    # The refusal is the last thing rendered, so it must end the output: a longer
    # format name or a contradictory remedy after it fails too.
    assert normalize_cli_output(text.stderr).endswith(
        "Invalid value: --content-digest needs --format json"
    )

    copy = copied(splice_seed, tmp_path)
    identities = {}
    for name, release in (("seed", splice_seed), ("copy", copy)):
        for part in ("", "dense"):
            result = _info(str(release / part), "--format", "json", "--content-digest")
            assert result.exit_code == 0, result.output
            identities[name, part] = json.loads(result.stdout)
    hybrid, dense = identities["seed", ""], identities["seed", "dense"]
    assert (hybrid["primary_layout"], dense["primary_layout"]) == ("hybrid", "dense")
    assert dense["content_digest"] != hybrid["content_digest"]
    assert identities["copy", ""] == hybrid and identities["copy", "dense"] == dense

    _flip(copy / OVERFLOW_PLANE)
    after = {part: json.loads(_info(str(copy / part), "--format", "json",
                                    "--content-digest").stdout)["content_digest"]
             for part in ("", "dense")}
    assert after["dense"] == dense["content_digest"]
    assert after[""] != hybrid["content_digest"]
    _flip(copy / DENSE_PLANE)
    changed = json.loads(_info(str(copy / "dense"), "--format", "json",
                               "--content-digest").stdout)["content_digest"]
    assert changed != dense["content_digest"]


#: `splice_seed`'s Analyses as its builder numbers them: `a` to `e` in order (#521).
SEED_MAP = [{"analysis_id": aid, "analysis_index": i} for i, aid in enumerate("abcde")]


def _rewrite_analyses(release: Path, rows: list[tuple[bytes, ...]] | None,
                      header: dict[bytes, bytes] | None = None) -> None:
    """Rewrite the `(analysis_index, analysis_id)` cells of `analyses.tsv`'s leading rows,
    in file order, keeping every other byte (its `\\r\\n` included); a row given as one
    cell stops after `analysis_index`. `rows=None` rewrites none, and `header` renames
    columns."""
    lines = (release / "analyses.tsv").read_bytes().splitlines(keepends=True)
    names = lines[0].rstrip(b"\r\n").split(b"\t")
    assert names[:2] == [b"analysis_index", b"analysis_id"], "fixture: the leading columns"
    given = rows or []
    assert len(given) <= len(lines) - 1, "fixture: a rewritten row exists"
    body = [
        b"\t".join(cells) + (b"\t" + line.split(b"\t", 2)[2] if len(cells) == 2 else b"\r\n")
        for cells, line in zip(given, lines[1:], strict=False)
    ] + lines[1 + len(given):]
    head = b"\t".join((header or {}).get(name, name) for name in names) + b"\r\n"
    (release / "analyses.tsv").write_bytes(head + b"".join(body))


def test_info_prints_the_analysis_map_only_when_asked_in_physical_order(
    splice_seed: Path, tmp_path: Path
) -> None:
    """#596: `--analysis-map` adds each Analysis's `analysis_id` and `analysis_index`, in
    `analysis_index` order whatever the table's row order (spec §7a), from the table
    `n_analyses` counts; a Dense Component answers with its Hybrid's. Without the flag the
    page is as it was; in text it is refused; beside the digests it changes neither."""
    plain = json.loads(_info(str(splice_seed), "--format", "json").stdout)
    assert "analysis_map" not in plain
    mapped = _info(str(splice_seed), "--format", "json", "--analysis-map")
    assert mapped.exit_code == 0, mapped.output
    assert json.loads(mapped.stdout) == {**plain, "analysis_map": SEED_MAP}
    assert plain["n_analyses"] == len(SEED_MAP)
    dense = _info(str(splice_seed / "dense"), "--format", "json", "--analysis-map")
    assert dense.exit_code == 0 and json.loads(dense.stdout)["analysis_map"] == SEED_MAP

    text = _info(str(splice_seed), "--analysis-map")
    assert text.exit_code == 2 and text.stdout == ""
    assert normalize_cli_output(text.stderr).endswith(
        "Invalid value: --analysis-map needs --format json"
    )

    digests = ("--format", "json", "--fingerprint", "--content-digest")
    both = json.loads(_info(str(splice_seed), *digests).stdout)
    with_map = _info(str(splice_seed), *digests, "--analysis-map")
    assert with_map.exit_code == 0, with_map.output
    assert json.loads(with_map.stdout) == {**both, "analysis_map": SEED_MAP}

    # Renumbered, rows left in file order: a, b, 007 (was c), d, e. An id that reads as a
    # number stays the string it is.
    copy = copied(splice_seed, tmp_path)
    _rewrite_analyses(copy, [(b"3", b"a"), (b"0", b"b"), (b"4", b"007"), (b"1", b"d"),
                             (b"2", b"e")])
    moved = _info(str(copy), "--format", "json", "--analysis-map", "--content-digest")
    assert moved.exit_code == 0, moved.output
    assert json.loads(moved.stdout)["analysis_map"] == [
        {"analysis_id": "b", "analysis_index": 0}, {"analysis_id": "d", "analysis_index": 1},
        {"analysis_id": "e", "analysis_index": 2}, {"analysis_id": "a", "analysis_index": 3},
        {"analysis_id": "007", "analysis_index": 4},
    ]


def _cut_within_the_last_id(release: Path) -> None:
    """A copy that stopped part way through the last row's id: `trait_b` read as `trait`,
    every cell after it missing, which a dict reader gives as None, not blank (#596)."""
    _rewrite_analyses(release, [(b"0", b"a"), (b"1", b"b"), (b"2", b"c"), (b"3", b"d"),
                                (b"4", b"trait_b")])
    data = (release / "analyses.tsv").read_bytes()
    cut = data.rindex(b"\n4\ttrait_b\t") + len(b"\n4\ttrait")
    assert data[cut:cut + 3] == b"_b\t", "fixture: the cut falls inside the last id"
    (release / "analyses.tsv").write_bytes(data[:cut])


def _column_appended(name: bytes, values: list[bytes]) -> Any:
    """A second column of `name` at the end of `analyses.tsv`, which a dict reader of the
    table would take in place of the first (#596)."""
    def append(release: Path) -> None:
        lines = (release / "analyses.tsv").read_bytes().splitlines()
        assert len(lines) == len(values) + 1, "fixture: one value per Analysis"
        cells = [name, *values]
        (release / "analyses.tsv").write_bytes(
            b"".join(line + b"\t" + cell + b"\r\n" for line, cell in zip(lines, cells,
                                                                       strict=True)))
    return append


def _refused_map(release: Path, part: str, named: str) -> None:
    """`info --analysis-map` at `release / part`, digest or not, exits 1 naming the
    release's `analyses.tsv` and `named`, prints nothing on stdout and raises nothing
    (#596)."""
    for extra in ((), ("--content-digest",)):
        result = _info(str(release / part), "--format", "json", "--analysis-map", *extra)
        assert result.exit_code == 1 and result.stdout == "", result.output
        assert isinstance(result.exception, SystemExit), result.exception
        assert str(release / "analyses.tsv") in result.stderr and named in result.stderr
        assert "Traceback" not in result.output


@pytest.mark.parametrize(("rows", "header", "named"), [
    ([(b"0", b"a"), (b"0", b"b")], None, "more than one row for analysis_index 0"),
    ([(b"0", b"a"), (b"1", b"b"), (b"2", b"c"), (b"3", b"d"), (b"5", b"e")], None,
     "not exactly the range 0..4"),
    ([(b"-1", b"a")], None, "not exactly the range 0..4"),
    ([(b"0", b"a"), (b"1.0", b"b")], None, "non-integer analysis_index '1.0'"),
    ([(b"", b"a")], None, "non-integer analysis_index ''"),
    ([(b"0", b"a"), (b"1", b"a")], None, "more than one row for analysis_id 'a'"),
    ([(b"0", b"")], None, "analysis_index 0 has no analysis_id"),
    ([(b"0",)], None, "row 1 stops before analysis_id"),
    (None, {b"analysis_id": b"analysis_name"}, "has no analysis_id column"),
    (None, {b"analysis_index": b"index"}, "has no analysis_index column"),
    ([], None, "holds no Analysis"),
    (_column_appended(b"analysis_id", [b"one", b"two", b"three", b"four", b"five"]), None,
     "names analysis_id 2 times"),
    (_column_appended(b"analysis_index", [b"4", b"3", b"2", b"1", b"0"]), None,
     "names analysis_index 2 times"),
    ([(b"a",)], {b"analysis_index": b"analysis_id", b"analysis_id": b"analysis_index"},
     "stops before analysis_index"),
    (_cut_within_the_last_id, None, "row 5 stops before analysis_label"),
], ids=["index-twice", "index-gap", "index-negative", "index-not-integer", "index-blank",
        "id-twice", "id-blank", "id-cut-short", "no-id-column", "no-index-column", "no-rows",
        "id-column-twice", "index-column-twice", "index-cut-short", "cut-within-last-id"])
def test_info_refuses_an_analysis_map_it_cannot_state_and_prints_nothing(
    splice_seed: Path, tmp_path: Path, rows: Any, header: Any, named: str
) -> None:
    """#596: a table whose indices are not exactly 0..n-1, or whose ids are missing or
    named twice, is refused by name, exit 1, nothing on stdout, with or without the digest:
    never a partial or coerced map. So is a header naming either column twice, whose last
    column a dict reader would silently take, and a row that stops before its index. `info`
    without the flag reports on it as before."""
    copy = copied(splice_seed, tmp_path)
    if callable(rows):
        rows(copy)
    elif rows == []:
        (copy / "analyses.tsv").write_bytes(
            (copy / "analyses.tsv").read_bytes().splitlines(keepends=True)[0])
    else:
        _rewrite_analyses(copy, rows, header)
    for part in ("", "dense"):
        plain = _info(str(copy / part), "--format", "json")
        assert plain.exit_code == 0, f"fixture: info reports on {part or 'the Hybrid'}"
        _refused_map(copy, part, named)


def _stamp_a_splice(release: Path, n_after: int) -> None:
    """Record a last `provenance.lineage` entry (spec §2b) in both manifests, as a drop of
    one Analysis `z` that leaves `n_after`: a spliced release whose table the lineage
    counts (#596)."""
    entry = {
        "source_release_id": "before", "source_fingerprint": None,
        "increment_release_id": None, "added": [], "dropped": ["z"],
        "n_analyses_before": n_after + 1, "n_analyses_after": n_after, "source_record": None,
        "reason": "erratum: test", "at": "2026-12-20T00:00:00Z", "tool": "test",
        "opengwasdb_version": "test", "opengwasdb_git_hash": "test",
    }
    for name in ("manifest.json", "dense/manifest.json"):
        manifest = json.loads((release / name).read_text())
        manifest["provenance"]["lineage"] = [entry]
        (release / name).write_text(json.dumps(manifest))


def test_info_refuses_a_spliced_analysis_map_its_lineage_does_not_count(
    splice_seed: Path, tmp_path: Path
) -> None:
    """#596: a spliced release states how many Analyses it holds (`n_analyses_after`, spec
    §2b). A table cut at a row boundary still numbers its rows 0..n-1, so only that count
    tells it is short: the map is refused at the Hybrid and its Dense Component, digest or
    not, and an intact splice maps as any release does."""
    copy = copied(splice_seed, tmp_path)
    _stamp_a_splice(copy, len(SEED_MAP))
    for part in ("", "dense"):
        intact = _info(str(copy / part), "--format", "json", "--analysis-map")
        assert intact.exit_code == 0, intact.output
        assert json.loads(intact.stdout)["analysis_map"] == SEED_MAP
    lines = (copy / "analyses.tsv").read_bytes().splitlines(keepends=True)
    assert len(lines) == len(SEED_MAP) + 1, "fixture: a header and one row per Analysis"
    (copy / "analyses.tsv").write_bytes(b"".join(lines[:-1]))
    for part in ("", "dense"):
        assert _info(str(copy / part), "--format", "json").exit_code == 0, "fixture"
        _refused_map(copy, part, "n_analyses_after 5, but analyses.tsv holds 4")


#: The committed 0.4.0 Reference-Completed Hybrid: built, never spliced, so its manifests
#: count its Analyses only as the builder's `provenance.n_analyses`.
HYBRID_COMPLETED = (
    Path(__file__).parent / "store_reader_contract" / "0.4.0" / "releases" / "hybrid_completed"
)


def _cut_after_row_three(release: Path) -> None:
    """A copy that stopped at a row boundary: rows 0..2, numbered as a whole table (#596)."""
    lines = (release / "analyses.tsv").read_bytes().splitlines(keepends=True)
    assert len(lines) == 5, "fixture: a header and four Analyses"
    (release / "analyses.tsv").write_bytes(b"".join(lines[:4]))


def _cut_inside_a_utf8_id(release: Path) -> None:
    """The last id written as `dé`, then the copy stopped between the two bytes of `é`
    (#596)."""
    lines = (release / "analyses.tsv").read_bytes().splitlines(keepends=True)
    assert lines[4].startswith(b"3\td\t"), "fixture: the last row is Analysis d"
    (release / "analyses.tsv").write_bytes(b"".join(lines[:4]) + b"3\td\xc3")


def _no_recorded_count(release: Path) -> None:
    """Neither manifest records `provenance.n_analyses` (#596)."""
    for name in ("manifest.json", "dense/manifest.json"):
        manifest = json.loads((release / name).read_text())
        del manifest["provenance"]["n_analyses"]
        (release / name).write_text(json.dumps(manifest))


@pytest.mark.parametrize(("change", "named"), [
    (_cut_after_row_three, "provenance.n_analyses is 4, but analyses.tsv holds 3"),
    (_cut_inside_a_utf8_id, "is not UTF-8 text (byte c3: unexpected end of data)"),
    (_no_recorded_count, "records no Analysis count apart from analyses.tsv"),
], ids=["cut-after-row-three", "cut-inside-a-utf8-id", "no-recorded-count"])
def test_info_refuses_an_analysis_map_its_builder_did_not_count(
    tmp_path: Path, change: Any, named: str
) -> None:
    """#596: an unspliced release's table must hold the `provenance.n_analyses` its
    builder recorded, at the Hybrid and its Dense Component, digest or not. A copy cut at a
    row boundary still numbers its rows 0..n-1, one cut inside an id is not UTF-8, and a
    manifest that records no count leaves the rows to vouch for themselves: each is refused
    by name with nothing on stdout, never a map of the rows that are left."""
    copy = Path(shutil.copytree(HYBRID_COMPLETED, tmp_path / HYBRID_COMPLETED.name))
    for part in ("", "dense"):
        provenance = json.loads((copy / part / "manifest.json").read_text())["provenance"]
        assert "lineage" not in provenance and provenance["n_analyses"] == 4, "fixture"
        intact = _info(str(copy / part), "--format", "json", "--analysis-map")
        assert intact.exit_code == 0, intact.output
        assert json.loads(intact.stdout)["analysis_map"] == [
            {"analysis_id": aid, "analysis_index": i} for i, aid in enumerate("abcd")]
    change(copy)
    for part in ("", "dense"):
        _refused_map(copy, part, named)


#: Run in a fresh interpreter: every file `info` opens, by name, through an audit hook,
#: which a test process cannot remove again.
_COUNT_OPENS = """
import collections, json, sys
from typer.testing import CliRunner
from opengwasdb.cli.main import app
opened = collections.Counter()
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) or (
            event == "open" and hasattr(args[0], "__fspath__")):
        name = str(args[0])
        if name.endswith(("manifest.json", "analyses.tsv")):
            opened[name] += 1
sys.addaudithook(hook)
counts = {}
for path in sys.argv[1:]:
    for flags in ((), ("--analysis-map",)):
        opened.clear()
        result = CliRunner().invoke(app, ["info", path, "--format", "json", *flags])
        assert result.exit_code == 0, result.output
        counts[" ".join((path, *flags))] = dict(opened)
print(json.dumps(counts))
"""


def test_the_analysis_map_opens_nothing_info_does_not(splice_seed: Path) -> None:
    """#596: the map is made from the manifest and table `info` already reads, at the
    Hybrid and its Dense Component: the same files, each opened as often."""
    import subprocess
    import sys

    paths = [str(splice_seed), str(splice_seed / "dense")]
    done = subprocess.run([sys.executable, "-c", _COUNT_OPENS, *paths],
                          capture_output=True, text=True, check=True)
    counts = json.loads(done.stdout)
    for path in paths:
        plain, mapped = counts[path], counts[f"{path} --analysis-map"]
        assert str(splice_seed / "analyses.tsv") in plain, "fixture: the table is counted"
        assert str(splice_seed / "manifest.json") in plain, "fixture: the manifest is counted"
        assert mapped == plain


def _symlink_to_file(release: Path) -> Path:
    (release / "target").write_bytes(b"x")
    (release / "link").symlink_to(release / "target")
    return release / "link"


def _symlink_to_directory(release: Path) -> Path:
    (release / "sub").mkdir()
    (release / "dense").symlink_to(release / "sub", target_is_directory=True)
    return release / "dense"


def _linked_manifest(release: Path) -> Path:
    (release / "manifest.json").rename(release / "real.json")
    (release / "manifest.json").symlink_to(release / "real.json")
    return release / "manifest.json"


def _manifest_directory(release: Path) -> Path:
    (release / "manifest.json").unlink()
    (release / "manifest.json").mkdir()
    return release / "manifest.json"


def _fifo(release: Path) -> Path:
    os.mkfifo(release / "pipe")
    return release / "pipe"


def _unreadable_file(release: Path) -> Path:
    (release / "chunk").write_bytes(b"x")
    os.chmod(release / "chunk", 0)
    return release / "chunk"


def _unreadable_directory(release: Path) -> Path:
    (release / "z").mkdir()
    (release / "z" / "c0").write_bytes(b"x")
    os.chmod(release / "z", 0)
    return release / "z"


def _unsearchable_directory(release: Path) -> Path:
    """Readable, so it opens and lists, but not searchable, so its entries cannot be
    stamped: refused, never digested without them."""
    (release / "z").mkdir()
    (release / "z" / "c0").write_bytes(b"x")
    os.chmod(release / "z", 0o444)
    return release / "z"


def _no_manifest(release: Path) -> Path:
    (release / "manifest.json").unlink()
    return release


def _missing(release: Path) -> Path:
    shutil.rmtree(release)
    return release


@pytest.mark.parametrize("make", [
    _symlink_to_file, _symlink_to_directory, _linked_manifest, _manifest_directory, _fifo,
    _unreadable_file, _unreadable_directory, _unsearchable_directory, _no_manifest, _missing,
])
def test_the_content_digest_refuses_what_it_cannot_read_whole_by_name(
    tmp_path: Path, make: Any
) -> None:
    """A link is refused, not hashed by its target's name; so is anything not a regular file
    or directory, anything unreadable, and a directory that is not a Store Release."""
    from opengwasdb.store.fingerprint import FingerprintError, content_digest

    release = _tree(tmp_path / "release", {b"data.zarr/z/c/0": b"bytes"})
    content_digest(release)
    named = make(release)
    try:
        with pytest.raises(FingerprintError, match=re.escape(str(named))):
            content_digest(release)
        if make in (_no_manifest, _missing):
            with pytest.raises(FingerprintError, match="not a Store Release"):
                release_fingerprint(release)
    finally:
        for path in (named, release / "chunk", release / "z"):
            if path.exists() and not path.is_symlink():
                os.chmod(path, 0o755)


def _link_inside(release: Path) -> tuple[Path, Path]:
    return release, _symlink_to_file(release / "dense")


def _linked_root(release: Path) -> tuple[Path, Path]:
    link = release.parent / "linked"
    link.symlink_to(release, target_is_directory=True)
    return link, link


def _fifo_manifest(release: Path) -> tuple[Path, Path]:
    (release / "manifest.json").unlink()
    os.mkfifo(release / "manifest.json")
    return release, release / "manifest.json"


def _component_under_a_fifo_manifest(release: Path) -> tuple[Path, Path]:
    """The reader of `<hybrid>/dense` reads the Hybrid's manifest whole to tell it is a
    component: a FIFO there would block it."""
    _, named = _fifo_manifest(release)
    return release / "dense", named


def _component_under_a_linked_manifest(release: Path) -> tuple[Path, Path]:
    os.rename(release / "manifest.json", release.parent / "hybrid-manifest.json")
    (release / "manifest.json").symlink_to(release.parent / "hybrid-manifest.json")
    return release / "dense", release / "manifest.json"


def _component_under_linked_analyses(release: Path) -> tuple[Path, Path]:
    os.rename(release / "analyses.tsv", release.parent / "hybrid-analyses.tsv")
    (release / "analyses.tsv").symlink_to(release.parent / "hybrid-analyses.tsv")
    return release / "dense", release / "analyses.tsv"


@pytest.mark.parametrize("make", [
    _link_inside, _linked_root, _fifo_manifest, _component_under_a_fifo_manifest,
    _component_under_a_linked_manifest, _component_under_linked_analyses,
])
def test_info_refuses_a_release_it_cannot_digest_before_reading_it(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Any
) -> None:
    """Refused by name, exit 1, nothing on stdout, and before any reader opens the release:
    a FIFO at `manifest.json` would otherwise block `info` (bounded here by a timeout)."""
    import opengwasdb.cli.main as cli

    copy = copied(splice_seed, tmp_path)
    given, named = make(copy)
    opened: list[Any] = []
    real = cli.open_store

    def open_store(path: Any, **kwargs: Any) -> Any:
        opened.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr(cli, "open_store", open_store)
    results: list[Any] = []
    worker = threading.Thread(target=lambda: results.append(
        _info(str(given), "--format", "json", "--content-digest")), daemon=True)
    worker.start()
    worker.join(timeout=60)
    if worker.is_alive():  # Unblock a reader stuck on the FIFO before failing.
        os.close(os.open(copy / "manifest.json", os.O_WRONLY | os.O_NONBLOCK))
        worker.join(timeout=10)
        pytest.fail("info blocked on the release")
    result = results[0]
    assert result.exit_code == 1 and result.stdout == "", result.output
    assert str(named) in result.stderr
    assert opened == [], "the release was opened before it was refused"


def _malformed_manifest(release: Path) -> None:
    (release / "manifest.json").write_text("{not json")


def _manifest_without_keys(release: Path) -> None:
    (release / "manifest.json").write_text("{}")


def _unsupported_format(release: Path) -> None:
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["format_version"] = "9.9.9"
    (release / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("spoil", [_malformed_manifest, _manifest_without_keys,
                                   _unsupported_format])
def test_info_names_an_invalid_store_and_prints_nothing(
    splice_seed: Path, tmp_path: Path, spoil: Any
) -> None:
    """With the flag, a Store `info` cannot open is a named refusal, exit 1: no traceback,
    no partial JSON. Without it, `info` fails as it always did."""
    copy = copied(splice_seed, tmp_path)
    spoil(copy)
    result = _info(str(copy), "--format", "json", "--content-digest")
    assert result.exit_code == 1 and result.stdout == "", result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.stderr.startswith(f"error: {copy}: ") and "Traceback" not in result.output
    plain = _info(str(copy), "--format", "json")
    assert plain.exit_code != 0 and not isinstance(plain.exception, SystemExit), \
        "fixture: the release is invalid to `info` itself"


def test_links_above_the_named_release_are_followed(splice_seed: Path, tmp_path: Path) -> None:
    """The guard covers the named release, what lies under it and, for a Dense Component,
    the two Hybrid files its reader consumes. A link among the path's ancestor directories
    is followed as the system follows it, and a release that is not a component has no
    parent file looked at, a FIFO beside it included."""
    copy = copied(splice_seed, tmp_path)
    (tmp_path / "via").symlink_to(tmp_path, target_is_directory=True)
    direct = _info(str(copy), "--format", "json", "--content-digest")
    through = _info(str(tmp_path / "via" / copy.name), "--format", "json", "--content-digest")
    assert through.exit_code == 0, through.output
    assert json.loads(through.stdout) == json.loads(direct.stdout)
    dense = _info(str(copy / "dense"), "--format", "json", "--content-digest")
    beside = _info(str(tmp_path / "via" / copy.name / "dense"), "--format", "json",
                   "--content-digest")
    assert beside.exit_code == 0 and json.loads(beside.stdout) == json.loads(dense.stdout)

    os.mkfifo(tmp_path / "manifest.json")
    assert copy.name != "dense", "fixture: the Hybrid is not a component"
    beneath = _info(str(copy), "--format", "json", "--content-digest")
    assert beneath.exit_code == 0 and json.loads(beneath.stdout) == json.loads(direct.stdout)


def _replace_manifest(release: Path) -> None:
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["release_id"] = "changed-during-info"
    (release / "manifest.json.new").write_text(json.dumps(manifest))
    os.replace(release / "manifest.json.new", release / "manifest.json")


def _manifest_replaced(release: Path) -> Iterator[None]:
    _replace_manifest(release)
    yield


def _manifest_replaced_and_put_back(release: Path) -> Iterator[None]:
    original = (release / "manifest.json").read_bytes()
    _replace_manifest(release)
    yield
    (release / "manifest.json.back").write_bytes(original)
    os.replace(release / "manifest.json.back", release / "manifest.json")


def _manifest_removed(release: Path) -> Iterator[None]:
    (release / "manifest.json").unlink()
    yield


def _dense_swapped_for_its_twin(release: Path) -> Iterator[None]:
    twin = shutil.copytree(release / "dense", release.parent / "twin")
    os.rename(release / "dense", release.parent / "old")
    os.rename(twin, release / "dense")
    yield


def _dense_briefly_a_link_to_itself(release: Path) -> Iterator[None]:
    os.rename(release / "dense", release / "moved")
    (release / "dense").symlink_to("moved", target_is_directory=True)
    yield
    (release / "dense").unlink()
    os.rename(release / "moved", release / "dense")


def _hybrid_analyses_rewritten_under_its_component(release: Path) -> Iterator[None]:
    """`info <release>/dense` counts the Hybrid's `analyses.tsv`, outside the component."""
    table = release / "analyses.tsv"
    rows = table.read_bytes().splitlines(keepends=True)
    (release / "analyses.tsv.new").write_bytes(b"".join(rows[:-1]))
    os.replace(release / "analyses.tsv.new", table)
    yield


@pytest.mark.parametrize(("change", "part"), [
    (_manifest_replaced, ""), (_manifest_replaced_and_put_back, ""), (_manifest_removed, ""),
    (_dense_swapped_for_its_twin, ""), (_dense_briefly_a_link_to_itself, ""),
    (_hybrid_analyses_rewritten_under_its_component, "dense"),
], ids=lambda value: getattr(value, "__name__", value or "release"))
def test_info_refuses_a_release_that_changes_while_it_reports_on_it(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Any, part: str
) -> None:
    """The metadata `info` prints and the digest describe one observation: a change while
    the manifest is read, even one put back or one that leaves every byte equal, is refused,
    exit 1, nothing on stdout."""
    import opengwasdb.cli.main as cli

    copy = copied(splice_seed, tmp_path)
    real = cli.open_store

    def open_store(path: Any, **kwargs: Any) -> Any:
        steps = change(copy)
        next(steps)
        store = real(path, **kwargs)
        next(steps, None)
        return store

    given = copy / part
    unchanged = _info(str(given), "--format", "json", "--content-digest")
    assert unchanged.exit_code == 0, "fixture: info reports on the release as it is"
    monkeypatch.setattr(cli, "open_store", open_store)
    result = _info(str(given), "--format", "json", "--content-digest")
    assert result.exit_code == 1 and result.stdout == "", result.output
    # Refused as the content pass reopens the release, or by the second inventory.
    assert str(given) in result.stderr and "changed while" in result.stderr
    monkeypatch.setattr(cli, "open_store", real)
    if change is _dense_swapped_for_its_twin:  # fixture: the swap left every byte equal
        assert content_digest(copy) == content_digest(splice_seed)


def _append_on_first_read(target: Path) -> Any:
    real = os.read
    state = {"done": False}

    def read(fd: int, n: int) -> bytes:
        if not state["done"] and os.path.samestat(os.fstat(fd), target.stat()):
            state["done"] = True
            with target.open("ab") as handle:
                handle.write(b"grown")
        return real(fd, n)
    return read


def _end_early_on_first_read(target: Path) -> Any:
    """A read that ends before the size the stamp gives, the file's stamp untouched: what a
    filesystem returning short data looks like."""
    real = os.read

    def read(fd: int, n: int) -> bytes:
        if os.path.samestat(os.fstat(fd), target.stat()):
            return b""
        return real(fd, n)
    return read


def _add_a_file_on_first_read(target: Path) -> Any:
    real = os.read
    state = {"done": False}

    def read(fd: int, n: int) -> bytes:
        if not state["done"]:
            state["done"] = True
            (target.parent / "late").write_bytes(b"late")
        return real(fd, n)
    return read


def _replace_before_open(target: Path) -> Any:
    real = os.open
    state = {"done": False}

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        named = os.fsencode(path) == os.fsencode(target.name) and not flags & os.O_DIRECTORY
        if not state["done"] and named:
            state["done"] = True
            (target.parent / "swap").write_bytes(b"other")
            os.replace(target.parent / "swap", target)
        return real(path, flags, *args, **kwargs)
    return open_


@pytest.mark.parametrize(("hook", "attribute", "message"), [
    (_append_on_first_read, "read", "changed while it was read"),
    (_replace_before_open, "open", "changed while it was read"),
    (_end_early_on_first_read, "read", "changed while it was read"),
    (_add_a_file_on_first_read, "read", "changed while the digest was taken"),
])
def test_the_content_digest_refuses_a_release_that_changes_during_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: Any, attribute: str, message: str,
) -> None:
    from opengwasdb.store.fingerprint import FingerprintError, content_digest

    release = _tree(tmp_path / "release", {b"data.zarr/z/c/0": b"bytes"})
    target = release / "data.zarr" / "z" / "c" / "0"
    monkeypatch.setattr(os, attribute, hook(target))
    with pytest.raises(FingerprintError, match=message):
        content_digest(release)
