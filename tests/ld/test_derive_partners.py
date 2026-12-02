"""Deriving the Partner Rows for an existing store (partner-rows §6.2, §6.3; ogld#69).

Every test works on a copy of the committed Test Store that `store_copies.unpartnered` puts back
to 0.1.0 — `partners/` removed, the four keys that describe it dropped — and holds the derived
component against the one the writer built, byte for byte. Nothing here writes into
`tests/ld/data/`.

The interruption test kills a real derivation with a real `SIGKILL`, after its first frame has
reached the file: the child replaces `FramesGroup._append` with itself plus `os.kill`, so the kill
lands mid-chromosome with no clock to wait on and no injected exception for the code to catch.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import zarr
from ld_script_modules import load_script
from ogquery.ld.format import InputError
from store_copies import TEST_STORE, copy_store, unpartnered

import opengwasdb.ld
from opengwasdb.ld.format import REncoding
from opengwasdb.ld.format.geometry import near_pair_of
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import derive_partners
from opengwasdb.ld.store.validation import (
    PARTNER_RULES,
    ValidationFailed,
    validate_at,
    validate_group,
)

#: The Test Store's chromosomes, and the Partner Threshold its writer used (partner-rows §3).
CHROMOSOMES = ("21", "22")
T_PARTNER = 0.01
#: The two chunk files whose bytes a derivation must reproduce: a chromosome's frames and the
#: offsets that address them (partner-rows §5.1).
FILES = ("frames/c/0", "frames_idx/c/0")


def provenance(store: Path) -> dict[str, Any]:
    """The store's `ld_store` provenance as it is stored."""
    root = zarr.open_group(str(store), mode="r")
    recorded: dict[str, Any] = root.attrs["ld_store"]
    return recorded


def chunk(store: Path, chrom: str, name: str) -> bytes:
    """One of a chromosome's two chunk files, as bytes."""
    return (store / "partners" / chrom / name).read_bytes()


def assert_the_builds_bytes(store: Path) -> None:
    """Every chromosome's two chunk files are the committed Test Store's, byte for byte."""
    for chrom in CHROMOSOMES:
        for name in FILES:
            assert chunk(store, chrom, name) == chunk(TEST_STORE, chrom, name), f"{chrom}/{name}"


def failing(store: Path) -> list[str]:
    """The Partner Rows rules this store breaks: the ten a derivation must pass (§10), read
    against the provenance it records — or the one it would claim, since a 0.1.0 store has none."""
    root = zarr.open_group(str(store), mode="r")
    recorded = dict(root.attrs["ld_store"])
    return [
        rule
        for rule, found in validate_group(root, recorded, PARTNER_RULES, threads=1).items()
        if found
    ]


def test_a_store_that_has_its_partner_rows_is_refused(tmp_path: Path) -> None:
    """Nothing to do is said, not done again: a chromosome's Partner Rows are written once."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    with pytest.raises(InputError, match=r"nothing to derive"):
        derive_partners(store, t_partner=T_PARTNER)


def test_a_second_t_partner_is_refused_rather_than_mixed_in(tmp_path: Path) -> None:
    """A store derived at one floor has rows at it; a second would put two floors in one store."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    with pytest.raises(InputError, match=r"records Partner Rows at t_partner = 0\.01"):
        derive_partners(store, t_partner=0.005)


def test_drop_index_removes_nothing_from_a_store_whose_component_fails(tmp_path: Path) -> None:
    """A component a rule fails is one the provenance must not claim, so the index it would have
    replaced is still there, whole (partner-rows §6.2, §10)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    frame = store / "partners" / "22" / "frames" / "c" / "0"
    damaged = bytearray(frame.read_bytes())
    damaged[0] ^= 0xFF
    frame.write_bytes(bytes(damaged))
    with pytest.raises(ValidationFailed) as failed:
        derive_partners(store, t_partner=T_PARTNER, drop_index=True)
    assert "partners.frames" in failed.value.findings
    assert (store / "index").exists(), "nothing is removed from a store whose component fails"
    assert "index_entries" in provenance(store)["counts"]


#: The child that derives and kills itself: a real `SIGKILL` of a real derivation, at the first
#: frame that reaches the file, which is one chromosome's frames part-written and nothing
#: published.
KILLED = """
import os, signal
from opengwasdb.ld.store import frames
appended = frames.FramesGroup._append
def append(self):
    appended(self)
    self._file.flush()
    os.kill(os.getpid(), signal.SIGKILL)
frames.FramesGroup._append = append
from opengwasdb.ld.cli import main
raise SystemExit(main())
"""


def run_killed(script: str, store: Path) -> None:
    """`derive-partners` over `store` in a process that runs `script` first, which kills it."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "derive-partners",
            str(store),
            "--t-partner",
            str(T_PARTNER),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == -9, f"the run was killed, not finished: {done.returncode}"


@pytest.fixture(scope="module")
def killed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """A Test Store copy whose derivation was killed mid-chromosome, and its provenance before."""
    store = unpartnered(tmp_path_factory.mktemp("killed") / "store")
    before = provenance(store)
    run_killed(KILLED, store)
    temporaries = list((store / "partners").glob(".*.tmp-*"))
    assert temporaries, "the killed run left the chromosome's group unpublished, as it must"
    written = list(temporaries[0].glob("frames.bin"))
    assert written, "the frame being written is on disk"
    assert written[0].stat().st_size > 0, "a frame reached the file before the kill"
    return store, before


def test_a_stale_temporary_left_by_a_kill_is_removed(tmp_path: Path) -> None:
    """A kill leaves a chromosome's group under a dot-prefixed name; the run that claims the
    component removes it, because `partners.files` refuses a store holding one (§5.1, §6.2)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER, chromosomes=["21"])
    stale = store / "partners" / ".22.tmp-killed"
    stale.mkdir()
    (stale / "zarr.json").write_text("{}")
    made = derive_partners(store, t_partner=T_PARTNER)
    assert made is not None
    assert not stale.exists()
    assert sorted(entry.name for entry in (store / "partners").iterdir()) == [
        "21",
        "22",
        "zarr.json",
    ]
    assert_the_builds_bytes(store)


def test_drop_index_refuses_before_a_derivation_that_would_stay_partial(tmp_path: Path) -> None:
    """`--drop-index` never rides on an incomplete derivation, so a subset of chromosomes is
    refused before anything is derived (partner-rows §6.2): the index is the only component a
    0.1.0 store can clump from, and it must not go first."""
    store = unpartnered(tmp_path / "store")
    with pytest.raises(InputError, match=r"--drop-index removes the Proxy Index only from a store"):
        derive_partners(store, t_partner=T_PARTNER, chromosomes=["21"], drop_index=True)
    assert not (store / "partners").exists(), "nothing was derived"
    assert (store / "index").exists()


# ---------------------------------------------------------------- the pool's contract (ogld#69)


def test_a_worker_that_finds_a_lost_chunk_fails_the_run(tmp_path: Path) -> None:
    """The real worker, in a real pool, on a store whose Far Pairs hold the fill value a lost
    chunk reads as: the failure crosses the process boundary and the run publishes nothing."""
    store = unpartnered(tmp_path / "store")
    before = provenance(store)
    r = zarr.open_group(str(store), mode="r+")["far"]["21"]["r"]
    assert isinstance(r, zarr.Array)
    r[0] = r.dtype.type(-32768)  # the reserved code: a value no store holds there
    with pytest.raises(ValueError, match=r"no LD Store holds there"):
        derive_partners(store, t_partner=T_PARTNER, processes=2)
    assert provenance(store) == before
    assert not (store / "partners" / "zarr.json").exists()


# ------------------------------------------------- the claim is one write, the rest is unclaimed


#: The child that derives, publishes the component, and is killed before the claim: the store
#: left is a 0.1.0 one whose `partners/` no provenance names (ogld#69).
UNCLAIMED = """
import os, signal
from opengwasdb.ld.store import assembly
def record(root, made):
    os.kill(os.getpid(), signal.SIGKILL)
assembly._record = record
from opengwasdb.ld.cli import main
raise SystemExit(main())
"""


@pytest.fixture(scope="module")
def unclaimed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Test Store copy killed between `partners/` becoming a node and the provenance that
    claims it, with the provenance it had before."""
    store = unpartnered(tmp_path_factory.mktemp("unclaimed") / "store")
    run_killed(UNCLAIMED, store)
    assert (store / "partners" / "zarr.json").exists(), "the node was published before the kill"
    assert "t_partner" not in provenance(store), "and the claim was not written"
    return store


def first_alid(store: Path) -> str:
    """One variant ALID of a store, as a query asks for it."""
    alid = zarr.open_group(str(store), mode="r")["variants"]["alid"]
    assert isinstance(alid, zarr.Array)
    return str(alid[0])


def unclaimed_keeping_keys(to: Path) -> Path:
    """A copy of the committed Test Store that keeps its Partner Rows' keys and frames but records
    format 0.1.0: a component no provenance claims, whatever keys a store carries beside it
    (ld-store §7, §13; partner-rows §6.2).

    It is the residue `_settle` exists for, and the one the final review reproduced: a 0.1.0 store
    whose `partners/` is whole and whose `t_partner` is recorded still has no Partner Rows, so
    `derive-partners` settles it and never answers "nothing to derive" (ogld#64).
    """
    store = copy_store(to)
    recorded = json.loads((store / "zarr.json").read_text())
    recorded["attributes"]["ld_store"]["format_version"] = "0.1.0"
    (store / "zarr.json").write_text(json.dumps(recorded))
    assert "t_partner" in provenance(store), "the fixture keeps the keys, or it proves nothing"
    assert (store / "partners" / "21" / "frames" / "c" / "0").exists(), "and the frames"
    return store


def test_a_0_1_0_store_that_keeps_the_keys_is_settled_not_refused(tmp_path: Path) -> None:
    """The recorded **format version** decides whether a store has Partner Rows, so a 0.1.0 store
    that keeps the keys and the frames is unclaimed: `derive-partners` settles the residue rather
    than claiming there is nothing to derive, and the store is the 0.2.0 one it was, byte for
    byte, clump included (ld-store §7, §13; partner-rows §6.2; ogld#64)."""
    store = unclaimed_keeping_keys(tmp_path / "store")
    alid = first_alid(store)
    with pytest.raises(InputError, match=r"format 0\.1\.0.*no Partner Rows"):
        opengwasdb.ld.open(store).clump([alid], [1.0], r2=T_PARTNER, kb=1000)
    made = derive_partners(store, t_partner=T_PARTNER)
    assert made is not None, "the residue is settled and the provenance claims it"
    assert made["format_version"] == "0.2.0"
    assert made["t_partner"] == T_PARTNER
    assert_the_builds_bytes(store)
    assert failing(store) == [], "the claimed component passes the ten rules it is judged by"
    alids = zarr.open_group(str(store), mode="r")["variants"]["alid"]
    assert isinstance(alids, zarr.Array)
    kept = [str(a) for a in alids[:40]]
    score = np.linspace(1.0, 6.0, len(kept))
    settled = opengwasdb.ld.open(store).clump(kept, score, r2=T_PARTNER, kb=1000)
    built = opengwasdb.ld.open(TEST_STORE).clump(kept, score, r2=T_PARTNER, kb=1000)
    assert len(settled) == len(built), "the same variants are present in both"
    np.testing.assert_array_equal(settled.lead, built.lead)
    np.testing.assert_array_equal(settled.r, built.r)


def drop_claim(store: Path) -> None:
    """Make a store's component unclaimed again: the provenance a derivation had not yet written."""
    root = zarr.open_group(str(store), mode="r+")
    prov = dict(root.attrs["ld_store"])
    prov.pop("t_partner", None)
    prov.pop("partner_code_floor", None)
    prov["format_version"] = "0.1.0"
    prov["counts"] = {k: v for k, v in prov["counts"].items() if k != "partner_entries"}
    prov["software"] = {k: v for k, v in prov["software"].items() if k != "zstd"}
    root.attrs.update({"ld_store": prov})


def test_a_rerun_rebuilds_an_unclaimed_component_the_rules_refuse(tmp_path: Path) -> None:
    """An unclaimed component one rule refuses is removed and derived again: a component nothing
    claims is one nothing may trust, however whole it looks (partner-rows §6.2, §10)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    drop_claim(store)
    frame = store / "partners" / "22" / "frames" / "c" / "0"
    damaged = bytearray(frame.read_bytes())
    damaged[0] ^= 0xFF
    frame.write_bytes(bytes(damaged))
    made = derive_partners(store, t_partner=T_PARTNER)
    assert made is not None, "the rebuilt component is claimed"
    assert_the_builds_bytes(store), "and it is the build's, not the damaged one"


def test_a_chromosome_group_that_is_a_link_is_refused(tmp_path: Path) -> None:
    """The same rule a group deeper: `partners/<chrom>` is a path the derivation writes, and a
    link there would publish a chromosome where the store is not (ogld#69)."""
    store = unpartnered(tmp_path / "store")
    outside = tmp_path / "outside"
    outside.mkdir()
    (store / "partners").mkdir()
    (store / "partners" / "21").symlink_to(outside)
    assert (store / "partners" / "21").is_dir(), "the link is a directory to a reader"
    with pytest.raises(InputError, match=r"partners/21 is a symbolic link"):
        derive_partners(store, t_partner=T_PARTNER)
    assert list(outside.iterdir()) == [], "nothing was written outside the store"


def test_a_symlinked_index_is_unlinked_and_its_target_kept(tmp_path: Path) -> None:
    """A scratch store's `index/` is a link to a published one: `--drop-index` removes the link
    and never what it names (partner-rows §6.2)."""
    store = unpartnered(tmp_path / "store")
    published = tmp_path / "published-index"
    (store / "index").rename(published)
    (store / "index").symlink_to(published)
    made = derive_partners(store, t_partner=T_PARTNER, drop_index=True)
    assert made is not None
    assert not (store / "index").is_symlink(), "the link is gone"
    assert not (store / "index").exists(), "and no index is left in the store"
    assert any(published.iterdir()), "the directory it named is untouched"
    assert "index_entries" not in made["counts"]


def test_a_failed_index_removal_keeps_its_count(tmp_path: Path) -> None:
    """A removal that fails is named, and the count that describes the index is kept: the
    provenance never claims a removal that did not happen (partner-rows §6.2)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    before = provenance(store)
    index = store / "index"
    index.chmod(0o500)  # its entries cannot be unlinked from it
    try:
        with pytest.raises(InputError, match=r"could not be removed .*: its count is kept"):
            derive_partners(store, t_partner=T_PARTNER, drop_index=True)
        assert provenance(store) == before, "the provenance is untouched"
        assert "index_entries" in provenance(store)["counts"]
        assert index.is_dir(), "the index is still the store's"
    finally:
        index.chmod(0o700)


def test_a_0_1_0_store_that_keeps_the_keys_answers_no_partner_read(tmp_path: Path) -> None:
    """A store's provenance may hold extra keys (ld-store §7), and one of them does not make it a
    store with Partner Rows: the recorded **format version** does. A 0.1.0 store carrying a
    whole component nothing claims is refused by both reads that would use it, rather than
    answered from frames no rule has judged (partner-rows §6.2; ld-store §13; ogld#69)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    recorded = json.loads((store / "zarr.json").read_text())
    recorded["attributes"]["ld_store"]["format_version"] = "0.1.0"
    (store / "zarr.json").write_text(json.dumps(recorded))
    assert "t_partner" in provenance(store), "the fixture keeps the keys, or it proves nothing"
    assert [rule for rule, found in validate_at(store, threads=1).items() if found] == []
    alid = first_alid(store)
    for refused in (
        lambda: opengwasdb.ld.open(store).clump([alid], [1.0], r2=T_PARTNER, kb=1000),
        lambda: opengwasdb.ld.open(store).proxies([alid], r2=T_PARTNER, kb=1000),
    ):
        with pytest.raises(InputError, match=r"format 0\.1\.0.*no Partner Rows") as caught:
            refused()
        assert str(store) in str(caught.value), "the refusal names the store it is about"
        message = str(caught.value)
        assert "opengwasdb ld derive-partners" in message, "and the command that settles it"


# ---- item 3: no link anywhere the derivation writes, and no planted metadata temporary --------


def test_a_planted_metadata_temporary_is_refused(tmp_path: Path) -> None:
    """Zarr writes a metadata document through `zarr.<uuid>.partial` beside it, and follows a link
    there: a store holding one before a derivation is refused, so a planted or stale temporary is
    never written through (partner-rows §6.2)."""
    store = unpartnered(tmp_path / "store")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (store / "zarr.0123456789abcdef0123456789abcdef.partial").symlink_to(outside)
    with pytest.raises(InputError, match=r"zarr\.[0-9a-f]+\.partial is a temporary"):
        derive_partners(store, t_partner=T_PARTNER)
    assert outside.read_text() == "{}", "the file the temporary names is untouched"
    assert not (store / "partners").exists(), "nothing was derived"


# ---- item 4: a residue whose own metadata is unreadable is a rejection, not a crash -----------


def test_a_rerun_rebuilds_an_unclaimed_component_that_has_no_count(tmp_path: Path) -> None:
    """A chromosome group with no `entries` cannot be counted, so the residue cannot be claimed:
    the rules reject it and `_settle` derives it again, rather than the run crashing before the
    rules are ever asked (partner-rows §6.2, §10)."""
    store = unpartnered(tmp_path / "store")
    derive_partners(store, t_partner=T_PARTNER)
    drop_claim(store)
    group = zarr.open_group(str(store / "partners" / "21"), mode="r+")
    del group.attrs["entries"]
    made = derive_partners(store, t_partner=T_PARTNER)
    assert made is not None
    assert_the_builds_bytes(store)


# ------------------------------------------------------------------

# The Far Pairs a store written before ADR 0093 derives from its Proxy Index (ogld#31; ld-store
# §5, §10): `far/<chrom>/` holds its pairs more than near_bp and at most far_bp apart whose code
# reaches the far code floor, once each, in the earlier variant's row.

_Pairs = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]


def far_provenance(store: Path) -> dict[str, object]:
    found: dict[str, object] = json.loads((store / "zarr.json").read_text())["attributes"][
        "ld_store"
    ]
    return found


def chromosomes(store: Path) -> list[tuple[str, int, int]]:
    ranges = zarr.open_group(store / "variants", mode="r").attrs["chromosomes"]
    return [(c["name"], c["row_start"], c["row_stop"]) for c in ranges]


def rows_of(store: Path, kind: str, chrom: str) -> _Pairs:
    """`kind/<chrom>/`'s entries as (row, partner, code), local rows, in stored order."""
    group = zarr.open_group(store / kind / chrom, mode="r")
    indptr = np.asarray(group["indptr"][:]).astype(np.int64)
    owner = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    partner = np.asarray(group["partner"][:]).astype(np.int64)
    return owner, partner, np.asarray(group["r"][:]).astype(np.int64)


def write_a_proxy_index(store: Path) -> None:
    """Give `store` the Proxy Index a store written before opengwas/ogld#72 held, rebuilt from its
    own Near Band and Far Pairs: every pair within far_bp at the far code floor, both ways,
    ascending by (row, partner). No store this package writes has one; it is the input
    `derive_far_pairs` migrates, which `without_far_pairs` below hands it."""
    floor = int(str(far_provenance(store)["far_code_floor"]))
    far_bp = int(str(far_provenance(store)["far_bp"]))
    encoding = REncoding.of(far_provenance(store)["encoding"])
    root = zarr.open_group(store, mode="r+")
    for chrom, start, stop in chromosomes(store):
        rows = stop - start
        position = np.asarray(root["variants/position"][start:stop], dtype=np.int64)
        indptr = np.asarray(root[f"near/{chrom}/indptr"][:], dtype=np.int64)
        codes = np.asarray(root[f"near/{chrom}/r"][:])
        at = np.flatnonzero(np.abs(codes.astype(np.int64)) >= floor)
        lo, hi = near_pair_of(indptr, at)
        owner = [lo.astype(np.int64)]
        partner = [hi.astype(np.int64)]
        keeper = [codes[at].astype(np.int64)]
        far_owner, far_partner, far_code = rows_of(store, "far", chrom)
        owner += [far_owner, far_partner]
        partner += [far_partner, far_owner]
        keeper += [far_code, far_code]
        owner_a = np.concatenate(owner)
        partner_a = np.concatenate(partner)
        code_a = np.concatenate(keeper)
        assert np.abs(position[partner_a] - position[owner_a]).max() <= far_bp, (
            "every index entry is within far_bp"
        )
        order = np.lexsort((partner_a, owner_a))
        counts = np.bincount(owner_a, minlength=rows)
        group = root.create_group(f"index/{chrom}")
        layout.put_numbers(group, "indptr", np.concatenate([[0], np.cumsum(counts)]), -1)
        layout.put_numbers(group, "partner", partner_a[order].astype(np.int32), -1)
        codes_of = code_a[order].astype(encoding.dtype)
        layout.new_r_array(group, "r", len(order), layout.SIDE, encoding)[:] = codes_of


# ------------------------------------------------------------------ stores written before them


def files(store: Path, under: str = "") -> dict[str, bytes]:
    """Every file of `store` under `under`, by path, with its bytes."""
    root = store / under
    return {str(p.relative_to(store)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def without_far_pairs(to: Path) -> Path:
    """A copy of the Test Store as a store written before ADR 0093 holds it: its Proxy Index,
    which no store this code writes has, and no far/."""
    copy = copy_store(to)
    write_a_proxy_index(copy)
    shutil.rmtree(copy / "far")
    return copy


def test_a_lost_index_chunk_is_refused_never_read_as_no_far_pair(tmp_path: Path) -> None:
    # A lost chunk reads as the fill value, partner −1, which is no pair above its row: read as
    # data, it would silently drop the Far Pairs it held.
    copy = without_far_pairs(tmp_path / "store")
    shutil.rmtree(copy / "index" / "22" / "partner" / "c")
    with pytest.raises(ValueError, match=r"index/22/partner read .* fill value -1"):
        load_script("derive_far_pairs").derive(copy)
