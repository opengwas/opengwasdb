"""The Store Reader contract: the committed bundles answer as `expected/` says (#474, #576).

Reads only the committed releases, through the Store Reader alone (`contract_reader`),
and builds nothing, so it runs wherever the Store Reader does: ogquery runs it on Linux,
macOS and Windows. It imports nothing from opengwasdb's test helpers. Two bundles: the
0.3.0 one, and the 0.4.0 one in `0.4.0/` (`contract_reader.BUNDLES`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from contract_reader import (
    BUNDLE,
    BUNDLES,
    RELEASES,
    CpraNormalFormMismatch,
    answers,
    differences,
    disagreements,
    expected,
    mismatches,
    open_query,
    open_store_release,
    readable_differences,
    release_names,
    require_joinable,
    version,
)

NAMES = release_names()
#: The 0.4.0 bundle's directory and its releases (#576).
CPRA = BUNDLES["0.4.0"]
CPRA_NAMES = release_names(CPRA)
#: Every release of every bundle, by its bundle's format.
EVERY = [
    pytest.param(bundle, name, id=f"{fmt}/{name}")
    for fmt, bundle in BUNDLES.items()
    for name in release_names(bundle)
]
EACH_BUNDLE = pytest.mark.parametrize("bundle", list(BUNDLES.values()), ids=list(BUNDLES))

#: What importing and asking the Store Reader every question must not load.
HEAVY = ("pandas", "scipy", "pysam", "sqlite3", "threadpoolctl")


@EACH_BUNDLE
def test_the_bundle_holds_every_layout_in_both_completion_states(bundle: Path):
    names = release_names(bundle)
    layouts = {
        (m["primary_layout"], m["completion_state"])
        for m in (_manifest(bundle / "releases" / name) for name in names)
    }
    assert layouts == {
        (layout, state)
        for layout in ("dense", "ragged", "hybrid")
        for state in ("observed_only", "reference_completed")
    }
    assert sorted(p.stem for p in (bundle / "expected").glob("*.json")) == names


@pytest.mark.parametrize("fmt", list(BUNDLES))
def test_version_names_the_format_every_release_and_answer_is(fmt: str):
    bundle = BUNDLES[fmt]
    stamped = version(bundle)
    assert set(stamped) == {"bundle", "format_version"}
    assert stamped["format_version"] == fmt
    for name in release_names(bundle):
        for manifest in sorted((bundle / "releases" / name).rglob("manifest.json")):
            assert _stamp(manifest) == stamped["format_version"], manifest
        want = expected(name, bundle)
        assert want["format_version"] == stamped["format_version"], name
        assert want["bundle_version"] == stamped["bundle"], name
        assert want["release"] == name


@EACH_BUNDLE
def test_the_readme_names_every_release_and_no_other(bundle: Path):
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    named = re.findall(r"^\| `([a-z_]+)` \| (?:Dense|Ragged|Hybrid),", readme, flags=re.M)
    assert sorted(named) == release_names(bundle)
    assert len(set(named)) == len(named), "a release is named twice"


@pytest.mark.parametrize(("bundle", "name"), EVERY)
def test_every_release_answers_as_expected(bundle: Path, name: str):
    assert mismatches(bundle / "releases" / name, expected(name, bundle)) == []


#: The values the libm derives (`query_digests.VALUES`), compared to a few ulps across machines.
LIBM_VALUES = ("pval", "log10_p")


def _nudged(answers: dict, change) -> tuple[dict, dict[str, int]]:
    """A copy of `answers` with every finite, non-zero `pval` and `log10_p` -- carried as
    values in `digests`, or a field of a readable row -- passed through `change(value, i)`;
    and how many of each it changed."""
    changed = dict.fromkeys(LIBM_VALUES, 0)

    def walk(node, key=None):
        if isinstance(node, dict):
            return {k: walk(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, key) for v in node]
        if key in changed and isinstance(node, float) and node:
            changed[key] += 1
            return change(node, changed[key])
        return node

    copy = json.loads(json.dumps(answers))
    for kind in LIBM_VALUES:
        copy["digests"][kind] = {
            shape: walk(values, kind) for shape, values in copy["digests"][kind].items()
        }
    copy["readable"] = walk(copy["readable"])
    return copy, changed


def _ulps(value: float, i: int) -> float:
    """`value` moved one or two ulps, up or down, by `i`."""
    toward = np.inf if i % 2 else -np.inf
    for _ in range(1 + i % 3 // 2):
        value = float(np.nextafter(value, toward))
    return value


def test_libm_values_are_compared_to_a_few_ulps_across_machines_and_exactly_within_one():
    """The libm differs between C libraries in the last ulp, so the contract, which reads on
    one machine what another wrote, takes `pval` and `log10_p` within `CROSS_MACHINE_RTOL`;
    the rewrite's proof, which reads both sides in one build, stays exact (`differences`)."""
    want = expected("dense_observed")
    found = answers(RELEASES / "dense_observed")
    nudged, changed = _nudged(want, _ulps)
    empty = dict.fromkeys(LIBM_VALUES, {})
    readable = _nudged({"digests": empty, "readable": want["readable"]}, _ulps)[1]
    assert changed["pval"] > 1000 and changed["log10_p"] > 100, changed
    assert readable["pval"] > 100, readable
    assert disagreements(found, want) == []
    assert disagreements(found, nudged) == []
    exact = differences(nudged["digests"], found["digests"])
    assert {d.split("/")[0] for d in exact} == set(LIBM_VALUES), exact[:3]
    assert readable_differences(nudged["readable"], found["readable"])
    far, _ = _nudged(want, lambda p, i: p * (1 + 1e-9))
    assert {d.split("/")[0] for d in disagreements(found, far)} == {*LIBM_VALUES, "readable"}
    assert differences(far["digests"], found["digests"])
    far_log10_p = {**want, "digests": {**want["digests"], "log10_p": far["digests"]["log10_p"]}}
    assert {d.split("/")[0] for d in disagreements(found, far_log10_p)} == {"log10_p"}


def test_the_0_3_0_bundle_holds_every_state_it_claims():
    """Asserted of the expected answers, so the contract cannot pass by asking nothing."""
    every = {name: expected(name) for name in NAMES}
    readable = {name: e["readable"] for name, e in every.items()}
    long = {
        len(row["alid"].encode())
        for r in readable.values()
        for row in r["variants_table"]["probed"]
    }
    assert {23, 24, 25, 32, 33} <= long and max(long) > 100, sorted(long)
    site = readable["dense_ranges"]["variant_reads"]["variants_in_range/shared"]["head"]
    assert [row["rsid"] for row in site] == ["rs5000", "rs5000"], "a multi-allelic rsID"
    refused = {
        a["error"]: a["fields"]
        for r in readable.values()
        for section in ("refusals", "shapes")
        for a in r[section].values()
        if "error" in a
    }
    assert set(refused) == {
        "UnknownAnalysisError", "UnstoredThresholdError", "UnsupportedChromosome",
    }
    # A port compares a refusal's type and its named fields, never its message (README).
    assert refused["UnknownAnalysisError"] == {"analysis_id": "absent"}
    assert refused["UnsupportedChromosome"] == {"chromosome": "27"}
    assert set(refused["UnstoredThresholdError"]) == {"threshold", "stored"}
    for name in NAMES:
        unknown = {k: a for k, a in readable[name]["refusals"].items() if "unknown" in k}
        assert {a["error"] for a in unknown.values()} == {"UnknownAnalysisError"}, name
        assert len(unknown) == 3, (name, sorted(unknown))
    infinite = [
        row
        for shape in readable["dense_ranges"]["shapes"].values()
        for row in shape.get("head", [])
        if row["se"] == "Infinity"
    ]
    assert infinite and all(r["pval"] == r["beta"] == "NaN" for r in infinite)
    assert all(every[n]["digests"]["indexed_subsets"] for n in NAMES if n.endswith(
        ("observed", "completed")) and not n.startswith("ragged"))
    offsetless = sorted(
        tier.relative_to(RELEASES).as_posix()
        for tier in RELEASES.glob("**/top_hits/p_*")
        if not (tier / "analysis_offsets").is_dir()
    )
    assert len(offsetless) == 4, offsetless  # a Hybrid's two components
    for name in NAMES:
        answered = [s for s, a in readable[name]["shapes"].items() if a.get("rows")]
        assert len(answered) > 10, (name, len(answered))


#: What the 0.4.0 bundle's inputs name (`0.4.0/README.md`, "What each state is"): each
#: merged rsid and the current rsid it answers, the CPRA dbSNP gives two rsids and the two,
#: the multi-allelic rsid, and the deletion.
CPRA_ALIASES = {"rs90001": "rs10030", "rs90002": "rs10177", "rs90003": "rs10177"}
CPRA_DISPUTE = ("1:1009010:G:A", "rs30001", "rs30002")
CPRA_MULTI_ALLELIC = "rs5000"
CPRA_DELETION = "1:1090591:CATG:C"
#: A deletion of one base fewer at the same anchor, which no release holds, and the held
#: deletion spelt with a shared trailing base, which the normal form trims.
CPRA_ABSENT_INDEL = "1:1090591:CAT:C"
CPRA_UNTRIMMED = "1:1090591:CATGG:CG"
#: The Hybrid releases' Overflow-only Analysis.
CPRA_OVERFLOW_ONLY = "d"


def _tiers_without_offsets(bundle: Path) -> list[str]:
    return sorted(
        tier.relative_to(bundle / "releases").as_posix()
        for tier in (bundle / "releases").glob("**/top_hits/p_*")
        if not (tier / "analysis_offsets").is_dir()
    )


def test_the_0_4_0_bundle_holds_every_state_it_claims():
    """Asserted of the expected answers, so the contract cannot pass by asking nothing: in
    every release, long CPRAs at each probed length, the multi-allelic rsid on two rows of
    one position, every range question posed, every refusal; an Indexed Variant Subset and
    an interior Rho on each Dense and Hybrid release, and on each Hybrid one an
    Overflow-only Analysis whose Rho is refused by name. No legacy state."""
    every = {name: expected(name, CPRA) for name in CPRA_NAMES}
    assert len(CPRA_NAMES) == 6, CPRA_NAMES
    for name, want in every.items():
        readable = want["readable"]
        long = {len(row["cpra"].encode()) for row in readable["variants_table"]["probed"]}
        assert {23, 24, 25, 32, 33} <= long and max(long) > 100, (name, sorted(long))
        site = readable["variant_reads"]["variants_in_range/shared"]["head"]
        assert [row["rsid"] for row in site] == [CPRA_MULTI_ALLELIC] * 2, (name, site)
        assert want["digests"]["unposed_range_questions"] == [], name
        refused = {
            a["error"]
            for section in ("refusals", "shapes")
            for a in readable[section].values()
            if "error" in a
        }
        dense = not name.startswith("ragged")
        assert refused == {"UnknownAnalysisError", "UnsupportedChromosome"} | (
            {"UnstoredThresholdError"} if dense else set()), (name, refused)
        assert bool(want["digests"]["indexed_subsets"]) == dense, name
        rho = readable["rho"]
        if not dense:
            assert not rho, name
            continue
        pairs = [v for row in rho["rho_matrix"]["rho"]["values"] for v in row]
        assert any(isinstance(v, float) and abs(v) < 0.99 for v in pairs), (name, pairs)
        overflow = {a["fields"]["analysis_id"] for a in rho.values()
                    if a.get("error") == "OverflowOnlyAnalysisError"}
        assert overflow == ({CPRA_OVERFLOW_ONLY} if name.startswith("hybrid") else set()), name
    assert _tiers_without_offsets(CPRA) == []
    assert not any(
        row["se"] == "Infinity"
        for want in every.values()
        for shape in want["readable"]["shapes"].values()
        for row in shape.get("head", [])
    )


def _statuses(readable: dict) -> set[str]:
    return {
        status
        for section in ("shapes", "alid_probes", "misses", "range_probes", "indexed_subsets")
        for answer in readable[section].values()
        for status in answer.get("by_status", {})
    }


@EACH_BUNDLE
def test_the_readable_rows_reach_every_status_a_release_holds(bundle: Path):
    """A port checks imputed and missing rows from `by_status`, without the digests: each
    Reference-Completed release spells out an imputed row, and the Ragged one, whose CSR
    stores a row where imputation failed, a missing row (spec §19)."""
    for name in release_names(bundle):
        statuses = _statuses(expected(name, bundle)["readable"])
        want = {"observed"} | ({"imputed"} if name.endswith("_completed") else set())
        want |= {"missing"} if name == "ragged_completed" else set()
        assert statuses == want, (name, statuses)


@pytest.mark.parametrize("name", ["hybrid_completed"])
def test_each_digest_release_holds_its_planted_rows(name: str):
    """Read through the Store Reader's Variant Axis: `source_alid` in states 0, 1 and 2
    (ADR 0105 §8), rows with no rsID, and a cell naming two rsIDs."""
    with open_query(RELEASES / name) as q:
        rows = list(q.variants_table().values())
    states = {
        0 if row["source_alid"] is None else 1 if row["source_alid"] == row["alid"] else 2
        for row in rows
    }
    assert states == {0, 1, 2}
    rsids = [row["rsid"] for row in rows]
    assert rsids.count(None) == 2 and rsids.count("rs77;rs78") == 1, rsids[:4]


def _source_state(row: dict) -> int:
    """A row's `source_cpra` state (spec §4.0): 0 none, 1 its own CPRA, 2 another locus."""
    return 0 if row["source_cpra"] is None else 1 if row["source_cpra"] == row["cpra"] else 2


@pytest.mark.parametrize("name", CPRA_NAMES)
def test_each_0_4_0_release_holds_its_inputs_states(name: str):
    """Read through the Store Reader's Variant Axis: `source_cpra` in states 1 and 2, and
    0 where a row has no source (a completion's panel rows; the Hybrid's Variant Reference
    rows no Analysis observed); rows with no rsid; the multi-allelic rsid on two rows; and
    the dispute's CPRA named by its lower rsid, the other naming nothing."""
    with open_query(CPRA / "releases" / name) as q:
        rows = list(q.variants_table().values())
    states = {_source_state(row) for row in rows}
    held = name.endswith("_completed") or name == "hybrid_observed"
    assert states == ({0, 1, 2} if held else {1, 2}), (name, states)
    rsids = [row["rsid"] for row in rows]
    assert None in rsids and rsids.count(CPRA_MULTI_ALLELIC) == 2, name
    cpra, lower, other = CPRA_DISPUTE
    assert [row["rsid"] for row in rows if row["cpra"] == cpra] == [lower], name
    assert other not in rsids, name
    assert not set(CPRA_ALIASES) & set(rsids), "a merged rsid names a row"


@pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
def test_a_0_4_0_release_joins_only_a_release_of_its_normal_form():
    """Every 0.4.0 release records one CPRA normal form -- REF/ALT, signed for ALT,
    left-aligned against one Byte Genome -- so any two join; a 0.3.0 release's keys are
    sorted alleles signed for A1, and a join of it with a 0.4.0 release is refused, since
    on the key string an SNV whose REF sorts first would match and be mis-signed (spec
    §21.2). There is no override."""
    releases = [open_store_release(CPRA / "releases" / name) for name in CPRA_NAMES]
    forms = {release.cpra_normal_form for release in releases}
    assert len(forms) == 1, forms
    [form] = forms
    assert (form.alleles, form.signed_for, form.indels) == ("ref_alt", "alt", "left_aligned")
    assert form.sequence is not None and form.sequence.assembly == "GRCh38"
    for other in releases[1:]:
        require_joinable(releases[0], other)
    legacy = open_store_release(BUNDLE / "releases" / "dense_observed")
    for release in releases:
        with pytest.raises(CpraNormalFormMismatch, match="there is no override"):
            require_joinable(release, legacy)


@pytest.mark.parametrize("name", CPRA_NAMES)
def test_a_merged_rsid_answers_as_its_current_rsid(name: str):
    """Each merged rsid finds exactly its current rsid's rows, and says so: one `RsidAlias`
    naming the rsid asked and the current one, which a row carries (spec §4.0). `ogquery.
    digests` does not ask a merged rsid yet, so `expected/` holds no such answer."""
    release_id = _manifest(CPRA / "releases" / name)["release_id"]
    with open_query(CPRA / "releases" / name) as q:
        for merged, current in CPRA_ALIASES.items():
            asked, named = q.phewas(merged), q.phewas(current)
            assert named.count > 0 and named.aliases == (), (name, current)
            assert asked.count == named.count, (name, merged)
            for array in ("variant_index", "analysis_index", "z", "se"):
                assert np.array_equal(asked[array], named[array], equal_nan=True), (name, array)
            [alias] = asked.aliases
            assert (alias.identifier, alias.rsid, alias.release_id) == (merged, current, release_id)


@pytest.mark.parametrize("name", CPRA_NAMES)
def test_a_miss_says_why(name: str):
    """No miss is bare (spec §4.0): an SNV asked with its alleles swapped names the row it
    meant, an absent indel and an rsid no release names (or the dispute's dropped one) say
    which they are, an absent SNV whose swap is absent too is no row and no diagnostic, and
    a CPRA the normal form would trim is refused, naming both spellings."""
    release_id = _manifest(CPRA / "releases" / name)["release_id"]
    with open_query(CPRA / "releases" / name) as q:
        current = CPRA_ALIASES["rs90001"]
        held = next(r for r in q.variants_table().values() if r["rsid"] == current)
        row = next(iter(q.variants([held["cpra"]])))
        swapped = f"{held['chromosome']}:{held['position']}:{held['alt']}:{held['ref']}"
        found = q.lookup([swapped, CPRA_ABSENT_INDEL, "rs999999999", CPRA_DISPUTE[2], "1:1:A:C"],
                         [r["analysis_id"] for r in q.analyses_table().values()])
        assert found.count == 0, name
        assert [(m.identifier, m.reason, m.cpra, m.variant_index) for m in found.misses] == [
            (swapped, "swapped_alleles", held["cpra"], row),
            (CPRA_ABSENT_INDEL, "indel_absent", None, None),
            ("rs999999999", "rsid_absent", None, None),
            (CPRA_DISPUTE[2], "rsid_absent", None, None),
        ], name
        assert {m.release_id for m in found.misses} == {release_id}
        with pytest.raises(Exception) as refused:
            q.phewas(CPRA_UNTRIMMED)
        assert type(refused.value).__name__ == "NotNormalCpra", refused.value
        assert (refused.value.identifier, refused.value.trimmed) == (
            CPRA_UNTRIMMED, CPRA_DELETION)


#: A sidecar file a byte of which the contract must notice changed: an ALID's text, and
#: from 0.4.0 a CPRA's.
CORRUPTED = [
    pytest.param(BUNDLE, "variant_alid_utf8.npy", id="0.3.0"),
    pytest.param(CPRA, "variant_cpra_utf8.npy", id="0.4.0"),
]


@pytest.mark.parametrize(("bundle", "sidecar"), CORRUPTED)
def test_one_corrupted_sidecar_byte_fails_the_contract(
    tmp_path: Path, bundle: Path, sidecar: str
):
    release = Path(shutil.copytree(
        bundle / "releases" / "dense_observed", tmp_path / "dense_observed"))
    path = release / sidecar
    values = np.load(path)
    assert values.size, f"{sidecar} holds nothing to corrupt"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01  # the last byte is the last value's, never the header's
    path.write_bytes(bytes(data))
    assert not np.array_equal(np.load(path), values), "the flip changed no value"
    try:
        found = mismatches(release, expected("dense_observed", bundle))
    except Exception as refused:  # a reader that refuses the release notices too
        found = [f"{type(refused).__name__}: {refused}"]
    assert found, f"one byte of {sidecar} changed and the contract still passed"


def test_asking_every_question_loads_no_heavy_dependency():
    """Every adapter asked every question in a fresh interpreter: none of `HEAVY` loads."""
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(BUNDLE)!r})\n"
        "from pathlib import Path\n"
        "from contract_reader import BUNDLES, answers\n"
        "for bundle in BUNDLES.values():\n"
        "    for name in ('dense_observed', 'ragged_completed', 'hybrid_completed'):\n"
        "        answers(bundle / 'releases' / name)\n"
        f"print(json.dumps([m for m in {HEAVY!r} if m in sys.modules]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=BUNDLE, capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


def _manifest(release: Path) -> dict:
    return json.loads((release / "manifest.json").read_text(encoding="utf-8"))


def _stamp(manifest: Path) -> str:
    return str(json.loads(manifest.read_text(encoding="utf-8"))["format_version"])
