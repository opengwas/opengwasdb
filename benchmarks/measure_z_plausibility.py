"""Measure the stored-z audit's threshold: the share of an Analysis's rows at 5e-8 (#510).

`associations.z_plausible` flags a genome-wide Analysis with more than 30% of its
observed associations at 5e-8 (ADR 0069, Decision 2). This script holds the two
measurements that bound that threshold, and the summary the spec, the ADR and the
rule cite:

- ``signals``: each source's first ``--max-rows`` rows read through the resolver
  (`resolve_analysis`, as `resolve-analyses` does), recording ADR 0069's statistics
  (median |Δ|, the refusing rule) and the share of the admitted rows whose |beta/se|
  clears 5e-8. The sources are a TSV of ``analysis_id, source_file,
  stored_effect_scale, group``: the eleven mis-scaled Analyses of OGS-00032 and
  OGS-00033 (``named``), ADR 0069's GCST002047, six height scans with the most 5e-8
  hits, and 100 random sources each of OGS-00006 and OGS-00011.
- ``survey``: the rule itself (`validate_store(rules=[RULE])`) over every published
  Store, recording each component's per-Analysis counts -- observed, and at 5e-8 --
  rather than only its findings, so the margin is visible.
- ``summarise``: both JSONL files reduced to the numbers cited: per signals group,
  the share at 5e-8 and how many ADR 0069 refused; per Store, each Analysis's counts
  summed over a Hybrid's components (as the rule sums them), which it flags, and the
  largest share of an Analysis it does not.

A survey record written by the rule before its last revision holds four counts per
Analysis (observed, above |z| 3, at 5e-8); `summarise` reads the first and the last,
which are the rule's two today.

Processes: ``survey`` runs `validate_store` with ``--n-workers`` workers; the others
run in one process.

Usage:

    pixi run -e dev python benchmarks/measure_z_plausibility.py signals \\
        --sources sources.tsv --max-rows 500000 --out signals.jsonl
    pixi run -e dev python benchmarks/measure_z_plausibility.py survey \\
        --n-workers 12 --out survey.jsonl /data/opengwasdb/stores/OGS-*/store.opengwasdb
    pixi run -e dev python benchmarks/measure_z_plausibility.py summarise \\
        --signals signals.jsonl --survey survey.jsonl \\
        --out docs/benchmark-output/opengwasdb_510_z_plausibility.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


# ── signals ──────────────────────────────────────────────────────────────────


def signals(sources: Path, max_rows: int, out: Path) -> None:
    """One JSON line per source: ADR 0069's statistics and the share at 5e-8."""
    sys.path.insert(0, str(REPO / "tests"))
    from test_resolve import _alid, _panel_frequencies, _write_panel  # a 200-variant panel

    from opengwasdb.build import effect_consistency
    from opengwasdb.build.resolve import AnalysisRequest, ScanLimit, resolve_analysis
    from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale
    from opengwasdb.model.p_value_test import PValueTest
    from opengwasdb.readers.registry import resolve_reader
    from opengwasdb.store_reader.stats import z_critical

    genome_wide = z_critical(5e-8)
    captured: list[tuple[np.ndarray, np.ndarray]] = []
    admit = effect_consistency.ConsistencySample.admit

    def capture(self: Any, chunk: Any) -> Any:
        captured.append((chunk.beta.copy(), chunk.se.copy()))
        return admit(self, chunk)

    effect_consistency.ConsistencySample.admit = capture
    panel = _write_panel(
        Path(tempfile.mkdtemp()), [_alid(i) for i in range(200)], _panel_frequencies()
    )
    with sources.open() as rows, out.open("a") as sink:
        for line in rows:
            analysis_id, source, scale_text, group = line.rstrip("\n").split("\t")
            scale = StoredEffectScale(scale_text)
            captured.clear()
            record: dict[str, Any] = {
                "analysis_id": analysis_id, "group": group,
                "stored_effect_scale": scale_text, "source_file": source,
            }
            try:
                request = AnalysisRequest(
                    analysis_id=analysis_id, source_file=source, sample_size=None,
                    original_sd_method=OriginalSdMethod.BINARY_TRAIT
                    if scale is StoredEffectScale.LOG_OR else OriginalSdMethod.UNAVAILABLE,
                    stored_effect_scale=scale, p_value_test=PValueTest.WALD_1DF,
                )
                reader = resolve_reader("opengwasdb.gwas-ssf", source, scale)
                resolved = resolve_analysis(
                    request, reader=reader, reference=panel,
                    scan_limit=ScanLimit(max_rows=max_rows),
                )
                found = resolved.diagnostics.effect_consistency
                beta = np.concatenate([b for b, _ in captured]) if captured else np.empty(0)
                se = np.concatenate([s for _, s in captured]) if captured else np.empty(0)
                usable = np.isfinite(beta) & np.isfinite(se) & (se > 0)
                z = np.abs(beta[usable] / se[usable])
                record |= {
                    "rows_read": resolved.diagnostics.rows_read, "n_z": int(z.size),
                    "refused_by": None if found is None else found.refused_by,
                    "median_abs_delta": None if found is None else found.median_abs_delta,
                    "share_5e8": float(np.mean(z >= genome_wide)) if z.size else None,
                    "error": resolved.error,
                }
            except Exception as exc:  # recorded, not hidden
                record["exception"] = f"{type(exc).__name__}: {exc}"
            sink.write(json.dumps(record) + "\n")
            sink.flush()


# ── survey ───────────────────────────────────────────────────────────────────


def survey(stores: list[str], n_workers: int, out: Path) -> None:
    """One JSON line per Store: the rule's findings and every component's counts."""
    from opengwasdb.validation.rules import z_plausibility
    from opengwasdb.validation.validate import validate_store

    captured: list[dict[str, Any]] = []
    (rule,) = z_plausibility.RULES
    judge = rule.judge

    def record(target: Any, counts: np.ndarray) -> Any:
        c = np.asarray(counts).reshape(2, -1)
        ids = z_plausibility._analysis_ids(target)
        captured.append({"target": target.label, "per_analysis": [
            [ids.get(i, str(i)), int(c[0, i]), int(c[1, i])] for i in range(c.shape[1])
        ]})
        return judge(target, counts)

    # The registered rule is the one validate runs, so its judge is wrapped in place.
    object.__setattr__(rule, "judge", record)
    with out.open("a") as sink:
        for store in stores:
            captured.clear()
            started = time.monotonic()
            try:
                result = validate_store(store, rules=[z_plausibility.RULE], n_workers=n_workers)
                line = {
                    "store": store, "seconds": round(time.monotonic() - started, 1),
                    "findings": [
                        {"severity": f.severity.value, "message": f.message, "target": f.target}
                        for f in result.findings if f.rule == z_plausibility.RULE
                    ],
                    "counts": list(captured),
                }
            except Exception as exc:  # recorded, not hidden
                line = {"store": store, "exception": f"{type(exc).__name__}: {exc}"}
            sink.write(json.dumps(line) + "\n")
            sink.flush()


# ── summarise ────────────────────────────────────────────────────────────────

#: The rule's bound and floor, restated so the summary is read off the counts alone.
MAX_SHARE, MIN_OBSERVED = 0.3, 1_000


def _spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": min(values), "median": float(np.median(values)), "max": max(values),
    }


def _signals_summary(path: Path) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text().splitlines():
        record = json.loads(line)
        by_group[record["group"]].append(record)
    groups = {
        group: {
            "n": len(rows),
            "n_measured": sum(r.get("share_5e8") is not None for r in rows),
            "n_refused_adr_0069": sum(r.get("refused_by") is not None for r in rows),
            "share_5e8": _spread([r["share_5e8"] for r in rows if r.get("share_5e8") is not None]),
        }
        for group, rows in sorted(by_group.items())
    }
    wrong = [r for g in ("named", "ogs00005_adr0069") for r in by_group.get(g, [])]
    sound = [r for g, rows in by_group.items() if g not in ("named", "ogs00005_adr0069")
             for r in rows if r.get("share_5e8") is not None]
    top = max(sound, key=lambda r: r["share_5e8"])
    return {
        "groups": groups,
        "mis_scaled": {"n": len(wrong), "min_share_5e8": min(r["share_5e8"] for r in wrong)},
        "sound": {"n": len(sound), "max_share_5e8": top["share_5e8"],
                  "max_analysis": top["analysis_id"]},
    }


def _store_name(store: str) -> str:
    return store.split("/stores/", 1)[-1]


def _survey_summary(path: Path) -> dict[str, Any]:
    stores: dict[str, Any] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = _store_name(record["store"])
        if "exception" in record:
            stores[name] = {"exception": record["exception"]}
            continue
        summed: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for component in record["counts"]:
            for row in component["per_analysis"]:
                summed[row[0]][0] += row[1]
                summed[row[0]][1] += row[-1]
        judged = {a: (o, g) for a, (o, g) in summed.items() if o >= MIN_OBSERVED}
        flagged = sorted(a for a, (o, g) in judged.items() if g / o > MAX_SHARE)
        sound = [(g / o, a) for a, (o, g) in judged.items() if a not in flagged]
        share, analysis = max(sound) if sound else (0.0, "")
        stores[name] = {
            "components": len(record["counts"]), "judged": len(judged), "flagged": flagged,
            "max_sound_share_5e8": round(share, 6), "max_sound_analysis": analysis,
        }
    current = {k: v for k, v in stores.items() if "/replaced/" not in k and "exception" not in v}
    top = max(current.items(), key=lambda kv: kv[1]["max_sound_share_5e8"])
    return {
        "stores": stores,
        "published": {
            "flagged": sorted(a for v in current.values() for a in v["flagged"]),
            "max_sound_share_5e8": top[1]["max_sound_share_5e8"],
            "max_sound_analysis": top[1]["max_sound_analysis"], "max_sound_store": top[0],
        },
    }


def summarise(signals_path: Path, survey_path: Path, out: Path) -> None:
    summary = {
        "issue": 510,
        "commit": _commit(),
        "rule": {"max_share_5e8": MAX_SHARE, "min_observed": MIN_OBSERVED},
        "signals": _signals_summary(signals_path),
        "survey": _survey_summary(survey_path),
    }
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"signals": summary["signals"]["mis_scaled"] | summary["signals"]["sound"],
                      "published": summary["survey"]["published"]}, indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("signals")
    s.add_argument("--sources", type=Path, required=True)
    s.add_argument("--max-rows", type=int, default=500_000)
    s.add_argument("--out", type=Path, required=True)
    v = commands.add_parser("survey")
    v.add_argument("--n-workers", type=int, default=12)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("stores", nargs="+")
    m = commands.add_parser("summarise")
    m.add_argument("--signals", type=Path, required=True)
    m.add_argument("--survey", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "signals":
        signals(args.sources, args.max_rows, args.out)
    elif args.command == "survey":
        survey(args.stores, args.n_workers, args.out)
    else:
        summarise(args.signals, args.survey, args.out)


if __name__ == "__main__":
    main()
