# Working in this repository

Short by design — it loads into every session. The detail lives in
[CONTRIBUTING.md](./CONTRIBUTING.md); read it before making changes.

## The principle that shapes everything

**A wrong answer that looks like a right answer is the worst thing this project
can produce.** Nearly every defect found here has been silent: an empty query
result indistinguishable from "no association"; a hit count 27% low; a
completion step that blanked 49,967 rsids; a frequency column reported against
the wrong allele. None raised an error.

So: fail loudly rather than degrade quietly, never substitute a default for
missing data, and give every silent failure class a validation rule.

## Performance is the product

This package exists to make large GWAS summary data fast: **correct but slow
is a defect.** Parallel by default; read each plane once, in bands; vectorise;
measure a budget on the largest real Store. See
[CONTRIBUTING.md](./CONTRIBUTING.md#performance-is-the-product).

## Environment

`pixi` manages Python and bcftools. If it is not on PATH,
`export PATH="$HOME/.pixi/bin:$PATH"`. Tasks are in the `dev` feature:

```bash
pixi run -e dev test        # pytest — takes ~2 min, run it in the background
pixi run -e dev lint        # ruff
pixi run -e dev typecheck   # mypy
pixi run -e dev python …    # anything ad hoc; a bare `python` lacks the deps
pixi run -e report …        # Quarto + Jupyter, for .qmd benchmark documents
```

## Branches

`feature → main`. **Work on a feature branch; never commit to `main`
directly.** Every merge to `main` is a tagged release. **Merge
your own finished pull request** with `gh pr merge --auto --merge`, unless
an owner gate in [CONTRIBUTING.md, Merging](./CONTRIBUTING.md#merging) applies.

## Before you finish a change

- [ ] A `changelog.d/<slug>.<type>.md` fragment added — CI fails a PR that
      changes `opengwasdb/` without a readable one (`no-changelog` exempts).
      The type sets the bump: `breaking`/`added`/`changed` minor, else patch.
- [ ] `docs/store-format-compatibility.md` updated if `format_version` moved.
- [ ] No new ruff or mypy findings. Baselines are in `.baselines.json`
      (57 / 34); `pixi run -e dev python scripts/check_baselines.py`.
- [ ] A fix **extends the existing test for its class** (a case, not a
      file) and is **observed to fail** against the unfixed code. A test that
      cannot fail is worse than none; a repeat only costs CI.
- [ ] Fixtures asserted meaningful before anything is asserted about them.
- [ ] Spec, ADRs and benchmarks match the code. Benchmark numbers are re-run,
      never hand-edited.
- [ ] A data path: reads counted in a test, budget measured at real scale.

## Where the authority lives

| | |
|---|---|
| [CONTEXT.md](./CONTEXT.md) | domain glossary — **use its vocabulary** (Analysis, Store Release, Variant Index; not phenotype, not SNP) |
| [docs/spec/store-format.md](./docs/spec/store-format.md) | the store contract |
| [docs/adr/](./docs/adr/) | decisions and their consequences; supersede, never silently contradict |
| [CONTRIBUTING.md](./CONTRIBUTING.md) | standards, in full |
| [CHANGELOG.md](./CHANGELOG.md) | history up to `0.3.0`; later notes are the GitHub Releases |
| [docs/store-format-compatibility.md](./docs/store-format-compatibility.md) | the package ↔ `format_version` compatibility table |

The package version and a Store Release's `format_version` are different
things and move independently.

## Two things that catch people out

**Docs for this package live in a sibling repository.** `opengwasdb-stores`
holds the walkthrough, catalogue, release manifests and build generators, which
depend silently on this CLI and its manifest columns: changing either is a
documentation change in both repositories.

**Verify against real data where it exists.** Fixtures prove logic, not that
code survives real input: flipped alleles, missing columns, 3,000-fold frequency
differences, |z| of 137. Pilot Stores and LD panels are under `/data/opengwasdb/`
on IEU nodes. Put the numbers in the commit message.

## Quality gates (cleat)

`python3 quality/bin/gate.py` runs every gate; it also runs when you stop and
hands a failure back to you. Each failure names the file, the line and the fix.

Do not edit `quality.json`, anything under `quality/`, or the hooks to make a
gate pass, and do not run `--write-baseline`: the baselines record debt a
person accepted, and only a person loosens them, in a reviewed commit. The
gates only ever tighten; that is the point.

## Agent skills

**Issue tracker.** GitHub issues, here and in `opengwas/opengwasdb-stores`.
Status lives only on the [OpenGWASDB project board](https://github.com/orgs/opengwas/projects/1).
Its README holds the conventions: workstreams, milestones, epics, tickets as
sub-issues, and triage labels. Read it with
`gh project view 1 --owner opengwas --format json --jq .readme` and follow it.
Don't copy it here.

**Domain docs.** Single-context: [CONTEXT.md](./CONTEXT.md) and
[docs/adr/](./docs/adr/).
