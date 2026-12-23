# Contributing to OpenGWASDB

This describes how work moves through the repository and the standards code is
held to. It documents what the codebase already does, so a change that follows
it will look like the code around it.

`CONTEXT.md` holds the domain glossary and is the authority on vocabulary —
use its terms (Analysis, Store Release, Variant Index) in code, comments and
commit messages.

**Sign the Contributor License Agreement first.** OpenGWASDB is released under
GPL-3.0-only ([LICENSE](./LICENSE)), and the University of Bristol holds the
copyright. Every contribution from outside the University needs a signed
Harmony agreement; [CLA.md](./CLA.md) says which one and how to sign it. The CLA
bot asks on your first pull request into `main`, and a pull request is not
merged until it passes.

---

## No wrong answer that looks right

**A wrong answer that looks like a right answer is the worst outcome this
project can produce.**

Nearly every defect found in the codebase so far has been silent: a store that
returned an empty result indistinguishable from "no association"; a Top-Hit
Count that was 27% low; a completion step that blanked 49,967 rsids; a
frequency column reported against the wrong allele. None raised an error. Each
was found by someone looking, not by anything failing.

Three habits follow, and they are not negotiable:

1. **Fail loudly over degrading quietly.** If a build cannot do the right
   thing, it stops and says which Analysis and which variant. Clipping,
   substituting a default, or skipping a row are all ways of shipping a
   plausible lie.
2. **Absence and zero are different.** Missing data is `NaN`, `None`, or an
   explicit sentinel — never `0`, never `0.5`, never the reference panel's
   value standing in for a cohort's own.
3. **Every silent failure class earns a validation rule.** Fixing the bug is
   half the work; the other half is making it impossible for the same shape of
   bug to go unnoticed again.

---

## Performance is the product

OpenGWASDB exists to make large amounts of GWAS summary data fast to build,
check, complete and query. A pass that gives the right answer in 14 hours has
failed at the project's purpose, so performance is held to the same standard as
correctness: designed in from the first commit, tested, and measured on real
Stores, not tuned later.

The incident that made this a rule (21 Dec 2026): the splice proof for
OGS-00011, 3,317 Analyses, projected 14 h. It ran in one process while 31 of
32 workers sat idle; its planning re-read a 59 GB `z` plane about 26 times,
1.53 TB of reads for one decision; and a harness was about to derive the same
MAF floors again in every command. Every piece was correct and had passed
review, and each was tested only on Stores of ten Analyses.

### The rules

1. **Parallel by default.** A pass over a Store (build, completion, proof,
   validation, derivation) splits its rows or Analyses across the configured
   workers. A single-process pass over data that splits naturally needs a
   reason in its docstring. Use the builders' process pool
   (`build/ordered_pool.py`): forked workers are safe because zarr's pipeline
   keeps one worker (ADR 0056), and they share the parent's read-only arrays.
2. **One read per plane per pass.** Walk a plane once, in bands, and give each
   band to every consumer that needs it: floors, largest N, proofs, counts.
   Never re-read a plane per Analysis, per check or per command; derive a value
   once and record it where later steps read it (a manifest, a plan, a
   checkpoint).
3. **Vectorise.** Work on whole bands with numpy. A Python loop over cells,
   variants or Analyses, or an `np.*.at` scatter over billions of cells, is a
   defect at Store scale, whatever its speed on a fixture.
4. **Memory is bounded by the band, not the Store.** Hold a band, never a whole
   plane; a step that holds a Store's plane in memory will not run on the next
   larger Store.
5. **Reuse the owner.** Banded and parallel reads have owners (the Association
   Reader's windows, the completion's band pipeline). Extend the owner rather
   than writing a new loop beside it, so one optimisation reaches every caller.

### How it is checked

- **Reads are counted in tests.** A test for a data path asserts how many times
  each plane is read, on a small Store: a re-read shows as two reads on ten
  Analyses exactly as it does on 3,317. This costs seconds, and it is what
  catches the pattern before real data does.
- **Workers are exercised in tests.** A test runs the pass with more than one
  worker and checks that the work was split, not run once and copied.
- **A budget at real scale.** A ticket that touches a data path states its wall
  time and bytes read on the largest real Store it serves (OGS-00011 for
  Hybrids, at the time of writing), and the change reports the measurement,
  taken with `benchmarks/benchmark_store_comparison.py` where it covers the
  step. Small Stores prove logic; only the real Store proves speed. Measure
  once before merging, not every round.
- **Review.** A re-read, a single-process pass over splittable data, or a loop
  over cells is a Blocking finding, because it is cheap to fix while the code is
  fresh and expensive afterwards. A measured time within about twice its budget,
  in code that is already structured this way, is noted and followed up; it
  does not hold the merge.

Never offer a long run as the answer to slow code. Fix the pass.

---

## Branches and releases

```
feature branch  ->  main
```

- **`main`** is the released code, and **every pull request merged into it is
  a version.** `.github/workflows/release.yml` tags the merge `vX.Y.Z` and
  publishes a GitHub Release; nothing else is committed to `main` for a
  release.
- **Feature branches** come off `main` and merge back into it, one issue or
  one coherent change each. An orchestrated epic merges as one pull request,
  so an epic is one version.

(`dev` was the integration branch until the cutover in
opengwas/opengwasdb#333 merged it into `main`. Feature branches now target
`main`.)

**A release run reconciles, it does not just react.** GitHub keeps one pending
run per concurrency group and discards the rest, so three quick merges cannot
be trusted to produce three runs. Each run therefore publishes every
first-parent commit after the newest `v*` tag that has no tag yet, and any
tagged commit whose Release is missing and whose tag is newer than the newest
Release there is — never the whole tag history, so the cutover repairs its own
tag and not one for every version the project ever made. Oldest first.
Publication is two steps — push the tag, create the Release — and each is
skipped when it is already done, so a run that dies halfway is finished by the
next push or by re-running the workflow. A tag is never moved: if one exists on
another commit, the run stops and says so. A burst is a handful of merges; a run
that finds more than 20 owed stops instead of publishing them, because a whole
merged branch is not a burst — at the cutover the merge commit is tagged before
it is pushed.

**The remote is the truth, and each commit's notes are its own.** Tags are read
from the remote (`git ls-remote --tags`), so a push that never reached it does
not count as published and a retry finishes it, and a tag that names another
commit ends the run rather than being moved. A commit's fragments are read from
that commit's tree (`git show <commit>:<path>`), so a later edit cannot change
what an earlier Release said.

**Releases go to PyPI the same way (ADR 0083).** `release.yml` dispatches
`.github/workflows/publish.yml`, which also runs daily. Each run publishes
every tag from `PYPI_FIRST_RELEASE` (`scripts/pypi_release.py`) on whose two
files PyPI does not yet hold. While that constant is `None`, nothing goes to
PyPI. The verified archives are attached to the tag's GitHub Release before
they are uploaded, and a retry uploads those same bytes. A file PyPI holds
with other content stops the run; nothing published is ever replaced.
Recovery is re-running it: `gh workflow run publish.yml` finishes a failed or
partial upload, and `-f tag=vX.Y.Z` limits a run to one tag. A Release left
holding one of the two archives is the one case to fix by hand: delete that
asset, then re-run. A TestPyPI rehearsal is
`gh workflow run publish.yml -f index=testpypi -f tag=vX.Y.Z`.
The PyPI project is owned by `explodecomputer`; `t0mrg` is invited as its
second maintainer once the first upload has created it. On TestPyPI,
`explodecomputer` alone.

**A pull request adds a changelog fragment instead of editing
`CHANGELOG.md`.** `changelog.d/<slug>.<type>.md` holds what a user would
notice, and the fragments of the pull request that merges are that version's
release notes — so parallel pull requests never edit one shared section of the
file and never conflict. [`changelog.d/README.md`](changelog.d/README.md) says
what to write; a change with no user-visible effect carries the
**`no-changelog`** label on the pull request instead.

Before a merge, the documentation must describe the code being released —
see [Documentation](#documentation) for the checklist and what regenerates
what.

### Versioning

The package follows [Semantic Versioning](https://semver.org). Below `1.0.0`
the minor number carries breaking changes, and the fragment type decides the
bump: `scripts/release.py` takes the strongest type the pull request added.

| fragment type | change | bump |
|---|---|---|
| `breaking` | breaking API, CLI, or store-format change | minor (`0.2.0` → `0.3.0`) |
| `added` | new capability, backwards compatible | minor |
| `changed` | existing behaviour changes | minor |
| `fixed` | fix only | patch (`0.2.0` → `0.2.1`) |
| `internal` | real but invisible to a user of the package | patch |

A pull request that adds no fragment at all is a patch: the workflow still
releases it, and the release notes say why they are empty. There is no
`Unreleased` section to date and no version to bump by hand; the version comes
from the tags (`hatch-vcs`, `opengwasdb.version`), so a checkout past the last
tag reports a development version such as `0.3.1.dev4+g1a2b3c4`, and only a
tagged commit reports a release.

**The package version and a Store Release's `format_version` are different
things and move independently.** A Store Release records the format it was
written against; the package records which formats it can read. A package
release may change neither, one, or both.
[`docs/store-format-compatibility.md`](docs/store-format-compatibility.md)
carries the compatibility table, and it is not optional — without it there is
no way to tell which builder produced a given store. A pull request that moves
the format updates that page in the same change.

---

## Decisions

**Anything that constrains future work gets an ADR** in `docs/adr/`, numbered
sequentially. Storage layouts, contracts between modules, controlled
vocabularies, anything a later contributor would otherwise have to reverse
engineer from the code.

An ADR records the *context* that forced the decision, the decision, and the
consequences — including the costs. Record what you rejected and why; the
rejected option is the part a reader most needs, because they will think of it
themselves.

**Supersede, never silently contradict.** When a later decision overrides an
earlier one, the earlier ADR gets a banner saying so and naming its successor.
An ADR that quietly stops being true is worse than no ADR.

**Correct an ADR when it turns out to be wrong.** ADR 0037 carries a correction
note recording three errors caught in review, because the wrong numbers had
already been committed and someone would otherwise have built on them.

---

## Code

### Comments and docstrings explain *why*

The code says what it does. A comment that restates it is noise. Comments
carry the reasoning that is not recoverable from the code: why this approach
and not the obvious one, what breaks if it changes, which issue or ADR forced
it.

```python
# Deliberately not delegated to the Dense Component. Hybrid builds write
# `analyses.tsv` twice -- once under `dense/` counting only that component's
# on-panel top hits, once at the shared root where `add_hit_counts()` has
# additionally counted the Ragged Overflow Component's -- so the Dense
# Component's own copy undercounts `n_hits_*` for any Analysis with off-panel
# hits (issue #107).
```

Cite issues and ADRs inline. `(issue #109)` or `(ADR 0036)` in a docstring is
how a reader gets from a line of code to the reasoning behind it.

### Naming and structure

- Follow the vocabulary in `CONTEXT.md`. Avoid "phenotype" for Trait,
  "SNP" for Variant.
- Private helpers take a leading underscore. Cross-module helpers do not.
- When a coupled operation can be half-done, make it one function. The rsid
  index lives inside `write_variant_axis` precisely so no builder can write
  rsids and forget to index them.

### Adding a validation rule

`validate` is a registry of named Validation Rules (ADR 0074). A new check is a
new rule, not a new branch in an existing one:

- Write it in the `validation/rules/` module for its subject, as a `Check`, or as
  a `Fold` if it reads association values. A fold measures each block of the
  shared `ASSOCIATIONS` scan; it never reads a plane itself. Tests hold every
  plane to one read per target, and the SE-decode guard fails a decode outside
  `validation/scans.py`.
- Name it `subject.what`, register it where its findings should appear, and add
  its row to spec §20.0 in the same place. `test_validation_registry.py` fails
  until both agree.
- Put in `after` only what the rule reads. It runs after unrelated failures, and
  that is the point: a release with two defects reports both.
- Where a Dense check and its Ragged twin judge the same thing, write one rule,
  keeping each layout's message. `validate --format json` is a contract, and its
  messages do not change in passing.
- Test it by identity, `result.failed() == {"subject.what"}`, which also catches
  a collateral failure, and see the test fail on the code before your change.
- A rule that checks what Association Admission guarantees names, in
  `witnesses`, the Admission `Reason`s that keep such a cell out of a Store.

### Tooling

`ruff` (line length 100; `E`, `F`, `I`, `UP`, `B`) and `mypy --strict`:

```bash
pixi run lint
pixi run typecheck
pixi run -e dev test
```

**The version an editable install reports is frozen when it is built.** The
package's version comes from the tags (issue #333), so a working tree that has
moved past the commit it was installed from keeps reporting that earlier
commit's version, and `pixi install` will not refresh it. When the version
matters — reading an `info` line, comparing two builds — refresh it with
`pixi reinstall --locked -e dev opengwasdb`; `opengwasdb_git_hash` in a
resolution record is the field that always names the commit the record came
from.

Both carry pre-existing findings. **The rule is that a change adds none** —
compare against the baseline rather than aiming for a clean run:

| | enforced (`.baselines.json`) | measured 2 Dec 2026, #534's branch |
|---|---|---|
| `pixi run -e dev lint` | 42 errors | 42 |
| `pixi run -e dev typecheck` | 28 errors | 28 |
| `pixi run -e dev test` | — | 2273 passed, 2 skipped |

`.baselines.json` carries the enforced numbers and is the only place they are
stated; this table repeats them so the two can be seen to agree. Both columns
are re-measured whenever either moves — the enforced count is lowered as
findings are fixed, so a version tag is not what dates it, and
`.baselines.json` says which change last moved it.

The useful check is a diff, not a count, since line numbers shift as code moves:

```bash
pixi run -e dev lint --output-format=concise \
  | sed 's/:[0-9]*:[0-9]*:/:/' | sort > after.txt
diff baseline.txt after.txt
```

Do not fix unrelated findings in a feature branch; they make the diff
unreviewable. Clearing a baseline is welcome as a change of its own.

---

## Tests

`pixi run -e dev test`. Every behavioural change is held by a test, usually an existing
one extended (*One test per error class* below). Use the task rather
than invoking `pytest` directly: it isolates the Pixi environment from user-site packages and
limits native numerical thread pools so fork-based integration fixtures do not inherit dozens
of idle BLAS threads.

### Test tiers

The default run is every test except two opt-in tiers: `realdata` (reads the
HGDP+1kGP panels, IEU nodes only: `pixi run -e dev ld-test-realdata`) and
`acceptance` (whole-panel runs: `ld-acceptance-*`). `ld` is an area, applied to
every test under `tests/ld/`, so `-m ld` and `-m "not ld"` split the suite in
two. A tier is run only when the `-m` expression *needs* it: `tests/conftest.py`
evaluates the expression with the tier's mark removed, and if it still selects
the test, something else selects it and the tier is deselected. So `-m
realdata` and `-m acceptance` run their tier; `-m ld`, `-m "not ld"`, `-m "ld
or not acceptance"` and `-m "ld or realdata"` do not (every realdata test is
also an `ld` test). A tier mark outside the tier's directory is a collection
error.

Each tier has a budget and a time to run it:

| tier | what | runs | budget |
|---|---|---|---|
| default | every test without a tier mark, `tests/ld` included | everywhere, with `pixi run -e dev test` | CI's `Tests` step under 4 minutes (#534); `tests/ld` ≤ 30 s as a directory (27 s at #455) and 5 s a test, by `tests/ld/conftest.py` |
| `realdata` | `tests/ld/realdata/`: reads the HGDP+1kGP panels under `/data/opengwasdb/reference/` | IEU compute nodes only, before a change that reads a panel is claimed to work; CI has no panels | ≤ 5 minutes |
| `acceptance` | `tests/ld/acceptance/`: a whole-panel comparison an epic needs | IEU compute nodes, on demand, before the ticket that owns it merges and when a change could alter its answer; the time and every difference go on the ticket | up to about an hour |
| `contract-check` | the Store Reader contract bundles are current: `tests/store_reader_contract/generate.py` (it answers by running the installed ogquery, the Store Reader since #475) rewrites the 0.3.0 bundle and the 0.4.0 one (`0.4.0/`, its genome and local LD included, #576) byte for byte (`git diff --no-index`), and the eleven 0.3.0 format-parity cases `test` leaves out (all of them, since #534) (`scripts/check_store_reader_contract.py`, #474) | `pixi run -e dev contract-check`, before a change to a builder, a planting, `query_digests` or the Store Reader's answers merges; a difference means regenerating the bundle and committing it with the change. It is meant to run as its own CI step; the owner adds it (`.github/workflows/` is the owner's) | about 2 minutes |

### A test that cannot fail is worse than no test

The most valuable thing a test can do is fail when the bug is present. Verify
that it does — reintroduce the bug and watch it go red.

This is not hypothetical. A test written for the Hybrid EAF fix passed *with
the bug present*, because its variant was on-panel and so never reached the
broken overflow path. The corrected version asserts the fixture spans both
components before asserting anything about them:

```python
assert len(before) == 2, "fixture must span both components for this to mean anything"
```

**Assert the fixture is meaningful before asserting on it.** A test comparing
two empty collections passes and proves nothing.

### Test the failure, not just the fix

Prefer a test that reproduces the user-visible symptom over one that checks an
internal detail. For a silent-wrong-answer bug, assert on the wrong answer:
same variant, two names, one result.

### One test per error class, not per ticket

The suite grew 3.7× in two months, one ticket at a time, until CI's `Tests` step
took 12 minutes and four tests in five ran only lines another test also ran
(#534). Each ticket had added its own file, and nothing ever removed one. So:

- **A fix extends the test that holds its class.** Find it — the rule's test,
  the builder's round trip, the defect's regression test — and add the failing
  case to its table or parametrization. A new file is for a new class.
- **One representative case per behaviour, not a cross product.** Parametrize
  over the inputs that reach different code (each layout, each format a builder
  writes), not over every reader × fixture × property.
- **Build a Store once and read it many times.** A test that only reads a Store
  takes a module- or session-scoped one (`tests/conftest.py` has the shared
  releases); a test that changes one copies it first.
- **Delete what another test already holds.** A test whose covered lines and
  assertions another test already has is maintenance and CI time for nothing.
  `pytest --cov=opengwasdb --cov-context=test` shows which tests cover a line.
- **Benchmark figures are re-run, not unit-tested.** A benchmark's own tests
  stop at making its script fail loudly rather than report a wrong number.

What a cut must never lose is the class: every `validate` rule keeps a test that
fails when the rule is broken, every known silent defect keeps one regression
test, and every builder keeps a builder-to-reader round trip for each format it
writes.

### Verify against real data

Fixtures prove correctness of logic. They do not prove a thing works on real
inputs — real files have flipped alleles, missing columns, 3,000-fold frequency
differences, and |z| of 137. Where production data is available, run against it
before claiming a fix works, and put the numbers in the commit message.

---

### LD Stores (`opengwasdb/ld`)

LD Store code is held to everything above, with its own vocabulary
([CONTEXT.md](./CONTEXT.md), *LD Stores*), contract
([docs/spec/ld-store.md](./docs/spec/ld-store.md), with
[build-inputs](./docs/spec/build-inputs.md),
[partner-rows](./docs/spec/partner-rows.md) and
[genotype-store](./docs/spec/genotype-store.md)) and decisions (ADRs 0087–0101,
formerly ogld's own 0001–0015). Cite a section as `ld-store §N`, never a bare `§N`. Its tiers
are described once, under *Test tiers* above.
`realdata` fails on a machine without the panels, never skips. An input a test
names by environment variable is asked for through
`tests/ld/realdata/realdata_inputs.py`: unset or missing, the test stops as an
expected failure naming the variable before it calls the code, so a missing input
never reads as a defect. An acceptance run fails when an input is missing. The
acceptance tasks are `ld-acceptance-clump` (`clump` against plink2 on the
37 analyses of #403), `ld-acceptance-genotypes` (the Genotype Store equals the LD
Store) and `ld-acceptance-stores` (the five HGDP+1kGP stores, or any LD Store
`$OPENGWASDB_LD_STORE` names, validate and decode as zarr does). The HGDP+1kGP
LD Stores and Genotype Stores are built, recorded and rebuilt in
opengwas/opengwasdb-stores (`tools/ld-stores/`, opengwasdb-stores#541);
`scripts/ld/build_hgdp1kgp.py` only converts their inputs.

A build's `threads` bounds BLAS and zarr from the moment `opengwasdb ld build`
starts: importing numpy starts OpenBLAS's own pool, which does no work. Measure a
build's CPU from after its imports, or set `OPENBLAS_NUM_THREADS=1` as the `test`
task does.

**Test data.** A test that needs genotypes uses the **Test Panel**, the committed
real subset of HGDP+1kGP EUR under `tests/ld/data/test-panel/`, through
`tests/ld/testdata.py`; one that needs an LD Store uses the **Test Store**
under `tests/ld/data/test-panel/store/`. There is no synthetic genotype
generator (ADR 0088). The Test Panel stays within **5 MB** and `tests/ld/data/`
within **8 MB** (3.5 MB now); new committed data needs a reason, given in the
commit that adds it.

**Contract tests.** `tests/ld/contract/` holds one module per ticket of ogld's
epic, now ordinary tests. A change keeps them passing without changing a signature
that `tests/ld/test_surface.py` pins, and that file fails if any body in
`opengwasdb/ld/` is a stub raising `NotImplementedError`. Each calls the function
it is about before it reads the Test Panel, so a missing loader or file can never
stand in for the function's own failure, and no test writes into `tests/ld/data/`.

## Documentation

**Docs are part of the change, not a follow-up.** A stale doc is worse than a
missing one: it is read, believed, and acted on. The same standard applies as
to code — a plausible wrong answer is the worst outcome.

Two instances of exactly this were live in the repository when this section was
written: `README.md` described a two-month-old codebase as "newly scaffolded",
and `benchmarks/README.md` documented seven commands using `uv run`, which
stopped working when the project moved to Pixi. Neither would fail a test.

### What goes stale, and what regenerates it

| artifact | invalidated by | how to bring it current |
|---|---|---|
| `docs/spec/store-format.md` | any change to the store format, envelope, or a validation rule | by hand, **in the same commit as the code** |
| `docs/adr/` | a decision that supersedes an earlier one | banner on the old ADR naming its successor; new ADR |
| `docs/architecture/components.yaml` and `layering-baseline.yaml` | a new engine source file no component claims, or an upward import that has gone | add the claim `tests/test_architecture_model.py` names; delete the entry `tests/test_architecture_layering.py` names |
| `CHANGELOG.md` | nothing after the cutover — it is the history up to `0.3.0` | do not edit it; add `changelog.d/<slug>.<type>.md` instead |
| `docs/store-format-compatibility.md` | a change to `format_version`, or to the formats the package writes or reads | add the row **in the same commit as the code** |
| `README.md` | status, quickstart, or tooling drift | by hand |
| `CONTRIBUTING.md` tooling baselines | any change to the ruff/mypy/test counts | re-measure at the version being cut |
| `benchmarks/*.py`, `docs/benchmark-output/*.json` | encoding, layout, chunking, or query-path changes | **re-run the scripts** — see `benchmarks/README.md` |
| `docs/benchmark-output/*.qmd` → `.html` | the JSON beneath them | `pixi run -e report quarto render <file>.qmd` |
| `overview.html` in a Store Release | `analyses.tsv` schema changes | regenerate per store (`ogdb regenerate-overview`) |

### Benchmarks are measurements, not prose

**Never hand-edit a number in a benchmark artifact.** Re-run the script and
commit what it produced. A benchmark table nobody can reproduce is a claim, not
evidence — and the numerical work behind ADR 0037 was initially not committed at
all, which is why #117 now requires the measurement harness in the repository.

Where re-running is genuinely impractical before a merge, say so explicitly in
the document — *"measured at v0.2.0, not re-run for v0.3.0"* — rather than
leaving a stale figure looking current. An honest stale number is a known
quantity; an undated one is not.

Changes that invalidate every timing (the statistic encodings in #119, chunk
shape, the query facade) should re-run benchmarks **before** the merge that cuts
the version, so the released numbers describe the released code.

### The pilot stores are defined in the other repository

**No store this project verifies against is defined here.** Every Store Family,
release bundle and build recipe lives in `opengwasdb-stores`; this repository
holds the builders they call, and nothing more. The built stores themselves sit
outside both, under `/data/opengwasdb/` on the IEU compute nodes.

| in `opengwasdb-stores` | is |
|---|---|
| `families/<family>/releases/<release>/release.yaml` | which Analyses a release contains, and where its source came from |
| `families/<family>/releases/<release>/build.yaml` | the release shape and the OpenGWASDB builder entry point it calls |
| `families/<family>/generators/config-*.yaml` | the selection that produced the release |
| `resources/generators/<generator>/build-store.py` | the command that actually builds it |

A release is built in stages, source acquisition first and the store last, so
rebuilding an existing pilot after a format change is only the final stage:

```sh
# in opengwasdb-stores
pixi run python resources/generators/gwas-ssf-ragged/build-store.py \
  --release-dir=families/pqtl-interval-2018/releases/2018-sun-pilot-100 \
  --store-dir=/data/opengwasdb/wip/<run>/<store>
```

**That repository pins this one by git revision** (`pixi.toml`:
`opengwasdb = { git = ..., rev = ... }`). A pilot therefore builds against the
pinned commit, not your working tree, and a format or builder change is not
reachable from a pilot build until it has merged *and* the pin has been bumped.
Plan that sequencing into any issue that ends in "rebuild the pilots": the
rebuild is downstream of the merge, not part of it.

### The walkthrough lives in the other repository

`opengwasdb-stores` holds documentation that depends on this package's
behaviour, and nothing here will fail when it drifts:

| in `opengwasdb-stores` | depends on |
|---|---|
| `resources/scripts/query-walkthrough.qmd` | CLI output columns, flags, error messages |
| `docs/store-catalog.md` | the built stores themselves |
| `docs/release-metadata-schema.md` | `analyses.tsv` column contract |
| `resources/generators/*/build-store.py` | builder APIs and manifest columns |

**A change to CLI output or a manifest column is a documentation change in
both repositories.** When #104 made query output human-readable by default,
the walkthrough silently became wrong — every example, plus a helper script it
told users to run that no longer had a purpose. It had to be rewritten against
real stores afterwards.

If a change touches the CLI surface or a manifest column, either update the
sibling repository in the same piece of work or open an issue there before
merging. Do not merge and intend to come back.

### Local quality gates: cleat

`python3 quality/bin/gate.py` runs the repository's deterministic quality
gates. Treat a failing gate as a hard standards failure: fix the reported file
and line rather than working around the gate. Code review's Standards axis
should report any cleat failure it observes, but should not duplicate checks the
gate already enforces.

Do not edit `quality.json`, files under `quality/`, hooks, or baselines to make
a gate pass. Do not run `--write-baseline` unless the baseline change is the
explicit purpose of a reviewed commit.

#### During development, run the changed-file gate

Use the fast, branch-scoped gate after meaningful edits and before handing work
off for review:

```bash
python3 quality/bin/gate.py --changed
```

This is the normal development loop and the agent Stop hook runs the same
command. It judges untracked files and the diff from the top-level `base_ref`
(`origin/main`), applying the configured source, language and exclusion scope
before each check. It therefore reports what the current branch adds to its
target branch, rather than resurfacing accepted repository-wide debt or changes
already merged since the last release.

`--changed` is deliberately not a whole-repository certification. Run
`python3 quality/bin/gate.py` when reconciling the repository baseline, and
`python3 quality/bin/gate.py --strict` for an integration gate after that
baseline is known to match `main`.

#### The changed-file and duplication scopes

The escapes and duplication checks share the `skip_dirs` in `quality.json`, and
the `--changed` gates share its top-level `base_ref`. The generic mechanics
live in `quality/README.md` and the checks' docstrings; this is the
reasoning specific to this repository, which is why it sits here rather than in
the imported guide:

- **`.claude/` and `.pixi/` are skipped because neither is source a review can
  change.** In this repository's agent-driven workflow both trees sit inside
  the checkout: `.claude/worktrees/…/` holds one git worktree per session,
  each with its own pixi environment, and `.pixi/` is never committed — pixi
  reconstructs it from `pyproject.toml`'s `[tool.pixi.*]` tables and
  `pixi.lock`. A scan whose roots are
  the whole repository reads them anyway. The first scans, before the two
  trees were excluded, recorded 19,121 escape sites and a duplication share
  of 92.51% (8,271,343 of 8,941,213 significant lines) — almost all of it the
  pixi environments and repository copies inside `.claude/worktrees/…/`; once
  excluded, the project's own source measured 39 escape sites and 7.1%
  (2,692 of 37,906 lines). Re-baselined on 7 Nov 2026 at `fb2688c`, it
  measured 28 escape sites and 1.20% (1,642 of 136,420 lines): fewer copies in
  a codebase 3.6 times the size. The baselines are committed ratchets, so they may
  only measure content that exists on every machine and that a reviewed
  change can affect:
  a pixi environment differs by machine and by day, so scanning one would
  fail the gate wherever an environment exists and make each re-baselining
  record machine state rather than project debt. The checks' built-in
  defaults already skip the same class of tree (`.venv`, `vendor`,
  `node_modules`, build output); `.claude` and `.pixi` are this repository's
  instances of it.
- **Changed lines are compared against the branch a change merges into.**
  The changed-lines judgment asks which clones this change introduced or
  touched, and the answer is the delta a feature branch adds to `main` — the
  branch every pull request targets. Without a configured base the check diffs
  against the pull request's base (`GITHUB_BASE_REF`) and then the default
  branch; the `base_ref` in `quality.json` makes a local run reproduce CI, the
  same reason `scripts/check_changelog.py` is run with `--base-ref origin/main`.
- **A clone overlapping a changed line can never be accepted by the density
  baseline.** The density is one repository-wide share (duplicated significant
  lines over all significant lines) held by a baseline that only lowers. It
  records no file, no line and no clone pair — pairs are not baselined
  because a pair's identity shifts as either side is edited — so there is no
  entry that could accept a specific twin. Nor can the share vouch for a
  change: it is a ratio over totals that move with the change, so a branch
  that introduces a fresh copy while removing older copies elsewhere can end
  below the baseline even though it added a twin — density records only that
  the repository got less duplicated on net. A share "within the density
  baseline" is therefore compatible with a changed line being cloned, which
  is why the changed-lines judgment exists at all and has no baseline: a
  clone touching a changed line fails the gate unconditionally. Raising the
  density baseline is a reviewed policy decision that accepts repository-wide
  debt; it does not and cannot let the change under review keep its twin.

### Enforced by CI

`.github/workflows/ci.yml` runs on every pull request and every push to `main`
(and to `dev` until the cutover removes it):

| check | script | fails when |
|---|---|---|
| tooling baselines | `scripts/check_baselines.py` | ruff or mypy findings exceed `.baselines.json` |
| cleat quality gates | `quality/bin/gate.py` | any configured non-strict repository gate fails |
| tests | `pixi run -e dev test` | any test fails |
| changelog | `scripts/check_changelog.py` | a PR changes `opengwasdb/` without adding a `changelog.d/<slug>.<type>.md` fragment, or adds one the release cannot read |

The check reads the *added* files under `changelog.d/`, so editing an existing
fragment or `CHANGELOG.md` does not satisfy it. Apply the **`no-changelog`**
label to a pull request whose change genuinely has no user-visible effect; the
label excuses the absence of a note, not a note whose name or body the release
cannot read. Both arrivals are tested in `tests/test_check_changelog.py`.

The same checks run locally:

```bash
pixi run -e dev python scripts/check_baselines.py
pixi run -e dev python quality/bin/gate.py
pixi run -e dev python scripts/check_changelog.py --base-ref origin/main
pixi run -e dev python scripts/release.py plan --repository opengwas/opengwasdb
pixi run -e dev python scripts/release.py next --previous-tag v0.3.0 \
    --fragment changelog.d/<slug>.<type>.md
```

The last two are the release dry runs, and neither writes anything. `plan`
lists every merge `main` is owed a version for, the version each would get and
which of the two publication steps is still missing. `next` answers the same
question for a single merge, from the previous tag you name.

The tooling-baseline script checks counts, not diffs — it catches a regression
but not a change that fixes one finding while adding another. The diff recipe
above remains the right local check.

### Before merging a pull request

- [ ] A `changelog.d/<slug>.<type>.md` fragment says what a user would notice,
      and its type is the bump this change deserves — or the `no-changelog`
      label says there is nothing to notice.
- [ ] `docs/store-format-compatibility.md` has a row for this version if
      `format_version`, or which formats are written or read, moved.
- [ ] Spec and ADRs describe the code as it now is; superseded ADRs carry a
      banner.
- [ ] Benchmarks re-run if anything they measure changed — or explicitly dated.
- [ ] A data-path change states and meets its budget at real scale
      ([Performance](#performance-is-the-product)): reads counted in a test, wall
      time and bytes read measured on the largest real Store.
- [ ] `README.md` and this file still true, tooling baselines re-measured.
- [ ] Sibling-repository docs updated, or an issue open there.

### Merging

A ruleset protects `main`: a pull request, and green `tests, lint, typecheck`
and `changelog fragment` checks, with no approval required. **Merge your own
pull request** once its work is finished: the checklist above, and for an
orchestrate run its final review. Run `gh pr merge <n> --auto --merge`, and
GitHub merges it when the checks pass. Never `--admin`, never a draft.

**Leave it for the owner instead**, and name the reason in the PR body, when it:

- moves `format_version` (`CURRENT_FORMAT_VERSION`), PATCH or MINOR, or changes
  which formats the package reads or writes. Every move is permanent: a reader
  of a series reads every Store ever written in it (spec §21);
- adds a `breaking` changelog fragment;
- adds or supersedes an ADR whose decision the owner has not made. An ADR that
  cites the owner's ruling (who, when, where) records the owner's decision;
- changes `.github/workflows/`, `quality.json` or `quality/`. CI is the
  reviewer, so its configuration is the owner's.

Spec and ADR edits are not gated by themselves. They touched 11 and 12 of the
26 merges between 15 Oct and 7 Nov 2026, so gating them would put half of all
merges back in front of the owner.

The `changelog fragment` check reads labels only when it runs. Add
`no-changelog` when you open the PR; if you add it later, close and reopen the
PR to re-run the check.

---

## Commits and pull requests

A commit message explains **why**, in prose. State the problem, what was
measured, what was decided, and what was deliberately not done. Length should
match consequence — a typo fix gets a line; a format change gets paragraphs.

Say what you rejected:

> Not taken: the reviewer's suggestion to bundle `(rows, z, se, eaf)` into a
> record type. It is right that the tuple now travels through eight functions,
> but that refactor touches the fork-pool worker and spill format of both
> production builders, which is not a change to make in the same breath as a
> bug fix.

Quote real numbers rather than adjectives. "27% undercount, 4,476 hits hidden"
beats "significant improvement".

Reference the issue. If the change alters a documented contract, update the
spec or ADR **in the same commit** — a spec that lags the code is how the next
contributor gets misled.

### Reporting your own work

State what you did and what you did not. If part of the scope is unfinished,
say which part and why. If a test is failing, show the output. Do not describe
work as complete when it is partial — the reader cannot check, and this project
has already lost time to plausible-looking claims that were not true.

### Licence

By contributing, you agree that your contribution is licensed as described in
the CLA you signed. OpenGWASDB is released under GPL-3.0-only ([LICENSE](./LICENSE)).

---

## Reviewing

Reviews here are expected to check arithmetic, not just style. A recent review
of the encoding proposal found a precision guarantee that was wrong by 5×, a
range bound contradicted by production data, and a missing-value contract that
did not exist — none of which was visible from reading the code.

Reviews check cost as well as correctness: how many times each plane is read,
whether the pass uses its workers, and what it holds in memory, against the
change's stated budget ([Performance](#performance-is-the-product)).

When a review finds an error, correct the durable artifact (spec, ADR) and not
only the conversation.
