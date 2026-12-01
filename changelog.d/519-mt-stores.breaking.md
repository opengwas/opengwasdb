- **MT Stores change three clumping functions' signatures, `clump`'s printed JSON, and what
  0.29.0's `validate --ld-store` makes of a Store clumped with an MT Store (issue #519, ADR
  0109 decision 5).**
  - **API changes.** `opengwasdb.clumps.compute_clumps` takes `mt_stores` as a required
    keyword, and `write_clumps` and `group_attribute` take it as a required argument after
    `y_stores`, each empty when there is none, so no caller can leave MT out. A 0.29.0 call
    that passes only `y_stores` now raises `TypeError`; add `mt_stores={}`.
  - **Routing.** A Y or MT row of an ancestry with no store of that chromosome is marked absent
    and no longer given to the ancestry's LD Store, so the step agrees with `clumps.greedy`. An
    `--ld-store` whose ploidy record names Y or MT is now refused, naming the store, the
    chromosome and `--ld-store-y` or `--ld-store-mt`, rather than having those rows go absent.
    No Y or MT result changes: no LD Store holds Y or MT: all six under `/data/opengwasdb/ld-stores/` (the five HGDP+1kGP v2 Genotype Stores and panukb-EUR-k15) record `autosomes_only` true and hold chromosomes 1–22 alone (verified 29 November 2026).
  - **CLI output.** `opengwasdb clump`'s printed JSON gains `ld_stores_mt`, each MT Store's
    identity by ancestry (`{}` when none was given). A consumer that reads that JSON should
    expect the key (opengwasdb-stores' walkthrough).
  - **Compatibility.** `format_version` does not move: `ld_stores_mt` is optional when read.
    Package 0.29.0 (measured) passes a Store clumped with an MT Store on the clumps rules
    without `--ld-store`, but its `validate --ld-store` fails `clumps.reclump`: it re-clumps the
    MT rows without the MT Store. Upgrade, and give `--ld-store-mt`
    (`docs/store-format-compatibility.md`).
  - **Removed name.** `opengwasdb.clumps.provenance_sha256` moved to
    `opengwasdb.ld.format.provenance_sha256`, its one owner; a 0.29.0 import of it from
    `opengwasdb.clumps` raises ImportError. `scripts/ld/realdata/make_403_inputs.py` now calls the
    owner too. Its old copy escaped non-ASCII (no `ensure_ascii=False`), so on a non-ASCII record,
    such as every HGDP+1kGP Store's, it gave another hash: EUR-k0's pins (`403-analyses/
    manifest.json`, `EUR-k0.plink2/pins.json`) record `992d7802…`, the owner gives `b30b8fce…`.
    Remake those inputs, or re-pin them, before `ld-acceptance-clump`.
  - **Changed message.** A `clumps.greedy` failure on a Y row now reads "(its Y or MT Store's on
    Y or MT)" where 0.29.0 named Y alone.
