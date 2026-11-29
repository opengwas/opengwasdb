- **MT Stores change three clumping functions' signatures, `clump`'s printed JSON, and what
  0.29.0's `validate --ld-store` makes of a Store clumped with an MT Store (issue #519, ADR
  0109 decision 5).**
  - **API changes.** `opengwasdb.clumps.compute_clumps` takes `mt_stores` as a required
    keyword, and `write_clumps` and `group_attribute` take it as a required argument after
    `y_stores`, each empty when there is none, so no caller can leave MT out. A 0.29.0 call
    that passes only `y_stores` now raises `TypeError`; add `mt_stores={}`.
  - **Routing.** A Y or MT row of an ancestry with no store of that chromosome is marked absent
    and no longer given to the ancestry's LD Store, so the step agrees with `clumps.greedy`.
    No LD Store built so far holds Y, so no Y result changes.
  - **CLI output.** `opengwasdb clump`'s printed JSON gains `ld_stores_mt`, each MT Store's
    identity by ancestry (`{}` when none was given). A consumer that reads that JSON should
    expect the key (opengwasdb-stores' walkthrough).
  - **Compatibility.** `format_version` does not move: `ld_stores_mt` is optional when read.
    Package 0.29.0 (measured) passes a Store clumped with an MT Store on the clumps rules
    without `--ld-store`, but its `validate --ld-store` fails `clumps.reclump`: it re-clumps the
    MT rows without the MT Store. Upgrade, and give `--ld-store-mt`
    (`docs/store-format-compatibility.md`).
