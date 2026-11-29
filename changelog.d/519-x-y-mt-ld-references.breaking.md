- **X, Y and MT in LD references change three engine APIs, `clump`'s printed JSON, and what an
  older package's `validate --ld-store` makes of a Store clumped with a Y Store (issue #519,
  ADR 0109).**
  - **API changes.**
    - `variant_set(filesets, settings, samples: alleles.Sexes)`: the samples argument is the
      kept samples with their sex, in place of a count (owner-approved, 28 November 2026).
    - `variant_filters(mac_min, info_min, ploidy)`: `ploidy` is required, typed `Ploidy`
      (`opengwasdb.ld.format`), or None for an autosomal build; one call records
      `autosomes_only` and, for X, Y or MT, the `ploidy` record.
    - `opengwasdb.clumps.compute_clumps`, `write_clumps` and `group_attribute` require
      `y_stores` (empty when there is none).
  - **CLI output.** `opengwasdb clump`'s printed JSON gains `ld_stores_y`, each Y Store's
    identity by ancestry (`{}` when none was given), as the `clumps` attribute records it. A
    consumer that reads that JSON should expect the key (opengwasdb-stores' walkthrough).
  - **Compatibility.** `format_version` does not move: `ld_stores_y` is optional when read
    (store-format §18.1). An older package (0.28.0, measured) passes a Store clumped with a Y
    Store on the clumps rules without `--ld-store`, but its `validate --ld-store` fails
    `clumps.reclump`: it re-clumps the Y rows without the Y Store and finds them changed.
    Upgrade the package, and give `--ld-store-y` with the Y Store the group records
    (`docs/store-format-compatibility.md`).
