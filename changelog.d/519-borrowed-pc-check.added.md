`opengwasdb ld build --pc-check-from STORE` (`BuildInputs.pc_check_from`): a build of Y or MT
alone, which has no autosomal window for the PC Check, regresses out the ancestry's main Store's
PCs and records that Store's passed check and its identity in `adjustment.pc_check_from`, never a
fresh result (owner ruling, ADR 0109 D5). The main Store's PC File SHA-256, k, k_min and ancestry
must match, each mismatch refused by name; only a Store of exactly Y or exactly MT may borrow,
and a lender's check must pass the PC Check's own rule (`pc_check.choose`). `ld validate` checks
the record's shape.
`opengwasdb.ld.format.provenance_sha256` is now the one owner of a Store's provenance hash.
