`opengwasdb ld import --join-onto STORE` (`ImportInputs.join_onto`): a Pan-UKB import, such as
EUR's X, is joined read-only onto a published Store's chromosomes into a new Store, by hard
links, at that Store's far_bp, with `variant_filters` reconciled and the provenance merged
(`joined_onto`). The join owns the matching rule and the import asks it before planning: a
Store whose assembly, n, k, r_scale, covariates, thresholds or `variant_filters` settings differ
is refused, naming the field and both values. The join's directories are new and writable, so a
retry removes a failed join; the source's modes and bytes never change. A symlink in a source is
refused by path, and a directory the join cannot read raises. `StoreWriter.join` now takes closed stores of several chromosomes, and its refusals
name the field and both values (ADR 0109, decision 11).
