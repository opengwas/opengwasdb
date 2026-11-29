`opengwasdb ld import --join-onto STORE` (`ImportInputs.join_onto`): a Pan-UKB import, such as
EUR's X, is joined read-only onto a published Store's chromosomes into a new Store, by hard
links, at that Store's far_bp, with `variant_filters` reconciled and the provenance merged
(`joined_onto`). A Store whose assembly, n, k, r_scale or covariates differ is refused, naming
the field. `StoreWriter.join` now takes closed stores of several chromosomes, and its refusals
name the field and both values (ADR 0109, decision 11).
