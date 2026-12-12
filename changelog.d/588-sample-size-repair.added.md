**Per-variant N for a release built without it: `opengwasdb repair-sample-sizes` (#588,
ADR 0118).** Given a 0.4.0 release and the build's own manifest, Byte Genome, dbSNP
table and Variant Reference (each held to the digest the release recorded), it re-reads
only the sources whose N vary, once each. It routes and admits their rows as the build
did, holds the result to the release's Admission counts, and proves every matched row's
z and SE against its stored cell. It then writes the `n` grid the N-aware builder would
have written, by #586's banded writer from memory-mapped per-Analysis spills, into a staged (reflink) copy. The
copy is stamped as a new release (`provenance.sample_size_repair`, a `lineage` entry),
validated, and swapped in. Every run first recovers an interrupted swap. `--into` writes
the copy elsewhere and swaps nothing; only it takes `--analyses`. `--prove-only` reads,
routes, proves and judges, and writes nothing. A Reference-Completed
release, one already carrying N, one before 0.4.0, and one with another tool's stale
artefact beside it are refused before anything is written. A Hybrid release is written
through #586's writers, its Overflow's by-variant copy rebuilt. The fidelity comparison `validate` uses is now public
(`opengwasdb.validation.fidelity.compare_cells`), and the Dense VCF builder's read, route
and admit step is a shared function (`opengwasdb.layouts.dense.routed_read`).
