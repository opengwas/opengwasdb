**Per-variant N for a release built without it: `opengwasdb repair-sample-sizes` (#588,
ADR 0118).** Given a 0.4.0 release and the build's own manifest, Byte Genome, dbSNP
table and Variant Reference (each held to the digest the release recorded), it re-reads
only the sources whose N vary, once each. It keys their rows as the build does, finds
each stored cell's row by key, and proves it by z and SE: of the rows that agree, the
first in source order. A stored cell with no agreeing row refuses its Analysis, by name.
It then writes the `n` arrays the N-aware builder would have written, through #586's
writers, into a staged (reflink) copy. The copy is stamped as a new release
(`provenance.sample_size_repair`, a `lineage` entry), held to what the repair writes (any
other file changed refuses it), and swapped in. Every run first recovers an interrupted
swap. `--into` writes the copy elsewhere and swaps nothing; only it takes `--analyses`.
`--prove-only` reads, matches, proves and judges, and writes nothing. A
Reference-Completed release, one already carrying N, one before 0.4.0, a source not on
GRCh38, and one with another tool's stale artefact beside it are refused before
anything is written. A Hybrid's Overflow by-variant copy is rebuilt. The fidelity
comparison `validate` uses is now public
(`opengwasdb.validation.fidelity.compare_cells`), and the Dense VCF builder's read, route
and admit step is a shared function (`opengwasdb.layouts.dense.routed_read`).
