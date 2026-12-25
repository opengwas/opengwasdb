# Finished completion panels joined by chromosome

**Status: Proposed (25 Dec 2026).** Issue [#516](https://github.com/opengwas/opengwasdb/issues/516).
It extends [ADR 0114](0114-cpra-native-completion-panels.md) and
[ADR 0115](0115-ld-store-panel-blocks-and-composite-panels.md), whose format, manifest and one
gate it keeps.

## Context

The owner ruled (25 Dec 2026, opengwasdb-stores#628) that OGS-00033 (AFR) and OGS-00032 (EAS) are
completed once, on panels whose autosomes come from Pan-UKB's published LD, with X, Y and MT from
the ancestry's HGDP+1kGP panel. ADR 0115's composite is generated in one run from sources open
together. Pan-UKB AFR's matrix parts inside the LD blocks are about 2.2 TB, so they are fetched,
decomposed and deleted a chromosome at a time, and each chromosome is finished as a panel of its
own. Nothing could make those one panel.

## Decision

1. **`join_panels` (`opengwasdb ld panel-join`) makes one panel of finished ones, decomposing
   nothing.** Each block keeps its files, byte for byte, and its record, but for `source`, its
   place in the joined `sources`. A source several inputs share is listed once; two records of
   one digest that differ are refused.
2. **A chromosome comes from one input.** An input gives every chromosome it holds, or those named
   (`--panel DIR=X,Y,MT`). Two giving one chromosome is refused, never settled by order: a
   chromosome missing from one input would otherwise be filled from another unnoticed.
3. **The inputs are one panel's**: one ancestry, Byte Genome, stored variance, MAC floors, sample
   rule and block bounds, and one method per kind of source (`rules.ld`). Anything else is
   refused before a file is linked.
4. **Files are hard-linked**, or copied where an input is on another file system. A published
   panel is read-only and never rewritten, so a link is as safe as a copy.
5. **The one gate decides.** The joined panel is staged, opened through `open_cpra_panel_at`,
   which hashes every file against the manifest, and published only then. An input's files are not
   hashed separately: a file changed since it was generated fails there.
6. `rules.joined_from` records each input's path, its manifest's SHA-256 and the chromosomes it
   gave, beside `rules.regions`, the inputs' own. It is an addition within `cpra_native` 1.0.0:
   the gate reads no such field.

## Consequences

- Joining Pan-UKB AFR's autosomes (1,580 blocks, 17,399,827 rows, 215 GB) with X, Y and MT of the
  HGDP+1kGP AFR panel (102 blocks, 305,858 rows) took 72 s on app-dc3-ogws-p0, nearly all of it
  the gate's hashing, and gave 1,682 blocks and 17,705,685 rows.
- A joined panel is not reproduced by one command: its inputs are, each at its own `--threads`.
