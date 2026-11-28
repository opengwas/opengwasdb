# Retain full normalised long alleles

> **Clarified 27 Nov 2026 (issue #479): no format has trimmed or left-aligned
> an allele.** The first sentence below states an intent that was never built.
> Every format to date, `0.1.0` to `0.3.0`, forms an ALID from the alleles as
> the source spells them: stripped of whitespace, upper-cased and required to be
> A, C, G or T (CONTEXT.md, ADR 0075), and after a lift projected onto the
> release assembly (ADR 0079 §3), but never trimmed or left-aligned (spec §4,
> ADR 0089). No Store holds a hashed ALID either. Whether and how to normalise
> indels is decided under #479: ADR 0108 (accepted 27 Nov 2026, revised 28 Nov)
> replaces the ALID with the CPRA, `chrom:pos:REF:ALT`, trimmed and left-aligned
> against GRCh38, from format 0.4.0. Until a Store is that format, read
> "normalised" below as only that.

Canonical variants are trimmed and left-aligned before identity is assigned. Long alleles may be represented compactly by a deterministic hashed ALID, but the Store retains the complete normalised alleles once per variant.

The hash is a compact identifier and lookup key, not the authoritative representation. Exact export, validation, and harmonisation must not depend on an irreversible hash.

