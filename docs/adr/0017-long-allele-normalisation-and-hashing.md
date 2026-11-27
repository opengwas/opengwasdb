# Retain full normalised long alleles

> **Clarified 27 Nov 2026 (issue #479): no format has trimmed or left-aligned
> an allele.** The first sentence below states an intent that was never built.
> Every format to date, `0.1.0` to `0.3.0`, forms an ALID from the alleles as
> the source spells them, upper-cased and nothing else (spec §4, ADR 0089), and
> no Store holds a hashed ALID either. Whether and how to normalise indels is decided
> under #479; until a format says otherwise, read "normalised" below as
> "upper-cased".

Canonical variants are trimmed and left-aligned before identity is assigned. Long alleles may be represented compactly by a deterministic hashed ALID, but the Store retains the complete normalised alleles once per variant.

The hash is a compact identifier and lookup key, not the authoritative representation. Exact export, validation, and harmonisation must not depend on an irreversible hash.

