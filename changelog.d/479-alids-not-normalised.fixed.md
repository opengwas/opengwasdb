- **The store-format spec, CONTEXT.md and ADR 0017 no longer say an ALID's
  alleles are trimmed and left-aligned (issue #479).** No format has done
  either: an indel's ALID spells its alleles as the source gives them, so the
  same indel spelt at another position in a repeat, or with extra shared bases,
  is a second ALID. The spec now says so, and ADR 0017 carries a clarification.
