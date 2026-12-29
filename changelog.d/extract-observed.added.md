- **`extract-observed` writes a completed Store's observed associations as an Observed-Only
  release, so it can be completed again without its study files (ADR 0125).** It takes a
  Reference-Completed 0.4.0 Dense or Hybrid release. Every observed association keeps its
  stored codes; imputed ones and the variants no Analysis observes are left out, with what
  describes the completed planes (Clumps, the Rho Matrix, Indexed Variant Subsets).
  `complete-dense` and `complete-hybrid` take the result unchanged, and
  `check-observed-view` proves it against the release it came from. The Dense extraction is
  one operation, on a Dense release's grid or a Hybrid's Dense Component's.
