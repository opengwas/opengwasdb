`complete-dense` and `complete-hybrid` take `--max-components`, a ceiling on the LD
eigenvectors each block's elastic-net fit keeps. A Pan-UKB EUR block keeps ~1,400 at the
default 0.9 variance share, and its fits ran 40–65 times slower than at a 200 cap, putting
the four EUR completions of stores#601 at weeks. The cap is recorded in the checkpoint (a
resume fits with it) and in `provenance.completion.max_components`; an Increment is refused
against a SOURCE completed with another cap.
