**opengwasdb now reads the released ogquery 0.18 (#597, opengwas/ogquery#66, epic #579).**
`pip install opengwasdb` requires `ogquery>=0.18,<0.19`, and the `ld-build` and `dev` extras
`ogquery[genotype]>=0.18,<0.19`. Epic #579 pinned ogquery by git to its integration branch;
the pin and `pixi.lock` now name the published 0.18.0 wheel. 0.18.0 is the reader that
returns per-variant N with `n_basis`, applies each completion's `completion_reference_n`
and answers the Store Reader contract bundle 0.4.0 version 9.
