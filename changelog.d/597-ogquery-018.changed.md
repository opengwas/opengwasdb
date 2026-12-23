**opengwasdb reads a released ogquery (#597, opengwas/ogquery#66, epic #579).**
`pip install opengwasdb` requires `ogquery>=0.22,<0.23`, and the `ld-build` and `dev` extras
`ogquery[genotype]>=0.22,<0.23` (#599). Epic #579 pinned ogquery by git to its integration
branch; the pin and `pixi.lock` now name a published wheel. Since 0.18 the reader returns
per-variant N with `n_basis`, applies each completion's `completion_reference_n` and answers
the Store Reader contract bundle 0.4.0 version 9.
