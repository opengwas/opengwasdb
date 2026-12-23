**opengwasdb now reads the released ogquery 0.21 (#599, opengwas/ogquery#79, epic #579).**
`pip install opengwasdb` requires `ogquery>=0.21,<0.22`, and the `ld-build` and `dev` extras
`ogquery[genotype]>=0.21,<0.22`. 0.21 streams the release walk that the splice proof runs
(`digests.projected_answers`) and reads a release at a stated reference N. Through 0.20,
`to_cpra` on a GRCh38 table now names a row with no position `position_missing`, where it
raised a `TypeError`. A GRCh37 table's positions must still be integers.
