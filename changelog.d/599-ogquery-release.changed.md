**opengwasdb now reads the released ogquery 0.22 (#599, opengwas/ogquery#79, #81, epic #579).**
`pip install opengwasdb` requires `ogquery>=0.22,<0.23`, and the `ld-build` and `dev` extras
`ogquery[genotype]>=0.22,<0.23`. 0.21 streams the release walk that the splice proof runs
(`digests.projected_answers`) and reads a release at a stated reference N. 0.22.1, which the lock holds, runs more of
that walk on its workers and compares whole answers in numpy blocks; on OGS-00011 the splice
proof fell from 3 h 9 min to 49 min. Through 0.20, `to_cpra` on a GRCh38 table now names a row
with no position `position_missing`, where it raised a `TypeError`. A GRCh37 table's positions
must still be integers.
