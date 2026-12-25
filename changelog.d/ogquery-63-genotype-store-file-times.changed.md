**opengwasdb now reads the released ogquery 0.23 (opengwas/ogquery#63, #599).**
`pip install opengwasdb` requires `ogquery>=0.23,<0.24`, and the `ld-build` and `dev` extras
`ogquery[genotype]>=0.23,<0.24`; the lock holds 0.23.2, which both changes below need.
**A copied or downloaded Genotype Store opens:** an open compares
each genotype file's size and no longer its modification time. It does not hash the files, so check
their SHA-256 when you copy or download them; `opengwasdb ld validate` compares every one with the
store's record. A banded read that stops early also raises its error, where it could wait for ever.
