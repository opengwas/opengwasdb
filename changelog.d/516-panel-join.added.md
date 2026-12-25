- **`opengwasdb ld panel-join` makes one completion panel of finished ones (issue #516, ADR
  0120).** `--panel DIR` gives every chromosome a panel holds, `--panel DIR=X,Y,MT` only those
  named. Blocks are kept byte for byte, their files hard-linked, and the joined panel is published
  only once every file matches its manifest. Two panels giving one chromosome, or of different
  ancestries, Byte Genomes or rules, are refused.
