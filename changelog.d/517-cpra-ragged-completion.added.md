- **`complete-ragged --byte-genome GENOME --dbsnp TABLE` completes format 0.4.0
  Ragged sources (#517, #524, ADR 0111).** It retains observed values and fills
  only within an Analysis's regions at the panel variants' canonical CPRA
  coordinates. `complete-ragged-resume` verifies the recorded inputs before
  reusing blocks, and `check-observed-view` checks the same CPRA geometry.
