- **A build, extraction or validation that lifts an indel now refuses it, naming
  it, instead of storing it at a spelling the target assembly does not carry
  (issue #479, ADR 0108 §3).** `lifted_rows` placed every variant by its first
  base; on a reverse-strand chain block that complemented an indel's alleles
  without reversing them (hg19 `2:1000:A:AT` became `2:999001:T:TA`), and GRCh38
  contradicts 729 of 1,456 such Pan-UKB indels. It now raises `IndelLiftRefused`
  for any batch holding an indel, until the span lift lands. No published Store
  holds a lifted indel, and the hg19 sources of the planned rebuild (ukb-b,
  eQTLGen) hold none.
