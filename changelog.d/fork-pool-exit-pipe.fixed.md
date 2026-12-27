A fork pool with more workers than its result pipe holds exit messages for (195 on a
one-page pipe, which a user past `pipe-user-pages-soft` gets) no longer hangs for ever as
it closes: `fork_pool` reads the pipe's size and runs fewer workers, with a warning.
`resolve-analyses`, `derive-dbsnp-rsids` and the 0.1.0 to 0.2.0 conversion now make their
pools through `fork_pool`, the conversion with no more workers than shards.
