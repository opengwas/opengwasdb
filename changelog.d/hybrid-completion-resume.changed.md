`complete-hybrid`'s band write sizes its worker pool for the band holding the most panel
crossovers (#594, the #593 review): each crossover costs a worker 256 bytes beside the band's
own cells (its indices, its gathered observation, the codes it is judged and coded by and
its side-table entries) and the parent 36 bytes of the band's result, counted from the
placed cells' rows alone. A 200,000-row band of 2,514 Analyses holding 200 million
crossovers was budgeted at 16.36 GB a worker, under the 18.65 GB its values, codes and
crossover arrays take; it is now budgeted at 67.6 GB, so a host that fits two
crossover-free bands runs it alone. Each shard is still written once.
