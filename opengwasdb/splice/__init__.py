"""Splice: Analyses enter and leave a published Store Release (ADR 0112, ADR 0125).

`release` owns the operation: the request, the plan, the stages and the report. `add` is what
an Increment brings; `dense`, `se` and `sample_size` write the Dense grid; `overflow` writes
a Hybrid's Overflow; `cells` and `proof` prove the result. Import the module you need: this
package imports none, so reading one costs nothing of the others.
"""
