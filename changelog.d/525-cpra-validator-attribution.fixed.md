**`validate` names the faulty dbSNP declaration or rsid index on a 0.4.0 Store
Release (issue #525, ADR 0110).** The Variant Table, CPRA sidecars and Hybrid
Dense grid remain readable when a shared rsid sidecar is missing or malformed.
Validation checks the dbSNP declaration against the Store Reader's requirements,
reports forbidden declarations on Dense Components, and checks the integer index
against Variant Table rows when the alias rule is selected on its own.
