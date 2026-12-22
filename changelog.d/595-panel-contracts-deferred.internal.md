- **A panel's block contracts can be checked by the caller that prepares its
  blocks (issue #595).** `bound_cpra_panel` and `open_cpra_panel_at` take
  `defer_contracts` (default off): set, the gate leaves each block's contract to
  its caller, which must check every block's (`_require_contract`) before it
  reads one. `_require_contract` takes the block's keys where its caller has
  already parsed the table from the verified bytes. The calibration harness uses
  both to check EUR's 1,459 contracts across its workers on the tables it
  prepares, rather than parsing 20.84 M table rows serially and again. Every
  completion still checks them at the gate; no answer, refusal or
  `format_version` changes.
