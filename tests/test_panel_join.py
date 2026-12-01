"""#535: a Store's CPRAs join a CPRA-native panel block's rows by its sorted key sidecar.

The block's rows are not in key-byte order (`1:100…` sorts before `1:20…` as bytes, after it as
a position), and one key is longer than the sidecar's 24-byte key, so the join must sort by the
sidecar's keys and settle a long key on its full bytes. Each expectation is a row of the list
below, read by eye.
"""

from __future__ import annotations

import numpy as np
from ogquery.alid_sidecar import KEY_WIDTH, encode_alids
from ogquery.cpra_sidecar import CpraSidecar

from opengwasdb.completion.panel_join import join_by_cpra, panel_keys

#: The block's rows, in its Variant Table order (position, REF, ALT).
PANEL = ["1:20:A:G", "1:100:C:T", "1:100:C:CTTTTTTTTTTTTTTTTTTTTTT", "1:150:CA:C"]


def _panel() -> CpraSidecar:
    encoded = encode_alids(PANEL)
    return panel_keys((encoded.utf8, encoded.offsets, encoded.keys, encoded.order))


def test_the_fixture_needs_the_sorted_keys_and_the_full_bytes() -> None:
    assert sorted(PANEL) != PANEL
    assert len(PANEL[2]) > KEY_WIDTH


def test_store_variants_join_their_panel_rows_and_the_rest_are_off_panel() -> None:
    store = [
        "1:150:CA:C",            # row 3
        "1:100:C:CTTTTTTTTTTTTTTTTTTTTTT",  # row 2, longer than a key
        "1:100:C:CTTTTTTTTTTTTTTTTTTTTTTT",  # shares its key, but not the panel's
        "1:20:A:G",              # row 0
        "1:20:G:A",              # the same site spelt the other way: no panel row
        "1:99:C:T",              # off the panel
    ]
    joined = join_by_cpra(store, _panel())
    assert joined.rows.tolist() == [3, 2, -1, 0, -1, -1]
    assert joined.off_panel.tolist() == [False, False, True, False, True, True]
    assert joined.n_off_panel == 3


def test_a_store_with_no_variant_on_the_panel_is_all_off_panel() -> None:
    joined = join_by_cpra(["2:5:A:C"], _panel())
    assert joined.n_off_panel == 1
    assert join_by_cpra([], _panel()).rows.dtype == np.int64
