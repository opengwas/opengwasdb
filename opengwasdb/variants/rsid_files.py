"""The shared Variant Axis's integer rsid and alias files (spec §4.0)."""

RSID_INDEX_FILES: tuple[str, str] = ("variant_rsid_index.npy", "variant_rsid_index_rows.npy")
RSID_ALIAS_FILES: tuple[str, str] = (
    "variant_rsid_alias_merged.npy",
    "variant_rsid_alias_current.npy",
)
