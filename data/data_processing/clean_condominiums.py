"""
clean_condominiums.py
---------------------
Cleans condominiums_features.csv into an ML-ready dataset and saves it as a CSV
so the cleaning step does not have to run on every model training iteration.

Usage:
  data/data_processing/clean_condominiums.py

Input:  data/raw_data/condominiums_features.csv
Output: data/processed_data/condominiums_clean.csv
"""

import time

import numpy as np
import pandas as pd

CONDO_PATH = "data/raw_data/condominiums_features.csv"
POI_DIST_PATH = "data/processed_data/condominiums_poi_distances.csv"
OUT_PATH = "data/processed_data/condominiums_clean.csv"

# POI distance columns to join in
POI_COLS = [
    "bfe_number",
    # Transport
    "dist_train_m",
    "dist_motorway_entrance_m",
    "dist_metro_m",
    "dist_bus_m",
    # Nature distances
    "dist_coastline_m",
    "dist_forest_m",
    "dist_lake_m",
    "dist_waterway_m",
    # Nuisance distances
    "dist_high_voltage_line_m",
    "dist_railway_track_m",
    "dist_wind_turbine_m",
    # Traffic
    "dist_traffic_count_m",
    "dist_traffic_noise_m",
]

# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
print("Loading raw data …", flush=True)
df = pd.read_csv(CONDO_PATH, low_memory=False)
print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

# ---------------------------------------------------------------------------
# 2. Drop columns
# ---------------------------------------------------------------------------
COLS_TO_DROP = [
    "building_damage_insurance",
    "on_maritime_territory",
    "facilities_toilet",
    "facilities_shower",
    "rental_status",
    "prop_level_valuation_year",
    "prop_level_property_value",
    "prop_level_land_value",
    "valuation_area_valued",
    "valuation_legal_category",
    "plan_zone",
    "plan_zone_status",
    "plan_type",
    "plan_status",
    "plan_max_environment_class",
    "plan_min_environment_class",
    # ESG category columns (redundant with scores, which are retained)
    "esg_cloudburst_category",
    "esg_coastal_erosion_category",
    "esg_coastal_erosion_score",
    "esg_groundwater_category",
    "esg_searise_category",
    "esg_waterways_category",
    # Near or all-zero columns confirmed by post-cleaning analysis
    "land_area",
    "beach_protection_area",
    "forest_reserve_area",
    "street_area",
    "area_total_floor",
    "area_unused_attic",
    "area_utilized_attic",
    "area_basement",
    "area_building_total",
    "area_building_residential",
    "area_building_commercial",
]
df = df.drop(columns=COLS_TO_DROP)
print(f"\nAfter dropping {len(COLS_TO_DROP)} columns: {df.shape[1]} cols remaining")

# ---------------------------------------------------------------------------
# 3. Row-level filters
# ---------------------------------------------------------------------------
n = len(df)

# a) bfe_number sanity check
zero_bfe = (df["bfe_number"] == 0).sum()
if zero_bfe:
    print(f"  WARNING: dropping {zero_bfe} rows with bfe_number == 0")
df = df[df["bfe_number"] != 0]

# b) construction_year: drop null and placeholder 1000
before = len(df)
df = df[df["construction_year"].notna() & (df["construction_year"] != 1000)]
print("\nRow filters:")
print(f"  construction_year (null / == 1000): -{before - len(df):,} rows")

# c) valuation_usage_code > 23 — non-residential types, keep null rows then drop col
before = len(df)
df = df[df["valuation_usage_code"].isna() | (df["valuation_usage_code"] <= 23)]
df = df.drop(columns=["valuation_usage_code"])
print(f"  valuation_usage_code > 23:          -{before - len(df):,} rows")

# d) Drop rows where property_value_preliminary_2024 is null
before = len(df)
df = df[df["property_value_preliminary_2024"].notna()]
print(f"  property_value_preliminary_2024 null: -{before - len(df):,} rows")

print(f"  Total rows after filtering: {len(df):,}  (removed {n - len(df):,})")
df = df.reset_index(drop=True)

# ---------------------------------------------------------------------------
# 4. Column transformations
# ---------------------------------------------------------------------------
print("\nApplying column transformations …")

# municipality_code: must be 3 digits
invalid_muni = df["municipality_code"].astype(str).str.len() != 3
if invalid_muni.any():
    print(
        f"  WARNING: dropping {invalid_muni.sum()} rows with invalid municipality_code"
    )
    df = df[~invalid_muni]

# zip_code: must be 4 digits
invalid_zip = df["zip_code"].astype(str).str.len() != 4
if invalid_zip.any():
    print(f"  WARNING: dropping {invalid_zip.sum()} rows with invalid zip_code")
    df = df[~invalid_zip]

# zip_name → category
df["zip_name"] = df["zip_name"].astype("category")

# energy_label: fill null → "no label" → category
df["energy_label"] = df["energy_label"].fillna("no label").astype("category")

# number_floors: fill NA with 1 → int
df["number_floors"] = df["number_floors"].fillna(1).astype(int)

# heating_installation: fill NA with 0 → int
df["heating_installation"] = df["heating_installation"].fillna(0).astype(int)

# heating_supplementary: fill NA with 0 → int
df["heating_supplementary"] = df["heating_supplementary"].fillna(0).astype(int)

# has_elevator: bool → int (True=1, False=0)
df["has_elevator"] = df["has_elevator"].astype(int)

# slks_preserved: bool True/False/NaN → 1/0/0 → int
df["slks_preserved"] = (
    df["slks_preserved"].map({True: 1, False: 0}).fillna(0).astype(int)
)

# slks_conservation_value: abs(), fill NA with 0 → int
df["slks_conservation_value"] = (
    df["slks_conservation_value"].abs().fillna(0).astype(int)
)

# slks_preservation_status: abs(), fill NA with 0 → int
df["slks_preservation_status"] = (
    df["slks_preservation_status"].abs().fillna(0).astype(int)
)

# unit_area_total: abs() for negative values, fill NA with 0 → int
df["unit_area_total"] = df["unit_area_total"].abs().fillna(0).astype(int)

# unit_area_residential: abs(), fill NA with 0 → int
df["unit_area_residential"] = df["unit_area_residential"].abs().fillna(0).astype(int)

# number_rooms: abs() for negative values, fill NA with 1 → int
df["number_rooms"] = df["number_rooms"].abs().fillna(1).astype(int)

# facilities_kitchen: E → 1, everything else (G/H/F/NA) → 0
df["facilities_kitchen"] = (df["facilities_kitchen"] == "E").astype(int)

# number_bathrooms: fill NA with 0 → int
df["number_bathrooms"] = df["number_bathrooms"].fillna(0).astype(int)

# number_flushing_toilets: fill NA with 0 → int
df["number_flushing_toilets"] = df["number_flushing_toilets"].fillna(0).astype(int)

# balcony_area: abs(), fill NA with 0 → int
df["balcony_area"] = df["balcony_area"].abs().fillna(0).astype(int)

# area_common_access_share: abs(), fill NA with 0 → int
df["area_common_access_share"] = (
    df["area_common_access_share"].abs().fillna(0).astype(int)
)

# plan_usage_general: fill NA with "Unknown" → category
df["plan_usage_general"] = df["plan_usage_general"].fillna("Unknown").astype("category")

# plan_max_floors: fill NA with column max → int
plan_max_floors_max = int(df["plan_max_floors"].max())
df["plan_max_floors"] = df["plan_max_floors"].fillna(plan_max_floors_max).astype(int)

# plan_max_constructed_percentage_area: fill NA with 60 → int
df["plan_max_constructed_percentage_area"] = (
    df["plan_max_constructed_percentage_area"].fillna(60).astype(int)
)


# unit_floor: "st" → 0, "kl" → -1, numeric strings → int, NA → 0
def _encode_floor(val) -> int:
    if pd.isna(val):
        return 0
    if val == "st":
        return 0
    if val == "kl":
        return -1
    try:
        return int(val)
    except (ValueError, TypeError):
        return 0


df["unit_floor"] = df["unit_floor"].apply(_encode_floor).astype(int)

# condominium_distribution_figure: ownership share (0–1), fill rare nulls with median
df["condominium_distribution_figure"] = df["condominium_distribution_figure"].fillna(
    df["condominium_distribution_figure"].median()
)

# ESG flood risk scores: fill rare nulls with 0 (= no risk)
for col in [
    "esg_cloudburst_score",
    "esg_groundwater_score",
    "esg_searise_score",
    "esg_waterways_score",
]:
    df[col] = df[col].fillna(0.0)

# plan_max_building_height: fill nulls with -1 (= no data, distinct from 0)
df["plan_max_building_height"] = df["plan_max_building_height"].fillna(-1).astype(int)

# plan_usage: zoning use type code, fill rare nulls with 0 (= unknown)
df["plan_usage"] = df["plan_usage"].fillna(0).astype(int)

# rebuilding_year: year of most recent renovation/extension, 0 = no rebuilding
df["rebuilding_year"] = df["rebuilding_year"].fillna(0).astype(int)

print("  Done.")

# ---------------------------------------------------------------------------
# 5. Join POI distances
# ---------------------------------------------------------------------------
print("\nJoining POI distance columns …", flush=True)
poi = pd.read_csv(POI_DIST_PATH, usecols=POI_COLS, dtype={"bfe_number": "int64"})
before_join = len(df)
df = df.merge(poi, on="bfe_number", how="left")
matched = df[POI_COLS[1:]].notna().all(axis=1).sum()
print(
    f"  Joined {len(poi):,} POI rows → {matched:,}/{before_join:,} condominiums matched"
)
if matched < before_join:
    print(
        f"  NOTE: {before_join - matched:,} condominiums have no POI distance data (left as NaN)."
    )
    print("        Run compute_poi_distances.py on the full dataset to populate these.")

# ---------------------------------------------------------------------------
# 6. Save
# ---------------------------------------------------------------------------
df.to_csv(OUT_PATH, index=False)
elapsed = time.perf_counter() - t0
print(f"\nSaved: {len(df):,} rows × {len(df.columns)} cols → {OUT_PATH}")
print(f"Total time: {elapsed:.1f}s")

# ---------------------------------------------------------------------------
# 6. Post-cleaning analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("POST-CLEANING ANALYSIS")
print("=" * 70)

# Remaining nulls
remaining_nulls = df.isnull().sum()
remaining_nulls = remaining_nulls[remaining_nulls > 0].sort_values(ascending=False)
if remaining_nulls.empty:
    print("\nNo remaining null values.")
else:
    print(f"\nRemaining nulls ({len(remaining_nulls)} columns):")
    for col, n_null in remaining_nulls.items():
        print(f"  {col:<45} {n_null:>7,} ({n_null / len(df) * 100:.1f}%)")

# Dtype summary
print("\nDtype breakdown:")
for dtype, cols in df.dtypes.groupby(df.dtypes.astype(str)):
    print(
        f"  {dtype:<12} {len(cols)} cols: {list(cols.index)[:6]}{'…' if len(cols) > 6 else ''}"
    )

# Numeric columns — outlier flags (3×IQR)
print("\nOutlier flags (3×IQR rule) — numeric columns:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
outlier_flags = []
for col in numeric_cols:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        continue
    n_high = (s > q3 + 3 * iqr).sum()
    n_low = (s < q1 - 3 * iqr).sum()
    if n_high or n_low:
        outlier_flags.append((col, n_low, n_high, s.min(), s.max()))

for col, n_low, n_high, vmin, vmax in sorted(
    outlier_flags, key=lambda x: -(x[2] + x[1])
):
    print(
        f"  {col:<45} low: {n_low:>5,}  high: {n_high:>5,}  range: [{vmin:.0f}, {vmax:.0f}]"
    )

# Specific quality flags
print("\nSpecific quality checks:")

land_gt_prop = (
    df["land_value_preliminary_2024"] > df["property_value_preliminary_2024"]
).sum()
print(
    f"  land_value_2024 > property_value_2024:   {land_gt_prop:,} rows  ← likely vurderingsstyrellsen error"
)

land_gt_prop22 = (
    df["land_value_preliminary_2022"] > df["property_value_preliminary_2022"]
).sum()
print(
    f"  land_value_2022 > property_value_2022:   {land_gt_prop22:,} rows  ← likely vurderingsstyrellsen error"
)

old_buildings = (df["construction_year"] < 1800).sum()
print(f"  construction_year < 1800:                {old_buildings:,} rows")

high_floor = (df["unit_floor"] > 30).sum()
print(f"  unit_floor > 30:                         {high_floor:,} rows")

zero_area = (df["unit_area_total"] == 0).sum()
print(f"  unit_area_total == 0:                    {zero_area:,} rows")

# Near-constant columns (single value dominates ≥90% of rows)
print("\nNear-constant columns (one value ≥90% of rows):")
found_const = False
for col in df.columns:
    top_freq = df[col].value_counts(dropna=False).iloc[0] / len(df)
    if top_freq >= 0.90:
        top_val = df[col].value_counts(dropna=False).index[0]
        print(f"  {col:<45} '{top_val}'  {top_freq * 100:.1f}%")
        found_const = True
if not found_const:
    print("  None found.")

# Categorical value counts
print("\nCategorical column distributions:")
cat_cols = df.select_dtypes(include="category").columns
for col in cat_cols:
    print(f"\n  {col}:")
    vc = df[col].value_counts(dropna=False)
    for val, cnt in vc.head(8).items():
        print(f"    {str(val):<40} {cnt:>7,} ({cnt / len(df) * 100:.1f}%)")
    if len(vc) > 8:
        print(f"    … {len(vc) - 8} more categories")
