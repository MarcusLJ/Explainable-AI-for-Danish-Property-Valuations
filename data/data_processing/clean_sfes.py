"""
clean_sfes.py
-------------
Cleans sfes_features.csv into an ML-ready dataset for the SFE hybrid model
and saves it as a CSV so the cleaning step does not have to run on every
model training iteration.

Mirrors clean_condominiums.py with SFE-specific rules:
  - Keep only building_usage in {120 parcelhus, 130 rækkehus, 131 rækkehus}
    (130 and 131 are both BBR codes for rowhouses / række-kæde-dobbelthuse.
    Excludes 132 tofamiliehus, 110 ubebygget grund, 140 ejerlejlighed-mapped,
    plus commercial/agricultural codes.)
  - Compute the BBR weighted area used as the price denominator
  - Drop condominium-only fields (no unit_floor / no condominium_*)

Assumptions documented in `compute_weighted_area`:
  - Basement is split via `area_legal_residential_basement`:
      legal residential portion        → factor 1.0
      remainder (`area_basement` − above) → factor 0.4 (ikke godkendt til bolig)
  - Auxiliary buildings (additional_building_*) are treated as fritliggende —
    sfes_features.csv has no indbygget-vs-fritliggende flag.

Usage:
  python data/data_processing/clean_sfes.py

Input:  data/raw_data/sfes_features.csv
        data/processed_data/sfes_poi_distances.csv  (run compute_poi_distances.py first)
Output: data/processed_data/sfes_clean.csv
"""

import time

import numpy as np
import pandas as pd

SFE_PATH = "data/raw_data/sfes_features.csv"
POI_DIST_PATH = "data/processed_data/sfes_poi_distances.csv"
OUT_PATH = "data/processed_data/sfes_clean.csv"

# SFE building usage codes we KEEP:
#   120 = parcelhus (single-family detached / villa)
#   130 = rækkehus (rowhouse — one BBR variant)
#   131 = rækkehus (rowhouse — another BBR variant)
# 132 (tofamiliehus) and 110 (ubebygget grund) are excluded by the spec.
SFE_BUILDING_USAGES = {120, 130, 131}

# BBR area-type factors for the weighted area, per the user spec.
# Indbygget/fritliggende cannot be distinguished in this CSV → assume fritliggende.
AUXILIARY_BUILDING_FACTORS: dict[int, float] = {
    120: 0.80,  # Anneks (residential auxiliary)
    910: 0.25,  # Garage
    920: 0.25,  # Udhus
    930: 0.10,  # Drivhus
    940: 0.25,  # Storage / lager
    950: 0.10,  # Other auxiliary
    970: 0.10,  # Landbrugsbygning ikke i brug
}

# POI distance columns to join (subset that matters for SFE valuation).
POI_COLS = [
    "bfe_number",
    # Transport / stations
    "dist_train_m",
    "dist_metro_m",
    "dist_motorway_entrance_m",
    "dist_bus_m",
    # Nature
    "dist_coastline_m",
    "dist_forest_m",
    "dist_lake_m",
    "dist_waterway_m",
    # Nuisance
    "dist_high_voltage_line_m",
    "dist_railway_track_m",
    "dist_wind_turbine_m",
    # Traffic
    "dist_traffic_count_m",
    "dist_traffic_noise_m",
]


def compute_weighted_area(df: pd.DataFrame) -> pd.Series:
    """Compute the BBR-style weighted area for each SFE row.

    Basement is split per the user spec using `area_legal_residential_basement`:
    the legal-residential portion is credited at factor 1.0, the remainder at
    0.4. Auxiliary buildings are treated as fritliggende (see module docstring).
    """
    wa = pd.Series(0.0, index=df.index)
    wa += 1.00 * df["area_building_residential"].clip(lower=0).fillna(0)
    wa += 0.90 * df["area_utilized_attic"].clip(lower=0).fillna(0)
    wa += 0.10 * df["area_unused_attic"].clip(lower=0).fillna(0)

    # `area_basement` is the total basement area. `area_legal_residential_basement`
    # is the portion of THAT total which is BBR-approved for residential use,
    # i.e. it is a subset of `area_basement` (not an independent component).
    #
    #   basement_total = basement_legal + basement_non_legal
    #
    # So we credit the legal portion at 1.0 and apply 0.4 only to the residual
    # (basement_total - basement_legal) — never to the full basement_total.
    basement_total = df["area_basement"].clip(lower=0).fillna(0)
    # Cap legal at total in case of any future data inconsistency.
    basement_legal = (
        df["area_legal_residential_basement"].clip(lower=0).fillna(0)
    ).clip(upper=basement_total)
    basement_non_legal = basement_total - basement_legal
    wa += 1.00 * basement_legal
    wa += 0.40 * basement_non_legal

    for k in range(1, 6):
        usage_col = f"additional_building_{k}_usage"
        area_col = f"additional_building_{k}_area"
        usage = df[usage_col].fillna(0).astype(int)
        area = df[area_col].clip(lower=0).fillna(0)
        factor = usage.map(AUXILIARY_BUILDING_FACTORS).fillna(0.0)
        wa += factor * area

    return wa


def main() -> None:
    t0 = time.perf_counter()

    # ----------------------------------------------------------------------
    # 1. Load
    # ----------------------------------------------------------------------
    print("Loading raw data …", flush=True)
    df = pd.read_csv(SFE_PATH, low_memory=False)
    print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    n0 = len(df)

    # ----------------------------------------------------------------------
    # 2. Row-level filters
    # ----------------------------------------------------------------------
    print("\nRow filters:")

    # a) bfe_number sanity check
    before = len(df)
    df = df[df["bfe_number"].fillna(0).astype("int64") != 0]
    print(f"  bfe_number != 0:                    -{before - len(df):,} rows")

    # b) building_usage filter — parcelhus + rækkehus only (130 & 131 are both rowhouses)
    before = len(df)
    df = df[df["building_usage"].isin(SFE_BUILDING_USAGES)]
    print(
        f"  building_usage ∈ {{120,130,131}}:    -{before - len(df):,} rows"
    )

    # c) construction_year null / placeholder
    before = len(df)
    df = df[df["construction_year"].notna() & (df["construction_year"] != 1000)]
    print(f"  construction_year null / == 1000:   -{before - len(df):,} rows")

    # d) Centroid coordinates required for spatial neighbours
    before = len(df)
    df = df[df["centroid_lat"].notna() & df["centroid_lon"].notna()]
    print(f"  centroid_lat/lon null:              -{before - len(df):,} rows")

    # e) valuation_usage_code > 23 — non-residential. Keep nulls.
    before = len(df)
    df = df[df["valuation_usage_code"].isna() | (df["valuation_usage_code"] <= 23)]
    print(f"  valuation_usage_code > 23:          -{before - len(df):,} rows")

    # f) property_value_preliminary_2022 required (regression target)
    before = len(df)
    df = df[df["property_value_preliminary_2022"].notna()]
    df = df[df["property_value_preliminary_2022"] > 0]
    print(f"  property_value_preliminary_2022 null/≤0: -{before - len(df):,} rows")

    # g) area_building_residential > 0 required for a meaningful weighted area
    before = len(df)
    df["area_building_residential"] = df["area_building_residential"].abs()
    df = df[df["area_building_residential"] > 0]
    print(f"  area_building_residential ≤ 0:      -{before - len(df):,} rows")

    print(f"  Total after row filters: {len(df):,}  (removed {n0 - len(df):,})")
    df = df.reset_index(drop=True)

    # ----------------------------------------------------------------------
    # 3. Column transformations (mirror clean_condominiums.py)
    # ----------------------------------------------------------------------
    print("\nApplying column transformations …")

    # municipality_code must be 3 digits
    invalid_muni = df["municipality_code"].astype(str).str.len() != 3
    if invalid_muni.any():
        print(f"  WARNING: dropping {invalid_muni.sum()} rows with invalid municipality_code")
        df = df[~invalid_muni].reset_index(drop=True)

    # zip_code must be 4 digits
    invalid_zip = df["zip_code"].astype(str).str.len() != 4
    if invalid_zip.any():
        print(f"  WARNING: dropping {invalid_zip.sum()} rows with invalid zip_code")
        df = df[~invalid_zip].reset_index(drop=True)

    df["zip_name"] = df["zip_name"].astype("category")
    df["energy_label"] = df["energy_label"].fillna("no label").astype("category")
    df["number_floors"] = df["number_floors"].fillna(1).astype(int)
    df["heating_installation"] = df["heating_installation"].fillna(0).astype(int)
    df["heating_medium"] = df["heating_medium"].fillna(0).astype(int)
    df["heating_supplementary"] = df["heating_supplementary"].fillna(0).astype(int)
    df["has_elevator"] = df["has_elevator"].fillna(False).astype(int)

    # Heritage: high null rate (~86%) → 0 = not registered
    df["slks_preserved"] = (
        df["slks_preserved"].map({True: 1, False: 0}).fillna(0).astype(int)
    )
    df["slks_conservation_value"] = (
        df["slks_conservation_value"].abs().fillna(0).astype(int)
    )
    df["slks_preservation_status"] = (
        df["slks_preservation_status"].abs().fillna(0).astype(int)
    )

    # Building materials — fill nulls with 0
    df["material_exterior_wall"] = df["material_exterior_wall"].fillna(0).astype(int)
    df["material_roofing"] = df["material_roofing"].fillna(0).astype(int)
    df["building_usage"] = df["building_usage"].astype(int)

    # Areas — abs / fill 0
    for col in [
        "area_building_residential",
        "area_utilized_attic",
        "area_unused_attic",
        "area_basement",
        "area_legal_residential_basement",
        "area_building_total",
        "land_area",
    ]:
        df[col] = df[col].abs().fillna(0).astype(int)

    # Additional buildings — usages fill 0, areas abs + fill 0
    for k in range(1, 6):
        u_col = f"additional_building_{k}_usage"
        a_col = f"additional_building_{k}_area"
        df[u_col] = df[u_col].fillna(0).astype(int)
        df[a_col] = df[a_col].abs().fillna(0).astype(int)

    # Number of rooms / bathrooms / toilets — abs / fill
    df["number_rooms"] = df["number_rooms"].abs().fillna(1).astype(int)
    df["number_bathrooms"] = df["number_bathrooms"].fillna(0).astype(int)
    df["number_flushing_toilets"] = df["number_flushing_toilets"].fillna(0).astype(int)

    # Facilities (letter codes, fill nulls with empty string then category)
    for col in ["facilities_kitchen", "facilities_toilet", "facilities_shower"]:
        df[col] = df[col].fillna("none").astype("category")

    # Balcony area (rare on SFE but harmless to keep consistent with condo schema)
    df["balcony_area"] = df["balcony_area"].abs().fillna(0).astype(int)

    # Plan fields
    df["plan_usage_general"] = (
        df["plan_usage_general"].fillna("Unknown").astype("category")
    )
    plan_max_floors_max = int(df["plan_max_floors"].max()) if df["plan_max_floors"].notna().any() else 2
    df["plan_max_floors"] = df["plan_max_floors"].fillna(plan_max_floors_max).astype(int)
    df["plan_max_constructed_percentage_area"] = (
        df["plan_max_constructed_percentage_area"].fillna(30).astype(int)
    )
    df["plan_usage"] = df["plan_usage"].fillna(0).astype(int)
    df["plan_max_building_height"] = df["plan_max_building_height"].fillna(-1).astype(int)

    # ESG columns are not used by the SFE model — drop them outright so the
    # cleaned CSV stays small.
    esg_cols = [c for c in df.columns if c.startswith("esg_")]
    if esg_cols:
        df = df.drop(columns=esg_cols)
        print(f"  Dropped {len(esg_cols)} ESG columns from output.")

    df["rebuilding_year"] = df["rebuilding_year"].fillna(0).astype(int)

    # Drop valuation_usage_code now that the filter has been applied
    df = df.drop(columns=["valuation_usage_code"], errors="ignore")

    # ----------------------------------------------------------------------
    # 4. Compute weighted area (BBR factors)
    # ----------------------------------------------------------------------
    print("\nComputing weighted area …")
    df["weighted_area"] = compute_weighted_area(df)
    before = len(df)
    df = df[df["weighted_area"] > 0].reset_index(drop=True)
    print(f"  weighted_area > 0 filter:            -{before - len(df):,} rows")
    print(
        f"  weighted_area summary: min={df['weighted_area'].min():.1f}, "
        f"median={df['weighted_area'].median():.1f}, max={df['weighted_area'].max():.1f}"
    )

    # ----------------------------------------------------------------------
    # 5. Join POI distances
    # ----------------------------------------------------------------------
    print("\nJoining POI distance columns …", flush=True)
    poi = pd.read_csv(POI_DIST_PATH, usecols=POI_COLS, dtype={"bfe_number": "int64"})
    before_join = len(df)
    df = df.merge(poi, on="bfe_number", how="left")
    matched = df[POI_COLS[1:]].notna().all(axis=1).sum()
    print(f"  Joined {len(poi):,} POI rows → {matched:,}/{before_join:,} SFEs matched")
    if matched < before_join:
        print(
            f"  NOTE: {before_join - matched:,} SFEs have no POI distance data (left as NaN)."
        )

    # ----------------------------------------------------------------------
    # 6. Save
    # ----------------------------------------------------------------------
    df.to_csv(OUT_PATH, index=False)
    elapsed = time.perf_counter() - t0
    print(f"\nSaved: {len(df):,} rows × {len(df.columns)} cols → {OUT_PATH}")
    print(f"Total time: {elapsed:.1f}s")

    # ----------------------------------------------------------------------
    # 7. Post-cleaning summary
    # ----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("POST-CLEANING SUMMARY")
    print("=" * 70)
    remaining_nulls = df.isnull().sum()
    remaining_nulls = remaining_nulls[remaining_nulls > 0].sort_values(ascending=False)
    if remaining_nulls.empty:
        print("\nNo remaining null values.")
    else:
        print(f"\nRemaining nulls ({len(remaining_nulls)} columns):")
        for col, n_null in remaining_nulls.items():
            print(f"  {col:<45} {n_null:>7,} ({n_null / len(df) * 100:.1f}%)")

    print("\nbuilding_usage distribution:")
    print(df["building_usage"].value_counts().to_string())


if __name__ == "__main__":
    main()
