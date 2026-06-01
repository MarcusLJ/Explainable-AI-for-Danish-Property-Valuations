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

# SFE main-building usage codes we KEEP (per the updated extraction spec):
#   120 = parcelhus (single-family detached / villa)
#   121 = stuehus til landbrugsejendom (farmhouse residence)
#   122 = fritliggende enfamiliehus i tæt-lav bebyggelse
#   130 = rækkehus (rowhouse — one BBR variant)
#   131 = rækkehus (rowhouse — another BBR variant)
#   132 = række/kæde/dobbelthus med lodret skel (two-unit variant)
# Any other main-building code (incl. 110 ubebygget grund, 140 ejerlejlighed,
# 132+ commercial / agricultural) → row excluded.
SFE_BUILDING_USAGES = {120, 121, 122, 130, 131, 132}

# BBR additional-building usage codes that are ALLOWED to remain on a row.
# Any additional building outside this set with non-zero area → drop the row.
# Code 999 (Ukendt) is allowed only structurally: we zero that specific slot
# but keep the row. Same applies if an unapproved code happens to have area=0.
ALLOWED_AUX_USAGES = frozenset({
    0,    # empty slot (no auxiliary building)
    185,  # Anneks i tilknytning til helårsbolig
    190,  # Anden bygning til helårsbeboelse
    223,  # Værksted (workshop)
    910,  # Garage
    920,  # Carport
    930,  # Udhus
    940,  # Drivhus
    950,  # Fritliggende overdækning (canopy)
    960,  # Fritliggende udestue (conservatory)
    970,  # Tiloversbleven landbrugsbygning
    990,  # Faldefærdig bygning (dilapidated)
    999,  # Ukendt bygning (zeroed out, row kept)
})

# BBR area-type factors for the weighted area, per the user spec from §1.
# Indbygget/fritliggende cannot be distinguished in this CSV → assume fritliggende.
AUXILIARY_BUILDING_FACTORS: dict[int, float] = {
    185: 0.80,  # Anneks i tilknytning til helårsbolig
    190: 0.80,  # Anden bygning til helårsbeboelse (treated as anneks-equivalent)
    223: 0.10,  # Værksted (workshop)
    910: 0.25,  # Garage (fritliggende)
    920: 0.10,  # Carport (fritliggende)
    930: 0.25,  # Udhus (fritliggende)
    940: 0.10,  # Drivhus
    950: 0.10,  # Fritliggende overdækning
    960: 0.25,  # Fritliggende udestue
    970: 0.10,  # Tiloversbleven landbrugsbygning
    990: 0.00,  # Faldefærdig bygning — contributes no weighted area
}

# Per-usage auxiliary-area feature names. Each row's additional_building_{1..5}
# entries are summed into one of these columns based on usage code, so the
# regression sees "this property has 20 m² of garage" rather than five
# anonymous (usage, area) slots that the model can't make sense of.
AUXILIARY_AREA_COLUMNS: dict[int, str] = {
    185: "aux_area_anneks",
    190: "aux_area_helaars_other",
    223: "aux_area_workshop",
    910: "aux_area_garage",
    920: "aux_area_carport",
    930: "aux_area_shed",          # udhus
    940: "aux_area_greenhouse",    # drivhus
    950: "aux_area_canopy",        # fritliggende overdækning
    960: "aux_area_conservatory",  # fritliggende udestue
    970: "aux_area_agricultural",
    990: "aux_area_dilapidated",
}

# Hard outlier filters per user spec.
MAX_RESIDENTIAL_AREA = 600  # m² — drop rows above this; mansions blow up the OLS tail.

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


def compute_auxiliary_areas(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Sum additional_building_{1..5}_area into per-usage categories.

    Returns a dict {col_name: Series} containing one column per entry in
    AUXILIARY_AREA_COLUMNS. A property with a 20 m² garage as
    additional_building_1 and a 8 m² greenhouse as additional_building_3 ends
    up with aux_area_garage=20 and aux_area_greenhouse=8.
    """
    out = {name: pd.Series(0, index=df.index, dtype=int)
           for name in AUXILIARY_AREA_COLUMNS.values()}
    for k in range(1, 6):
        usage_col = f"additional_building_{k}_usage"
        area_col = f"additional_building_{k}_area"
        usage = df[usage_col].fillna(0).astype(int)
        area = df[area_col].clip(lower=0).fillna(0).astype(int)
        for code, col_name in AUXILIARY_AREA_COLUMNS.items():
            out[col_name] = out[col_name] + np.where(usage == code, area, 0)
    return out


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

    # h) area_building_residential ≤ MAX_RESIDENTIAL_AREA (drops mansions whose
    #    extreme size² and commercial/auxiliary mixes destabilise the OLS tail).
    before = len(df)
    df = df[df["area_building_residential"] <= MAX_RESIDENTIAL_AREA]
    print(
        f"  area_building_residential > {MAX_RESIDENTIAL_AREA}:     -{before - len(df):,} rows"
    )

    # i) Commercial area must never exceed residential area. A property whose
    #    commercial floor area is larger than its residential floor area is
    #    fundamentally a commercial property mis-classified as an SFE; the
    #    valuation model is not designed for those.
    before = len(df)
    commercial = df["area_building_commercial"].fillna(0)
    residential = df["area_building_residential"].fillna(0)
    df = df[commercial <= residential]
    print(
        f"  area_building_commercial > residential: -{before - len(df):,} rows"
    )

    # j) Additional-building usage validation per the updated extraction spec:
    #    - Code 999 (ukendt): zero out that specific slot but keep the row.
    #    - Unapproved code with area == 0: zero out the slot, keep the row.
    #    - Unapproved code with area > 0: drop the row (real building of a
    #      non-residential / mis-classified type).
    #    With the current extraction this is a defensive no-op because the
    #    pipeline upstream already restricts the codes, but it keeps cleaning
    #    robust against future re-extractions.
    before = len(df)
    row_drop_mask = pd.Series(False, index=df.index)
    for k in range(1, 6):
        u_col = f"additional_building_{k}_usage"
        a_col = f"additional_building_{k}_area"
        usage = df[u_col].fillna(0).astype(int)
        area = df[a_col].fillna(0)
        approved = usage.isin(ALLOWED_AUX_USAGES)
        # Slot-zeroing: (999 OR unapproved-but-zero-area) → blank that slot.
        zero_slot = (usage == 999) | (~approved & (area <= 0))
        if zero_slot.any():
            df.loc[zero_slot, u_col] = 0
            df.loc[zero_slot, a_col] = 0
        # Row-drop: unapproved code AND area > 0.
        row_drop_mask |= (~approved) & (area > 0)
    if row_drop_mask.any():
        df = df[~row_drop_mask]
    n_dropped = before - len(df)
    print(
        f"  additional_building disallowed code w/ area>0: -{n_dropped:,} rows"
    )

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
    # 4. Compute weighted area (BBR factors) + per-usage auxiliary areas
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

    print("\nComputing per-usage auxiliary-area features …")
    aux = compute_auxiliary_areas(df)
    for col_name, series in aux.items():
        df[col_name] = series
    nonzero_summary = {c: int((df[c] > 0).sum()) for c in AUXILIARY_AREA_COLUMNS.values()}
    print("  Rows with non-zero auxiliary area, by category:")
    for c, n in nonzero_summary.items():
        print(f"    {c:<28} {n:>9,}")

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
