"""
sfe_hybrid_model.py
-------------------
Reconstructs Vurderingsstyrelsen's hybrid valuation model for Danish
single-family estates (SFEs — parcelhus and rækkehus; BBR codes 120, 130, 131).

Same architecture as models/hybrid_model.py with two key differences (per
the user spec):
  1. K = 15 spatial neighbours (instead of 10), with the user-supplied
     decreasing weight vector that sums to ~100 %.
  2. Square-meter price is denominated by the BBR weighted_area
     (computed in clean_sfes.py), not by residential area.

Method:
  1. Fit OLS on log(property_value_preliminary_2022 / weighted_area) using all
     SFE features (one-hot encoded categoricals incl. building_usage).
  2. Build a BallTree (haversine) on SOLD SFEs only — references already
     filtered to free-trade transactions in 2016–2022 with the MAD outlier
     filter applied by compute_sfe_prices.py.
  3. For each property, query the K=15 nearest sold neighbours (no rerank —
     SFEs are one-unit-per-coordinate so no in-building ties).
  4. Base price = weighted average of those 15 neighbours' sales sqm prices.
  5. Hedonic correction = weighted average over neighbours of
     (subject_features − neighbour_features) · beta.
  6. Predicted log sqm price = base price + hedonic correction.
     Predicted property value = exp(predicted log sqm) × weighted_area.

Usage:
  python models/sfe_hybrid_model.py

Input:  data/processed_data/sfes_with_area_prices.csv
Output: models/artifacts/hybrid_model_sfe.joblib
"""

import gc
import os
import sys
import time

# Make `from models._shared import …` work when invoked as `python models/sfe_hybrid_model.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)
from sklearn.neighbors import BallTree

from models._shared import (
    MUNICIPALITY_TO_REGION,
    compute_hedonic_correction,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = "data/processed_data/sfes_with_area_prices.csv"
ARTIFACT_PATH = "models/artifacts/hybrid_model_sfe.joblib"

# ---------------------------------------------------------------------------
# Columns to drop before modelling
# ---------------------------------------------------------------------------
DROP_COLS = [
    # Identifiers / display-only
    "bfe_number",
    "address",
    "street_name",
    "zip_name",
    "energy_label_valid_from",
    "land_lot_code",
    "supplementary_city_name",
    # Exact linear dual of `age` (age = 2022 - construction_year). Keeping
    # both causes OLS to dump the entire age signal into age_sq via the
    # collinear pair, which corrupts feature attributions. Keep `age` and
    # `age_sq` only.
    "construction_year",
    # Targets / leakage
    "square_meter_price_2022",
    "price_2022",
    "trade_date",
    "sales_price",
    "land_value_preliminary_2024",
    "land_value_preliminary_2022",
    "property_value_preliminary_2024",
    # SFE additional-building components — already baked into weighted_area
    "additional_building_1_usage",
    "additional_building_1_area",
    "additional_building_2_usage",
    "additional_building_2_area",
    "additional_building_3_usage",
    "additional_building_3_area",
    "additional_building_4_usage",
    "additional_building_4_area",
    "additional_building_5_usage",
    "additional_building_5_area",
    # ESG categorical scores already aggregated as numeric
    "esg_cloudburst_score",
    "esg_groundwater_score",
    "esg_searise_score",
    "esg_waterways_score",
    "esg_cloudburst_category",
    "esg_groundwater_category",
    "esg_searise_category",
    "esg_waterways_category",
    "esg_coastal_erosion_category",
    "esg_coastal_erosion_score",
    # Plan / valuation auxiliary fields with extreme nullity or weak signal
    "plan_max_building_height",
    "plan_usage",
    "plan_zone",
    "plan_zone_status",
    "plan_type",
    "plan_status",
    "plan_min_parcel_size",
    "plan_max_environment_class",
    "plan_min_environment_class",
    "valuation_legal_category",
    "valuation_area_valued",
    "prop_level_valuation_year",
    "prop_level_property_value",
    "prop_level_land_value",
    # Misc
    "beach_protection_area",
    "forest_reserve_area",
    "street_area",
    "floor_area_br18",
    "area_total_floor",
    "rental_status",
    "public_subsidy",
    "water_supply",
    "drainage",
    "building_damage_insurance",
    "on_maritime_territory",
    "unit_area_total",
    "unit_area_commercial",
    "area_building_commercial",
    "area_building_total",
    "cadastre_registered_area",
]

# ---------------------------------------------------------------------------
# Categorical columns for one-hot encoding
# ---------------------------------------------------------------------------
CATEGORICAL_COLS = [
    "plan_usage_general",
    "material_exterior_wall",
    "material_roofing",
    "heating_installation",
    "heating_medium",
    "heating_supplementary",
    "has_elevator",
    "slks_preserved",
    "slks_conservation_value",
    "slks_preservation_status",
    "facilities_kitchen",
    "facilities_toilet",
    "facilities_shower",
    "municipality_code",
    "region_code",
    "energy_label",
    "building_usage",  # parcelhus (120) vs. rækkehus (130 / 131) shifts
]

# ---------------------------------------------------------------------------
# POI distance columns — grouped by type with clipping thresholds
# (mirrors the condo model; values match the user's max-distance spec)
# ---------------------------------------------------------------------------
TRANSPORT_POI_COLS = [
    "dist_bus_m",
    "dist_metro_m",
    "dist_motorway_entrance_m",
    "dist_train_m",
]
NATURE_POI_COLS = [
    "dist_coastline_m",
    "dist_forest_m",
    "dist_lake_m",
    "dist_waterway_m",
]
NUISANCE_POI_COLS = [
    "dist_high_voltage_line_m",
    "dist_railway_track_m",
    "dist_wind_turbine_m",
]
TRAFFIC_POI_COLS = [
    "dist_traffic_count_m",
    "dist_traffic_noise_m",
]

# ---------------------------------------------------------------------------
# Spatial neighbour settings — SFE-specific
# ---------------------------------------------------------------------------
K_NEIGHBORS = 15
# No reranking for SFE (one unit per coordinate), so we only need K candidates.
# Keeping query_k tight is a substantial memory win for the BallTree result arrays.
QUERY_K = K_NEIGHBORS
NEIGHBOR_WEIGHTS = np.array(
    [12.9, 12.0, 11.1, 10.2, 9.3, 8.4, 7.6, 6.7,
      5.8,  4.9,  4.0,  3.1, 2.2, 1.3, 0.4],
    dtype=float,
)

# Columns to drop from `df` right after CSV load — they are neither model
# inputs nor needed by anything downstream (raw_property_data is captured as a
# subset BEFORE this drop, so display still has access to additional_building_*
# usage/area columns). Shedding these ~35 cols early roughly halves pandas
# memory through the rest of the pipeline.
EARLY_DROP_COLS = [
    # All ESG columns — explicitly excluded per user request
    "esg_cloudburst_category",
    "esg_cloudburst_score",
    "esg_coastal_erosion_category",
    "esg_coastal_erosion_score",
    "esg_groundwater_category",
    "esg_groundwater_score",
    "esg_searise_category",
    "esg_searise_score",
    "esg_waterways_category",
    "esg_waterways_score",
    # High-null / unused planning fields
    "plan_zone",
    "plan_zone_status",
    "plan_type",
    "plan_status",
    "plan_min_parcel_size",
    "plan_max_environment_class",
    "plan_min_environment_class",
    "plan_max_building_height",
    "plan_usage",
    # SFE-only fields with low coverage and weak signal
    "rental_status",
    "public_subsidy",
    "water_supply",
    "drainage",
    "building_damage_insurance",
    "on_maritime_territory",
    "valuation_legal_category",
    "valuation_area_valued",
    "prop_level_valuation_year",
    "prop_level_property_value",
    "prop_level_land_value",
    # Misc dead-weight
    "beach_protection_area",
    "forest_reserve_area",
    "street_area",
    "floor_area_br18",
    "area_total_floor",
    "area_building_total",
    "area_building_commercial",
    "cadastre_registered_area",
    "unit_area_total",
    "unit_area_commercial",
    # BBR unit-level residential area; for SFEs this duplicates
    # area_building_residential and creates a near-collinear pair that
    # splits the size signal across two columns in the explainer.
    "unit_area_residential",
    "land_lot_code",
    "energy_label_valid_from",
    "supplementary_city_name",
    "balcony_area",
    # Additional-building components already baked into weighted_area
    "additional_building_1_usage",
    "additional_building_1_area",
    "additional_building_2_usage",
    "additional_building_2_area",
    "additional_building_3_usage",
    "additional_building_3_area",
    "additional_building_4_usage",
    "additional_building_4_area",
    "additional_building_5_usage",
    "additional_building_5_area",
]

# Columns kept verbatim for the variables-display view
DISPLAY_COLS_FROM_PROCESSED = [
    "bfe_number",
    "address",
    "municipality_code",
    "zip_code",
    "zip_name",
    "centroid_lat",
    "centroid_lon",
    "construction_year",
    "energy_label",
    "building_usage",
    "land_area",
    "weighted_area",
    "area_building_residential",
    "area_utilized_attic",
    "area_unused_attic",
    "area_basement",
    "area_legal_residential_basement",
    "rebuilding_year",
    "material_exterior_wall",
    "material_roofing",
    "number_floors",
    "heating_installation",
    "heating_medium",
    "heating_supplementary",
    "has_elevator",
    "slks_preserved",
    "slks_conservation_value",
    "slks_preservation_status",
    "number_rooms",
    "facilities_kitchen",
    "facilities_toilet",
    "facilities_shower",
    "number_bathrooms",
    "number_flushing_toilets",
    "plan_usage_general",
    "plan_max_floors",
    "plan_max_constructed_percentage_area",
    "property_value_preliminary_2022",
    "land_value_preliminary_2022",
    "property_value_preliminary_2024",
    "land_value_preliminary_2024",
    "additional_building_1_usage",
    "additional_building_1_area",
    "additional_building_2_usage",
    "additional_building_2_area",
    "additional_building_3_usage",
    "additional_building_3_area",
    "additional_building_4_usage",
    "additional_building_4_area",
    "additional_building_5_usage",
    "additional_building_5_area",
    # Per-usage aggregated auxiliary areas (model features + variables view).
    # Keys match the BBR codes documented in clean_sfes.py:
    #   185 anneks, 190 helårsbeboelse, 223 værksted, 910 garage, 920 carport,
    #   930 udhus, 940 drivhus, 950 overdækning, 960 udestue, 970 landbrug,
    #   990 faldefærdig.
    "aux_area_anneks",
    "aux_area_helaars_other",
    "aux_area_workshop",
    "aux_area_garage",
    "aux_area_carport",
    "aux_area_shed",
    "aux_area_greenhouse",
    "aux_area_canopy",
    "aux_area_conservatory",
    "aux_area_agricultural",
    "aux_area_dilapidated",
    # POI distances
    "dist_bus_m",
    "dist_metro_m",
    "dist_motorway_entrance_m",
    "dist_train_m",
    "dist_coastline_m",
    "dist_forest_m",
    "dist_lake_m",
    "dist_waterway_m",
    "dist_high_voltage_line_m",
    "dist_railway_track_m",
    "dist_wind_turbine_m",
    "dist_traffic_count_m",
    "dist_traffic_noise_m",
    # Sales
    "sales_price",
    "trade_date",
    "price_2022",
    "square_meter_price_2022",
    "area_square_meter_price_2022",
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows, engineer features, add region codes — in place on the
    already-loaded DataFrame. (CSV is loaded once at the top of main().)"""
    before = len(df)
    df = df[df["property_value_preliminary_2022"].notna()]
    df = df[df["property_value_preliminary_2022"] > 0]
    df = df[df["weighted_area"] > 0]
    df = df[df["area_square_meter_price_2022"] > 0]
    print(
        f"  Filtered: removed {before - len(df):,} invalid rows ({len(df):,} remaining)"
    )

    # POI distance clipping (matches the condo model's caps)
    df[TRANSPORT_POI_COLS] = df[TRANSPORT_POI_COLS].clip(upper=2000)
    df[TRAFFIC_POI_COLS] = df[TRAFFIC_POI_COLS].clip(upper=1000)
    df[NUISANCE_POI_COLS] = df[NUISANCE_POI_COLS].clip(upper=2000)
    df[NATURE_POI_COLS] = df[NATURE_POI_COLS].clip(upper=2000)

    # Engineered features (parallel to condo's age / m2 transforms)
    df["log_property_value_square_meter"] = np.log(
        df["property_value_preliminary_2022"] / df["weighted_area"]
    )
    df["log_area_prices"] = np.log(df["area_square_meter_price_2022"])
    df["lat_lon"] = df["centroid_lat"] * df["centroid_lon"]
    df["age"] = 2022 - df["construction_year"]
    df["age_sq"] = df["age"] ** 2
    df["weighted_area_sq"] = df["weighted_area"] ** 2
    df["weighted_area_log"] = np.log(df["weighted_area"])
    df["land_area_log"] = np.log(df["land_area"].clip(lower=1))

    # Region mapping
    df["region_code"] = df["municipality_code"].map(MUNICIPALITY_TO_REGION)
    unmapped = df["region_code"].isna().sum()
    if unmapped > 0:
        raise ValueError(
            f"{unmapped} rows have unmapped municipality codes: "
            f"{df.loc[df['region_code'].isna(), 'municipality_code'].unique()}"
        )
    df["region_code"] = df["region_code"].astype(int)

    region_counts = df["region_code"].value_counts().sort_index()
    print(f"  Region distribution:\n{region_counts.to_string()}")
    print("\n  building_usage distribution:")
    print(df["building_usage"].value_counts().to_string())

    return df


def prepare_features(df: pd.DataFrame):
    """Drop columns, one-hot encode categoricals, split X and y."""
    y = df["log_property_value_square_meter"]

    X = df.drop(columns=DROP_COLS, errors="ignore")
    X = X.drop(
        columns=[
            "log_property_value_square_meter",
            "property_value_preliminary_2022",
            "area_square_meter_price_2022",
            "log_area_prices",
        ],
        errors="ignore",
    )

    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].astype("category")

    X = pd.get_dummies(
        X,
        columns=[c for c in CATEGORICAL_COLS if c in X.columns],
        drop_first=True,
        dtype=np.uint8,  # one-hot indicators only need 1 byte each
    )

    print(f"  Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} cols")
    return X, y, list(X.columns)


def fit_hybrid_model(X_all, y_all, coords, sold_mask, log_sales_sqm):
    """Fit the SFE hybrid model (no rerank — one unit per coordinate).

    Standardisation note
    --------------------
    Pure OLS is scale-invariant in exact arithmetic, but with raw-scale columns
    whose norms differ by 3–9 orders of magnitude (e.g. age_sq σ≈8,000 vs.
    one-hot dummies σ≤1), the float32 LAPACK SVD path used by sklearn rounds
    tiny coefficients down to ~1e-7 (the float32 epsilon), collapsing ~99 %
    of the attribution mass into the two largest-norm columns (age_sq and
    weighted_area_sq). We empirically verified that even after the
    residential≤600 cap + deduplication, plain raw OLS still leaves only ~4
    features with non-trivial contributions per property — the column-norm
    asymmetry is the dominant numerical issue, not the outliers.

    To recover non-trivial coefficients for every feature we z-standardise
    X_all before the fit, then map the standardised-scale beta back to raw
    scale so the existing explainer math (`feature_diff * beta` in raw scale)
    keeps working unchanged.
    """
    print("  Capturing column means and stds for standardisation …", flush=True)
    x_mean = X_all.mean(axis=0)  # float32, shape (F,)
    x_std = X_all.std(axis=0)    # float32, shape (F,)
    # Guard against zero-variance columns — replace with 1 so the divide is a
    # no-op and beta_std for that feature is whatever OLS assigns (usually 0).
    safe_std = np.where(x_std > 0, x_std, 1).astype(np.float32)

    # Standardise X_all in place: float32 throughout to keep memory flat.
    X_all -= x_mean
    X_all /= safe_std

    model = LinearRegression(copy_X=False)
    model.fit(X_all, y_all)

    # Restore X_all to raw scale in place (no extra allocation).
    X_all *= safe_std
    X_all += x_mean

    # Map standardised-scale beta -> raw-scale beta so the explainer (which
    # consumes raw X) reproduces identical predictions.
    beta_std = model.coef_.copy().astype(np.float64)
    intercept_std = float(model.intercept_)
    beta_raw = beta_std / safe_std.astype(np.float64)
    intercept_raw = intercept_std - x_mean.astype(np.float64) @ beta_raw
    model.coef_ = beta_raw.astype(np.float64)
    model.intercept_ = float(intercept_raw)
    beta = model.coef_

    sold_indices = np.where(sold_mask)[0]
    coords_rad = np.radians(coords)
    coords_sold_rad = coords_rad[sold_indices]
    tree_sold = BallTree(coords_sold_rad, metric="haversine")

    print(f"  OLS fitted on {len(y_all):,} SFEs")
    print(f"  BallTree built on {len(sold_indices):,} sold SFEs")

    q_k = min(QUERY_K, len(sold_indices))
    _, nn_local_raw = tree_sold.query(coords_rad, k=q_k)
    nn_local_final = nn_local_raw[:, :K_NEIGHBORS]
    nn_full_final = sold_indices[nn_local_final]

    # Base price = weighted avg of sold neighbours' sales sqm prices
    neighbor_sales = log_sales_sqm[nn_local_final]  # (N, K)
    base_log_price = np.average(neighbor_sales, axis=1, weights=NEIGHBOR_WEIGHTS)

    # Hedonic correction — small chunk_size (2 000) keeps the (chunk, K, F)
    # float32 tensor under ~25 MB at K=15, F~200, on top of X_all itself.
    weighted_corrections = compute_hedonic_correction(
        X_all=X_all,
        nn_full=nn_full_final,
        beta=beta,
        weights=NEIGHBOR_WEIGHTS,
        chunk_size=2_000,
    )

    y_pred_log = base_log_price + weighted_corrections
    y_pred = np.exp(y_pred_log)
    y_true = np.exp(y_all)

    r2 = r2_score(y_all, y_pred_log)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    metrics = {"r2": r2, "mae": mae, "mape": mape}
    return model, tree_sold, coords_rad, sold_indices, metrics


def save_artifacts(
    path,
    model,
    tree_sold,
    feature_names,
    X_all,
    y_all,
    coords_rad,
    sold_indices,
    log_sales_sqm,
    bfe_numbers,
    property_values_2022,
    weighted_areas,
    addresses,
    categorical_values,
    raw_property_data,
    metrics,
):
    """Serialize SFE model artifacts to a single joblib file.

    NOTE: `unit_areas` carries the weighted_area for SFE artifacts so the
    PropertyExplainer can use a single attribute name across property types.
    The artifact also stores `area_denominator_field` = "weighted_area" so
    consumers know what the values represent.
    """
    n_all = len(bfe_numbers)
    artifacts = {
        "property_type": "sfe",
        "area_denominator_field": "weighted_area",
        "k_neighbors": K_NEIGHBORS,
        "query_k": QUERY_K,
        "beta": model.coef_,
        "intercept": model.intercept_,
        "feature_names": feature_names,
        "tree_sold": tree_sold,
        "X_all": X_all,
        "y_all": y_all,
        "coords_rad": coords_rad,
        "sold_indices": sold_indices,
        "log_sales_sqm": log_sales_sqm,
        "bfe_numbers": bfe_numbers,
        "property_values_2022": property_values_2022,
        "unit_areas": weighted_areas,  # carries weighted_area for SFEs
        "addresses": addresses,
        "floors": np.zeros(n_all, dtype=int),    # placeholder — no rerank for SFE
        "sides": np.array([""] * n_all, dtype=object),
        "weights": NEIGHBOR_WEIGHTS,
        "categorical_columns": CATEGORICAL_COLS,
        "categorical_values": categorical_values,
        "raw_property_data": raw_property_data,
        "metrics": metrics,
    }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(artifacts, path, compress=3)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Artifacts saved to {path} ({size_mb:.1f} MB)")


def main() -> None:
    np.random.seed(42)
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Load CSV exactly once. Avoids holding two ~3 GB copies of the
    #    1.17 M-row DataFrame simultaneously, which was the OOM cause.
    # ------------------------------------------------------------------
    print("Loading data …", flush=True)
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # ------------------------------------------------------------------
    # 2. Snapshot the variables-view BEFORE dropping any columns, then
    #    shed every column the model does not need (~35 cols incl. ESG)
    #    so the working DataFrame is roughly half-sized.
    # ------------------------------------------------------------------
    display_cols = [c for c in DISPLAY_COLS_FROM_PROCESSED if c in df.columns]
    raw_property_data = df[display_cols].copy()
    df = df.drop(columns=[c for c in EARLY_DROP_COLS if c in df.columns])
    print(f"  After early drops: {df.shape[1]} cols")
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Run filters / feature engineering in-place on the trimmed df.
    # ------------------------------------------------------------------
    df = preprocess(df)
    df["address"] = df["address"].fillna("")

    # Align raw_property_data to the filtered df
    raw_property_data = raw_property_data[
        raw_property_data["bfe_number"].isin(df["bfe_number"])
    ].copy()
    bfe_order = df["bfe_number"].reset_index(drop=True)
    raw_property_data = (
        raw_property_data.set_index("bfe_number").loc[bfe_order].reset_index()
    )

    # Extract numpy arrays needed beyond df's lifetime.
    bfe_numbers = df["bfe_number"].to_numpy()
    addresses = df["address"].to_numpy()
    property_values_2022 = df["property_value_preliminary_2022"].to_numpy(dtype=np.float64)
    weighted_areas = df["weighted_area"].to_numpy(dtype=np.float32)
    coords = df[["centroid_lat", "centroid_lon"]].to_numpy(dtype=np.float64)

    categorical_values = df[[c for c in CATEGORICAL_COLS if c in df.columns]].copy()
    categorical_values.index = pd.RangeIndex(len(categorical_values))

    sold_mask = (
        df["square_meter_price_2022"].notna() & (df["square_meter_price_2022"] > 0)
    ).to_numpy()
    log_sales_sqm = np.log(
        df.loc[sold_mask, "square_meter_price_2022"].to_numpy(dtype=np.float64)
    )
    print(f"\n  Sold properties: {sold_mask.sum():,} / {len(sold_mask):,}")

    # ------------------------------------------------------------------
    # 4. Build the model matrix as float32 — halves X_all memory.
    # ------------------------------------------------------------------
    print("\nPreparing features …", flush=True)
    X, y, feature_names = prepare_features(df)
    # df is no longer needed past this point. Releasing it before the
    # one-hot DataFrame `X` is materialised to numpy keeps the high-water
    # mark close to a single dataset's worth of memory.
    del df
    gc.collect()

    X_all = X.to_numpy(dtype=np.float32)
    y_all = y.to_numpy(dtype=np.float64)
    del X, y
    gc.collect()
    print(f"  X_all dtype={X_all.dtype}, shape={X_all.shape}, "
          f"~{X_all.nbytes / 1024 / 1024:.0f} MB")

    print("\nFitting hybrid model …", flush=True)
    model, tree_sold, coords_rad, sold_indices, metrics = fit_hybrid_model(
        X_all, y_all, coords, sold_mask, log_sales_sqm
    )

    print(f"\n  R²:   {metrics['r2']:.6f}")
    print(f"  MAE:  {metrics['mae']:.2f} DKK/m²")
    print(f"  MAPE: {metrics['mape']:.4%}")

    print("\nSaving artifacts …", flush=True)
    save_artifacts(
        ARTIFACT_PATH,
        model,
        tree_sold,
        feature_names,
        X_all,
        y_all,
        coords_rad,
        sold_indices,
        log_sales_sqm,
        bfe_numbers,
        property_values_2022,
        weighted_areas,
        addresses,
        categorical_values,
        raw_property_data,
        metrics,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
