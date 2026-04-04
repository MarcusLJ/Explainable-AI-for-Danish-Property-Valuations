"""
hybrid_model.py
---------------
Reconstructs Vurderingsstyrelsen's hybrid valuation model for Danish
condominiums.  The model combines comparable-sales neighbourhood prices
with hedonic regression adjustments for property-specific characteristics.

Method:
  1. Fit OLS on log(property_value / m²) using all property features
  2. For each property find K=10 nearest spatial neighbours (BallTree, haversine)
  3. Compute weighted average of neighbours' log sqm prices  (base price)
  4. Compute weighted average of (subject - neighbour) feature diffs × beta
  5. Predicted log sqm price = base price + hedonic correction

Usage:
  python models/hybrid_model.py

Input:  data/processed_data/condominiums_with_area_prices.csv
Output: models/artifacts/hybrid_model.joblib
"""

import os
import re
import time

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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = "data/processed_data/condominiums_with_area_prices.csv"
RAW_DATA_PATH = "data/raw_data/condominiums_features.csv"
ARTIFACT_PATH = "models/artifacts/hybrid_model.joblib"

# ---------------------------------------------------------------------------
# Columns to drop before modelling (notebook cell 16)
# ---------------------------------------------------------------------------
DROP_COLS = [
    "square_meter_price_2022",
    "price_2022",
    "trade_date",
    "sales_price",
    "land_value_preliminary_2024",
    "land_value_preliminary_2022",
    "property_value_preliminary_2024",
    "street_name",
    "energy_label_valid_from",
    "zip_name",
    "bfe_number",
    "building_usage",
    "condominium_tinglyst_area",
    "unit_area_total",
    "land_lot_code",
    "esg_cloudburst_score",
    "esg_groundwater_score",
    "esg_searise_score",
    "esg_waterways_score",
    "plan_max_building_height",
    "condominium_distribution_figure",
]

# ---------------------------------------------------------------------------
# Categorical columns for one-hot encoding (notebook cell 20)
# ---------------------------------------------------------------------------
CATEGORICAL_COLS = [
    "plan_usage_general",
    "material_exterior_wall",
    "material_roofing",
    "heating_installation",
    "heating_supplementary",
    "has_elevator",
    "slks_preserved",
    "slks_conservation_value",
    "slks_preservation_status",
    "facilities_kitchen",
    "municipality_code",
    "region_code",
    "energy_label",
]

# ---------------------------------------------------------------------------
# POI distance columns — grouped by type with clipping thresholds
# Thresholds match the notebook (NOT linear_model.py)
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
# Spatial nearest-neighbour settings
# ---------------------------------------------------------------------------
K_NEIGHBORS = 10
QUERY_K = 50  # fetch extra candidates for tiebreaking within same building
NEIGHBOR_WEIGHTS = np.array([19, 17, 15, 13, 11, 9, 7, 5, 3, 1])
SAME_LOCATION_THRESHOLD = 1e-10  # radians — units in same building have distance ≈ 0

# Columns to load from raw_data CSV (address + building characteristics)
RAW_COLS_FROM_RAW = [
    "bfe_number", "address",
]

# Columns to preserve from processed data for the variables display view
# These include everything interesting before model transformations
DISPLAY_COLS_FROM_PROCESSED = [
    "bfe_number", "municipality_code", "zip_code", "zip_name",
    "centroid_lat", "centroid_lon", "construction_year", "energy_label",
    "cadastre_registered_area", "rebuilding_year", "material_exterior_wall",
    "material_roofing", "number_floors", "heating_installation",
    "heating_supplementary", "number_units_in_building", "has_elevator",
    "slks_preserved", "slks_conservation_value", "slks_preservation_status",
    "unit_area_residential", "number_rooms", "facilities_kitchen",
    "number_bathrooms", "number_flushing_toilets", "balcony_area",
    "area_common_access_share", "unit_floor", "plan_usage_general",
    "plan_max_floors", "plan_max_constructed_percentage_area",
    "property_value_preliminary_2022", "land_value_preliminary_2022",
    "property_value_preliminary_2024", "land_value_preliminary_2024",
    # Distance / POI columns (from processed data, pre-clipping values)
    "dist_bus_m", "dist_metro_m", "dist_motorway_entrance_m", "dist_train_m",
    "dist_coastline_m", "dist_forest_m", "dist_lake_m", "dist_waterway_m",
    "dist_high_voltage_line_m", "dist_railway_track_m", "dist_wind_turbine_m",
    "dist_traffic_count_m", "dist_traffic_noise_m",
    # Sales data
    "sales_price", "trade_date", "price_2022", "square_meter_price_2022",
    "area_square_meter_price_2022",
    # Other useful columns
    "building_usage", "condominium_tinglyst_area", "unit_area_total",
]

# ---------------------------------------------------------------------------
# Municipality code → Region code  (official Danish NUTS mapping, 98 entries)
# Region Hovedstaden=84, Sjælland=85, Syddanmark=83, Midtjylland=82,
# Nordjylland=81
# ---------------------------------------------------------------------------
MUNICIPALITY_TO_REGION = {
    # Region Hovedstaden (84) — 29 municipalities
    101: 84, 147: 84, 151: 84, 153: 84, 155: 84, 157: 84, 159: 84,
    161: 84, 163: 84, 165: 84, 167: 84, 169: 84, 173: 84, 175: 84,
    183: 84, 185: 84, 187: 84, 190: 84, 201: 84, 210: 84, 217: 84,
    219: 84, 223: 84, 230: 84, 240: 84, 250: 84, 260: 84, 270: 84,
    400: 84,
    # Region Sjælland (85) — 17 municipalities
    253: 85, 259: 85, 265: 85, 269: 85, 306: 85, 316: 85, 320: 85,
    326: 85, 329: 85, 330: 85, 336: 85, 340: 85, 350: 85, 360: 85,
    370: 85, 376: 85, 390: 85,
    # Region Syddanmark (83) — 22 municipalities
    410: 83, 420: 83, 430: 83, 440: 83, 450: 83, 461: 83, 479: 83,
    480: 83, 482: 83, 492: 83, 510: 83, 530: 83, 540: 83, 550: 83,
    561: 83, 563: 83, 573: 83, 575: 83, 580: 83, 607: 83, 621: 83,
    630: 83,
    # Region Midtjylland (82) — 19 municipalities
    615: 82, 657: 82, 661: 82, 665: 82, 671: 82, 706: 82, 707: 82,
    710: 82, 727: 82, 730: 82, 740: 82, 741: 82, 746: 82, 751: 82,
    756: 82, 760: 82, 766: 82, 779: 82, 791: 82,
    # Region Nordjylland (81) — 11 municipalities
    773: 81, 787: 81, 810: 81, 813: 81, 820: 81, 825: 81, 840: 81,
    846: 81, 849: 81, 851: 81, 860: 81,
}


# ---------------------------------------------------------------------------
# Address parsing helpers
# ---------------------------------------------------------------------------
_FLOOR_SIDE_RE = re.compile(r"(\d+|st)\.\s*(\w+)")


def parse_side(address: str) -> str:
    """Extract side code (tv/th/mf) from a Danish address string.

    Returns "tv", "th", "mf", or "" if no recognisable side.
    """
    m = _FLOOR_SIDE_RE.search(str(address))
    if m:
        side = m.group(2).lower()
        if side in ("tv", "th", "mf"):
            return side
    return ""


def side_sort_key(target_side: str, neighbor_side: str) -> int:
    """Return a sort key for neighbor_side relative to target_side.

    If target is "tv": prefer tv(0) > mf(1) > th(2)
    If target is "th": prefer th(0) > mf(1) > tv(2)
    If target is "mf" or "":  side doesn't matter, return 0.
    """
    if target_side not in ("tv", "th"):
        return 0
    if neighbor_side == target_side:
        return 0
    if neighbor_side == "mf":
        return 1
    if neighbor_side in ("tv", "th"):
        return 2
    return 1  # numeric or unknown side


def rerank_neighbors(
    target_full_idx: int,
    candidate_local: np.ndarray,
    candidate_dists: np.ndarray,
    sold_indices: np.ndarray,
    floors: np.ndarray,
    sides: np.ndarray,
    k: int = K_NEIGHBORS,
) -> np.ndarray:
    """Re-sort BallTree candidates so that same-building ties are broken
    by self-priority, floor proximity, then side preference.

    Parameters
    ----------
    target_full_idx : int — index of the target property in the full arrays
    candidate_local : (Q,) — local indices into the sold array from BallTree
    candidate_dists : (Q,) — haversine distances from BallTree
    sold_indices : (N_sold,) — mapping from local sold index to full index
    floors : (N_all,) — unit_floor for every property (full array)
    sides : (N_all,) — side string for every property (full array, object)
    k : int — how many neighbors to return

    Returns
    -------
    selected_local : (k,) — local sold-array indices of the best k neighbors
    """
    candidate_full = sold_indices[candidate_local]
    target_floor = floors[target_full_idx]
    target_side = sides[target_full_idx]

    # Build sort keys for each candidate
    n = len(candidate_local)
    sort_keys = np.empty(n, dtype=[
        ("is_not_self", "i1"),      # 0 if self, 1 otherwise (self first)
        ("distance", "f8"),         # haversine distance
        ("floor_diff", "i4"),       # |target_floor - neighbor_floor|
        ("side_key", "i1"),         # side preference
    ])

    sort_keys["is_not_self"] = (candidate_full != target_full_idx).astype(np.int8)
    sort_keys["distance"] = candidate_dists
    sort_keys["floor_diff"] = np.abs(floors[candidate_full] - target_floor)

    for i in range(n):
        sort_keys["side_key"][i] = side_sort_key(target_side, str(sides[candidate_full[i]]))

    order = np.argsort(sort_keys, order=("is_not_self", "distance", "floor_diff", "side_key"))
    return candidate_local[order[:k]]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_and_preprocess(path: str) -> pd.DataFrame:
    """Load data, filter rows, engineer features, add region codes.

    Returns the full DataFrame with all columns still present (drops happen
    later in prepare_features).
    """
    df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

    # --- Row filters (notebook cells 9) ---
    before = len(df)
    df = df[df["property_value_preliminary_2022"].notna()]
    df = df[df["area_square_meter_price_2022"] > 0]
    df = df[
        (df["property_value_preliminary_2022"] > 0)
        & (df["unit_area_residential"] > 0)
    ]
    print(
        f"  Filtered: removed {before - len(df):,} invalid rows "
        f"({len(df):,} remaining)"
    )

    # --- POI distance clipping (notebook cell 10) ---
    df[TRANSPORT_POI_COLS] = df[TRANSPORT_POI_COLS].clip(upper=2000)
    df[TRAFFIC_POI_COLS] = df[TRAFFIC_POI_COLS].clip(upper=1000)
    df[NUISANCE_POI_COLS] = df[NUISANCE_POI_COLS].clip(upper=2000)
    df[NATURE_POI_COLS] = df[NATURE_POI_COLS].clip(upper=2000)

    # --- Feature engineering (notebook cells 11-12) ---
    df["log_property_value_square_meter"] = np.log(
        df["property_value_preliminary_2022"] / df["unit_area_residential"]
    )
    df["log_area_prices"] = np.log(df["area_square_meter_price_2022"])

    df["lat_lon"] = df["centroid_lat"] * df["centroid_lon"]
    df["age"] = 2022 - df["construction_year"]
    df["age_sq"] = df["age"] ** 2
    df["m2_area_sq"] = df["unit_area_residential"] ** 2
    df["m2_area_log"] = np.log(df["unit_area_residential"])

    # --- Region mapping (notebook cells 13-14) ---
    df["region_code"] = df["municipality_code"].map(MUNICIPALITY_TO_REGION)
    unmapped = df["region_code"].isna().sum()
    if unmapped > 0:
        raise ValueError(
            f"{unmapped} rows have unmapped municipality codes: "
            f"{df.loc[df['region_code'].isna(), 'municipality_code'].unique()}"
        )
    df["region_code"] = df["region_code"].astype(int)

    # Validate region distribution
    region_counts = df["region_code"].value_counts().sort_index()
    print(f"  Region distribution:\n{region_counts.to_string()}")

    return df


def prepare_features(df: pd.DataFrame):
    """Drop columns, encode categoricals, split X and y.

    Returns (X, y, feature_names) where X is a DataFrame after one-hot
    encoding and y is the log sqm price Series.
    """
    y = df["log_property_value_square_meter"]

    X = df.drop(columns=DROP_COLS, errors="ignore")
    X = X.drop(
        columns=[
            "log_property_value_square_meter",
            "property_value_preliminary_2022",
            "area_square_meter_price_2022",
            "address",
            "log_area_prices",
        ]
    )

    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")

    X = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True)

    print(f"  Feature matrix: {X.shape[0]:,} rows x {X.shape[1]} cols")
    return X, y, list(X.columns)


def fit_hybrid_model(X_all, y_all, coords, sold_mask, log_sales_sqm, floors, sides):
    """Fit the hybrid comparable-sales + hedonic regression model.

    The model follows Vurderingsstyrelsen's intended approach:
      1. OLS hedonic model fitted on ALL properties (target: log official valuation/m²)
      2. BallTree built on SOLD properties only (~88K with 2016-2022 sales)
      3. For each property query 50 nearest sold, rerank by self-priority /
         floor proximity / side preference, select top 10
      4. Base price = weighted avg of 10 nearest sold properties' sales sqm prices
      5. Hedonic correction = feature differences vs those same sold comparables × beta
      6. Predicted price = base + correction
    """
    # Step 1: OLS hedonic model on all properties
    model = LinearRegression()
    model.fit(X_all, y_all)
    beta = model.coef_

    # Step 2: BallTree on SOLD properties only
    sold_indices = np.where(sold_mask)[0]
    coords_rad = np.radians(coords)
    coords_sold_rad = coords_rad[sold_indices]
    tree_sold = BallTree(coords_sold_rad, metric="haversine")

    print(f"  OLS fitted on {len(y_all):,} properties")
    print(f"  BallTree built on {len(sold_indices):,} sold properties")

    # Step 3: Query extra candidates, then rerank
    q_k = min(QUERY_K, len(sold_indices))
    distances_raw, nn_local_raw = tree_sold.query(coords_rad, k=q_k)

    N = len(y_all)
    nn_local_final = np.empty((N, K_NEIGHBORS), dtype=np.intp)

    # Identify which rows need reranking (have ties at shortest distance)
    needs_rerank = distances_raw[:, 0] >= 0  # start True for all
    if q_k > K_NEIGHBORS:
        # Only rerank rows where 2nd neighbor is at same distance as 1st
        needs_rerank = (
            np.abs(distances_raw[:, 1] - distances_raw[:, 0])
            < SAME_LOCATION_THRESHOLD
        )

    n_rerank = needs_rerank.sum()
    print(f"  Reranking {n_rerank:,} / {N:,} properties with same-building ties")

    # Fast path: rows without ties just take first K from BallTree
    no_rerank = ~needs_rerank
    nn_local_final[no_rerank] = nn_local_raw[no_rerank, :K_NEIGHBORS]

    # Slow path: rerank rows with ties
    rerank_indices = np.where(needs_rerank)[0]
    for i in rerank_indices:
        nn_local_final[i] = rerank_neighbors(
            target_full_idx=i,
            candidate_local=nn_local_raw[i],
            candidate_dists=distances_raw[i],
            sold_indices=sold_indices,
            floors=floors,
            sides=sides,
            k=K_NEIGHBORS,
        )

    del distances_raw, nn_local_raw  # free memory

    # Map local sold indices to full-array indices
    nn_full_final = sold_indices[nn_local_final]

    # Step 4: Base price = weighted avg of sold neighbours' sales sqm prices
    neighbor_sales = log_sales_sqm[nn_local_final]  # (N, K)
    base_log_price = np.average(neighbor_sales, axis=1, weights=NEIGHBOR_WEIGHTS)

    # Step 5: Hedonic correction (chunked to limit memory)
    chunk_size = 10_000
    weighted_corrections = np.empty(N, dtype=float)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        X_nb = X_all[nn_full_final[start:end]]  # (chunk, K, F)
        diff = X_all[start:end, None, :] - X_nb
        corrections = diff @ beta
        weighted_corrections[start:end] = np.average(
            corrections, axis=1, weights=NEIGHBOR_WEIGHTS
        )

    # Step 6: Hybrid prediction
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
    unit_areas,
    addresses,
    categorical_values,
    floors,
    sides,
    raw_property_data,
    metrics,
):
    """Serialize all model artifacts to a single joblib file."""
    artifacts = {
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
        "unit_areas": unit_areas,
        "addresses": addresses,
        "floors": floors,
        "sides": sides,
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    np.random.seed(42)
    t0 = time.perf_counter()

    print("Loading data ...", flush=True)
    df_raw_csv = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"  Loaded: {df_raw_csv.shape[0]:,} rows x {df_raw_csv.shape[1]} cols")

    # Capture raw property data BEFORE any transformations (for variables view)
    display_cols = [c for c in DISPLAY_COLS_FROM_PROCESSED if c in df_raw_csv.columns]
    raw_property_data = df_raw_csv[display_cols].copy()

    # Load addresses from raw data (not in processed data)
    print("\nLoading addresses from raw data ...", flush=True)
    addr_df = pd.read_csv(RAW_DATA_PATH, usecols=RAW_COLS_FROM_RAW, low_memory=False)
    raw_property_data = raw_property_data.merge(
        addr_df, on="bfe_number", how="left"
    )
    raw_property_data["address"] = raw_property_data["address"].fillna("")

    # Now run the preprocessing pipeline
    df = load_and_preprocess(DATA_PATH)

    # Add addresses to main df
    df = df.merge(addr_df, on="bfe_number", how="left")
    df["address"] = df["address"].fillna("")
    print(f"  Matched {(df['address'] != '').sum():,} addresses")

    # Align raw_property_data to the filtered df (same rows, same order)
    raw_property_data = raw_property_data[
        raw_property_data["bfe_number"].isin(df["bfe_number"])
    ].copy()
    # Reorder to match df's bfe_number order
    bfe_order = df["bfe_number"].reset_index(drop=True)
    raw_property_data = raw_property_data.set_index("bfe_number").loc[bfe_order].reset_index()

    # Preserve metadata before feature preparation drops columns
    bfe_numbers = df["bfe_number"].to_numpy()
    addresses = df["address"].to_numpy()
    property_values_2022 = df["property_value_preliminary_2022"].to_numpy()
    unit_areas = df["unit_area_residential"].to_numpy()
    coords = df[["centroid_lat", "centroid_lon"]].to_numpy(dtype=float)

    # Store original categorical values for explanation display
    categorical_values = df[
        [c for c in CATEGORICAL_COLS if c in df.columns]
    ].copy()
    categorical_values.index = range(len(categorical_values))

    # Identify sold properties and their sales sqm prices
    sold_mask = (
        df["square_meter_price_2022"].notna()
        & (df["square_meter_price_2022"] > 0)
    ).to_numpy()
    log_sales_sqm = np.log(
        df.loc[sold_mask, "square_meter_price_2022"].to_numpy(dtype=float)
    )
    print(f"\n  Sold properties: {sold_mask.sum():,} / {len(sold_mask):,}")

    # Parse floor and side from addresses for neighbor tiebreaking
    floors = df["unit_floor"].to_numpy(dtype=int)
    sides = np.array([parse_side(a) for a in addresses], dtype=object)
    print(f"  Parsed sides: {(sides != '').sum():,} with tv/th/mf")

    print("\nPreparing features ...", flush=True)
    X, y, feature_names = prepare_features(df)

    X_all = X.to_numpy(dtype=float)
    y_all = y.to_numpy(dtype=float)

    print("\nFitting hybrid model ...", flush=True)
    model, tree_sold, coords_rad, sold_indices, metrics = fit_hybrid_model(
        X_all, y_all, coords, sold_mask, log_sales_sqm, floors, sides
    )

    print(f"\n  R²:   {metrics['r2']:.6f}")
    print(f"  MAE:  {metrics['mae']:.2f} DKK/m²")
    print(f"  MAPE: {metrics['mape']:.4%}")

    print("\nSaving artifacts ...", flush=True)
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
        unit_areas,
        addresses,
        categorical_values,
        floors,
        sides,
        raw_property_data,
        metrics,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
