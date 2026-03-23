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
NEIGHBOR_WEIGHTS = np.array([19, 17, 15, 13, 11, 9, 7, 5, 3, 1])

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
# Helpers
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

    X = df.drop(columns=DROP_COLS)
    X = X.drop(
        columns=[
            "log_property_value_square_meter",
            "property_value_preliminary_2022",
            "area_square_meter_price_2022",
            "log_area_prices",
        ]
    )

    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")

    X = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True)

    print(f"  Feature matrix: {X.shape[0]:,} rows x {X.shape[1]} cols")
    return X, y, list(X.columns)


def fit_hybrid_model(X_all, y_all, coords):
    """Fit the hybrid comparable-sales + hedonic regression model.

    Returns (model, tree, y_pred_log, distances, indices, metrics).
    """
    # Step 1: OLS hedonic model
    model = LinearRegression()
    model.fit(X_all, y_all)
    beta = model.coef_

    # Step 2: Spatial nearest neighbours
    coords_rad = np.radians(coords)
    tree = BallTree(coords_rad, metric="haversine")
    distances, indices = tree.query(coords_rad, k=K_NEIGHBORS)

    # Step 3: Weighted average of neighbour log prices
    neighbor_price = np.average(y_all[indices], axis=1, weights=NEIGHBOR_WEIGHTS)

    # Step 4: Hedonic correction term
    X_neighbors = X_all[indices]
    diff = X_all[:, None, :] - X_neighbors
    corrections = diff @ beta
    weighted_corrections = np.average(corrections, axis=1, weights=NEIGHBOR_WEIGHTS)

    # Step 5: Hybrid prediction
    y_pred_log = neighbor_price + weighted_corrections

    y_pred = np.exp(y_pred_log)
    y_true = np.exp(y_all)

    r2 = r2_score(y_all, y_pred_log)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    metrics = {"r2": r2, "mae": mae, "mape": mape}

    return model, tree, coords_rad, y_pred_log, metrics


def save_artifacts(
    path,
    model,
    tree,
    feature_names,
    X_all,
    y_all,
    coords_rad,
    bfe_numbers,
    property_values_2022,
    unit_areas,
    categorical_values,
    metrics,
):
    """Serialize all model artifacts to a single joblib file."""
    artifacts = {
        "beta": model.coef_,
        "intercept": model.intercept_,
        "feature_names": feature_names,
        "tree": tree,
        "X_all": X_all,
        "y_all": y_all,
        "coords_rad": coords_rad,
        "bfe_numbers": bfe_numbers,
        "property_values_2022": property_values_2022,
        "unit_areas": unit_areas,
        "weights": NEIGHBOR_WEIGHTS,
        "categorical_columns": CATEGORICAL_COLS,
        "categorical_values": categorical_values,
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
    t0 = time.perf_counter()

    print("Loading data ...", flush=True)
    df = load_and_preprocess(DATA_PATH)

    # Preserve metadata before feature preparation drops columns
    bfe_numbers = df["bfe_number"].to_numpy()
    property_values_2022 = df["property_value_preliminary_2022"].to_numpy()
    unit_areas = df["unit_area_residential"].to_numpy()
    coords = df[["centroid_lat", "centroid_lon"]].to_numpy(dtype=float)

    # Store original categorical values for explanation display
    categorical_values = df[
        [c for c in CATEGORICAL_COLS if c in df.columns]
    ].copy()
    categorical_values.index = range(len(categorical_values))

    print("\nPreparing features ...", flush=True)
    X, y, feature_names = prepare_features(df)

    X_all = X.to_numpy(dtype=float)
    y_all = y.to_numpy(dtype=float)

    print("\nFitting hybrid model ...", flush=True)
    model, tree, coords_rad, y_pred_log, metrics = fit_hybrid_model(
        X_all, y_all, coords
    )

    print(f"\n  R²:   {metrics['r2']:.6f}")
    print(f"  MAE:  {metrics['mae']:.2f} DKK/m²")
    print(f"  MAPE: {metrics['mape']:.4%}")

    print("\nSaving artifacts ...", flush=True)
    save_artifacts(
        ARTIFACT_PATH,
        model,
        tree,
        feature_names,
        X_all,
        y_all,
        coords_rad,
        bfe_numbers,
        property_values_2022,
        unit_areas,
        categorical_values,
        metrics,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
