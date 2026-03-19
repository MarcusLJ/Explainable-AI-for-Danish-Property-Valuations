"""
linear_model.py
---------------
Compares linear regression variants for Danish condominium valuation.
The target is log(property_value_preliminary_2022 / unit_area_residential).

Models compared:
  v1  OLS           — baseline with all original features
  v2  OLS           — reduced multicollinearity features
  v3  OLS           — v2 + ordinal energy label
  v4  OLS           — v3 + log-transform skewed features
  v5  OLS           — v4 + StandardScaler
  v6  OLS           — v4 + interaction term (area_price * floor)
  v2  Ridge         — L2 regularization (RidgeCV)
  v2  Lasso         — L1 regularization + feature selection (LassoCV)
  v2  ElasticNet    — L1+L2 (ElasticNetCV)
  v2  Huber         — robust to outliers
  v2  Multiple LR   — curated numeric-only feature subset

Usage:
  python models/linear_model.py

Input:  data/processed_data/condominiums_with_area_prices.csv
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import (
    ElasticNetCV,
    HuberRegressor,
    LassoCV,
    LinearRegression,
    RidgeCV,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/processed_data/condominiums_with_area_prices.csv"

# Columns to drop before modelling (both v1 and v2)
DROP_COLS = [
    # Identifiers
    "bfe_number",
    "street_name",
    "zip_name",
    # Target source columns (dropped after target construction)
    "property_value_preliminary_2022",
    "unit_area_residential",
    # Derived / leakage
    "property_value_preliminary_2024",
    "land_value_preliminary_2022",
    "land_value_preliminary_2024",
    # Sales data (not valuation features - encoded in area price)
    "sales_price",
    "trade_date",
    "price_2022",
    "square_meter_price_2022",
    # Date string with 13% null
    "energy_label_valid_from",
    # Original area price (replaced by log version)
    "area_square_meter_price_2022",
]

# Additional columns to drop in v2 (multicollinearity reduction)
V2_DROP_COLS = [
    "municipality_code",       # r=0.987 with zip_code
    "slks_preservation_status",  # r=0.95 with slks_conservation_value
    "unit_area_total",         # r=0.87 with condominium_tinglyst_area
]

# Categorical columns to one-hot encode
CATEGORICAL_COLS = [
    "energy_label",
    "material_exterior_wall",
    "material_roofing",
    "heating_installation",
    "heating_supplementary",
    "building_usage",
    "plan_usage_general",
    "plan_usage",
]

# POI distance columns — grouped by type with different caps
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

# Energy label ordinal mapping (best → worst, "no label" last)
ENERGY_LABEL_ORDER = {
    "A2020": 0, "A2015": 1, "A2010": 2,
    "B": 3, "C": 4, "D": 5, "E": 6, "F": 7, "G": 8,
    "no label": 9,
}

# Heavily skewed numeric columns to log1p-transform (v4+)
SKEWED_COLS = [
    "number_units_in_building",   # skew=102
    "condominium_tinglyst_area",  # skew=8.9
    "cadastre_registered_area",   # skew=high
]

# Curated features for the Multiple LR model (numeric only, low collinearity)
MULTIPLE_LR_FEATURES = [
    "log_area_sqm_price",
    "zip_code",
    "centroid_lat",
    "centroid_lon",
    "construction_year",
    "condominium_tinglyst_area",
    "number_rooms",
    "unit_floor",
    "balcony_area",
    "number_bathrooms",
    "has_elevator",
    "dist_metro_m",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_and_preprocess(path: str):
    """Load data, filter rows, construct target, engineer features.

    Returns the full DataFrame (before column drops / encoding) and the
    target Series y, both aligned on the same index.
    """
    df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

    before = len(df)
    df = df[df["property_value_preliminary_2022"].notna()]
    df = df[df["property_value_preliminary_2022"] > 0]
    df = df[df["unit_area_residential"] > 0]
    print(f"  Filtered: removed {before - len(df):,} invalid rows "
          f"({len(df):,} remaining)")

    y = pd.Series(
        np.log(df["property_value_preliminary_2022"] / df["unit_area_residential"]),
        index=df.index,
        name="log_sqm_price",
    )

    # Log-transform the area square meter price
    df["log_area_sqm_price"] = np.log(df["area_square_meter_price_2022"])

    # Cap POI distances with type-specific thresholds
    for col in TRANSPORT_POI_COLS + TRAFFIC_POI_COLS:
        df[col] = df[col].clip(upper=1000)
    for col in NATURE_POI_COLS:
        df[col] = df[col].clip(upper=10_000)
    for col in NUISANCE_POI_COLS:
        df[col] = df[col].clip(upper=5000)

    return df, y


def prepare_features(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Drop columns and encode features.

    Versions:
      v1 — all original features, one-hot all categoricals
      v2 — drop 3 collinear columns, one-hot all categoricals
      v3 — v2 + ordinal encode energy_label
      v4 — v3 + log1p skewed numeric features
      v5 — v4 (scaling applied separately in run_model)
      v6 — v4 + interaction term (log_area_sqm_price * unit_floor)
    """
    X = df.drop(columns=DROP_COLS)

    # v2+ drops collinear columns
    if version != "v1":
        X = X.drop(columns=V2_DROP_COLS)

    # v3+ ordinal-encodes energy_label instead of one-hot
    if version in ("v3", "v4", "v5", "v6"):
        X["energy_label"] = X["energy_label"].map(ENERGY_LABEL_ORDER).fillna(9).astype(int)
        cat_cols = [c for c in CATEGORICAL_COLS if c != "energy_label"]
    else:
        cat_cols = list(CATEGORICAL_COLS)

    # v4+ log-transforms skewed features
    if version in ("v4", "v5", "v6"):
        for col in SKEWED_COLS:
            X[col] = np.log1p(X[col])

    # v6 adds interaction term
    if version == "v6":
        X["area_price_x_floor"] = X["log_area_sqm_price"] * X["unit_floor"]

    # One-hot encode remaining categoricals
    for col in cat_cols:
        X[col] = X[col].astype(str)
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    return X


RESIDUAL_PLOT_PATH = "models/ols_v1_residuals.png"


def residual_analysis(y_true, y_pred, save_path: str = RESIDUAL_PLOT_PATH):
    """Compute and plot residual diagnostics for a log-space model."""
    residuals = y_true - y_pred
    fitted = y_pred

    # Summary stats
    mean_r = residuals.mean()
    std_r = residuals.std()
    skew_r = float(stats.skew(residuals))
    within_1 = (np.abs(residuals) <= std_r).mean() * 100
    within_2 = (np.abs(residuals) <= 2 * std_r).mean() * 100
    within_3 = (np.abs(residuals) <= 3 * std_r).mean() * 100

    print("\n  OLS v1 Residual Analysis (test set, log space)")
    print(f"    Mean:     {mean_r:.6f}")
    print(f"    Std:      {std_r:.4f}")
    print(f"    Skewness: {skew_r:.4f}")
    print(f"    Within ±1σ: {within_1:.1f}%  (expect 68%)")
    print(f"    Within ±2σ: {within_2:.1f}%  (expect 95%)")
    print(f"    Within ±3σ: {within_3:.1f}%  (expect 99.7%)")

    # 2x2 plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("OLS v1 — Residual Diagnostics", fontsize=14)

    # Top-left: Residuals vs Fitted
    ax = axes[0, 0]
    ax.scatter(fitted, residuals, alpha=0.05, s=1, color="steelblue")
    ax.axhline(0, color="red", linewidth=0.8)
    ax.set_xlabel("Fitted values (log sqm price)")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Fitted")

    # Top-right: Histogram of residuals
    ax = axes[0, 1]
    ax.hist(residuals, bins=100, density=True, color="steelblue", edgecolor="white")
    x_norm = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x_norm, stats.norm.pdf(x_norm, mean_r, std_r), "r-", linewidth=1.5,
            label="Normal fit")
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distribution")
    ax.legend()

    # Bottom-left: Q-Q plot
    ax = axes[1, 0]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q Plot")

    # Bottom-right: Residuals vs Actual
    ax = axes[1, 1]
    ax.scatter(y_true, residuals, alpha=0.05, s=1, color="steelblue")
    ax.axhline(0, color="red", linewidth=0.8)
    ax.set_xlabel("Actual values (log sqm price)")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Actual")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved to {save_path}")


def evaluate(y_true_log, y_pred_log):
    """Compute R² (log space), MAE and MAPE (original DKK/m² space)."""
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)
    return {
        "r2": r2_score(y_true_log, y_pred_log),
        "mae": mean_absolute_error(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    print("Loading data …", flush=True)
    df, y = load_and_preprocess(DATA_PATH)

    # Prepare feature versions
    X_v1 = prepare_features(df, "v1")
    X_v2 = prepare_features(df, "v2")
    X_v3 = prepare_features(df, "v3")
    X_v4 = prepare_features(df, "v4")
    X_v5 = prepare_features(df, "v5")  # same as v4, scaling applied at train time
    X_v6 = prepare_features(df, "v6")
    print(f"  v1: {X_v1.shape[1]}  v2: {X_v2.shape[1]}  v3: {X_v3.shape[1]}  "
          f"v4: {X_v4.shape[1]}  v6: {X_v6.shape[1]}")

    # Shared train/test split (same indices for all models)
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.25, random_state=42
    )
    y_train, y_test = y.loc[idx_train], y.loc[idx_test]
    print(f"  Train: {len(idx_train):,}  |  Test: {len(idx_test):,}\n")

    results = []

    def run_model(name, version, X, model, scale=False):
        Xtr, Xte = X.loc[idx_train], X.loc[idx_test]

        if scale:
            scaler = StandardScaler()
            Xtr = pd.DataFrame(scaler.fit_transform(Xtr), columns=Xtr.columns, index=Xtr.index)
            Xte = pd.DataFrame(scaler.transform(Xte), columns=Xte.columns, index=Xte.index)

        model.fit(Xtr, y_train)
        train_m = evaluate(y_train, model.predict(Xtr))
        test_m = evaluate(y_test, model.predict(Xte))

        # Count non-zero coefficients
        coef = model.coef_ if hasattr(model, "coef_") else None
        n_features = int((np.abs(coef) > 1e-10).sum()) if coef is not None else Xtr.shape[1]

        results.append({
            "model": name,
            "version": version,
            "r2_train": train_m["r2"],
            "r2_test": test_m["r2"],
            "mae_test": test_m["mae"],
            "mape_test": test_m["mape"],
            "n_features": n_features,
        })
        print(f"  {name:<16} ({version}) done")

    # -------------------------------------------------------------------
    # OLS v1 — original baseline
    # -------------------------------------------------------------------
    print("Training models …", flush=True)
    ols_v1 = LinearRegression()
    run_model("OLS", "v1", X_v1, ols_v1)

    # Residual analysis for OLS v1
    y_test_pred_v1 = ols_v1.predict(X_v1.loc[idx_test])
    residual_analysis(y_test.values, y_test_pred_v1)

    # -------------------------------------------------------------------
    # OLS v2 — reduced multicollinearity
    # -------------------------------------------------------------------
    run_model("OLS", "v2", X_v2, LinearRegression())

    # -------------------------------------------------------------------
    # OLS v3 — v2 + ordinal energy label
    # -------------------------------------------------------------------
    run_model("OLS", "v3", X_v3, LinearRegression())

    # -------------------------------------------------------------------
    # OLS v4 — v3 + log1p skewed features
    # -------------------------------------------------------------------
    run_model("OLS", "v4", X_v4, LinearRegression())

    # -------------------------------------------------------------------
    # OLS v5 — v4 + StandardScaler
    # -------------------------------------------------------------------
    run_model("OLS", "v5", X_v5, LinearRegression(), scale=True)

    # -------------------------------------------------------------------
    # OLS v6 — v4 + interaction term (area_price * floor)
    # -------------------------------------------------------------------
    run_model("OLS", "v6", X_v6, LinearRegression())

    # -------------------------------------------------------------------
    # Ridge v2
    # -------------------------------------------------------------------
    run_model("Ridge", "v2", X_v2, RidgeCV(
        alphas=np.logspace(-3, 3, 50),
    ), scale=True)

    # -------------------------------------------------------------------
    # Lasso v2
    # -------------------------------------------------------------------
    run_model("Lasso", "v2", X_v2, LassoCV(
        cv=5, max_iter=10_000, n_jobs=-1,
    ), scale=True)

    # -------------------------------------------------------------------
    # ElasticNet v2
    # -------------------------------------------------------------------
    run_model("ElasticNet", "v2", X_v2, ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        cv=5, max_iter=10_000, n_jobs=-1,
    ), scale=True)

    # -------------------------------------------------------------------
    # Huber v2
    # -------------------------------------------------------------------
    run_model("Huber", "v2", X_v2, HuberRegressor(
        epsilon=1.35, max_iter=200,
    ), scale=True)

    # -------------------------------------------------------------------
    # Multiple LR v2 — curated numeric features only
    # -------------------------------------------------------------------
    X_multi = df[MULTIPLE_LR_FEATURES].copy()
    run_model("Multiple LR", "v2", X_multi, LinearRegression())

    # -------------------------------------------------------------------
    # Results table
    # -------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    print(f"\n{'Model':<16} {'Ver':<4} {'R²(train)':>10} {'R²(test)':>10} "
          f"{'MAE(DKK/m²)':>13} {'MAPE':>8} {'Features':>9}")
    print("─" * 74)
    for r in results:
        print(f"{r['model']:<16} {r['version']:<4} {r['r2_train']:>10.4f} "
              f"{r['r2_test']:>10.4f} {r['mae_test']:>13,.0f} "
              f"{r['mape_test']:>7.2%} {r['n_features']:>9}")

    print(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
