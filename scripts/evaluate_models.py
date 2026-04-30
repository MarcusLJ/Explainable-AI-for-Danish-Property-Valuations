"""
evaluate_models.py
------------------
5-fold CV comparison of 4 valuation models on the sold-properties subset
(~88K rows where square_meter_price_2022 > 0).

Target for every model: log(square_meter_price_2022). Metrics are computed on
the back-transformed DKK/m² scale.

  hybrid       KNN base + OLS hedonic correction
  ols_sales    OLS only, with municipality + global mean anchor features
  knn          weighted neighbour log price (no correction)
  rf           random forest on hedonic + 5 neighbour summary features

Output is written to models/artifacts/eval/.

Run:
  ~/.pyenv/versions/3.12.11/bin/python3 scripts/evaluate_models.py
  ~/.pyenv/versions/3.12.11/bin/python3 scripts/evaluate_models.py --smoke
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.hybrid_model import (  # noqa: E402
    CATEGORICAL_COLS,
    DROP_COLS,
    K_NEIGHBORS,
    NEIGHBOR_WEIGHTS,
    QUERY_K,
    SAME_LOCATION_THRESHOLD,
    load_and_preprocess,
    parse_side,
    side_sort_key,
)

DATA_PATH = os.path.join(ROOT, "data/processed_data/condominiums_with_area_prices.csv")
OUT_DIR = os.path.join(ROOT, "models/artifacts/eval")
PLOT_DIR = os.path.join(OUT_DIR, "plots")

N_SPLITS = 5
RANDOM_STATE = 42
RF_N_ESTIMATORS = 200
RF_MIN_SAMPLES_LEAF = 5

EXTRA_DROP_COLS = [
    "log_property_value_square_meter",
    "property_value_preliminary_2022",
    "area_square_meter_price_2022",
    "address",
    "log_area_prices",
]
TARGET_LIKE_COLS = {
    "square_meter_price_2022",
    "sales_price",
    "price_2022",
    "area_square_meter_price_2022",
    "log_area_prices",
    "property_value_preliminary_2022",
    "log_property_value_square_meter",
}

NEIGHBOUR_SUMMARY_COLS = [
    "nn_weighted_log_price",
    "nn_min_log_price",
    "nn_max_log_price",
    "nn_std_log_price",
    "nn_mean_distance_rad",
]
ANCHOR_COLS = [
    "municipality_mean_log_sqm_price",
    "global_mean_log_sqm_price",
]

MODEL_NAMES = ["hybrid", "ols_sales", "knn", "rf"]


def prepare_features_for_fold(df: pd.DataFrame, train_pos: np.ndarray, test_pos: np.ndarray):
    """Drop columns and one-hot encode categoricals using ONLY train rows.

    Returns (X_train, X_test, feature_names).
    """
    drop_full = list(DROP_COLS) + EXTRA_DROP_COLS

    train_df = df.iloc[train_pos].drop(columns=drop_full, errors="ignore").copy()
    test_df = df.iloc[test_pos].drop(columns=drop_full, errors="ignore").copy()

    for col in CATEGORICAL_COLS:
        train_cats = train_df[col].astype("category").cat.categories
        train_df[col] = pd.Categorical(train_df[col], categories=train_cats)
        # Map test categories not seen in train to NaN before constructing Categorical
        # (avoids pandas 4 deprecation warning for unseen categories).
        test_col = test_df[col].where(test_df[col].isin(train_cats))
        test_df[col] = pd.Categorical(test_col, categories=train_cats)

    X_train_df = pd.get_dummies(train_df, columns=CATEGORICAL_COLS, drop_first=True)
    X_test_df = pd.get_dummies(test_df, columns=CATEGORICAL_COLS, drop_first=True)
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0)

    feature_names = list(X_train_df.columns)
    leaks = TARGET_LIKE_COLS & set(feature_names)
    if leaks:
        raise AssertionError(f"target-like columns leaked into features: {leaks}")

    return (
        X_train_df.to_numpy(dtype=float),
        X_test_df.to_numpy(dtype=float),
        feature_names,
    )


def _rerank_excluding_self(
    target_full_idx: int,
    candidate_local: np.ndarray,
    candidate_dists: np.ndarray,
    sold_indices: np.ndarray,
    floors: np.ndarray,
    sides: np.ndarray,
    k: int,
):
    """CV-safe variant of rerank_neighbors that always EXCLUDES self.

    Production `rerank_neighbors` sorts self-first by design (in-sample
    usage). For CV we need self-exclusion when training rows query the tree
    they live in. Returns (selected_local, selected_dists) so the caller can
    keep distance bookkeeping consistent.
    """
    candidate_full = sold_indices[candidate_local]
    keep = candidate_full != target_full_idx
    cand_local = candidate_local[keep]
    cand_dists = candidate_dists[keep]
    cand_full = candidate_full[keep]

    target_floor = floors[target_full_idx]
    target_side = sides[target_full_idx]

    n = len(cand_local)
    sort_keys = np.empty(
        n,
        dtype=[
            ("distance", "f8"),
            ("floor_diff", "i4"),
            ("side_key", "i1"),
        ],
    )
    sort_keys["distance"] = cand_dists
    sort_keys["floor_diff"] = np.abs(floors[cand_full] - target_floor)
    for i in range(n):
        sort_keys["side_key"][i] = side_sort_key(target_side, str(sides[cand_full[i]]))

    order = np.argsort(sort_keys, order=("distance", "floor_diff", "side_key"))
    sel = order[:k]
    return cand_local[sel], cand_dists[sel]


def compute_neighbour_features(
    query_global_pos: np.ndarray,
    tree: BallTree,
    train_sold_pos: np.ndarray,
    coords_rad: np.ndarray,
    floors: np.ndarray,
    sides: np.ndarray,
    train_sold_log_sales: np.ndarray,
    k: int = K_NEIGHBORS,
    query_k: int = QUERY_K,
) -> dict:
    """Find K reranked neighbours per query row and return summary features.

    Reranks (with self-exclusion) any row whose closest BallTree hit is at
    distance ~0 — that catches both training rows finding themselves in the
    tree and same-building ties. Test rows aren't in the tree so the
    exclusion is a no-op for them.
    """
    Q = len(query_global_pos)
    q_k = min(query_k, len(train_sold_pos))
    coords_query = coords_rad[query_global_pos]

    distances_raw, nn_local_raw = tree.query(coords_query, k=q_k)

    nn_local_final = np.empty((Q, k), dtype=np.intp)
    distances_final = np.empty((Q, k), dtype=float)

    needs_rerank = distances_raw[:, 0] < SAME_LOCATION_THRESHOLD
    no_rerank = ~needs_rerank

    nn_local_final[no_rerank] = nn_local_raw[no_rerank, :k]
    distances_final[no_rerank] = distances_raw[no_rerank, :k]

    rerank_indices = np.where(needs_rerank)[0]
    for i in rerank_indices:
        target_g = int(query_global_pos[i])
        sel_local, sel_dists = _rerank_excluding_self(
            target_full_idx=target_g,
            candidate_local=nn_local_raw[i],
            candidate_dists=distances_raw[i],
            sold_indices=train_sold_pos,
            floors=floors,
            sides=sides,
            k=k,
        )
        nn_local_final[i] = sel_local
        distances_final[i] = sel_dists

    nn_log_sales = train_sold_log_sales[nn_local_final]
    return {
        "nn_local": nn_local_final,
        "distances": distances_final,
        "weighted_log_price": np.average(nn_log_sales, axis=1, weights=NEIGHBOR_WEIGHTS),
        "min_log_price": nn_log_sales.min(axis=1),
        "max_log_price": nn_log_sales.max(axis=1),
        "std_log_price": nn_log_sales.std(axis=1),
        "mean_distance": distances_final.mean(axis=1),
    }


def neighbour_summary_matrix(nn: dict) -> np.ndarray:
    return np.column_stack(
        [
            nn["weighted_log_price"],
            nn["min_log_price"],
            nn["max_log_price"],
            nn["std_log_price"],
            nn["mean_distance"],
        ]
    )


def compute_hedonic_correction(
    X_query: np.ndarray,
    X_train: np.ndarray,
    nn_local: np.ndarray,
    beta: np.ndarray,
    weights: np.ndarray,
    chunk_size: int = 10_000,
) -> np.ndarray:
    Q = X_query.shape[0]
    out = np.empty(Q, dtype=float)
    for start in range(0, Q, chunk_size):
        end = min(start + chunk_size, Q)
        X_nb = X_train[nn_local[start:end]]
        diff = X_query[start:end, None, :] - X_nb
        corrections = diff @ beta
        out[start:end] = np.average(corrections, axis=1, weights=weights)
    return out


def predict_hybrid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    nn_test: dict,
    train_sold_log_sales: np.ndarray,
) -> np.ndarray:
    """Hybrid prediction = neighbour base + hedonic correction.

    X_train / y_train are the OLS fit set, indexed by train_sold_pos so
    nn_test["nn_local"] aligns with X_train rows directly.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)

    nn_log_sales = train_sold_log_sales[nn_test["nn_local"]]
    base_log_price = np.average(nn_log_sales, axis=1, weights=NEIGHBOR_WEIGHTS)

    correction = compute_hedonic_correction(
        X_test, X_train, nn_test["nn_local"], model.coef_, NEIGHBOR_WEIGHTS
    )
    return base_log_price + correction


def predict_ols_sales(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def predict_knn(nn_test: dict, train_sold_log_sales: np.ndarray) -> np.ndarray:
    nn_log_sales = train_sold_log_sales[nn_test["nn_local"]]
    return np.average(nn_log_sales, axis=1, weights=NEIGHBOR_WEIGHTS)


def predict_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_estimators: int = RF_N_ESTIMATORS,
    min_samples_leaf: int = RF_MIN_SAMPLES_LEAF,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test)


def add_anchor_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    df: pd.DataFrame,
    train_sold_pos: np.ndarray,
    test_pos: np.ndarray,
    log_sales: np.ndarray,
):
    train_log_sales = log_sales[train_sold_pos]
    global_mean = float(train_log_sales.mean())

    train_mun = df["municipality_code"].iloc[train_sold_pos].to_numpy()
    test_mun = df["municipality_code"].iloc[test_pos].to_numpy()
    mun_mean = pd.Series(train_log_sales).groupby(train_mun).mean()

    train_mun_means = mun_mean.reindex(train_mun).fillna(global_mean).to_numpy()
    test_mun_means = mun_mean.reindex(test_mun).fillna(global_mean).to_numpy()

    train_global = np.full(len(train_sold_pos), global_mean)
    test_global = np.full(len(test_pos), global_mean)

    X_train_aug = np.column_stack([X_train, train_mun_means, train_global])
    X_test_aug = np.column_stack([X_test, test_mun_means, test_global])
    return X_train_aug, X_test_aug


def fold_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    y_true_dkk = np.exp(y_true_log)
    y_pred_dkk = np.exp(y_pred_log)
    return {
        "r2": r2_score(y_true_log, y_pred_log),
        "mae": mean_absolute_error(y_true_dkk, y_pred_dkk),
        "mape": mean_absolute_percentage_error(y_true_dkk, y_pred_dkk),
    }


def make_scatter_plot(y_true: np.ndarray, y_pred: np.ndarray, name: str, path: str) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    sample = min(10_000, n)
    if n > sample:
        idx = rng.choice(n, size=sample, replace=False)
        x, y = y_true[idx], y_pred[idx]
    else:
        x, y = y_true, y_pred

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, s=2, alpha=0.3)
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual sale price (DKK/m²)")
    ax.set_ylabel("Predicted sale price (DKK/m²)")
    ax.set_title(f"{name}: predicted vs actual ({sample:,} sample)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_residual_plot(y_true: np.ndarray, y_pred: np.ndarray, name: str, path: str) -> None:
    rel_err = (y_pred - y_true) / y_true * 100
    rel_err = np.clip(rel_err, -100, 100)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rel_err, bins=80, color="steelblue", edgecolor="black", alpha=0.85)
    ax.axvline(0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel("Relative error (%)  (clipped to ±100%)")
    ax.set_ylabel("Count")
    ax.set_title(f"{name}: residual distribution")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def assert_no_self_in_train_neighbours(
    train_sold_pos: np.ndarray, nn_local: np.ndarray, n_check: int = 200
) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(train_sold_pos), size=min(n_check, len(train_sold_pos)), replace=False)
    for s in sample:
        self_global = int(train_sold_pos[s])
        neighbour_globals = train_sold_pos[nn_local[s]]
        if self_global in neighbour_globals:
            raise AssertionError(
                f"self-leakage at training row {s} (global df index {self_global})"
            )


def run_evaluation(
    n_splits: int = N_SPLITS,
    rf_n_estimators: int = RF_N_ESTIMATORS,
    rf_min_samples_leaf: int = RF_MIN_SAMPLES_LEAF,
) -> None:
    t0 = time.perf_counter()

    print("Loading data ...", flush=True)
    df = load_and_preprocess(DATA_PATH).reset_index(drop=True)
    df["address"] = df["address"].fillna("")

    sold_mask = (
        df["square_meter_price_2022"].notna() & (df["square_meter_price_2022"] > 0)
    ).to_numpy()
    sold_pos = np.where(sold_mask)[0]
    print(f"  Sold properties: {len(sold_pos):,}", flush=True)

    coords = df[["centroid_lat", "centroid_lon"]].to_numpy(dtype=float)
    coords_rad = np.radians(coords)
    floors = df["unit_floor"].to_numpy(dtype=int)
    sides = np.array([parse_side(a) for a in df["address"]], dtype=object)

    log_sales = np.full(len(df), np.nan)
    log_sales[sold_pos] = np.log(
        df["square_meter_price_2022"].iloc[sold_pos].to_numpy(dtype=float)
    )
    bfe_numbers = df["bfe_number"].to_numpy()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    metrics_rows: list[dict] = []
    predictions: dict[str, list[pd.DataFrame]] = {m: [] for m in MODEL_NAMES}

    for fold_idx, (train_sub, test_sub) in enumerate(kf.split(sold_pos)):
        t_fold = time.perf_counter()
        print(f"\n=== Fold {fold_idx + 1}/{n_splits} ===", flush=True)
        train_sold_pos = sold_pos[train_sub]
        test_pos = sold_pos[test_sub]
        print(f"  train: {len(train_sold_pos):,}  test: {len(test_pos):,}", flush=True)

        X_train, X_test, feature_names = prepare_features_for_fold(
            df, train_sold_pos, test_pos
        )
        print(f"  features: {len(feature_names)}", flush=True)

        tree = BallTree(coords_rad[train_sold_pos], metric="haversine")
        train_sold_log_sales = log_sales[train_sold_pos]

        print("  computing neighbour features (test) ...", flush=True)
        nn_test = compute_neighbour_features(
            test_pos, tree, train_sold_pos, coords_rad, floors, sides, train_sold_log_sales
        )
        print("  computing neighbour features (train) ...", flush=True)
        nn_train = compute_neighbour_features(
            train_sold_pos, tree, train_sold_pos, coords_rad, floors, sides, train_sold_log_sales
        )
        assert_no_self_in_train_neighbours(train_sold_pos, nn_train["nn_local"])

        nn_summary_train = neighbour_summary_matrix(nn_train)
        nn_summary_test = neighbour_summary_matrix(nn_test)

        y_train_sales = log_sales[train_sold_pos]
        y_test_sales = log_sales[test_pos]

        # 1. hybrid
        print("  fitting hybrid ...", flush=True)
        preds_hybrid = predict_hybrid(
            X_train, y_train_sales, X_test, nn_test, train_sold_log_sales
        )

        # 2. ols_sales with municipality + global anchors
        print("  fitting ols_sales (with anchors) ...", flush=True)
        X_train_anchor, X_test_anchor = add_anchor_features(
            X_train, X_test, df, train_sold_pos, test_pos, log_sales
        )
        preds_ols = predict_ols_sales(X_train_anchor, y_train_sales, X_test_anchor)

        # 3. knn
        preds_knn = predict_knn(nn_test, train_sold_log_sales)

        # 4. random forest
        print(f"  fitting random forest ({rf_n_estimators} trees) ...", flush=True)
        X_train_rf = np.column_stack([X_train, nn_summary_train])
        X_test_rf = np.column_stack([X_test, nn_summary_test])
        preds_rf = predict_rf(
            X_train_rf,
            y_train_sales,
            X_test_rf,
            n_estimators=rf_n_estimators,
            min_samples_leaf=rf_min_samples_leaf,
        )

        fold_preds = {
            "hybrid": preds_hybrid,
            "ols_sales": preds_ols,
            "knn": preds_knn,
            "rf": preds_rf,
        }

        for model_name in MODEL_NAMES:
            y_pred_log = fold_preds[model_name]
            m = fold_metrics(y_test_sales, y_pred_log)
            metrics_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "n_test": len(test_pos),
                    "r2": m["r2"],
                    "mae": m["mae"],
                    "mape": m["mape"],
                }
            )
            preds_df = pd.DataFrame(
                {
                    "bfe_number": bfe_numbers[test_pos],
                    "fold": fold_idx,
                    "y_true_dkk": np.exp(y_test_sales),
                    "y_pred_dkk": np.exp(y_pred_log),
                }
            )
            preds_df["abs_pct_error"] = (
                (preds_df["y_pred_dkk"] - preds_df["y_true_dkk"]).abs()
                / preds_df["y_true_dkk"]
            )
            predictions[model_name].append(preds_df)
            print(
                f"    {model_name:>17}: R²={m['r2']:.4f}  "
                f"MAE={m['mae']:>9,.0f}  MAPE={m['mape']:.4%}",
                flush=True,
            )

        print(f"  fold time: {time.perf_counter() - t_fold:.1f}s", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    metrics_df = pd.DataFrame(metrics_rows)

    aggregate_rows: list[dict] = []
    for model_name in MODEL_NAMES:
        all_preds = pd.concat(predictions[model_name], ignore_index=True)
        all_preds.to_csv(
            os.path.join(OUT_DIR, f"predictions_{model_name}.csv"), index=False
        )

        y_true_dkk = all_preds["y_true_dkk"].to_numpy()
        y_pred_dkk = all_preds["y_pred_dkk"].to_numpy()
        log_true = np.log(y_true_dkk)
        log_pred = np.log(y_pred_dkk)
        aggregate_rows.append(
            {
                "model": model_name,
                "fold": "aggregate",
                "n_test": len(all_preds),
                "r2": r2_score(log_true, log_pred),
                "mae": mean_absolute_error(y_true_dkk, y_pred_dkk),
                "mape": mean_absolute_percentage_error(y_true_dkk, y_pred_dkk),
            }
        )

        make_scatter_plot(
            y_true_dkk,
            y_pred_dkk,
            model_name,
            os.path.join(PLOT_DIR, f"{model_name}_scatter.png"),
        )
        make_residual_plot(
            y_true_dkk,
            y_pred_dkk,
            model_name,
            os.path.join(PLOT_DIR, f"{model_name}_residuals.png"),
        )

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame(aggregate_rows)], ignore_index=True
    )
    metrics_df.to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)

    print("\n" + "=" * 88)
    print("Aggregate metrics (5-fold CV on sold properties)")
    print("=" * 88)
    agg_only = metrics_df[metrics_df["fold"] == "aggregate"].copy()
    print(
        agg_only.to_string(
            index=False,
            formatters={
                "r2": "{:.4f}".format,
                "mae": "{:,.0f}".format,
                "mape": "{:.4%}".format,
            },
        )
    )

    elapsed = time.perf_counter() - t0
    print(f"\nTotal time: {elapsed / 60:.1f} min")
    print(f"Outputs in: {OUT_DIR}")


def main() -> None:
    if "--smoke" in sys.argv:
        print("SMOKE MODE: 2 folds, 20 trees", flush=True)
        run_evaluation(n_splits=2, rf_n_estimators=20)
    else:
        run_evaluation()


if __name__ == "__main__":
    main()
