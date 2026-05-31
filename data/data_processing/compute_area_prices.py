"""
compute_area_prices.py
----------------------

Computes local square-meter prices from K nearest sold neighbours
(haversine BallTree). Used as the `area_square_meter_price_*` feature in the
hybrid model.

Two property-type modes:

  --type condominium  (default)
      k=10, weights = [19,17,15,13,11,9,7,5,3,1]
      input:  data/processed_data/condominiums_with_sales.csv
      output: data/processed_data/condominiums_with_area_prices.csv

  --type sfe
      k=15, weights = [12.9, 12.0, 11.1, 10.2, 9.3, 8.4, 7.6, 6.7,
                        5.8,  4.9,  4.0,  3.1, 2.2, 1.3, 0.4]
      input:  data/processed_data/sfes_with_sales.csv
      output: data/processed_data/sfes_with_area_prices.csv

Adds:
    area_square_meter_price_2022
"""

import argparse
import time
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# ---------------------------------------------------------------------
# Per-type configuration
# ---------------------------------------------------------------------

CONFIGS = {
    "condominium": {
        "input": "data/processed_data/condominiums_with_sales.csv",
        "output": "data/processed_data/condominiums_with_area_prices.csv",
        "k": 10,
        "weights": [19, 17, 15, 13, 11, 9, 7, 5, 3, 1],
    },
    "sfe": {
        "input": "data/processed_data/sfes_with_sales.csv",
        "output": "data/processed_data/sfes_with_area_prices.csv",
        "k": 15,
        "weights": [
            12.9,
            12.0,
            11.1,
            10.2,
            9.3,
            8.4,
            7.6,
            6.7,
            5.8,
            4.9,
            4.0,
            3.1,
            2.2,
            1.3,
            0.4,
        ],
    },
}


def compute_area_prices(
    df,
    price_col="square_meter_price_2022",
    lat_col="centroid_lat",
    lon_col="centroid_lon",
    k=10,
    weights=None,
):
    """Weighted-average of the K nearest sold neighbours' sqm prices."""
    mask_priced = df[price_col].notna() & (df[price_col] > 0)

    coords_priced = df.loc[mask_priced, [lat_col, lon_col]].values
    coords_all = df[[lat_col, lon_col]].values

    coords_priced = np.radians(coords_priced)
    coords_all = np.radians(coords_all)

    if weights is None:
        weights = np.ones(k)
    weights = np.array(weights)
    if len(weights) != k:
        raise ValueError("Length of weights must equal k")

    tree = BallTree(coords_priced, metric="haversine")
    _, indices = tree.query(coords_all, k=k)

    priced_values = df.loc[mask_priced, price_col].values

    area_prices = np.empty(len(df), dtype=float)
    for i, neighbor_idx in enumerate(indices):
        area_prices[i] = np.average(priced_values[neighbor_idx], weights=weights)
    return area_prices


def build_area_price_dataset(property_type: str = "condominium") -> None:
    cfg = CONFIGS[property_type]
    t0 = time.perf_counter()

    print(f"Loading {cfg['input']} …", flush=True)
    df = pd.read_csv(cfg["input"], low_memory=False)
    print(f"  {len(df):,} rows × {df.shape[1]} cols")

    weights = np.array(cfg["weights"])
    if len(weights) != cfg["k"]:
        raise ValueError("Length of configured weights must equal k")

    print(
        f"\nComputing area square-meter prices "
        f"(k={cfg['k']}, weights sum={weights.sum():.2f}) …",
        flush=True,
    )
    df["area_square_meter_price_2022"] = compute_area_prices(
        df, k=cfg["k"], weights=weights
    )

    df.to_csv(cfg["output"], index=False)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved → {cfg['output']}")
    print(f"Rows: {len(df):,}")
    print(f"Time: {elapsed:.1f}s")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--type",
        choices=sorted(CONFIGS.keys()),
        default="condominium",
        help="Property type to process (default: condominium)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_area_price_dataset(property_type=args.type)
