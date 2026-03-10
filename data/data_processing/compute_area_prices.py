#!/usr/bin/env python3
"""
compute_area_prices.py
----------------------

Computes local square meter prices based on adjusted sales prices for 10 closest neighbors, measured using haversine distance.

Adds:
    area_square_meter_price_2022

Input:
    data/processed_data/condominiums_with_sales.csv

Output:
    data/processed_data/condominiums_with_area_prices.csv
"""

import time
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

INPUT_PATH = "data/processed_data/condominiums_with_sales.csv"
OUTPUT_PATH = "data/processed_data/condominiums_with_area_prices.csv"


# ---------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------

def compute_area_prices(
    df,
    price_col="square_meter_price_2022",
    lat_col="centroid_lat",
    lon_col="centroid_lon",
    k=10,
    weights=None):

    mask_priced = df[price_col].notna()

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

    area_prices = []
    
    for neighbor_idx in indices:
        neighbor_prices = priced_values[neighbor_idx]
        weighted_avg = np.average(neighbor_prices, weights=weights)
        area_prices.append(weighted_avg)
    
    return np.array(area_prices)

# ---------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------

def build_area_price_dataset(k=10, weighting=None):

    t0 = time.perf_counter()

    condo_w_sales = pd.read_csv(INPUT_PATH)

    if weighting is None:
        weighting = [19,17,15,13,11,9,7,5,3,1]

    if len(weighting) != k:
            raise ValueError("Length of weights must equal k")

    weights = np.array(weighting)

    condo_w_sales["area_square_meter_price_2022"] = compute_area_prices(condo_w_sales, k=k, weights=weights)

    condo_w_sales.to_csv(OUTPUT_PATH, index=False)

    elapsed = time.perf_counter() - t0

    print(f"\nSaved → {OUTPUT_PATH}")
    print(f"Rows: {len(condo_w_sales):,}")
    print(f"Time: {elapsed:.1f}s")

# ---------------------------------------------------------------------

if __name__ == "__main__":
    build_area_price_dataset()