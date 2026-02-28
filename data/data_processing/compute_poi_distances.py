"""
compute_poi_distances.py
------------------------
For each condominium (BFE) in condominiums_features.csv, compute the distance
in metres to the closest POI of every type in poi_features.csv, and record
the name of that nearest POI.

Output columns (126 total, 2 per POI type):
  dist_<type>_m       – great-circle distance in metres (float32)
  nearest_<type>_name – poi_name of the closest POI of that type (str)

Usage:
  python compute_poi_distances.py

Memory strategy:
  - Only bfe_number + centroid_lat/lon are loaded from the large condo file.
  - Condo coords are pre-converted to radians once.
  - BallTree is built, queried, and discarded for each POI type independently.
  - Distance arrays stored as float32 (half the footprint of float64).
  - Final DataFrame is assembled in one pass from pre-built arrays, avoiding
    repeated concatenation or copy-on-write overhead.
"""

import re
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# ---------------------------------------------------------------------------
# Paths - You can change this bu it should match for you as well
# ---------------------------------------------------------------------------
INPUT_PATH = "data/raw_data/condominiums_features.csv"
POI_PATH = "data/raw_data/poi_features.csv"
OUT_PATH = "data/processed_data/condominiums_poi_distances.csv"

EARTH_RADIUS_M = 6_371_000.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sanitize(name: str) -> str:
    """Convert a POI type string into a clean ASCII column-name fragment.

    Examples
    --------
    'bus'                                        -> 'bus'
    'Aldersintegreret institution (0-5 år)'      -> 'aldersintegreret_institution_0_5_ar'
    'convenience_store_and_materialists'         -> 'convenience_store_and_materialists'
    """
    s = name.lower().strip()
    # Transliterate common Danish characters - this ensures we don't fuck up somthing when encoding at some point, should prob have done it from the begining
    # Replace anything that is not alphanumeric or underscore with _ - same reason
    s = s.replace("å", "a").replace("æ", "ae").replace("ø", "o")
    s = s.replace("Å", "A").replace("Æ", "AE").replace("Ø", "O")
    s = re.sub(r"[^a-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


# ---------------------------------------------------------------------------
# Main - this is the actual function you run below
# ---------------------------------------------------------------------------
def compute_poi_distances() -> None:
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Load condominium coordinates (minimal columns only)
    # ------------------------------------------------------------------
    print(f"Loading condominiums from {INPUT_PATH} …", flush=True)
    condos = pd.read_csv(
        INPUT_PATH,
        usecols=["bfe_number", "centroid_lat", "centroid_lon"],
        dtype={
            "bfe_number": np.int64,
            "centroid_lat": np.float64,
            "centroid_lon": np.float64,
        },
    )

    # Drop rows without coordinates (cannot compute distances)
    n_before = len(condos)
    condos = condos.dropna(subset=["centroid_lat", "centroid_lon"]).reset_index(
        drop=True
    )
    n_dropped = n_before - len(condos)
    if n_dropped:
        print(f"  Dropped {n_dropped:,} rows with missing coordinates.")

    print(f"  {len(condos):,} condominiums loaded.", flush=True)

    # Pre-convert to radians once - reused for every BallTree query
    condo_rad = np.radians(condos[["centroid_lat", "centroid_lon"]].values)

    # ------------------------------------------------------------------
    # 2. Load POI data (11 MB - should fit in memory running localy)
    # ------------------------------------------------------------------
    print(f"\nLoading POIs from {POI_PATH} …", flush=True)
    pois = pd.read_csv(
        POI_PATH,
        dtype={
            "poi_type": "category",
            "poi_name": str,
            "lat": np.float64,
            "lon": np.float64,
        },
    )
    pois = pois.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    poi_types = sorted(pois["poi_type"].unique())
    n_types = len(poi_types)
    print(f"  {len(pois):,} POIs across {n_types} types loaded.", flush=True)

    # ------------------------------------------------------------------
    # 3. Per-type nearest-neighbour search
    # ------------------------------------------------------------------
    print(f"\nComputing nearest-POI distances …\n{'─' * 60}", flush=True)

    # Pre-allocate result arrays (avoids per-iteration allocation overhead)
    dist_arrays: dict[str, np.ndarray] = {}
    name_arrays: dict[str, np.ndarray] = {}

    for i, poi_type in enumerate(poi_types, start=1):
        safe = sanitize(poi_type)
        subset_poi = pois[pois["poi_type"] == poi_type]
        n_poi = len(subset_poi)

        t_type = time.perf_counter()
        print(
            f"  [{i:>2}/{n_types}] '{poi_type}'  ({n_poi:,} POIs) … ",
            end="",
            flush=True,
        )

        # Build BallTree with haversine metric (expects radians)
        poi_rad = np.radians(subset_poi[["lat", "lon"]].values)
        tree = BallTree(poi_rad, metric="haversine")

        # Query: k=1 nearest neighbour for every condominium
        dist_rad, idx = tree.query(condo_rad, k=1)

        # Convert radians → metres; flatten from (n,1) to (n,)
        dist_m = (dist_rad[:, 0] * EARTH_RADIUS_M).astype(np.float32)

        # Look up the POI name via positional index into the filtered subset
        names = subset_poi["poi_name"].iloc[idx[:, 0]].values

        dist_arrays[f"dist_{safe}_m"] = dist_m
        name_arrays[f"nearest_{safe}_name"] = names

        elapsed = time.perf_counter() - t_type
        print(f"done  ({elapsed:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 4. Assemble result DataFrame and save
    # ------------------------------------------------------------------
    print(f"\n{'─' * 60}\nAssembling output DataFrame …", flush=True)

    # Build ordered dict: bfe_number, then for each type: dist col, name col
    result_data: dict[str, np.ndarray] = {"bfe_number": condos["bfe_number"].values}
    for poi_type in poi_types:
        safe = sanitize(poi_type)
        result_data[f"dist_{safe}_m"] = dist_arrays[f"dist_{safe}_m"]
        result_data[f"nearest_{safe}_name"] = name_arrays[f"nearest_{safe}_name"]

    out = pd.DataFrame(result_data)
    out.to_csv(OUT_PATH, index=False)

    total = time.perf_counter() - t0
    print(f"Saved {len(out):,} rows × {len(out.columns)} columns → {OUT_PATH}")
    print(f"Total time: {total:.1f}s  ({total / 60:.1f} min)")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    compute_poi_distances()
