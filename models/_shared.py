"""
_shared.py
----------
Helpers shared between the condominium and SFE hybrid models.

Contains:
  - MUNICIPALITY_TO_REGION : Danish municipality → NUTS region mapping
  - parse_side / side_sort_key / rerank_neighbors : in-building tie-breaking
    (used by the condominium pipeline; SFE pipeline does not call rerank)
  - SAME_LOCATION_THRESHOLD : haversine threshold for "same building" detection
"""

import re

import numpy as np

# ---------------------------------------------------------------------------
# Municipality code → Region code (official Danish NUTS mapping, 98 entries)
# Region Hovedstaden=84, Sjælland=85, Syddanmark=83, Midtjylland=82, Nordjylland=81
# ---------------------------------------------------------------------------
MUNICIPALITY_TO_REGION = {
    # Region Hovedstaden (84) — 29 municipalities
    101: 84,
    147: 84,
    151: 84,
    153: 84,
    155: 84,
    157: 84,
    159: 84,
    161: 84,
    163: 84,
    165: 84,
    167: 84,
    169: 84,
    173: 84,
    175: 84,
    183: 84,
    185: 84,
    187: 84,
    190: 84,
    201: 84,
    210: 84,
    217: 84,
    219: 84,
    223: 84,
    230: 84,
    240: 84,
    250: 84,
    260: 84,
    270: 84,
    400: 84,
    # Region Sjælland (85) — 17 municipalities
    253: 85,
    259: 85,
    265: 85,
    269: 85,
    306: 85,
    316: 85,
    320: 85,
    326: 85,
    329: 85,
    330: 85,
    336: 85,
    340: 85,
    350: 85,
    360: 85,
    370: 85,
    376: 85,
    390: 85,
    # Region Syddanmark (83) — 22 municipalities
    410: 83,
    420: 83,
    430: 83,
    440: 83,
    450: 83,
    461: 83,
    479: 83,
    480: 83,
    482: 83,
    492: 83,
    510: 83,
    530: 83,
    540: 83,
    550: 83,
    561: 83,
    563: 83,
    573: 83,
    575: 83,
    580: 83,
    607: 83,
    621: 83,
    630: 83,
    # Region Midtjylland (82) — 19 municipalities
    615: 82,
    657: 82,
    661: 82,
    665: 82,
    671: 82,
    706: 82,
    707: 82,
    710: 82,
    727: 82,
    730: 82,
    740: 82,
    741: 82,
    746: 82,
    751: 82,
    756: 82,
    760: 82,
    766: 82,
    779: 82,
    791: 82,
    # Region Nordjylland (81) — 11 municipalities
    773: 81,
    787: 81,
    810: 81,
    813: 81,
    820: 81,
    825: 81,
    840: 81,
    846: 81,
    849: 81,
    851: 81,
    860: 81,
}

# Haversine distance threshold (radians) for "same building" detection — units
# of a condominium share a centroid so their pairwise haversine ≈ 0.
SAME_LOCATION_THRESHOLD = 1e-10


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
    return 1


def rerank_neighbors(
    target_full_idx: int,
    candidate_local: np.ndarray,
    candidate_dists: np.ndarray,
    sold_indices: np.ndarray,
    floors: np.ndarray,
    sides: np.ndarray,
    k: int,
) -> np.ndarray:
    """Re-sort BallTree candidates so that same-building ties are broken
    by self-priority, floor proximity, then side preference.

    Used by the condominium model where multiple units share a centroid.
    The SFE model has one unit per coordinate and skips this step.
    """
    candidate_full = sold_indices[candidate_local]
    target_floor = floors[target_full_idx]
    target_side = sides[target_full_idx]

    n = len(candidate_local)
    sort_keys = np.empty(
        n,
        dtype=[
            ("is_not_self", "i1"),
            ("distance", "f8"),
            ("floor_diff", "i4"),
            ("side_key", "i1"),
        ],
    )

    sort_keys["is_not_self"] = (candidate_full != target_full_idx).astype(np.int8)
    sort_keys["distance"] = candidate_dists
    sort_keys["floor_diff"] = np.abs(floors[candidate_full] - target_floor)

    for i in range(n):
        sort_keys["side_key"][i] = side_sort_key(
            target_side, str(sides[candidate_full[i]])
        )

    order = np.argsort(
        sort_keys, order=("is_not_self", "distance", "floor_diff", "side_key")
    )
    return candidate_local[order[:k]]


def compute_hedonic_correction(
    X_all: np.ndarray,
    nn_full: np.ndarray,
    beta: np.ndarray,
    weights: np.ndarray,
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Chunked hedonic correction for the hybrid model.

    For each row i: average over the K neighbours of (X_all[i] - X_all[nn_full[i, k]]) @ beta,
    weighted by `weights`. Chunked so the intermediate (chunk, K, F) tensor stays small.

    Parameters
    ----------
    X_all : (N, F) — feature matrix for all properties
    nn_full : (N, K) — full-array indices of each row's K neighbours
    beta : (F,) — hedonic coefficients
    weights : (K,) — neighbour weights
    chunk_size : rows per chunk

    Returns
    -------
    (N,) array of weighted log-price corrections.
    """
    n = X_all.shape[0]
    out = np.empty(n, dtype=float)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        X_nb = X_all[nn_full[start:end]]  # (chunk, K, F)
        diff = X_all[start:end, None, :] - X_nb
        corrections = diff @ beta
        out[start:end] = np.average(corrections, axis=1, weights=weights)
    return out
