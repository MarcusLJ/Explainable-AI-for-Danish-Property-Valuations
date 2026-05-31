"""
compute_sfe_prices.py
---------------------

Filters SFE trades to 2016–2022 keeping the most recent trade for each property.
Computes 2022 indexed price using the municipal price index and calculates the
weighted-area square-meter price for each traded property.

Then applies a per-municipality MAD-based outlier filter on log(sqm price):
references that deviate strongly from their municipality's median sqm price
get their square_meter_price_2022 cleared, so the BallTree's sold pool excludes
them but the property itself still appears in the dataset (it can still be
valued, just not used as a reference).

Adds:
    sales_price
    trade_date
    price_2022
    square_meter_price_2022   (= price_2022 / weighted_area; cleared for outliers)

Input:
    data/raw_data/sfe_rowhouse_trades.csv
    data/processed_data/sfes_clean.csv
    data/raw_data/price_index.csv

Output:
    data/processed_data/sfes_with_sales.csv
"""

import time

import numpy as np
import pandas as pd


INPUT_TRADES = "data/raw_data/sfe_rowhouse_trades.csv"
INPUT_SFES = "data/processed_data/sfes_clean.csv"
INPUT_INDEX = "data/raw_data/price_index.csv"

OUTPUT_PATH = "data/processed_data/sfes_with_sales.csv"

# MAD threshold for the per-municipality reference filter
# |log(sqm) - median| > MAD_THRESHOLD * MAD → exclude from reference pool
MAD_THRESHOLD = 3.0


def adjust_sfe_prices() -> None:
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Load and filter trades to 2016–2022, most-recent per BFE
    # ------------------------------------------------------------------
    print(f"Loading trades from {INPUT_TRADES} …", flush=True)
    trades = pd.read_csv(INPUT_TRADES)
    trades["trade_date"] = pd.to_datetime(trades["trade_date"])
    trades = trades[
        (trades["trade_date"] >= "2016-01-01") & (trades["trade_date"] <= "2022-01-01")
    ].copy()
    trades["year"] = trades["trade_date"].dt.year
    trades = trades.sort_values("trade_date").drop_duplicates("bfe_number", keep="last")
    print(f"  {len(trades):,} trades after 2016–2022 filter (most-recent per BFE)")

    # ------------------------------------------------------------------
    # 2. Load price index (semicolon-separated, European decimals)
    # ------------------------------------------------------------------
    print(f"\nLoading price index from {INPUT_INDEX} …", flush=True)
    price_index = pd.read_csv(
        INPUT_INDEX,
        sep=";",
        usecols=lambda c: c == "Kommunekode" or c.startswith("20"),
    )
    price_index = price_index.dropna(how="all")
    price_index["Kommunekode"] = price_index["Kommunekode"].astype("Int64")
    if "2020 (b*)" in price_index.columns:
        price_index = price_index.drop(columns=["2020 (b*)"])
    if "2020 (a*)" in price_index.columns:
        price_index = price_index.rename(columns={"2020 (a*)": "2020"})

    year_cols = [c for c in price_index.columns if c.startswith("20")]
    for col in year_cols:
        price_index[col] = pd.to_numeric(
            price_index[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    price_index = price_index.set_index("Kommunekode")

    # ------------------------------------------------------------------
    # 3. Index-adjust sales prices to 2022
    # ------------------------------------------------------------------
    trades = trades.join(price_index, on="municipality_code")
    trades["index_sale_year"] = trades.apply(lambda row: row[str(row["year"])], axis=1)
    trades = trades.rename(columns={"2022": "index_2022"})
    trades["price_2022"] = (
        trades["sales_price"] * (trades["index_2022"] / trades["index_sale_year"])
    ).round(0)
    drop_year_cols = [
        c for c in trades.columns if c.startswith("20") and c != "price_2022"
    ]
    trades = trades.drop(columns=drop_year_cols).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4. Merge into the cleaned SFE features
    # ------------------------------------------------------------------
    print(f"\nLoading SFEs from {INPUT_SFES} …", flush=True)
    sfes = pd.read_csv(INPUT_SFES, low_memory=False)
    if "weighted_area" not in sfes.columns:
        raise SystemExit(
            "weighted_area column missing from sfes_clean.csv — run clean_sfes.py first."
        )

    trade_cols = trades[["bfe_number", "sales_price", "trade_date", "price_2022"]]
    sfes = sfes.merge(trade_cols, on="bfe_number", how="left")

    # square_meter_price_2022 = price_2022 / weighted_area (denominator per spec)
    sfes["square_meter_price_2022"] = sfes["price_2022"] / sfes["weighted_area"].where(
        sfes["weighted_area"] > 0
    )

    sold_mask = sfes["square_meter_price_2022"].notna() & (
        sfes["square_meter_price_2022"] > 0
    )
    print(f"  Joined sales → {sold_mask.sum():,} sold properties (sqm > 0)")

    # ------------------------------------------------------------------
    # 5. Per-municipality MAD outlier filter on log(sqm)
    #
    # The user spec: "Referenceejendomme må ikke adskille sig væsentligt
    # fra andre salg ift størrelse og pris (de ejendomme sorteres fra)".
    # We don't remove the property — we just clear its sqm price so the
    # BallTree sold pool ignores it as a reference candidate.
    # ------------------------------------------------------------------
    print("\nApplying per-municipality MAD outlier filter on log sqm price …")
    sold = sfes.loc[sold_mask, ["municipality_code", "square_meter_price_2022"]].copy()
    sold["log_sqm"] = np.log(sold["square_meter_price_2022"])

    grouped = sold.groupby("municipality_code")["log_sqm"]
    medians = grouped.transform("median")
    mads = grouped.transform(lambda s: np.median(np.abs(s - s.median())))
    # Guard against zero MAD (constant municipalities) — keep everyone
    mads = mads.where(mads > 0, np.inf)

    deviation = np.abs(sold["log_sqm"] - medians) / mads
    outlier_idx = sold.index[deviation > MAD_THRESHOLD]
    n_outliers = len(outlier_idx)
    print(
        f"  Cleared {n_outliers:,} reference properties exceeding ±{MAD_THRESHOLD}·MAD"
        f" ({n_outliers / max(sold_mask.sum(), 1) * 100:.2f}% of sold)"
    )

    # Per-municipality counts for sanity-check
    if n_outliers:
        per_muni = sold.loc[outlier_idx, "municipality_code"].value_counts().head(10)
        print("  Top 10 municipalities by outlier count:")
        for muni, cnt in per_muni.items():
            print(f"    {muni}: {cnt:,}")

    sfes.loc[outlier_idx, "square_meter_price_2022"] = np.nan

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    sfes.to_csv(OUTPUT_PATH, index=False)
    elapsed = time.perf_counter() - t0

    final_sold = (
        sfes["square_meter_price_2022"].notna() & (sfes["square_meter_price_2022"] > 0)
    ).sum()
    print(f"\nSaved → {OUTPUT_PATH}")
    print(f"Rows: {len(sfes):,}  (final reference pool: {final_sold:,} sold)")
    print(f"Time: {elapsed:.1f}s")


if __name__ == "__main__":
    adjust_sfe_prices()
