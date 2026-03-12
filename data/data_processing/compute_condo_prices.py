#!/usr/bin/env python3
"""
compute_condo_prices.py
-----------------------

Filters condominium trades to 2016-2022 keeping the most recent trade for each property.
Computes 2022 indexed price using the municipal price index and calculates price per square meter for the traded properties.
Adds recent sales prices to the condominium features dataset.

Adds:
    price_2022
    square_meter_price_2022

Output:
    data/processed_data/condominiums_with_sales.csv
"""

import time
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

INPUT_TRADES = "data/raw_data/condominium_trades.csv"
INPUT_CONDOS = "data/processed_data/condominiums_clean.csv"
INPUT_INDEX = "data/raw_data/price_index.csv"

OUTPUT_PATH = "data/processed_data/condominiums_with_sales.csv"


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def adjust_condo_prices():

    t0 = time.perf_counter()

    condo_trade = pd.read_csv(INPUT_TRADES)

    condo_trade["trade_date"] = pd.to_datetime(condo_trade["trade_date"])
    condo_trade["title"] = condo_trade["title"].astype(str)

    condo_trade = condo_trade[
        (condo_trade["trade_date"] >= "2016-01-01")
        & (condo_trade["trade_date"] <= "2022-01-01")
    ].copy()

    condo_trade["year"] = condo_trade["trade_date"].dt.year

    condo_trade = condo_trade.sort_values("trade_date").drop_duplicates(
        "bfe_number", keep="last"
    )

    print(f"{len(condo_trade):,} trades after filtering")

    # ------------------------------------------------------------
    # Load price index
    # ------------------------------------------------------------

    price_index = pd.read_csv(
        INPUT_INDEX, sep=";", usecols=lambda c: c == "Kommunekode" or c.startswith("20")
    )

    price_index = price_index.dropna(how="all")

    price_index["Kommunekode"] = price_index["Kommunekode"].astype("Int64")
    price_index = price_index.drop(columns=["2020 (b*)"])

    price_index.rename(columns={"2020 (a*)": "2020"}, inplace=True)

    year_cols = [col for col in price_index.columns if col.startswith("20")]

    for col in year_cols:
        price_index[col] = pd.to_numeric(
            price_index[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )

    price_index = price_index.set_index("Kommunekode")

    # ------------------------------------------------------------
    # Join index
    # ------------------------------------------------------------

    condo_trade = condo_trade.join(price_index, on="municipality_code")

    condo_trade["index_sale_year"] = condo_trade.apply(
        lambda row: row[str(row["year"])], axis=1
    )

    condo_trade.rename(columns={"2022": "index_2022"}, inplace=True)

    condo_trade["price_2022"] = (
        condo_trade["sales_price"]
        * (condo_trade["index_2022"] / condo_trade["index_sale_year"])
    ).round(0)

    year_cols_condo = [col for col in condo_trade.columns if col.startswith("20")]

    condo_trade = condo_trade.drop(columns=year_cols_condo).reset_index(drop=True)

    # ------------------------------------------------------------
    # Merge with condominium features
    # ------------------------------------------------------------

    condo_feat = pd.read_csv(INPUT_CONDOS)

    trade_cols = condo_trade[["bfe_number", "sales_price", "trade_date", "price_2022"]]

    condo_feat = condo_feat.merge(trade_cols, on="bfe_number", how="left")

    condo_feat["square_meter_price_2022"] = (
        condo_feat["price_2022"] / condo_feat["unit_area_total"]
    )

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    condo_feat.to_csv(OUTPUT_PATH, index=False)

    elapsed = time.perf_counter() - t0

    print(f"\nSaved → {OUTPUT_PATH}")
    print(f"Rows: {len(condo_feat):,}")
    print(f"Time: {elapsed:.1f}s")


# ---------------------------------------------------------------------

if __name__ == "__main__":
    adjust_condo_prices()
