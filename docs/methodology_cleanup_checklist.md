# Methodology Cleanup Checklist

Companion to the repo cleanup that aligns the code with `docs/Main Document draft.md`.
Each item below is a passage in the draft that no longer matches the code and should be reviewed/edited.
Line numbers are from the current draft (review locally — they will shift as you edit).

---

## 1. Single-family homes / row houses (SFE) — out of scope

The deployed pipeline is condominium-only. SFE-specific extraction has been moved to a non-pipeline `sfe_extract.py` and should be removed from the methodology entirely.

- **Line 35** — Table of contents entry: `[3.X.2 Single-Family Homes Features 25]`. Delete the line and renumber subsequent entries.
- **Line 47** — Table of contents entry: `[4.X.2 Single-Family Homes Features 34]`. Delete the line and renumber.
- **Line 284** — "Most apartments and **single-family homes** being valuated semi-annually …". Either reword to talk about condominiums only, or move the sentence to the historical context section (3.x).
- **Line 468–469** — `### 4.2.3 Transaction extraction` paragraph that lists the SFE/row-house extract: "*Single-family and rowhouse trades, filtered to the subtypes NON_COMMERCIAL_VILLA and NON_COMMERCIAL_ROW_HOUSING, yield approximately 685,000 transactions … (XXXX, legacy from our ambitions)*". Delete the italicised SFE sentence in full; keep only the condominium-trades sentence.
- **Line 1130** (Discussion / Limitations) — "It is also important to note that the case of this thesis have covered **only residential condominiums** …". Acceptable to keep, but the wording "the work must be repeated for each type of valuations property" should not imply we already have an SFE artefact.
- **Line 1166** (Future research) — "The **single-family home** would in this be the natural next step …". Acceptable to keep as future work, but ensure no claim is made about having an existing SFE pipeline.

After these edits, verify that any sub-section headings in `3.X` and `4.X` are sequentially numbered.

---

## 2. ESG coastal-erosion — already flagged in the draft

- **Line 462** — explicit XXXX marker:  *"The ESG coastal-erosion fields are kept despite being entirely null in the current extract … (Legacy, we forgot to remove, we could remove all mentions of it and just remove it form the raw data XXXX)"*.

  Action: delete that sentence entirely. The columns `esg_coastal_erosion_category` and `esg_coastal_erosion_score` have been removed from `ml_property_features_extract.py`'s `_SOURCE_INCLUDES`, the `BASE_FIELDNAMES` schema, and the `ALWAYS_KEEP_COLUMNS` exemption. The cleaning step no longer drops them because they no longer exist.

  In the same paragraph, the list of "Five fields … exempted from the null filter" should now read **"Four fields … exempted: balcony_area, the three SLKS heritage fields, and rebuilding_year"** — `esg_coastal_erosion_*` is no longer in the exemption list. (The current count of "Five" appears to mis-count the original list; please verify and fix.)

---

## 3. Trades extraction — `title` column removed

- **Line 468** — *"Each output carries five columns: title, bfe_number, sales_price, trade_date, and municipality_code"*.

  Action: change "five columns" → "four columns" and remove "title," from the list. The condominium trades CSV produced by `trades_extract.py` now has four columns: `bfe_number, sales_price, trade_date, municipality_code`.

---

## 4. Property feature columns — drop methodology mentions of removed columns

Thirty-three columns have been removed from `condominiums_features.csv` (they were extracted only to be dropped immediately by the cleaning step, plus the ESG-coastal-erosion pair). The methodology generally describes columns it actually uses, but please scan for any of the following names and delete or reword the surrounding sentence if found:

- Building / land: `building_damage_insurance`, `on_maritime_territory`, `land_area`, `beach_protection_area`, `forest_reserve_area`, `street_area`, `area_total_floor`, `area_unused_attic`, `area_utilized_attic`, `area_basement`, `area_building_total`, `area_building_residential`, `area_building_commercial`
- Unit: `facilities_toilet`, `facilities_shower`, `rental_status`
- Property-level valuation: `prop_level_valuation_year`, `prop_level_property_value`, `prop_level_land_value`, `valuation_area_valued`, `valuation_legal_category`
- Plan / zoning: `plan_zone`, `plan_zone_status`, `plan_type`, `plan_status`, `plan_max_environment_class`, `plan_min_environment_class`
- ESG categorical: `esg_cloudburst_category`, `esg_coastal_erosion_category`, `esg_coastal_erosion_score`, `esg_groundwater_category`, `esg_searise_category`, `esg_waterways_category`

Most of these are not described individually, but `prop_level_*`, `plan_zone*`, `area_basement`, and `building_damage_insurance` have higher chances of being mentioned — search for them and adjust.

---

## 5. POI extraction — `poi_id` column removed

- **Line ~478** (`### 4.2.4 POI extraction` paragraph) — currently states:  *"The output schema collapses these heterogeneous sources into five columns: poi_id, poi_type, poi_name, lat, lon."*

  Action: change "five columns" → "four columns" and drop `poi_id` from the list. The new POI schema is `poi_type, poi_name, lat, lon`.

- **Section 4.2.5 / 4.2.6** (POI distance enrichment) — if the text says "63 enrichment columns" or otherwise describes that *both* `dist_<type>_m` and `nearest_<type>_name` are emitted, update it. The pipeline now emits only `dist_<type>_m` (one column per POI type, plus `bfe_number`). The `nearest_<type>_name` columns were never consumed downstream.

---

## 6. Row / column counts

- **Line 462** — "*The output extract contains 330,900 rows and 81 columns*". Row count is unchanged. Column count drops by ~33 → roughly **48 columns**. Re-run `head -1 data/raw_data/condominiums_features.csv | tr ',' '\n' | wc -l` after regeneration and substitute the actual number.

---

## 7. Sanity sweep

After the edits above, do a final search of the draft for the following terms and confirm none remain in a load-bearing position:

```
sfe | sfes_features | sfe_rowhouse | NON_COMMERCIAL_VILLA | NON_COMMERCIAL_ROW
title (in the trades context)
poi_id
esg_coastal_erosion
prop_level_
plan_zone_status (the zone_status we keep is plan_zone_status_regulated; the unqualified plan_zone_status is gone)
```
