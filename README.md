# Master Thesis - Explainable AI for Danish Property Valuations

This repository accompanies a master thesis at Copenhagen Business School. It reconstructs the hybrid hedonic / comparable-sales model that Vurderingsstyrelsen uses to produce preliminary property valuations for Danish **condominiums** (ejerlejligheder) and **single-family estates** (SFEs — parcelhuse and rækkehuse, BBR codes 120, 130, 131), and pairs the reconstruction with a web-based explanation interface that combines visual feature contributions with grounded LLM narratives.

The end product is a working pipeline plus a localhost web application: enter a BFE number or address of any Danish condominium or single-family estate with a 2022 valuation, see the reconstructed valuation alongside the official one, the per-feature contributions, the nearest comparables (10 for condos, 15 for SFEs), and an AI-generated plain-language summary. The API auto-detects the property type from the BFE number — no UI toggle required.

---

## Prerequisites

- **Python 3.12** (the project is developed against version 3.12.11; any 3.12.x should work).
- The dependencies in `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
  Installs `numpy`, `pandas`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn[standard]`, and `google-genai`.
- **Optional**: a `GEMINI_API_KEY` environment variable. Required only for the LLM narrative endpoint (`/api/explain/{bfe}/narrative`); everything else works without it. `GEMINI_MODEL` may also be set to override the default `gemini-3-flash-preview`.

---

## Getting the data

For just starting the localhosted webapplication no addtional data is needed.
If you want to run the full cleaning pipeline to validate results, the raw data can be provided.

The raw data comes from Resights' database as such please request the data from one of the 2 authers:

- **Request the prepared CSVs.** Email `marcussolbakkevej@gmail.dk`|`julie.bach.nielsen@gmail.com` for the raw CSVs:
  - `condominiums_features.csv`, `condominium_trades.csv` — condominium pipeline
  - `sfes_features.csv`, `sfe_rowhouse_trades.csv` — SFE pipeline
  - `poi_features.csv`, `price_index.csv` — shared between both pipelines

  Place them in `data/raw_data/`. The trained condominium artifact (`models/artifacts/hybrid_model.joblib`, ~40 MB) is committed to this repo, so the web application can be started for condominiums without any additional download. The SFE artifact (`models/artifacts/hybrid_model_sfe.joblib`, ~270 MB) is **not committed** because of GitHub's 100 MB file-size limit — regenerate it locally by running the SFE pipeline below (the API gracefully falls back to condominium-only routing if the SFE artifact is missing).

---

## Running the full pipeline

This guides you through how to run the pipeline to validate the model against the provided data.

### Condominium pipeline

```bash
# 1. Distance from each condominium to nearest POI of every type
python data/data_processing/compute_poi_distances.py

# 2. Drop bad rows, normalise types, join POI distances
python data/data_processing/clean_condominiums.py

# 3. Filter sales to 2016–2022 and index to 2022 prices
python data/data_processing/compute_condo_prices.py

# 4. Add weighted neighbour-based area-price feature (k=10)
python data/data_processing/compute_area_prices.py

# 5. Fit the condominium hybrid model and serialise the artifact
python models/hybrid_model.py
```

### SFE pipeline

The SFE chain mirrors the condominium chain with two differences: k=15 neighbours
(with the user-specified decreasing weights), and the sqm-price denominator is the
BBR **weighted area** computed during cleaning.

```bash
# 1. POI distances for SFEs (reuses compute_poi_distances.py with --input/--output)
python data/data_processing/compute_poi_distances.py \
    --input  data/raw_data/sfes_features.csv \
    --output data/processed_data/sfes_poi_distances.csv

# 2. Filter to building_usage ∈ {120 parcelhus, 130 rækkehus, 131 rækkehus},
#    fix types, join POI distances, compute weighted_area
python data/data_processing/clean_sfes.py

# 3. Filter sales 2016–2022, index to 2022, sqm = price_2022 / weighted_area,
#    drop per-municipality MAD outliers from the reference pool
python data/data_processing/compute_sfe_prices.py

# 4. Add weighted neighbour-based area-price feature (k=15)
python data/data_processing/compute_area_prices.py --type sfe

# 5. Fit the SFE hybrid model and serialise the artifact
python models/sfe_hybrid_model.py
```

Running the cleaning pipeline is **optional for most readers** — both artifacts are committed and the API loads them directly. Re-train only if you want to validate the reconstruction or regenerate the artifact from a refreshed dataset.

---

## Running the web application locally

The FastAPI app serves both the JSON API and the static frontend.

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` in a browser. Try a BFE number or address known to have a 2022 valuation (condominium from `data/processed_data/condominiums_clean.csv` or SFE from `data/processed_data/sfes_clean.csv`). The "AI Summary" tab requires the `GEMINI_API_KEY` environment variable to be set; the rest of the interface works without it.

The API auto-detects which model owns a given BFE by checking both loaded artifacts at startup.

API endpoints:
- `GET /api/health` — per-property-type counts and overall total.
- `GET /api/search?q=<prefix>&limit=10` — autocomplete by BFE number or address; results carry `property_type`.
- `GET /api/explain/{bfe_number}` — full structured explanation (valuations, contributions, neighbours). The response carries `property_type` and `area_label`.
- `GET /api/explain/{bfe_number}/narrative` — streamed plain-text LLM summary, generated with a property-type-specific system prompt.

---

## Standalone analysis (origin/main)

Beyond the deployed pipeline, the repository contains the following scripts and notebooks that supported the thesis:

- [scripts/evaluate_models.py](scripts/evaluate_models.py) — 5-fold cross-validation comparison of the hybrid reconstruction against three baselines (OLS-with-anchors, KNN, Random Forest). Targets the realised square-meter sale price (`square_meter_price_2022`) on sold properties only. Writes per-model fold metrics, prediction CSVs, and scatter / residual plots to `models/artifacts/eval/`. Use the `--smoke` flag for a fast 2-fold sanity check with a 20-tree forest.
- [data/data_processing/data_exploration.ipynb](data/data_processing/data_exploration.ipynb) — exploratory analysis of the raw condominium extract: shape, missingness, outlier flags. Underpins the cleaning rules implemented in `clean_condominiums.py`.
- [data/data_exploration/evaluation_explanations.ipynb](data/data_exploration/evaluation_explanations.ipynb) — analysis of the cases where the reconstructed valuation diverges most from the official one; informs the discussion of error modes in the thesis.
- [models/Prompts_for_LLM.md](models/Prompts_for_LLM.md) — the four iterated system prompts evaluated in the prompt-design study, captured as Markdown so they can be copied verbatim into `api/llm.py`.


---

## Repository layout

```
.
├── api/                          FastAPI explainer (loads the joblib at startup)
│   ├── app.py                    HTTP endpoints + static-file mount
│   ├── explain.py                PropertyExplainer (reconstruction + neighbour query)
│   ├── llm.py                    Gemini streaming integration
│   └── schemas.py                Pydantic response models
├── frontend/index.html           Single-page UI (vanilla JS + Chart.js)
├── data/
│   ├── raw_data/                 Drop the requested raw CSVs here
│   ├── data_processing/          POI distances, cleaning, price indexing, area prices
│   └── data_exploration/         Notebooks
├── models/
│   ├── hybrid_model.py           Condominium fitter (k=10, residential-area denominator)
│   ├── sfe_hybrid_model.py       SFE fitter (k=15, weighted-area denominator, no rerank)
│   ├── _shared.py                Helpers shared by both models (region map, rerank, hedonic correction)
│   ├── Prompts_for_LLM.md        LLM prompt iterations
│   └── artifacts/
│       ├── hybrid_model.joblib       Condominium artifact (~40 MB)
│       ├── hybrid_model_sfe.joblib   SFE artifact (gitignored — regenerated locally via the SFE pipeline)
│       └── eval/                     Evaluation plots (regenerated by evaluate_models.py)
├── scripts/
│   └── evaluate_models.py        Cross-validation benchmarking
├── docs/                         Thesis drafts and methodology checklist
└── requirements.txt
```
