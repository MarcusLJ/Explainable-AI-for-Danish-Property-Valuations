"""FastAPI application for the property valuation explainer.

Routes between the condominium model and the SFE model by auto-detecting which
artifact owns a given BFE number. Both artifacts are loaded at startup; the
search endpoint merges results from every loaded explainer.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .explain import PropertyExplainer
from .llm import stream_narrative
from .schemas import ExplanationResponse

# Property-type → artifact path. The order matters only for collision logging.
ARTIFACT_PATHS: dict[str, str] = {
    "condominium": "models/artifacts/hybrid_model.joblib",
    "sfe": "models/artifacts/hybrid_model_sfe.joblib",
}

# Populated in lifespan() — one explainer per property type that has an artifact.
explainers: dict[str, PropertyExplainer] = {}
# Combined BFE → property_type lookup for auto-detect routing.
bfe_to_type: dict[int, str] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every artifact present on disk and build the auto-detect map."""
    print("Loading model artifacts …", flush=True)
    for ptype, path in ARTIFACT_PATHS.items():
        if not os.path.exists(path):
            print(f"  [skip] {path} not found — {ptype} routing disabled.")
            continue
        explainer = PropertyExplainer(path)
        explainers[ptype] = explainer
        # Merge BFE → ptype; warn on cross-type collisions (shouldn't happen).
        collisions = 0
        for bfe in explainer.bfe_to_idx:
            existing = bfe_to_type.get(bfe)
            if existing is not None and existing != ptype:
                collisions += 1
                continue  # keep the first owner
            bfe_to_type[bfe] = ptype
        m = explainer.metrics
        print(
            f"  [{ptype}] loaded {len(explainer.bfe_to_idx):,} properties "
            f"(R²={m['r2']:.4f}, MAE={m['mae']:.0f}, MAPE={m['mape']:.2%})"
            + (f"  [{collisions:,} collisions skipped]" if collisions else "")
        )
    if not explainers:
        raise RuntimeError(
            "No model artifacts found on disk — train at least one model first."
        )
    print(f"Total BFEs routable: {len(bfe_to_type):,}", flush=True)
    yield


app = FastAPI(
    title="Property Valuation Explainer",
    description=(
        "Explains Danish condominium and single-family-estate valuations using"
        " the reconstructed hybrid model. The API auto-detects property type"
        " by BFE number."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve(bfe_number: int) -> PropertyExplainer:
    """Look up which explainer owns this BFE; raise KeyError if unknown."""
    ptype = bfe_to_type.get(bfe_number)
    if ptype is None:
        raise KeyError(bfe_number)
    return explainers[ptype]


@app.get("/api/health")
def health():
    """Return per-type property counts and overall total."""
    return {
        "status": "ok",
        "properties_loaded": len(bfe_to_type),
        "by_property_type": {
            ptype: len(exp.bfe_to_idx) for ptype, exp in explainers.items()
        },
    }


@app.get("/api/explain/{bfe_number}", response_model=ExplanationResponse)
def explain_property(bfe_number: int):
    try:
        explainer = _resolve(bfe_number)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"BFE number {bfe_number} not found")
    try:
        return explainer.explain(bfe_number)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"BFE number {bfe_number} not found")


@app.get("/api/explain/{bfe_number}/narrative")
async def explain_narrative(bfe_number: int):
    try:
        explainer = _resolve(bfe_number)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"BFE number {bfe_number} not found")
    try:
        data = explainer.explain(bfe_number)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"BFE number {bfe_number} not found")
    try:
        return StreamingResponse(stream_narrative(data), media_type="text/plain")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/api/search")
def search_properties(q: str, limit: int = 10):
    """Search BFE / address across all loaded explainers.

    Each explainer is asked for up to `limit` matches; the merged list is then
    truncated. Each result item carries `property_type` so the UI can render
    a badge without an extra round-trip.
    """
    merged: list[dict] = []
    per_type_limit = max(1, limit)
    for explainer in explainers.values():
        merged.extend(explainer.search(q, limit=per_type_limit))
    # Stable sort: address-string matches keep their order from each explainer.
    merged = merged[:limit]
    return {"results": merged}


# Serve frontend static files (must be last — catches all unmatched routes)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
