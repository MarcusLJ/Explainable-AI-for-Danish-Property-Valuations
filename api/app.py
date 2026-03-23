"""FastAPI application for the property valuation explainer."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .explain import PropertyExplainer
from .schemas import ExplanationResponse

ARTIFACT_PATH = "models/artifacts/hybrid_model.joblib"

explainer: PropertyExplainer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global explainer
    print("Loading model artifacts ...", flush=True)
    explainer = PropertyExplainer(ARTIFACT_PATH)
    print(
        f"Loaded {len(explainer.bfe_to_idx):,} properties. "
        f"Model metrics: R²={explainer.metrics['r2']:.4f}, "
        f"MAE={explainer.metrics['mae']:.0f}, "
        f"MAPE={explainer.metrics['mape']:.2%}"
    )
    yield


app = FastAPI(
    title="Property Valuation Explainer",
    description="Explains Danish condominium valuations using the reconstructed hybrid model",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "properties_loaded": len(explainer.bfe_to_idx)}


@app.get("/api/explain/{bfe_number}", response_model=ExplanationResponse)
def explain_property(bfe_number: int):
    try:
        return explainer.explain(bfe_number)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"BFE number {bfe_number} not found")


@app.get("/api/search")
def search_bfe(q: str, limit: int = 10):
    """Search BFE numbers by prefix (for autocomplete)."""
    matches = [
        bfe for bfe in explainer.bfe_to_idx
        if str(bfe).startswith(q)
    ]
    return {"results": sorted(matches)[:limit]}


# Serve frontend static files (must be last — catches all unmatched routes)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
